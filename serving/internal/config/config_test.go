package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func writeConfig(t *testing.T, body string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "config.json")
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestDefaultIsValid(t *testing.T) {
	if err := Default().Validate(); err != nil {
		t.Fatalf("default config is invalid: %v", err)
	}
}

func TestExampleFileLoads(t *testing.T) {
	cfg, err := Load("../../config.example.json")
	if err != nil {
		t.Fatal(err)
	}
	if got := len(cfg.Retrieval.Replicas); got != 2 {
		t.Fatalf("replicas = %d, want 2", got)
	}
	if cfg.Request.Deadline.Std() != 100*time.Millisecond {
		t.Fatalf("deadline = %s, want 100ms", cfg.Request.Deadline)
	}
}

func TestOmittedKeysKeepDefaults(t *testing.T) {
	cfg, err := Load(writeConfig(t, `{"request": {"deadline": "80ms"}}`))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Request.Deadline.Std() != 80*time.Millisecond {
		t.Errorf("deadline = %s, want 80ms", cfg.Request.Deadline)
	}
	if cfg.Request.MaxK != Default().Request.MaxK {
		t.Errorf("max_k = %d, want the default %d", cfg.Request.MaxK, Default().Request.MaxK)
	}
	if cfg.HTTP.Addr != Default().HTTP.Addr {
		t.Errorf("addr = %q, want the default", cfg.HTTP.Addr)
	}
}

func TestReplicasInFileReplaceTheDefaultList(t *testing.T) {
	cfg, err := Load(writeConfig(t, `{"retrieval": {"replicas": [
		{"name": "gpu", "addr": "10.0.0.5:50051", "max_inflight_batches": 4, "max_batch_size": 64}
	]}}`))
	if err != nil {
		t.Fatal(err)
	}
	reps := cfg.Retrieval.Replicas
	if len(reps) != 1 || reps[0].Name != "gpu" || reps[0].MaxInflightBatches != 4 || reps[0].MaxBatchSize != 64 {
		t.Fatalf("replicas = %+v", reps)
	}
}

// A replica in the file must not pick up fields from the default replica
// that encoding/json would otherwise decode it on top of.
func TestFileReplicaDoesNotInheritDefaultFields(t *testing.T) {
	_, err := Load(writeConfig(t, `{"retrieval": {"replicas": [{"name": "a", "addr": "a:1"}]}}`))
	if err == nil || !strings.Contains(err.Error(), "max_inflight_batches") || !strings.Contains(err.Error(), "max_batch_size") {
		t.Fatalf("want errors for both missing capacity fields, got %v", err)
	}
}

func TestLoadRejects(t *testing.T) {
	cases := []struct {
		name, body, wantErr string
	}{
		{"unknown key", `{"request": {"dealine": "80ms"}}`, `unknown field "dealine"`},
		{"bare number duration", `{"request": {"deadline": 100}}`, `like "100ms"`},
		{"bad duration", `{"request": {"deadline": "fast"}}`, `invalid duration`},
		{"trailing data", `{} {}`, "trailing data"},
		{"not json", `deadline: 100ms`, "invalid character"},
		{"negative deadline", `{"request": {"deadline": "-1s"}}`, "request.deadline must be positive"},
		{"deadline past write timeout", `{"request": {"deadline": "6s"}}`, "must be shorter than http.write_timeout"},
		{"default k above max", `{"request": {"default_k": 200}}`, "request.default_k"},
		{"body not above query", `{"request": {"max_body_bytes": 100}}`, "max_body_bytes"},
		{"bad http addr", `{"http": {"addr": "8080"}}`, `http.addr "8080"`},
		{"no candidates", `{"ranking": {"candidates": 0}}`, "ranking.candidates"},
		{"more candidates than retrieval returns", `{"ranking": {"candidates": 1001}}`, "ranking.candidates"},
		{"negative min similarity", `{"ranking": {"min_similarity": -0.1}}`, "ranking.min_similarity"},
		{"min similarity above 1", `{"ranking": {"min_similarity": 40}}`, "ranking.min_similarity"},
		{"no queue", `{"retrieval": {"queue_size": 0}}`, "retrieval.queue_size"},
		{"no replicas", `{"retrieval": {"replicas": []}}`, "need at least one"},
		{"replica without name", `{"retrieval": {"replicas": [
			{"addr": "a:1", "max_inflight_batches": 1, "max_batch_size": 1}]}}`, "name is empty"},
		{"duplicate name", `{"retrieval": {"replicas": [
			{"name": "a", "addr": "a:1", "max_inflight_batches": 1, "max_batch_size": 1},
			{"name": "a", "addr": "b:1", "max_inflight_batches": 1, "max_batch_size": 1}]}}`, `"a" is used twice`},
		{"duplicate addr", `{"retrieval": {"replicas": [
			{"name": "a", "addr": "a:1", "max_inflight_batches": 1, "max_batch_size": 1},
			{"name": "b", "addr": "a:1", "max_inflight_batches": 1, "max_batch_size": 1}]}}`, `"a:1" is used twice`},
		{"zero inflight", `{"retrieval": {"replicas": [
			{"name": "a", "addr": "a:1", "max_inflight_batches": 0, "max_batch_size": 1}]}}`, "max_inflight_batches"},
		{"zero batch size", `{"retrieval": {"replicas": [
			{"name": "a", "addr": "a:1", "max_inflight_batches": 1, "max_batch_size": 0}]}}`, "max_batch_size"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := Load(writeConfig(t, tc.body))
			if err == nil {
				t.Fatalf("loaded; want an error containing %q", tc.wantErr)
			}
			if !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("error %q does not mention %q", err, tc.wantErr)
			}
		})
	}
}

func TestValidateReportsEveryProblem(t *testing.T) {
	cfg := Default()
	cfg.Request.MaxK = 0
	cfg.Retrieval.QueueSize = 0
	cfg.Retrieval.Replicas[0].MaxBatchSize = 0
	err := cfg.Validate()
	if err == nil {
		t.Fatal("want an error")
	}
	for _, want := range []string{"request.max_k", "retrieval.queue_size", "max_batch_size"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error does not mention %q:\n%v", want, err)
		}
	}
}

func TestMissingFile(t *testing.T) {
	if _, err := Load(filepath.Join(t.TempDir(), "nope.json")); err == nil {
		t.Fatal("want an error for a missing file")
	}
}
