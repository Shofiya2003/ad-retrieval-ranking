// Package config loads the serving layer's settings from a JSON file.
//
// Everything that changes how the server behaves under load (deadlines,
// queue size, how many batches each Python replica may have in flight, how
// big a batch may be) lives here rather than in code, so it can be tuned from
// a load test without a rebuild. Load fails on anything it doesn't recognise
// or can't make sense of: a typo in a config key should stop the server, not
// silently leave a default in place.
package config

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"os"
	"time"
)

type Config struct {
	HTTP      HTTP      `json:"http"`
	Request   Request   `json:"request"`
	Retrieval Retrieval `json:"retrieval"`
	Ranking   Ranking   `json:"ranking"`
}

type HTTP struct {
	Addr              string   `json:"addr"`
	ReadHeaderTimeout Duration `json:"read_header_timeout"`
	ReadTimeout       Duration `json:"read_timeout"`
	WriteTimeout      Duration `json:"write_timeout"`
	IdleTimeout       Duration `json:"idle_timeout"`
	// How long in-flight requests get to finish after SIGTERM.
	ShutdownTimeout Duration `json:"shutdown_timeout"`
}

type Request struct {
	// The whole budget for one /v1/rank call, from the handler starting to
	// the response being ready. Every downstream step works within it.
	Deadline      Duration `json:"deadline"`
	DefaultK      int      `json:"default_k"`
	MaxK          int      `json:"max_k"`
	MaxQueryBytes int      `json:"max_query_bytes"`
	MaxBodyBytes  int64    `json:"max_body_bytes"`
}

type Retrieval struct {
	// How long startup waits for every replica to answer GetInfo. A replica
	// only opens its port after building its HNSW index (~30s for 44,200
	// ads), so this has to cover that.
	StartupTimeout Duration `json:"startup_timeout"`
	// Requests waiting for a free slot on any replica. When it's full the
	// server answers 503 at once instead of queueing work it can't finish.
	QueueSize int       `json:"queue_size"`
	Replicas  []Replica `json:"replicas"`
}

// Replica is one Python retrieval server and how much work Go may give it.
//
// The capacity figures are set by hand for now. The plan is for each replica
// to announce them in GetInfo, with these values as the fallback.
type Replica struct {
	Name string `json:"name"`
	Addr string `json:"addr"`
	// Batches Go may have outstanding on this replica at once (its tokens).
	MaxInflightBatches int `json:"max_inflight_batches"`
	// Most queries Go will put in one batch for this replica.
	MaxBatchSize int `json:"max_batch_size"`
}

// Ranking sets which retrieved ads compete for the top k.
type Ranking struct {
	// Ads to retrieve per query for ranking to choose from. A request for
	// more than this retrieves what it asked for. More gives high bids
	// further down the list a chance, and costs retrieval time.
	Candidates int `json:"candidates"`
	// Ads less similar to the query than this are never shown, whatever they
	// bid. A query with no ad above it gets an empty list.
	MinSimilarity float64 `json:"min_similarity"`
}

// maxCandidates is the most the retrieval service returns for one query.
const maxCandidates = 1000

func (r Ranking) Validate() error {
	var errs []error
	if r.Candidates < 1 || r.Candidates > maxCandidates {
		errs = append(errs, fmt.Errorf("ranking.candidates must be in 1..%d, got %d", maxCandidates, r.Candidates))
	}
	// Not below 0: score is similarity x bid, so among ads with negative
	// similarity the lowest bid would win. Written to reject NaN too.
	if !(r.MinSimilarity >= 0 && r.MinSimilarity <= 1) {
		errs = append(errs, fmt.Errorf("ranking.min_similarity must be in 0..1, got %v", r.MinSimilarity))
	}
	return errors.Join(errs...)
}

// Default is a working single-replica setup for local development.
func Default() Config {
	return Config{
		HTTP: HTTP{
			Addr:              ":8080",
			ReadHeaderTimeout: Duration(2 * time.Second),
			ReadTimeout:       Duration(5 * time.Second),
			WriteTimeout:      Duration(5 * time.Second),
			IdleTimeout:       Duration(60 * time.Second),
			ShutdownTimeout:   Duration(10 * time.Second),
		},
		Request: Request{
			Deadline:      Duration(100 * time.Millisecond),
			DefaultK:      10,
			MaxK:          100,
			MaxQueryBytes: 1024,
			MaxBodyBytes:  8 << 10,
		},
		Retrieval: Retrieval{
			StartupTimeout: Duration(90 * time.Second),
			QueueSize:      1024,
			Replicas: []Replica{
				{Name: "local", Addr: "localhost:50051", MaxInflightBatches: 2, MaxBatchSize: 16},
			},
		},
		Ranking: Ranking{Candidates: 100, MinSimilarity: 0.40},
	}
}

// Load reads path over the defaults: keys the file leaves out keep their
// default value, unknown keys are an error.
func Load(path string) (Config, error) {
	cfg := Default()
	// encoding/json decodes array elements on top of whatever the slice
	// already holds, without zeroing them first. Decoding over the default
	// replica would let a file entry that leaves out a field silently inherit
	// it from "local". So the list starts empty, and the default list is only
	// used when the file has no replicas key at all.
	defaultReplicas := cfg.Retrieval.Replicas
	cfg.Retrieval.Replicas = nil
	data, err := os.ReadFile(path)
	if err != nil {
		return Config{}, fmt.Errorf("config: %w", err)
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&cfg); err != nil {
		return Config{}, fmt.Errorf("config: %s: %w", path, err)
	}
	if dec.More() {
		return Config{}, fmt.Errorf("config: %s: trailing data after the JSON object", path)
	}
	if cfg.Retrieval.Replicas == nil {
		cfg.Retrieval.Replicas = defaultReplicas
	}
	if err := cfg.Validate(); err != nil {
		return Config{}, fmt.Errorf("config: %s: %w", path, err)
	}
	return cfg, nil
}

// Validate reports every problem at once, so fixing a config file takes one
// round trip rather than one per mistake.
func (c Config) Validate() error {
	var errs []error
	bad := func(format string, args ...any) { errs = append(errs, fmt.Errorf(format, args...)) }

	if _, _, err := net.SplitHostPort(c.HTTP.Addr); err != nil {
		bad("http.addr %q: %v", c.HTTP.Addr, err)
	}
	for name, d := range map[string]Duration{
		"http.read_header_timeout":  c.HTTP.ReadHeaderTimeout,
		"http.read_timeout":         c.HTTP.ReadTimeout,
		"http.write_timeout":        c.HTTP.WriteTimeout,
		"http.idle_timeout":         c.HTTP.IdleTimeout,
		"http.shutdown_timeout":     c.HTTP.ShutdownTimeout,
		"request.deadline":          c.Request.Deadline,
		"retrieval.startup_timeout": c.Retrieval.StartupTimeout,
	} {
		if d <= 0 {
			bad("%s must be positive, got %s", name, d)
		}
	}
	// A request that outlives the connection's write timeout gets cut off
	// mid-response instead of getting a clean 504.
	if c.Request.Deadline >= c.HTTP.WriteTimeout {
		bad("request.deadline (%s) must be shorter than http.write_timeout (%s)", c.Request.Deadline, c.HTTP.WriteTimeout)
	}

	r := c.Request
	if r.MaxK < 1 {
		bad("request.max_k must be at least 1, got %d", r.MaxK)
	}
	if r.DefaultK < 1 || r.DefaultK > r.MaxK {
		bad("request.default_k must be in 1..max_k (%d), got %d", r.MaxK, r.DefaultK)
	}
	if r.MaxQueryBytes < 1 {
		bad("request.max_query_bytes must be at least 1, got %d", r.MaxQueryBytes)
	}
	if r.MaxBodyBytes <= int64(r.MaxQueryBytes) {
		bad("request.max_body_bytes (%d) must be larger than max_query_bytes (%d)", r.MaxBodyBytes, r.MaxQueryBytes)
	}

	if c.Retrieval.QueueSize < 1 {
		bad("retrieval.queue_size must be at least 1, got %d", c.Retrieval.QueueSize)
	}
	if len(c.Retrieval.Replicas) == 0 {
		bad("retrieval.replicas: need at least one")
	}
	names := map[string]bool{}
	addrs := map[string]bool{}
	for i, rep := range c.Retrieval.Replicas {
		at := fmt.Sprintf("retrieval.replicas[%d]", i)
		if rep.Name == "" {
			bad("%s.name is empty", at)
		} else if names[rep.Name] {
			bad("%s.name %q is used twice", at, rep.Name)
		}
		names[rep.Name] = true
		if _, _, err := net.SplitHostPort(rep.Addr); err != nil {
			bad("%s.addr %q: %v", at, rep.Addr, err)
		} else if addrs[rep.Addr] {
			// Two entries for one server would double its tokens and
			// overload it while looking like spare capacity.
			bad("%s.addr %q is used twice", at, rep.Addr)
		}
		addrs[rep.Addr] = true
		if rep.MaxInflightBatches < 1 {
			bad("%s.max_inflight_batches must be at least 1, got %d", at, rep.MaxInflightBatches)
		}
		if rep.MaxBatchSize < 1 {
			bad("%s.max_batch_size must be at least 1, got %d", at, rep.MaxBatchSize)
		}
	}
	if err := c.Ranking.Validate(); err != nil {
		errs = append(errs, err)
	}
	return errors.Join(errs...)
}

// Duration is a time.Duration written in config files as a string such as
// "100ms" or "5s", so nobody has to guess the unit of a bare number.
type Duration time.Duration

func (d Duration) Std() time.Duration { return time.Duration(d) }

func (d Duration) String() string { return time.Duration(d).String() }

func (d Duration) MarshalJSON() ([]byte, error) { return json.Marshal(d.String()) }

func (d *Duration) UnmarshalJSON(b []byte) error {
	var s string
	if err := json.Unmarshal(b, &s); err != nil {
		return fmt.Errorf("duration must be a string like \"100ms\", got %s", b)
	}
	parsed, err := time.ParseDuration(s)
	if err != nil {
		return err
	}
	*d = Duration(parsed)
	return nil
}
