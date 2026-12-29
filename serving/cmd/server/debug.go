package main

import (
	"encoding/json"
	"errors"
	"io/fs"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"time"

	"github.com/Shofiya2003/ad-retrieval-ranking/serving/internal/batch"
	"github.com/Shofiya2003/ad-retrieval-ranking/serving/internal/config"
	"github.com/Shofiya2003/ad-retrieval-ranking/serving/internal/loadtest"
	"github.com/Shofiya2003/ad-retrieval-ranking/serving/internal/retrieval"
	"github.com/Shofiya2003/ad-retrieval-ranking/serving/web"
)

// debug is everything the status page and the /debug endpoints read.
// They're on the same port as the API, which is fine locally; a production
// server would put them on an internal port or export metrics instead.
type debug struct {
	cfg     config.Config
	batcher *batch.Batcher // nil when -fake or -unbatched
	info    retrieval.Info // what the replicas serve; zero when -fake
	load    *loadtest.Runner
	evalDir string // offline measurements; "" to show none
	log     *slog.Logger
}

// evalFiles are the offline measurements the status page shows, by key.
// Each is optional: a missing file is reported as null.
var evalFiles = map[string]string{
	"bench":      "bench.json",      // make bench: HNSW recall, latency, throughput, memory
	"relevance":  "relevance.json",  // make eval: nDCG and the similarity cutoff sweep
	"coherence":  "coherence.json",  // do generated ads describe one product?
	"similarity": "similarity.json", // query similarity, old corpus vs new
}

// routes adds, next to the API:
//
//	GET    /                the status page (serving/web)
//	GET    /debug/system    replicas, config and batcher counters right now
//	GET    /debug/timings   where requests spent their time, by outcome; DELETE resets
//	GET    /debug/samples   one record per request in the timing window
//	POST   /debug/load      start a load test {"clients": 64, "seconds": 10}
//	GET    /debug/load      the current or last load test; DELETE stops it
//	GET    /debug/eval      the offline measurements from -eval-dir
func (d *debug) routes(api http.Handler) http.Handler {
	mux := http.NewServeMux()
	mux.Handle("/", api)

	static := http.FileServerFS(web.FS)
	mux.HandleFunc("GET /{$}", func(w http.ResponseWriter, r *http.Request) {
		http.ServeFileFS(w, r, web.FS, "index.html")
	})
	mux.Handle("GET /web/", http.StripPrefix("/web/", static))

	mux.HandleFunc("GET /debug/system", d.handleSystem)
	mux.HandleFunc("GET /debug/eval", d.handleEval)
	mux.HandleFunc("GET /debug/load", func(w http.ResponseWriter, _ *http.Request) {
		d.writeJSON(w, http.StatusOK, d.load.State())
	})
	mux.HandleFunc("POST /debug/load", d.handleStartLoad)
	mux.HandleFunc("DELETE /debug/load", func(w http.ResponseWriter, _ *http.Request) {
		d.load.Stop()
		w.WriteHeader(http.StatusNoContent)
	})

	if b := d.batcher; b != nil {
		mux.HandleFunc("GET /debug/timings", func(w http.ResponseWriter, _ *http.Request) {
			d.writeJSON(w, http.StatusOK, b.Timings())
		})
		mux.HandleFunc("DELETE /debug/timings", func(w http.ResponseWriter, _ *http.Request) {
			b.ResetTimings()
			w.WriteHeader(http.StatusNoContent)
		})
		// One JSON record per request in the current window, for comparing late
		// requests with on-time ones (batch size, replica, load, query length).
		mux.HandleFunc("GET /debug/samples", func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "application/x-ndjson")
			enc := json.NewEncoder(w)
			for _, s := range b.Samples() {
				if err := enc.Encode(s); err != nil {
					d.log.Error("encode samples", "err", err)
					return
				}
			}
		})
	}
	return mux
}

type systemReport struct {
	Mode          string              `json:"mode"` // batched | unbatched | fake
	BundleVersion string              `json:"bundle_version"`
	Model         string              `json:"model"`
	Ads           int                 `json:"ads"`
	IndexKind     string              `json:"index_kind"`
	Request       config.Request      `json:"request"`
	Ranking       config.Ranking      `json:"ranking"`
	QueueSize     int                 `json:"queue_size"`
	Queued        int                 `json:"queued"`
	Replicas      []replicaReport     `json:"replicas"`
	Stats         *batch.Stats        `json:"stats,omitempty"`
	Timings       *batch.TimingReport `json:"timings,omitempty"`
	Now           time.Time           `json:"now"`
}

type replicaReport struct {
	batch.ReplicaStatus
	Addr string `json:"addr"`
}

func (d *debug) handleSystem(w http.ResponseWriter, _ *http.Request) {
	rep := systemReport{
		Mode:          "fake",
		BundleVersion: d.info.BundleVersion,
		Model:         d.info.ModelName,
		Ads:           d.info.AdCount,
		IndexKind:     d.info.IndexKind,
		Request:       d.cfg.Request,
		Ranking:       d.cfg.Ranking,
		QueueSize:     d.cfg.Retrieval.QueueSize,
		Replicas:      []replicaReport{},
		Now:           time.Now(),
	}
	if d.info.BundleVersion != "" {
		rep.Mode = "unbatched"
	}
	if b := d.batcher; b != nil {
		rep.Mode = "batched"
		rep.Queued = b.Queued()
		// Replicas() is in config order, like cfg.Retrieval.Replicas.
		for i, s := range b.Replicas() {
			rep.Replicas = append(rep.Replicas, replicaReport{ReplicaStatus: s, Addr: d.cfg.Retrieval.Replicas[i].Addr})
		}
		stats, timings := b.Stats(), b.Timings()
		rep.Stats, rep.Timings = &stats, &timings
	}
	d.writeJSON(w, http.StatusOK, rep)
}

func (d *debug) handleEval(w http.ResponseWriter, _ *http.Request) {
	out := map[string]json.RawMessage{}
	for key, name := range evalFiles {
		out[key] = json.RawMessage("null")
		if d.evalDir == "" {
			continue
		}
		b, err := os.ReadFile(filepath.Join(d.evalDir, name))
		if err != nil {
			if !errors.Is(err, fs.ErrNotExist) {
				d.log.Warn("read eval file", "file", name, "err", err)
			}
			continue
		}
		if !json.Valid(b) {
			d.log.Warn("eval file is not JSON", "file", name)
			continue
		}
		out[key] = b
	}
	d.writeJSON(w, http.StatusOK, out)
}

func (d *debug) handleStartLoad(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Clients int     `json:"clients"`
		Seconds float64 `json:"seconds"`
	}
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1024)).Decode(&body); err != nil {
		d.writeJSON(w, http.StatusBadRequest, map[string]string{"error": "body must be {\"clients\": n, \"seconds\": s}"})
		return
	}
	err := d.load.Start(body.Clients, time.Duration(body.Seconds*float64(time.Second)))
	switch {
	case errors.Is(err, loadtest.ErrBusy):
		d.writeJSON(w, http.StatusConflict, map[string]string{"error": err.Error()})
	case err != nil:
		d.writeJSON(w, http.StatusBadRequest, map[string]string{"error": err.Error()})
	default:
		d.log.Info("load test started", "clients", body.Clients, "seconds", body.Seconds)
		w.WriteHeader(http.StatusAccepted)
	}
}

func (d *debug) writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	if err := json.NewEncoder(w).Encode(v); err != nil {
		d.log.Error("encode debug response", "err", err)
	}
}
