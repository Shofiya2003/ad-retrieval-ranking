// Command server runs the HTTP serving layer.
//
//	go run ./cmd/server -config config.example.json
//
// At startup it connects to every Python retrieval replica in the config and
// checks they all serve the same bundle and model, waiting up to
// retrieval.startup_timeout for replicas that are still building their index.
// It only reports ready once that has passed.
//
// Each request retrieves candidates and ranks them by similarity x bid.
// Retrieval goes through the batcher, which groups concurrent requests into one
// RetrieveBatch call per free replica slot. -unbatched sends one RPC per
// request instead (the baseline to compare against), and -fake answers from
// made-up data without any replica.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/signal"
	"syscall"

	"github.com/Shofiya2003/ad-retrieval-ranking/serving/internal/api"
	"github.com/Shofiya2003/ad-retrieval-ranking/serving/internal/batch"
	"github.com/Shofiya2003/ad-retrieval-ranking/serving/internal/config"
	"github.com/Shofiya2003/ad-retrieval-ranking/serving/internal/rank"
	"github.com/Shofiya2003/ad-retrieval-ranking/serving/internal/ranking"
	"github.com/Shofiya2003/ad-retrieval-ranking/serving/internal/retrieval"
)

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, "server:", err)
		os.Exit(1)
	}
}

func run() error {
	configPath := flag.String("config", "", "path to a JSON config file (default: built-in local settings)")
	fake := flag.Bool("fake", false, "answer from made-up data instead of the retrieval replicas")
	unbatched := flag.Bool("unbatched", false, "send one RPC per request instead of batching (baseline)")
	flag.Parse()

	log := slog.New(slog.NewJSONHandler(os.Stdout, nil))

	cfg := config.Default()
	if *configPath != "" {
		var err error
		if cfg, err = config.Load(*configPath); err != nil {
			return err
		}
	} else if err := cfg.Validate(); err != nil {
		return fmt.Errorf("built-in config: %w", err)
	}

	var ranker rank.Ranker
	var timings *batch.Batcher // set when batching, for /debug/timings
	if *fake {
		ranker = rank.Fake{}
		log.Warn("using the fake ranker: responses are made up, bundle_version is \"fake\"")
	} else {
		log.Info("connecting to retrieval replicas", "replicas", len(cfg.Retrieval.Replicas),
			"timeout", cfg.Retrieval.StartupTimeout.String())
		dialCtx, cancel := context.WithTimeout(context.Background(), cfg.Retrieval.StartupTimeout.Std())
		clients, err := retrieval.DialAll(dialCtx, cfg.Retrieval.Replicas)
		cancel()
		if err != nil {
			return fmt.Errorf("retrieval replicas: %w", err)
		}
		defer func() {
			for _, c := range clients {
				c.Close()
			}
		}()
		for _, c := range clients {
			info := c.Info()
			log.Info("replica ready", "replica", c.Name(), "bundle_version", info.BundleVersion,
				"model", info.ModelName, "ads", info.AdCount, "max_batch_size", info.MaxBatchSize)
		}
		var retriever rank.Retriever
		if *unbatched {
			log.Warn("batching is off: one RPC per request")
			if retriever, err = retrieval.NewUnbatched(clients); err != nil {
				return err
			}
		} else {
			// DialAll returns clients in config order, so clients[i] is
			// cfg.Retrieval.Replicas[i].
			backends := make([]batch.Backend, len(clients))
			for i, c := range clients {
				rep := cfg.Retrieval.Replicas[i]
				backends[i] = batch.Backend{Replica: c, MaxInflight: rep.MaxInflightBatches, MaxBatch: rep.MaxBatchSize}
			}
			batcher, err := batch.New(backends, batch.DefaultOptions(cfg.Retrieval.QueueSize), log)
			if err != nil {
				return err
			}
			// Deferred after the clients' Close, so it runs before it: the
			// batcher finishes its in-flight batches while the connections
			// are still open. It runs after the HTTP server has drained.
			defer func() {
				batcher.Close()
				s := batcher.Stats()
				log.Info("batcher stopped", "batches", s.Batches, "queries", s.Queries,
					"retried", s.Retried, "expired", s.Expired, "rejected", s.Rejected, "unavailable", s.Unavailable)
			}()
			retriever = batcher
			timings = batcher
		}
		if ranker, err = ranking.New(retriever, cfg.Ranking); err != nil {
			return err
		}
	}

	srv := api.New(ranker, cfg.Request, log)
	httpServer := &http.Server{
		Addr:              cfg.HTTP.Addr,
		Handler:           withDebug(srv.Routes(), timings, log),
		ReadHeaderTimeout: cfg.HTTP.ReadHeaderTimeout.Std(),
		ReadTimeout:       cfg.HTTP.ReadTimeout.Std(),
		WriteTimeout:      cfg.HTTP.WriteTimeout.Std(),
		IdleTimeout:       cfg.HTTP.IdleTimeout.Std(),
	}

	// Bind before reporting ready, so a port clash fails startup loudly
	// instead of surfacing later from a goroutine.
	ln, err := net.Listen("tcp", cfg.HTTP.Addr)
	if err != nil {
		return err
	}

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	serveErr := make(chan error, 1)
	go func() { serveErr <- httpServer.Serve(ln) }()

	srv.SetReady(true)
	log.Info("serving", "addr", ln.Addr().String(), "deadline", cfg.Request.Deadline.String(),
		"replicas", len(cfg.Retrieval.Replicas))

	select {
	case err := <-serveErr:
		return err
	case <-ctx.Done():
	}

	// Shutdown order: report not-ready first so load balancers stop sending
	// new work, then let in-flight requests finish within the timeout.
	log.Info("shutting down", "timeout", cfg.HTTP.ShutdownTimeout.String())
	srv.SetReady(false)
	shutdownCtx, cancel := context.WithTimeout(context.Background(), cfg.HTTP.ShutdownTimeout.Std())
	defer cancel()
	if err := httpServer.Shutdown(shutdownCtx); err != nil {
		return fmt.Errorf("shutdown: %w", err)
	}
	if err := <-serveErr; !errors.Is(err, http.ErrServerClosed) {
		return err
	}
	log.Info("stopped")
	return nil
}

// withDebug adds /debug/timings and /debug/samples next to the API when the
// batcher is in use. GET /debug/timings reports where requests spent their
// time, grouped by outcome; DELETE starts a fresh window (the load generator
// does this before a run). GET /debug/samples returns the raw records.
// It's on the same port as the API, which is fine locally; a production
// server would put it on an internal port or export metrics instead.
func withDebug(routes http.Handler, b *batch.Batcher, log *slog.Logger) http.Handler {
	if b == nil {
		return routes
	}
	mux := http.NewServeMux()
	mux.Handle("/", routes)
	mux.HandleFunc("GET /debug/timings", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		enc := json.NewEncoder(w)
		enc.SetIndent("", "  ")
		if err := enc.Encode(b.Timings()); err != nil {
			log.Error("encode timings", "err", err)
		}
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
				log.Error("encode samples", "err", err)
				return
			}
		}
	})
	return mux
}
