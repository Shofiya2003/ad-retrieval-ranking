// Command server runs the HTTP serving layer.
//
//	go run ./cmd/server -config config.example.json
//
// Until the gRPC client exists it answers from rank.Fake, and says so in the
// startup log and in every response's bundle_version ("fake").
package main

import (
	"context"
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
	"github.com/Shofiya2003/ad-retrieval-ranking/serving/internal/config"
	"github.com/Shofiya2003/ad-retrieval-ranking/serving/internal/rank"
)

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, "server:", err)
		os.Exit(1)
	}
}

func run() error {
	configPath := flag.String("config", "", "path to a JSON config file (default: built-in local settings)")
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

	ranker := rank.Fake{}
	log.Warn("using the fake ranker: responses are made up, bundle_version is \"fake\"")

	srv := api.New(ranker, cfg.Request, log)
	httpServer := &http.Server{
		Addr:              cfg.HTTP.Addr,
		Handler:           srv.Routes(),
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
