// Package loadtest sends closed-loop load to POST /v1/rank: Clients workers
// each send requests back to back for Duration, every query different, so no
// cache can help. cmd/loadgen runs it from the command line; the server runs
// it behind /debug/load for the status page.
//
// Closed loop means a worker sends its next request only once the last one
// has answered, so the load adapts to the server: Clients is how many
// requests are in flight, not a request rate.
package loadtest

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"slices"
	"strconv"
	"sync"
	"time"
)

type Options struct {
	URL      string        // the /v1/rank endpoint
	Clients  int           // concurrent workers
	Duration time.Duration // how long to send for
	K        int           // ads per request
	Tick     time.Duration // how often OnTick is called; 0 means never
	OnTick   func(Point)   // called from one goroutine, never concurrently
}

// Point covers one tick: requests that finished during it.
type Point struct {
	T        float64        `json:"t"` // seconds since the start, at the end of the tick
	OKPerSec float64        `json:"ok_per_s"`
	P50MS    float64        `json:"p50_ms"` // of the successful requests
	P95MS    float64        `json:"p95_ms"`
	P99MS    float64        `json:"p99_ms"`
	Failed   int            `json:"failed"` // non-200 answers and transport errors
	Statuses map[string]int `json:"statuses"`
}

// Summary covers the whole run.
type Summary struct {
	Clients  int            `json:"clients"`
	Seconds  float64        `json:"seconds"`
	OK       int            `json:"ok"`
	OKPerSec float64        `json:"ok_per_s"`
	P50MS    float64        `json:"p50_ms"`
	P95MS    float64        `json:"p95_ms"`
	P99MS    float64        `json:"p99_ms"`
	MaxMS    float64        `json:"max_ms"`
	Failed   int            `json:"failed"`
	OKShare  float64        `json:"ok_share"` // successful / all answers
	Statuses map[string]int `json:"statuses"` // HTTP status -> count; "error" for transport errors
}

const MaxClients = 1024

var words = []string{"tax", "jacket", "flights", "dog food", "headphones", "python course",
	"running shoes", "meal kit", "laptop", "yoga mat"}

// Run blocks until Duration has passed or ctx is cancelled.
func Run(ctx context.Context, opts Options) (Summary, error) {
	if opts.Clients < 1 || opts.Clients > MaxClients {
		return Summary{}, fmt.Errorf("loadtest: clients must be 1..%d, got %d", MaxClients, opts.Clients)
	}
	if opts.Duration <= 0 {
		return Summary{}, errors.New("loadtest: duration must be positive")
	}
	if opts.K < 1 {
		opts.K = 10
	}
	client := &http.Client{
		Transport: &http.Transport{MaxIdleConns: opts.Clients, MaxIdleConnsPerHost: opts.Clients},
		Timeout:   5 * time.Second,
	}
	defer client.CloseIdleConnections()

	ctx, cancel := context.WithTimeout(ctx, opts.Duration)
	defer cancel()
	start := time.Now()

	var mu sync.Mutex
	var all, window []time.Duration
	statuses, windowStatuses := map[string]int{}, map[string]int{}
	failed, windowFailed := 0, 0
	record := func(code int, el time.Duration) {
		key := "error"
		if code > 0 {
			key = strconv.Itoa(code)
		}
		mu.Lock()
		defer mu.Unlock()
		statuses[key]++
		windowStatuses[key]++
		if code == http.StatusOK {
			all = append(all, el)
			window = append(window, el)
		} else {
			failed++
			windowFailed++
		}
	}

	var wg sync.WaitGroup
	for w := range opts.Clients {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; ctx.Err() == nil; i++ {
				body := fmt.Sprintf(`{"query":"cheap %s deal %d-%d","k":%d}`, words[(w+i)%len(words)], w, i, opts.K)
				t := time.Now()
				code := send(ctx, client, opts.URL, body)
				if ctx.Err() != nil && code <= 0 {
					return // cut off by the end of the run, not an error
				}
				record(code, time.Since(t))
			}
		}()
	}

	done := make(chan struct{})
	go func() { wg.Wait(); close(done) }()
	if opts.Tick > 0 && opts.OnTick != nil {
		ticker := time.NewTicker(opts.Tick)
		last := start
	loop:
		for {
			select {
			case <-done:
				break loop
			case now := <-ticker.C:
				mu.Lock()
				lat, st, f := window, windowStatuses, windowFailed
				window, windowStatuses, windowFailed = nil, map[string]int{}, 0
				mu.Unlock()
				slices.Sort(lat)
				opts.OnTick(Point{
					T:        now.Sub(start).Seconds(),
					OKPerSec: float64(len(lat)) / now.Sub(last).Seconds(),
					P50MS:    pct(lat, 0.50), P95MS: pct(lat, 0.95), P99MS: pct(lat, 0.99),
					Failed: f, Statuses: st,
				})
				last = now
			}
		}
		ticker.Stop()
	}
	<-done

	elapsed := time.Since(start).Seconds()
	slices.Sort(all)
	s := Summary{
		Clients: opts.Clients, Seconds: elapsed, OK: len(all),
		OKPerSec: float64(len(all)) / elapsed,
		P50MS:    pct(all, 0.50), P95MS: pct(all, 0.95), P99MS: pct(all, 0.99), MaxMS: pct(all, 1),
		Failed: failed, Statuses: statuses,
	}
	if n := len(all) + failed; n > 0 {
		s.OKShare = float64(len(all)) / float64(n)
	}
	return s, nil
}

// send returns the HTTP status, or -1 for a transport error.
func send(ctx context.Context, client *http.Client, url, body string) int {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewBufferString(body))
	if err != nil {
		return -1
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := client.Do(req)
	if err != nil {
		return -1
	}
	io.Copy(io.Discard, resp.Body)
	resp.Body.Close()
	return resp.StatusCode
}

// pct is the q-th percentile of sorted durations, in milliseconds.
func pct(sorted []time.Duration, q float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	return float64(sorted[int(q*float64(len(sorted)-1))].Microseconds()) / 1000
}
