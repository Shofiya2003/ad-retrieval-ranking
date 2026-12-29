package loadtest

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"
)

// server answers 200, except every third request gets 504.
func server(t *testing.T) (*httptest.Server, *atomic.Int64) {
	t.Helper()
	var n atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Content-Type") != "application/json" {
			w.WriteHeader(http.StatusUnsupportedMediaType)
			return
		}
		time.Sleep(time.Millisecond)
		if n.Add(1)%3 == 0 {
			w.WriteHeader(http.StatusGatewayTimeout)
			return
		}
		w.Write([]byte(`{}`))
	}))
	t.Cleanup(srv.Close)
	return srv, &n
}

func TestRunCountsEveryAnswer(t *testing.T) {
	srv, n := server(t)
	var ticks atomic.Int64
	s, err := Run(context.Background(), Options{
		URL: srv.URL, Clients: 4, Duration: 300 * time.Millisecond,
		Tick: 50 * time.Millisecond, OnTick: func(Point) { ticks.Add(1) },
	})
	if err != nil {
		t.Fatal(err)
	}
	if s.OK == 0 || s.Failed == 0 {
		t.Fatalf("want both successes and failures, got %+v", s)
	}
	if got := int64(s.OK + s.Failed); got > n.Load() {
		t.Errorf("counted %d answers, server saw only %d", got, n.Load())
	}
	if s.Statuses["200"] != s.OK || s.Statuses["504"] != s.Failed {
		t.Errorf("statuses %v don't match ok=%d failed=%d", s.Statuses, s.OK, s.Failed)
	}
	if s.OKShare <= 0.5 || s.OKShare >= 0.8 {
		t.Errorf("ok share %.2f, want about 2/3", s.OKShare)
	}
	if s.P50MS <= 0 || s.P99MS < s.P50MS {
		t.Errorf("bad percentiles p50=%v p99=%v", s.P50MS, s.P99MS)
	}
	if ticks.Load() < 3 {
		t.Errorf("got %d ticks in 300ms at 50ms", ticks.Load())
	}
}

func TestRunRejectsBadOptions(t *testing.T) {
	for _, o := range []Options{{Clients: 0, Duration: time.Second}, {Clients: MaxClients + 1, Duration: time.Second}, {Clients: 1}} {
		if _, err := Run(context.Background(), o); err == nil {
			t.Errorf("%+v: want an error", o)
		}
	}
}

func TestRunnerOneRunAtATime(t *testing.T) {
	srv, _ := server(t)
	var resets atomic.Int64
	r := NewRunner(srv.URL, func() { resets.Add(1) })
	if err := r.Start(2, 2*time.Second); err != nil {
		t.Fatal(err)
	}
	if err := r.Start(2, time.Second); !errors.Is(err, ErrBusy) {
		t.Fatalf("second start: got %v, want ErrBusy", err)
	}
	time.Sleep(600 * time.Millisecond)
	r.Stop()

	deadline := time.Now().Add(2 * time.Second)
	for r.State().Running {
		if time.Now().After(deadline) {
			t.Fatal("run didn't stop")
		}
		time.Sleep(10 * time.Millisecond)
	}
	st := r.State()
	if st.Summary == nil || st.Summary.OK == 0 {
		t.Fatalf("want a summary of what ran, got %+v", st)
	}
	if len(st.Points) == 0 {
		t.Error("no points recorded")
	}
	if resets.Load() != 1 {
		t.Errorf("before() ran %d times, want 1", resets.Load())
	}
	if err := r.Start(1, 100*time.Millisecond); err != nil {
		t.Errorf("start after a finished run: %v", err)
	}
	if err := r.Start(1, MaxDuration+time.Second); err == nil {
		t.Error("want an error for a run longer than MaxDuration")
	}
}
