package api

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/Shofiya2003/ad-retrieval-ranking/serving/internal/config"
	"github.com/Shofiya2003/ad-retrieval-ranking/serving/internal/rank"
)

// rankerFunc lets each test decide what the ranker does.
type rankerFunc func(ctx context.Context, req rank.Request) (rank.Response, error)

func (f rankerFunc) Rank(ctx context.Context, req rank.Request) (rank.Response, error) {
	return f(ctx, req)
}

func newServer(t *testing.T, r rank.Ranker) *Server {
	t.Helper()
	return New(r, config.Default().Request, slog.New(slog.NewTextHandler(io.Discard, nil)))
}

func post(t *testing.T, s *Server, body string, headers ...string) *httptest.ResponseRecorder {
	t.Helper()
	req := httptest.NewRequest(http.MethodPost, "/v1/rank", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	for i := 0; i+1 < len(headers); i += 2 {
		req.Header.Set(headers[i], headers[i+1])
	}
	rec := httptest.NewRecorder()
	s.Routes().ServeHTTP(rec, req)
	return rec
}

func decodeBody[T any](t *testing.T, rec *httptest.ResponseRecorder) T {
	t.Helper()
	var v T
	if err := json.Unmarshal(rec.Body.Bytes(), &v); err != nil {
		t.Fatalf("body is not JSON: %v\n%s", err, rec.Body.String())
	}
	return v
}

func TestRankHappyPath(t *testing.T) {
	var got rank.Request
	s := newServer(t, rankerFunc(func(_ context.Context, req rank.Request) (rank.Response, error) {
		got = req
		return rank.Response{BundleVersion: "v1", Ads: []rank.Ad{{AdID: "ad-1", Score: 0.9}, {AdID: "ad-2", Score: 0.8}}}, nil
	}))

	rec := post(t, s, `{"query": "  cheap flights to tokyo  ", "k": 2}`)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, body %s", rec.Code, rec.Body)
	}
	if ct := rec.Header().Get("Content-Type"); ct != "application/json" {
		t.Errorf("Content-Type = %q", ct)
	}
	resp := decodeBody[rankResponse](t, rec)
	if resp.BundleVersion != "v1" || len(resp.Ads) != 2 || resp.Ads[0].AdID != "ad-1" {
		t.Errorf("response = %+v", resp)
	}
	if resp.RequestID == "" || resp.RequestID != rec.Header().Get(requestIDHeader) {
		t.Errorf("request id body %q vs header %q", resp.RequestID, rec.Header().Get(requestIDHeader))
	}
	if got.Query != "cheap flights to tokyo" || got.K != 2 || got.ID != resp.RequestID {
		t.Errorf("ranker got %+v", got)
	}
}

func TestStageTimingsAreReportedWhenTheRankerMeasuresThem(t *testing.T) {
	s := newServer(t, rankerFunc(func(context.Context, rank.Request) (rank.Response, error) {
		return rank.Response{BundleVersion: "v1", Timing: &rank.Timing{
			Queue: 3 * time.Millisecond, RPC: 20 * time.Millisecond, Python: 18 * time.Millisecond,
			Embed: 12 * time.Millisecond, Search: 4 * time.Millisecond, BatchSize: 7,
		}}, nil
	}))
	rec := post(t, s, `{"query": "x"}`)
	var resp struct {
		TimingsMS map[string]float64 `json:"timings_ms"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Fatal(err)
	}
	want := map[string]float64{"queue": 3, "rpc": 20, "transport": 2, "python": 18, "embed": 12, "search": 4, "batch_size": 7}
	for k, v := range want {
		if resp.TimingsMS[k] != v {
			t.Errorf("timings_ms.%s = %v, want %v", k, resp.TimingsMS[k], v)
		}
	}
	if resp.TimingsMS["total"] <= 0 {
		t.Error("total missing")
	}
}

func TestOnlyTotalWithoutStageTimings(t *testing.T) {
	rec := post(t, newServer(t, rank.Fake{}), `{"query": "x"}`)
	var resp struct {
		TimingsMS map[string]float64 `json:"timings_ms"`
	}
	json.Unmarshal(rec.Body.Bytes(), &resp)
	if len(resp.TimingsMS) != 1 || resp.TimingsMS["total"] <= 0 {
		t.Fatalf("timings_ms = %v, want only total", resp.TimingsMS)
	}
}

func TestOmittedKUsesDefault(t *testing.T) {
	var gotK int
	s := newServer(t, rankerFunc(func(_ context.Context, req rank.Request) (rank.Response, error) {
		gotK = req.K
		return rank.Response{}, nil
	}))
	if rec := post(t, s, `{"query": "dog food"}`); rec.Code != http.StatusOK {
		t.Fatalf("status = %d", rec.Code)
	}
	if want := config.Default().Request.DefaultK; gotK != want {
		t.Errorf("k = %d, want default %d", gotK, want)
	}
}

func TestEmptyResultIsAnArrayNotNull(t *testing.T) {
	s := newServer(t, rankerFunc(func(context.Context, rank.Request) (rank.Response, error) {
		return rank.Response{BundleVersion: "v1"}, nil
	}))
	rec := post(t, s, `{"query": "x"}`)
	if !strings.Contains(rec.Body.String(), `"ads":[]`) {
		t.Errorf("want \"ads\":[] in %s", rec.Body)
	}
}

func TestBadRequestsNeverReachTheRanker(t *testing.T) {
	cases := []struct {
		name, body, contentType string
		status                  int
		code                    string
	}{
		{"not json", `query=x`, "application/json", 400, "invalid_request"},
		{"unknown field", `{"query": "x", "limit": 5}`, "application/json", 400, "invalid_request"},
		{"two objects", `{"query": "x"} {"query": "y"}`, "application/json", 400, "invalid_request"},
		{"empty query", `{"query": "   "}`, "application/json", 400, "invalid_request"},
		{"missing query", `{"k": 3}`, "application/json", 400, "invalid_request"},
		{"k zero", `{"query": "x", "k": 0}`, "application/json", 400, "invalid_request"},
		{"k too big", `{"query": "x", "k": 101}`, "application/json", 400, "invalid_request"},
		{"k not a number", `{"query": "x", "k": "ten"}`, "application/json", 400, "invalid_request"},
		{"query too long", `{"query": "` + strings.Repeat("a", 1025) + `"}`, "application/json", 400, "invalid_request"},
		{"invalid utf8", "{\"query\": \"caf\xe9\"}", "application/json", 400, "invalid_request"},
		{"body too large", `{"query": "` + strings.Repeat("a", 9000) + `"}`, "application/json", 413, "body_too_large"},
		{"wrong content type", `{"query": "x"}`, "text/plain", 415, "unsupported_media_type"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			s := newServer(t, rankerFunc(func(context.Context, rank.Request) (rank.Response, error) {
				t.Fatal("ranker called for a bad request")
				return rank.Response{}, nil
			}))
			rec := post(t, s, tc.body, "Content-Type", tc.contentType)
			if rec.Code != tc.status {
				t.Fatalf("status = %d, want %d; body %s", rec.Code, tc.status, rec.Body)
			}
			resp := decodeBody[errorResponse](t, rec)
			if resp.Error.Code != tc.code || resp.RequestID == "" {
				t.Errorf("error = %+v", resp)
			}
		})
	}
}

func TestMissingContentTypeIsAccepted(t *testing.T) {
	s := newServer(t, rank.Fake{})
	req := httptest.NewRequest(http.MethodPost, "/v1/rank", strings.NewReader(`{"query": "x"}`))
	rec := httptest.NewRecorder()
	s.Routes().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, body %s", rec.Code, rec.Body)
	}
}

func TestRankerErrorsMapToStatusCodes(t *testing.T) {
	cases := []struct {
		name   string
		err    error
		status int
		code   string
	}{
		{"overloaded", rank.ErrOverloaded, 503, "overloaded"},
		{"wrapped overloaded", errors.Join(errors.New("queue full"), rank.ErrOverloaded), 503, "overloaded"},
		{"unavailable", fmt.Errorf("replica py-1: %w", rank.ErrUnavailable), 503, "unavailable"},
		{"deadline", context.DeadlineExceeded, 504, "deadline_exceeded"},
		{"wrapped deadline", fmt.Errorf("replica py-1: %w", context.DeadlineExceeded), 504, "deadline_exceeded"},
		{"invalid query", &rank.InvalidQueryError{Reason: "query exceeds the token limit"}, 400, "invalid_request"},
		{"anything else", errors.New("replica py-1: connection refused"), 500, "internal"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			s := newServer(t, rankerFunc(func(context.Context, rank.Request) (rank.Response, error) {
				return rank.Response{}, tc.err
			}))
			rec := post(t, s, `{"query": "x"}`)
			if rec.Code != tc.status {
				t.Fatalf("status = %d, want %d", rec.Code, tc.status)
			}
			resp := decodeBody[errorResponse](t, rec)
			if resp.Error.Code != tc.code {
				t.Errorf("code = %q, want %q", resp.Error.Code, tc.code)
			}
			if strings.Contains(rec.Body.String(), "connection refused") {
				t.Error("internal error detail leaked to the client")
			}
		})
	}
}

func TestDeadlineIsEnforced(t *testing.T) {
	cfg := config.Default().Request
	cfg.Deadline = config.Duration(20 * time.Millisecond)
	s := New(rank.Fake{Latency: time.Second}, cfg, slog.New(slog.NewTextHandler(io.Discard, nil)))

	start := time.Now()
	rec := post(t, s, `{"query": "x"}`)
	if rec.Code != http.StatusGatewayTimeout {
		t.Fatalf("status = %d, want 504", rec.Code)
	}
	if took := time.Since(start); took > 500*time.Millisecond {
		t.Fatalf("took %s; the deadline should have cut the 1s ranker short", took)
	}
}

func TestClientCancelIsNotA504(t *testing.T) {
	s := newServer(t, rank.Fake{Latency: time.Second})
	ctx, cancel := context.WithCancel(context.Background())
	req := httptest.NewRequest(http.MethodPost, "/v1/rank", strings.NewReader(`{"query": "x"}`)).WithContext(ctx)
	rec := httptest.NewRecorder()
	go func() { time.Sleep(10 * time.Millisecond); cancel() }()
	s.Routes().ServeHTTP(rec, req)
	if rec.Code != statusClientClosedRequest {
		t.Fatalf("status = %d, want %d", rec.Code, statusClientClosedRequest)
	}
}

func TestRequestIDHeader(t *testing.T) {
	s := newServer(t, rank.Fake{})

	rec := post(t, s, `{"query": "x"}`, requestIDHeader, "upstream-abc.123")
	if got := rec.Header().Get(requestIDHeader); got != "upstream-abc.123" {
		t.Errorf("caller's id not kept: %q", got)
	}

	for _, bad := range []string{"has space", strings.Repeat("a", 65), "new\nline"} {
		rec := post(t, s, `{"query": "x"}`, requestIDHeader, bad)
		if got := rec.Header().Get(requestIDHeader); got == bad || len(got) != 32 {
			t.Errorf("unsafe id %q should be replaced by a generated one, got %q", bad, got)
		}
	}
}

func TestMethodAndRoute(t *testing.T) {
	s := newServer(t, rank.Fake{})
	for _, tc := range []struct {
		method, path string
		status       int
	}{
		{http.MethodGet, "/v1/rank", http.StatusMethodNotAllowed},
		{http.MethodPost, "/v1/nope", http.StatusNotFound},
		{http.MethodGet, "/healthz", http.StatusOK},
	} {
		rec := httptest.NewRecorder()
		s.Routes().ServeHTTP(rec, httptest.NewRequest(tc.method, tc.path, nil))
		if rec.Code != tc.status {
			t.Errorf("%s %s = %d, want %d", tc.method, tc.path, rec.Code, tc.status)
		}
	}
}

func TestReadyz(t *testing.T) {
	s := newServer(t, rank.Fake{})
	get := func() int {
		rec := httptest.NewRecorder()
		s.Routes().ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/readyz", nil))
		return rec.Code
	}
	if got := get(); got != http.StatusServiceUnavailable {
		t.Errorf("before SetReady: %d, want 503", got)
	}
	s.SetReady(true)
	if got := get(); got != http.StatusOK {
		t.Errorf("ready: %d, want 200", got)
	}
	s.SetReady(false)
	if got := get(); got != http.StatusServiceUnavailable {
		t.Errorf("draining: %d, want 503", got)
	}
}

// Each request runs in its own goroutine and must get its own answer back,
// never another request's. Run with -race.
func TestConcurrentRequestsGetTheirOwnAnswers(t *testing.T) {
	s := newServer(t, rank.Fake{Latency: time.Millisecond})
	handler := s.Routes()

	const n = 200
	var wg sync.WaitGroup
	errs := make(chan string, n)
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			query := "query number " + string(rune('a'+i%26)) + strings.Repeat("x", i)
			want, _ := rank.Fake{}.Rank(context.Background(), rank.Request{Query: query, K: 3})

			body := `{"query": "` + query + `", "k": 3}`
			rec := httptest.NewRecorder()
			req := httptest.NewRequest(http.MethodPost, "/v1/rank", strings.NewReader(body))
			handler.ServeHTTP(rec, req)
			if rec.Code != http.StatusOK {
				errs <- rec.Body.String()
				return
			}
			var got rankResponse
			_ = json.Unmarshal(rec.Body.Bytes(), &got)
			if len(got.Ads) != 3 || got.Ads[0].AdID != want.Ads[0].AdID {
				errs <- "request " + query + " got someone else's ads"
			}
		}(i)
	}
	wg.Wait()
	close(errs)
	for e := range errs {
		t.Error(e)
	}
}

func TestIncludeTextReachesTheRankerAndTextComesBack(t *testing.T) {
	var got rank.Request
	s := newServer(t, rankerFunc(func(_ context.Context, req rank.Request) (rank.Response, error) {
		got = req
		return rank.Response{BundleVersion: "v1", Ads: []rank.Ad{{AdID: "ad-1", Headline: "Trail boots", Description: "Grippy."}}}, nil
	}))
	rec := post(t, s, `{"query": "boots", "include_text": true}`)
	if rec.Code != http.StatusOK || !got.IncludeText {
		t.Fatalf("status %d, include_text reached ranker: %v", rec.Code, got.IncludeText)
	}
	body := rec.Body.String()
	if !strings.Contains(body, `"headline":"Trail boots"`) || !strings.Contains(body, `"description":"Grippy."`) {
		t.Errorf("text missing from %s", body)
	}

	// Without it, the fields are left out entirely.
	s = newServer(t, rankerFunc(func(_ context.Context, req rank.Request) (rank.Response, error) {
		got = req
		return rank.Response{BundleVersion: "v1", Ads: []rank.Ad{{AdID: "ad-1"}}}, nil
	}))
	rec = post(t, s, `{"query": "boots"}`)
	if got.IncludeText || strings.Contains(rec.Body.String(), "headline") || strings.Contains(rec.Body.String(), "text_error") {
		t.Errorf("include_text %v, body %s", got.IncludeText, rec.Body)
	}
}
