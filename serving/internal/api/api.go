// Package api is the HTTP front door: POST /v1/rank plus health checks.
//
// net/http already runs every request in its own goroutine, so this package
// does no concurrency of its own. Each request is a straight line: decode,
// validate, call the Ranker under the request deadline, map the outcome to a
// status code. Everything about batching and replicas sits behind the Ranker.
package api

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"log/slog"
	"mime"
	"net/http"
	"strings"
	"sync/atomic"
	"time"
	"unicode/utf8"

	"github.com/Shofiya2003/ad-retrieval-ranking/serving/internal/config"
	"github.com/Shofiya2003/ad-retrieval-ranking/serving/internal/rank"
)

// statusClientClosedRequest is nginx's code for "the client went away before
// we answered". Nobody reads the response; it's there so logs and metrics
// don't count it as a server failure.
const statusClientClosedRequest = 499

const requestIDHeader = "X-Request-ID"

type Server struct {
	ranker rank.Ranker
	cfg    config.Request
	log    *slog.Logger
	ready  atomic.Bool
}

func New(ranker rank.Ranker, cfg config.Request, log *slog.Logger) *Server {
	return &Server{ranker: ranker, cfg: cfg, log: log}
}

// SetReady controls /readyz. It starts false: the server only reports ready
// once its dependencies are, and goes back to false at shutdown so load
// balancers stop sending traffic before connections close.
func (s *Server) SetReady(ready bool) { s.ready.Store(ready) }

func (s *Server) Routes() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/rank", s.handleRank)
	mux.HandleFunc("GET /healthz", s.handleHealthz)
	mux.HandleFunc("GET /readyz", s.handleReadyz)
	return mux
}

type rankRequest struct {
	Query string `json:"query"`
	K     *int   `json:"k"` // pointer: "omitted" means the default, an explicit 0 is an error
	// Return each ad's headline and description too. For showing results
	// to a person; it costs one more RPC, so ad traffic leaves it off.
	IncludeText bool `json:"include_text"`
}

type rankResponse struct {
	RequestID     string    `json:"request_id"`
	BundleVersion string    `json:"bundle_version"`
	Degraded      bool      `json:"degraded"`
	Ads           []rank.Ad `json:"ads"`
	// Why the ads have no text although include_text was set.
	TextError string  `json:"text_error,omitempty"`
	TimingsMS timings `json:"timings_ms"`
}

// timings is where the request's time went, in milliseconds. Total is
// measured here; the stages come from the Ranker and are left out when it
// doesn't measure them (the fake ranker).
type timings struct {
	Total float64 `json:"total"`
	*stages
}

type stages struct {
	Queue     float64 `json:"queue"`
	RPC       float64 `json:"rpc"`
	Transport float64 `json:"transport"`
	Python    float64 `json:"python"`
	Embed     float64 `json:"embed"`
	Search    float64 `json:"search"`
	BatchSize int     `json:"batch_size"`
}

func newTimings(total time.Duration, t *rank.Timing) timings {
	out := timings{Total: ms(total)}
	if t != nil {
		out.stages = &stages{
			Queue: ms(t.Queue), RPC: ms(t.RPC), Transport: ms(t.RPC - t.Python),
			Python: ms(t.Python), Embed: ms(t.Embed), Search: ms(t.Search),
			BatchSize: t.BatchSize,
		}
	}
	return out
}

type errorResponse struct {
	RequestID string    `json:"request_id"`
	Error     errorBody `json:"error"`
}

type errorBody struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}

func (s *Server) handleRank(w http.ResponseWriter, r *http.Request) {
	start := time.Now()
	id := requestID(r)
	w.Header().Set(requestIDHeader, id)

	req, apiErr := s.decode(w, r)
	if apiErr != nil {
		s.writeError(w, id, apiErr)
		s.logRequest(id, apiErr.status, start, 0, 0, apiErr.message, nil)
		return
	}
	req.ID = id

	// The deadline covers everything downstream. The request's own context
	// is the parent, so a client that hangs up cancels the work too.
	ctx, cancel := context.WithTimeout(r.Context(), s.cfg.Deadline.Std())
	defer cancel()

	resp, err := s.ranker.Rank(ctx, req)
	if err != nil {
		apiErr := classify(err, r.Context())
		s.writeError(w, id, apiErr)
		s.logRequest(id, apiErr.status, start, len(req.Query), req.K, err.Error(), nil)
		return
	}

	ads := resp.Ads
	if ads == nil {
		ads = []rank.Ad{} // always a JSON array, never null
	}
	s.writeJSON(w, http.StatusOK, rankResponse{
		RequestID:     id,
		BundleVersion: resp.BundleVersion,
		Degraded:      resp.Degraded,
		Ads:           ads,
		TextError:     resp.TextError,
		TimingsMS:     newTimings(time.Since(start), resp.Timing),
	})
	s.logRequest(id, http.StatusOK, start, len(req.Query), req.K, "", resp.Timing)
}

type apiError struct {
	status  int
	code    string
	message string
}

func badRequest(message string) *apiError {
	return &apiError{status: http.StatusBadRequest, code: "invalid_request", message: message}
}

func (s *Server) decode(w http.ResponseWriter, r *http.Request) (rank.Request, *apiError) {
	if ct := r.Header.Get("Content-Type"); ct != "" {
		if mt, _, err := mime.ParseMediaType(ct); err != nil || mt != "application/json" {
			return rank.Request{}, &apiError{
				status: http.StatusUnsupportedMediaType, code: "unsupported_media_type",
				message: "Content-Type must be application/json",
			}
		}
	}

	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, s.cfg.MaxBodyBytes))
	if err != nil {
		var tooBig *http.MaxBytesError
		if errors.As(err, &tooBig) {
			return rank.Request{}, &apiError{
				status: http.StatusRequestEntityTooLarge, code: "body_too_large",
				message: "request body is too large",
			}
		}
		return rank.Request{}, badRequest("could not read the request body")
	}
	// Checked on the raw bytes: encoding/json silently swaps invalid UTF-8
	// for U+FFFD, so after decoding there is nothing left to detect.
	if !utf8.Valid(body) {
		return rank.Request{}, badRequest("body is not valid UTF-8")
	}

	dec := json.NewDecoder(bytes.NewReader(body))
	dec.DisallowUnknownFields()
	var in rankRequest
	if err := dec.Decode(&in); err != nil {
		return rank.Request{}, badRequest("body must be a JSON object: " + err.Error())
	}
	// Exactly one JSON value: `{...}{...}` is a client bug, not two requests.
	if _, err := dec.Token(); err != io.EOF {
		return rank.Request{}, badRequest("body must contain a single JSON object")
	}

	query := strings.TrimSpace(in.Query)
	switch {
	case query == "":
		return rank.Request{}, badRequest("query is empty")
	case len(query) > s.cfg.MaxQueryBytes:
		return rank.Request{}, badRequest("query is too long")
	}

	k := s.cfg.DefaultK
	if in.K != nil {
		k = *in.K
		if k < 1 || k > s.cfg.MaxK {
			return rank.Request{}, badRequest("k must be between 1 and max_k")
		}
	}
	return rank.Request{Query: query, K: k, IncludeText: in.IncludeText}, nil
}

// classify turns a Ranker error into the response. clientCtx is the request's
// own context, used to tell "the client left" apart from "we ran out of time".
func classify(err error, clientCtx context.Context) *apiError {
	var invalid *rank.InvalidQueryError
	switch {
	case clientCtx.Err() != nil:
		return &apiError{status: statusClientClosedRequest, code: "client_closed", message: "client closed the request"}
	case errors.Is(err, context.DeadlineExceeded):
		return &apiError{status: http.StatusGatewayTimeout, code: "deadline_exceeded", message: "no answer within the request deadline"}
	case errors.Is(err, rank.ErrOverloaded):
		return &apiError{status: http.StatusServiceUnavailable, code: "overloaded", message: "server is at capacity, retry shortly"}
	case errors.Is(err, rank.ErrUnavailable):
		return &apiError{status: http.StatusServiceUnavailable, code: "unavailable", message: "retrieval is temporarily unavailable, retry shortly"}
	case errors.As(err, &invalid):
		return badRequest(invalid.Reason)
	default:
		// The detail goes to the log, not to the client.
		return &apiError{status: http.StatusInternalServerError, code: "internal", message: "internal error"}
	}
}

func (s *Server) handleHealthz(w http.ResponseWriter, _ *http.Request) {
	w.WriteHeader(http.StatusOK)
}

func (s *Server) handleReadyz(w http.ResponseWriter, _ *http.Request) {
	if !s.ready.Load() {
		w.WriteHeader(http.StatusServiceUnavailable)
		return
	}
	w.WriteHeader(http.StatusOK)
}

func (s *Server) writeError(w http.ResponseWriter, id string, e *apiError) {
	if e.status == statusClientClosedRequest {
		w.WriteHeader(e.status) // nobody is listening; skip the body
		return
	}
	s.writeJSON(w, e.status, errorResponse{RequestID: id, Error: errorBody{Code: e.code, Message: e.message}})
}

func (s *Server) writeJSON(w http.ResponseWriter, status int, v any) {
	// Encode before writing the status, so an encoding failure can still
	// become a 500 instead of a 200 with half a body.
	var buf bytes.Buffer
	if err := json.NewEncoder(&buf).Encode(v); err != nil {
		s.log.Error("encode response", "err", err)
		http.Error(w, `{"error":{"code":"internal","message":"internal error"}}`, http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = w.Write(buf.Bytes())
}

// logRequest records one line per request. The query text is left out on
// purpose: it's user input and may be personal. Its length is enough to debug.
func (s *Server) logRequest(id string, status int, start time.Time, queryBytes, k int, detail string, t *rank.Timing) {
	level := slog.LevelInfo
	if status >= 500 && status != statusClientClosedRequest {
		level = slog.LevelWarn
	}
	attrs := []any{
		"request_id", id, "status", status,
		"duration_ms", ms(time.Since(start)), "query_bytes", queryBytes, "k", k,
	}
	if detail != "" {
		attrs = append(attrs, "detail", detail)
	}
	if t != nil {
		attrs = append(attrs, "queue_ms", ms(t.Queue), "rpc_ms", ms(t.RPC), "python_ms", ms(t.Python),
			"embed_ms", ms(t.Embed), "search_ms", ms(t.Search), "batch_size", t.BatchSize)
	}
	s.log.Log(context.Background(), level, "rank", attrs...)
}

// requestID keeps a caller's X-Request-ID so one id follows the request
// across services, as long as it's short and safe to log. Otherwise it makes
// a new one.
func requestID(r *http.Request) string {
	if id := r.Header.Get(requestIDHeader); validRequestID(id) {
		return id
	}
	var b [16]byte
	_, _ = rand.Read(b[:]) // crypto/rand.Read never fails on supported platforms
	return hex.EncodeToString(b[:])
}

func validRequestID(id string) bool {
	if id == "" || len(id) > 64 {
		return false
	}
	for _, c := range id {
		ok := c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' || c == '-' || c == '_' || c == '.'
		if !ok {
			return false
		}
	}
	return true
}

func ms(d time.Duration) float64 { return float64(d.Microseconds()) / 1000 }
