// Package rank defines what the HTTP layer asks for and gets back.
//
// The handler depends only on the Ranker interface. The first implementation
// is Fake; the gRPC client and the batcher plug in behind the same interface
// later, so the handler doesn't change when they do.
package rank

import (
	"context"
	"errors"
	"fmt"
	"time"
)

// Request is one validated ranking request.
type Request struct {
	ID    string
	Query string
	K     int
}

type Ad struct {
	AdID  string  `json:"ad_id"`
	Score float32 `json:"score"`
}

type Response struct {
	// The bundle the ad ids came from. An ad id only means something
	// together with the bundle that produced it.
	BundleVersion string
	Ads           []Ad
	// Set when the answer came from a fallback rather than full retrieval.
	Degraded bool
	// Where the time went, when the Ranker knows. Nil for rankers that
	// don't measure (Fake).
	Timing *Timing
}

// Timing breaks one request's time into stages:
//
//	Queue   waiting for a free replica slot, until its batch was sent
//	RPC     the gRPC round trip for its batch, as Go saw it
//	Python  time inside Python's handler, part of RPC
//	Embed   embedding the batch, part of Python
//	Search  HNSW search for the batch, part of Python
//
// RPC - Python is transport: network, serialization, waiting for a Python
// worker thread. Python - Embed - Search is Python's other work: cleaning,
// tokenizing, building the response. Embed, Search and Python cover the whole
// batch, which every request in it waited for.
type Timing struct {
	Queue     time.Duration
	RPC       time.Duration
	Python    time.Duration
	Embed     time.Duration
	Search    time.Duration
	BatchSize int
}

// Ranker returns the best ads for one query. Implementations must respect
// ctx: when its deadline passes they return promptly with ctx.Err().
type Ranker interface {
	Rank(ctx context.Context, req Request) (Response, error)
}

// ErrOverloaded means the request was turned away without being tried, for
// example because the queue was full. Retrying elsewhere is safe.
var ErrOverloaded = errors.New("overloaded")

// ErrUnavailable means no retrieval replica could take the request, for
// example because it is down or restarting. Like ErrOverloaded, it's a
// temporary server-side condition, not a bug.
var ErrUnavailable = errors.New("retrieval unavailable")

// InvalidQueryError means the query itself can't be served, for example it is
// longer than the model's token limit. Retrying won't help.
type InvalidQueryError struct{ Reason string }

func (e *InvalidQueryError) Error() string { return fmt.Sprintf("invalid query: %s", e.Reason) }
