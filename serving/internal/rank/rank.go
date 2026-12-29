// Package rank defines the types and interfaces the serving layer's parts
// share, so that none of them depends on another directly:
//
//	HTTP handler -> Ranker (ranking.Pipeline) -> Retriever (batch.Batcher)
//
// Fake stands in for the whole chain after the handler.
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
	// Fill in each returned ad's headline and description. Only for
	// showing results to a person: it costs one more RPC.
	IncludeText bool
}

type Ad struct {
	AdID string `json:"ad_id"`
	// What the ads are ordered by, best first. Set by the Ranker; a
	// Retriever leaves it at zero.
	Score float64 `json:"score"`
	// Cosine similarity between the query and the ad.
	Similarity   float32 `json:"similarity"`
	BidCPMUSD    float64 `json:"bid_cpm_usd"`
	Category     string  `json:"category"`
	AdvertiserID string  `json:"advertiser_id"`
	// Set only when the request asked for text.
	Headline    string `json:"headline,omitempty"`
	Description string `json:"description,omitempty"`
}

// AdText is what a person reads about an ad.
type AdText struct {
	Headline    string
	Description string
}

// TextSource looks up ads' text by id. texts[i] answers ids[i]. bundle is
// the bundle the ids came from; ids from any other bundle are refused.
type TextSource interface {
	AdTexts(ctx context.Context, bundle string, ids []string) ([]AdText, error)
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
	// Why the ads have no text although the request asked for it. The ads
	// themselves are still right: text is for display, so failing to fetch
	// it doesn't fail the request.
	TextError string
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

// Retriever returns the req.K ads most similar to one query, most similar
// first, with everything but Score filled in. Like a Ranker, it must respect
// ctx.
type Retriever interface {
	Retrieve(ctx context.Context, req Request) (Response, error)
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
