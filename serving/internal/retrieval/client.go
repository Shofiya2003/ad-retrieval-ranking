// Package retrieval is Go's client for the Python retrieval replicas.
//
// One Client is one replica: one gRPC connection, plus what the replica said
// about itself at startup. The client sends batches and gets results back,
// and it refuses to hand on anything it can't prove belongs to the batch it
// sent. It doesn't decide which replica gets a batch or how batches form;
// that's the batcher's job, built on top of this.
package retrieval

import (
	"context"
	"errors"
	"fmt"
	"math"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/backoff"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/status"

	retrievalv1 "github.com/Shofiya2003/ad-retrieval-ranking/serving/gen/adretrieval/v1"
	"github.com/Shofiya2003/ad-retrieval-ranking/serving/internal/config"
	"github.com/Shofiya2003/ad-retrieval-ranking/serving/internal/rank"
)

// ErrMisaligned means a response doesn't line up with the batch that was
// sent: the wrong number of results, or a request id in the wrong place.
// Handing those results out could give one user another user's ads, so the
// whole batch fails instead.
var ErrMisaligned = errors.New("response does not line up with the batch")

// ErrBundleChanged means a replica answered from a different bundle than the
// one it reported at startup. Its ad ids could point at different ads.
var ErrBundleChanged = errors.New("replica is serving a different bundle")

// ErrInvalidBid means a hit came back without a usable bid. The usual cause is
// a replica older than the bid field, whose hits all read as 0: ranking would
// score every ad 0 and return them in no useful order, with nothing to show
// that it had. So the whole batch fails instead.
var ErrInvalidBid = errors.New("ad has no valid bid (is the replica out of date?)")

// Query is one entry in a batch.
type Query struct {
	RequestID string
	Text      string
	K         int
}

// Result answers the Query at the same position in the batch. Err is set,
// as a *rank.InvalidQueryError, when Python rejected that query alone (empty,
// over the token limit); the rest of the batch is unaffected.
type Result struct {
	Ads []rank.Ad
	Err error
}

// Stats is Python's own timing for a whole batch.
type Stats struct {
	Embed  time.Duration
	Search time.Duration
	Total  time.Duration // all of Python's handler, Embed and Search included
}

// Info is what a replica reported about itself at startup.
type Info struct {
	BundleVersion string
	ModelName     string
	ModelRevision string
	Dim           int
	AdCount       int
	IndexKind     string
	MaxBatchSize  int
}

type Client struct {
	name string
	conn *grpc.ClientConn
	stub retrievalv1.RetrievalServiceClient
	info Info
}

// reconnect caps how long gRPC waits between attempts to reach a replica
// whose connection failed. gRPC's default backoff grows to 120s, so after a
// minute-long outage (a restart rebuilding its index takes ~45s) a replica
// that was back could go unnoticed for another minute or more: calls fail at
// once while the connection is backing off, health probes included. With a
// 1s cap, a recovered replica is found within about a second.
var reconnect = grpc.ConnectParams{
	Backoff: backoff.Config{
		BaseDelay:  100 * time.Millisecond,
		Multiplier: 1.6,
		Jitter:     0.2,
		MaxDelay:   time.Second,
	},
	MinConnectTimeout: 2 * time.Second,
}

// Dial connects to one replica and checks it can serve this config. It waits
// (until ctx ends) for the replica to come up, because a replica only opens
// its port once its index is built.
func Dial(ctx context.Context, rep config.Replica) (*Client, error) {
	conn, err := grpc.NewClient(rep.Addr,
		grpc.WithTransportCredentials(insecure.NewCredentials()),
		grpc.WithConnectParams(reconnect))
	if err != nil {
		return nil, fmt.Errorf("replica %s (%s): %w", rep.Name, rep.Addr, err)
	}
	c := &Client{name: rep.Name, conn: conn, stub: retrievalv1.NewRetrievalServiceClient(conn)}

	// WaitForReady: keep retrying the connection until ctx's deadline
	// instead of failing on the first refused connect.
	resp, err := c.stub.GetInfo(ctx, &retrievalv1.GetInfoRequest{}, grpc.WaitForReady(true))
	if err != nil {
		conn.Close()
		return nil, fmt.Errorf("replica %s (%s): GetInfo: %w", rep.Name, rep.Addr, err)
	}
	c.info = Info{
		BundleVersion: resp.GetBundleVersion(),
		ModelName:     resp.GetModelName(),
		ModelRevision: resp.GetModelRevision(),
		Dim:           int(resp.GetDim()),
		AdCount:       int(resp.GetAdCount()),
		IndexKind:     resp.GetIndexKind(),
		MaxBatchSize:  int(resp.GetMaxBatchSize()),
	}
	if c.info.BundleVersion == "" {
		conn.Close()
		return nil, fmt.Errorf("replica %s (%s): reports no bundle version", rep.Name, rep.Addr)
	}
	// Config wanting bigger batches than the replica accepts would fail
	// every full batch at run time. Better to refuse to start.
	if rep.MaxBatchSize > c.info.MaxBatchSize {
		conn.Close()
		return nil, fmt.Errorf("replica %s (%s): config max_batch_size %d, but the replica accepts at most %d",
			rep.Name, rep.Addr, rep.MaxBatchSize, c.info.MaxBatchSize)
	}
	return c, nil
}

func (c *Client) Name() string { return c.name }
func (c *Client) Info() Info   { return c.info }
func (c *Client) Close() error { return c.conn.Close() }

// Ping asks the replica for GetInfo without waiting for a connection, and
// checks it still serves the bundle it started with. It's how a replica that
// was taken out of rotation is found to be healthy again.
func (c *Client) Ping(ctx context.Context) error {
	resp, err := c.stub.GetInfo(ctx, &retrievalv1.GetInfoRequest{})
	if err != nil {
		return c.translate(ctx, err)
	}
	if got := resp.GetBundleVersion(); got != c.info.BundleVersion {
		return fmt.Errorf("replica %s: %w: started with %s, now serves %s",
			c.name, ErrBundleChanged, c.info.BundleVersion, got)
	}
	return nil
}

// RetrieveBatch sends one batch and returns one Result per query, in the
// same order. An error means the whole batch failed and no result may be
// used; it wraps rank.ErrUnavailable when the replica couldn't be reached,
// and the context's error when ctx ended first.
func (c *Client) RetrieveBatch(ctx context.Context, queries []Query, exact bool) ([]Result, Stats, error) {
	if len(queries) == 0 {
		return nil, Stats{}, errors.New("retrieval: empty batch")
	}
	req := &retrievalv1.RetrieveBatchRequest{
		Queries: make([]*retrievalv1.BatchQuery, len(queries)),
		Exact:   exact,
	}
	for i, q := range queries {
		req.Queries[i] = &retrievalv1.BatchQuery{RequestId: q.RequestID, Query: q.Text, K: uint32(q.K)}
	}

	// No WaitForReady: if this replica is down, fail now so the request can
	// go to another replica or a fallback, rather than wait out its deadline.
	resp, err := c.stub.RetrieveBatch(ctx, req)
	if err != nil {
		return nil, Stats{}, c.translate(ctx, err)
	}

	if got := resp.GetBundleVersion(); got != c.info.BundleVersion {
		return nil, Stats{}, fmt.Errorf("replica %s: %w: started with %s, answered from %s",
			c.name, ErrBundleChanged, c.info.BundleVersion, got)
	}
	results := resp.GetResults()
	if len(results) != len(queries) {
		return nil, Stats{}, fmt.Errorf("replica %s: %w: sent %d queries, got %d results",
			c.name, ErrMisaligned, len(queries), len(results))
	}

	out := make([]Result, len(results))
	for i, r := range results {
		if r.GetRequestId() != queries[i].RequestID {
			return nil, Stats{}, fmt.Errorf("replica %s: %w: result %d is for %q, sent %q",
				c.name, ErrMisaligned, i, r.GetRequestId(), queries[i].RequestID)
		}
		if e := r.GetError(); e != nil {
			out[i] = Result{Err: &rank.InvalidQueryError{Reason: e.GetMessage()}}
			continue
		}
		ads := make([]rank.Ad, len(r.GetHits()))
		for j, h := range r.GetHits() {
			bid := h.GetBidCpmUsd()
			if !(bid > 0) || math.IsInf(bid, 0) { // !(bid > 0) also catches NaN
				return nil, Stats{}, fmt.Errorf("replica %s: %w: ad %s, bid %v", c.name, ErrInvalidBid, h.GetAdId(), bid)
			}
			ads[j] = rank.Ad{
				AdID: h.GetAdId(), Similarity: h.GetScore(), BidCPMUSD: bid,
				Category: h.GetCategory(), AdvertiserID: h.GetAdvertiserId(),
			}
		}
		out[i] = Result{Ads: ads}
	}
	stats := Stats{
		Embed:  time.Duration(resp.GetEmbedUs()) * time.Microsecond,
		Search: time.Duration(resp.GetSearchUs()) * time.Microsecond,
		Total:  time.Duration(resp.GetTotalUs()) * time.Microsecond,
	}
	return out, stats, nil
}

// GetAds returns the text of each ad, in the order of ids. bundle is the
// bundle the ids came from; it must be the one this replica serves.
func (c *Client) GetAds(ctx context.Context, bundle string, ids []string) ([]rank.AdText, error) {
	if bundle != c.info.BundleVersion {
		return nil, fmt.Errorf("replica %s: %w: ids are from %s, replica serves %s",
			c.name, ErrBundleChanged, bundle, c.info.BundleVersion)
	}
	resp, err := c.stub.GetAds(ctx, &retrievalv1.GetAdsRequest{AdIds: ids, BundleVersion: bundle})
	if err != nil {
		return nil, c.translate(ctx, err)
	}
	ads := resp.GetAds()
	if len(ads) != len(ids) {
		return nil, fmt.Errorf("replica %s: %w: asked for %d ads, got %d", c.name, ErrMisaligned, len(ids), len(ads))
	}
	out := make([]rank.AdText, len(ads))
	for i, a := range ads {
		if a.GetAdId() != ids[i] {
			return nil, fmt.Errorf("replica %s: %w: ad %d is %q, asked for %q", c.name, ErrMisaligned, i, a.GetAdId(), ids[i])
		}
		out[i] = rank.AdText{Headline: a.GetHeadline(), Description: a.GetDescription()}
	}
	return out, nil
}

// translate turns a gRPC error into one the rest of the server understands:
// the context's own error for deadlines and cancellation (so the API answers
// 504 or 499), rank.ErrUnavailable when the replica couldn't be reached
// (503), and a plain error for anything else (500).
func (c *Client) translate(ctx context.Context, err error) error {
	if ctxErr := ctx.Err(); ctxErr != nil {
		return fmt.Errorf("replica %s: %w", c.name, ctxErr)
	}
	switch status.Code(err) {
	case codes.DeadlineExceeded:
		return fmt.Errorf("replica %s: %w", c.name, context.DeadlineExceeded)
	case codes.Canceled:
		return fmt.Errorf("replica %s: %w", c.name, context.Canceled)
	case codes.Unavailable:
		return fmt.Errorf("replica %s: %w: %v", c.name, rank.ErrUnavailable, err)
	default:
		return fmt.Errorf("replica %s: %w", c.name, err)
	}
}

// DialAll connects to every replica in parallel and checks they all serve
// the same bundle with the same model. Mixed replicas would make an ad id's
// meaning depend on which replica a batch happened to reach. On any failure
// every connection is closed.
func DialAll(ctx context.Context, reps []config.Replica) ([]*Client, error) {
	clients := make([]*Client, len(reps))
	errs := make([]error, len(reps))
	done := make(chan struct{})
	for i, rep := range reps {
		go func() {
			defer func() { done <- struct{}{} }()
			clients[i], errs[i] = Dial(ctx, rep)
		}()
	}
	for range reps {
		<-done
	}

	closeAll := func() {
		for _, c := range clients {
			if c != nil {
				c.Close()
			}
		}
	}
	if err := errors.Join(errs...); err != nil {
		closeAll()
		return nil, err
	}

	first := clients[0].info
	for _, c := range clients[1:] {
		got := c.info
		if got.BundleVersion != first.BundleVersion || got.ModelName != first.ModelName ||
			got.ModelRevision != first.ModelRevision || got.Dim != first.Dim {
			closeAll()
			return nil, fmt.Errorf("replicas disagree: %s serves %s with %s@%.12s, %s serves %s with %s@%.12s",
				clients[0].name, first.BundleVersion, first.ModelName, first.ModelRevision,
				c.name, got.BundleVersion, got.ModelName, got.ModelRevision)
		}
	}
	return clients, nil
}
