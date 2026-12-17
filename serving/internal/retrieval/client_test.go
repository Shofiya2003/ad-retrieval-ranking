package retrieval

import (
	"context"
	"errors"
	"fmt"
	"math"
	"net"
	"strings"
	"sync"
	"testing"
	"time"

	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	retrievalv1 "github.com/Shofiya2003/ad-retrieval-ranking/serving/gen/adretrieval/v1"
	"github.com/Shofiya2003/ad-retrieval-ranking/serving/internal/config"
	"github.com/Shofiya2003/ad-retrieval-ranking/serving/internal/rank"
)

// fakeReplica is a real gRPC server on a local port, standing in for Python.
// By default it answers correctly: hit "ad-<query>-<rank>" per query, and a
// QueryError for an empty query. Tests override the hooks to misbehave.
type fakeReplica struct {
	retrievalv1.UnimplementedRetrievalServiceServer

	info *retrievalv1.GetInfoResponse
	// mutate, when set, edits each response before it's sent.
	mutate func(*retrievalv1.RetrieveBatchResponse)
	// fail, when set, is returned instead of a response.
	fail  error
	delay time.Duration

	mu      sync.Mutex
	batches [][]string // request ids of each batch received
}

func newFakeReplica() *fakeReplica {
	return &fakeReplica{info: &retrievalv1.GetInfoResponse{
		BundleVersion: "bundle-1", ModelName: "m", ModelRevision: "r", Dim: 384,
		AdCount: 100, IndexKind: "hnsw", MaxBatchSize: 64,
	}}
}

func (f *fakeReplica) GetInfo(context.Context, *retrievalv1.GetInfoRequest) (*retrievalv1.GetInfoResponse, error) {
	return f.info, nil
}

func (f *fakeReplica) RetrieveBatch(ctx context.Context, req *retrievalv1.RetrieveBatchRequest) (*retrievalv1.RetrieveBatchResponse, error) {
	ids := make([]string, len(req.GetQueries()))
	for i, q := range req.GetQueries() {
		ids[i] = q.GetRequestId()
	}
	f.mu.Lock()
	f.batches = append(f.batches, ids)
	f.mu.Unlock()

	if f.delay > 0 {
		select {
		case <-time.After(f.delay):
		case <-ctx.Done():
			return nil, status.FromContextError(ctx.Err()).Err()
		}
	}
	if f.fail != nil {
		return nil, f.fail
	}
	resp := &retrievalv1.RetrieveBatchResponse{BundleVersion: f.info.GetBundleVersion(), EmbedUs: 1500, SearchUs: 400, TotalUs: 2100}
	for _, q := range req.GetQueries() {
		r := &retrievalv1.QueryResult{RequestId: q.GetRequestId()}
		if q.GetQuery() == "" {
			r.Error = &retrievalv1.QueryError{Code: retrievalv1.QueryError_EMPTY_QUERY, Message: "query is empty"}
		} else {
			for j := 0; j < int(q.GetK()); j++ {
				r.Hits = append(r.Hits, &retrievalv1.Hit{
					AdId: fmt.Sprintf("ad-%s-%d", q.GetQuery(), j), Score: 1 - float32(j)/10,
					BidCpmUsd: float64(j) + 0.5, Category: "footwear", AdvertiserId: fmt.Sprintf("adv-%d", j),
				})
			}
		}
		resp.Results = append(resp.Results, r)
	}
	if f.mutate != nil {
		f.mutate(resp)
	}
	return resp, nil
}

// serve starts f on a free local port and returns a Replica config for it.
func serve(t *testing.T, f *fakeReplica, name string) config.Replica {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	srv := grpc.NewServer()
	retrievalv1.RegisterRetrievalServiceServer(srv, f)
	go srv.Serve(ln)
	t.Cleanup(srv.Stop)
	return config.Replica{Name: name, Addr: ln.Addr().String(), MaxInflightBatches: 2, MaxBatchSize: 32}
}

func dial(t *testing.T, rep config.Replica) *Client {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	c, err := Dial(ctx, rep)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { c.Close() })
	return c
}

func queries(texts ...string) []Query {
	qs := make([]Query, len(texts))
	for i, text := range texts {
		qs[i] = Query{RequestID: fmt.Sprintf("req-%d", i), Text: text, K: 2}
	}
	return qs
}

func TestDialRecordsWhatTheReplicaReports(t *testing.T) {
	c := dial(t, serve(t, newFakeReplica(), "py-1"))
	if c.Name() != "py-1" {
		t.Errorf("name = %q", c.Name())
	}
	want := Info{BundleVersion: "bundle-1", ModelName: "m", ModelRevision: "r", Dim: 384, AdCount: 100, IndexKind: "hnsw", MaxBatchSize: 64}
	if c.Info() != want {
		t.Errorf("info = %+v, want %+v", c.Info(), want)
	}
}

func TestDialWaitsForAReplicaThatIsStillStarting(t *testing.T) {
	// Reserve a port, release it, and only start serving on it a little
	// later, the way a replica only binds after building its index.
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	addr := ln.Addr().String()
	ln.Close()

	go func() {
		time.Sleep(300 * time.Millisecond)
		ln, err := net.Listen("tcp", addr)
		if err != nil {
			return // port taken in the meantime; the test will fail on Dial
		}
		srv := grpc.NewServer()
		retrievalv1.RegisterRetrievalServiceServer(srv, newFakeReplica())
		t.Cleanup(srv.Stop)
		srv.Serve(ln)
	}()

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	c, err := Dial(ctx, config.Replica{Name: "late", Addr: addr, MaxInflightBatches: 1, MaxBatchSize: 8})
	if err != nil {
		t.Fatalf("Dial gave up on a replica that came up 300ms later: %v", err)
	}
	c.Close()
}

func TestDialGivesUpAtTheStartupDeadline(t *testing.T) {
	ln, _ := net.Listen("tcp", "127.0.0.1:0")
	addr := ln.Addr().String()
	ln.Close() // nothing will ever listen here

	ctx, cancel := context.WithTimeout(context.Background(), 200*time.Millisecond)
	defer cancel()
	if _, err := Dial(ctx, config.Replica{Name: "dead", Addr: addr, MaxInflightBatches: 1, MaxBatchSize: 1}); err == nil {
		t.Fatal("Dial succeeded against a port nobody listens on")
	}
}

func TestDialRefusesBatchesBiggerThanTheReplicaAccepts(t *testing.T) {
	f := newFakeReplica()
	f.info.MaxBatchSize = 16
	rep := serve(t, f, "small") // config asks for 32

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	_, err := Dial(ctx, rep)
	if err == nil || !strings.Contains(err.Error(), "accepts at most 16") {
		t.Fatalf("err = %v", err)
	}
}

func TestRetrieveBatchReturnsResultsInQueryOrder(t *testing.T) {
	c := dial(t, serve(t, newFakeReplica(), "py-1"))
	results, stats, err := c.RetrieveBatch(context.Background(), queries("shoes", "flights", "tax"), false)
	if err != nil {
		t.Fatal(err)
	}
	for i, want := range []string{"shoes", "flights", "tax"} {
		if len(results[i].Ads) != 2 || results[i].Ads[0].AdID != "ad-"+want+"-0" {
			t.Errorf("result %d = %+v, want ads for %q", i, results[i], want)
		}
	}
	if stats.Embed != 1500*time.Microsecond || stats.Search != 400*time.Microsecond || stats.Total != 2100*time.Microsecond {
		t.Errorf("stats = %+v", stats)
	}
}

func TestAQueryRejectedByPythonFailsAlone(t *testing.T) {
	c := dial(t, serve(t, newFakeReplica(), "py-1"))
	results, _, err := c.RetrieveBatch(context.Background(), queries("shoes", "", "tax"), false)
	if err != nil {
		t.Fatalf("one bad query failed the batch: %v", err)
	}
	var invalid *rank.InvalidQueryError
	if !errors.As(results[1].Err, &invalid) || invalid.Reason != "query is empty" {
		t.Errorf("result 1 err = %v, want InvalidQueryError", results[1].Err)
	}
	if results[0].Err != nil || results[2].Err != nil || len(results[2].Ads) != 2 {
		t.Errorf("the good queries were affected: %+v", results)
	}
}

func TestMisalignedResponsesFailTheWholeBatch(t *testing.T) {
	cases := map[string]func(*retrievalv1.RetrieveBatchResponse){
		"swapped": func(r *retrievalv1.RetrieveBatchResponse) {
			r.Results[0], r.Results[1] = r.Results[1], r.Results[0]
		},
		"missing": func(r *retrievalv1.RetrieveBatchResponse) { r.Results = r.Results[:2] },
		"extra": func(r *retrievalv1.RetrieveBatchResponse) {
			r.Results = append(r.Results, &retrievalv1.QueryResult{RequestId: "req-9"})
		},
		"wrong id": func(r *retrievalv1.RetrieveBatchResponse) { r.Results[2].RequestId = "someone-else" },
	}
	for name, mutate := range cases {
		t.Run(name, func(t *testing.T) {
			f := newFakeReplica()
			f.mutate = mutate
			c := dial(t, serve(t, f, "py-1"))
			results, _, err := c.RetrieveBatch(context.Background(), queries("a", "b", "c"), false)
			if !errors.Is(err, ErrMisaligned) {
				t.Fatalf("err = %v, want ErrMisaligned", err)
			}
			if results != nil {
				t.Error("results returned alongside a misalignment error")
			}
		})
	}
}

func TestABundleChangeAfterStartupIsRefused(t *testing.T) {
	f := newFakeReplica()
	f.mutate = func(r *retrievalv1.RetrieveBatchResponse) { r.BundleVersion = "bundle-2" }
	c := dial(t, serve(t, f, "py-1"))
	if _, _, err := c.RetrieveBatch(context.Background(), queries("a"), false); !errors.Is(err, ErrBundleChanged) {
		t.Fatalf("err = %v, want ErrBundleChanged", err)
	}
}

func TestErrorsAreTranslatedForTheAPI(t *testing.T) {
	cases := []struct {
		name string
		fail error
		want error
	}{
		{"unavailable", status.Error(codes.Unavailable, "restarting"), rank.ErrUnavailable},
		{"server deadline", status.Error(codes.DeadlineExceeded, "too slow"), context.DeadlineExceeded},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			f := newFakeReplica()
			f.fail = tc.fail
			c := dial(t, serve(t, f, "py-1"))
			if _, _, err := c.RetrieveBatch(context.Background(), queries("a"), false); !errors.Is(err, tc.want) {
				t.Fatalf("err = %v, want %v", err, tc.want)
			}
		})
	}

	t.Run("other codes are plain errors", func(t *testing.T) {
		f := newFakeReplica()
		f.fail = status.Error(codes.InvalidArgument, "batch has 65 queries")
		c := dial(t, serve(t, f, "py-1"))
		_, _, err := c.RetrieveBatch(context.Background(), queries("a"), false)
		if err == nil || errors.Is(err, rank.ErrUnavailable) || errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("err = %v, want a plain error", err)
		}
	})
}

func TestTheCallersDeadlineCutsTheCallShort(t *testing.T) {
	f := newFakeReplica()
	f.delay = 2 * time.Second
	c := dial(t, serve(t, f, "py-1"))

	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	start := time.Now()
	_, _, err := c.RetrieveBatch(ctx, queries("a"), false)
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("err = %v, want DeadlineExceeded", err)
	}
	if took := time.Since(start); took > time.Second {
		t.Fatalf("took %s; the deadline should have ended the call", took)
	}
}

func TestADeadReplicaFailsFastNotAtTheDeadline(t *testing.T) {
	f := newFakeReplica()
	ln, _ := net.Listen("tcp", "127.0.0.1:0")
	srv := grpc.NewServer()
	retrievalv1.RegisterRetrievalServiceServer(srv, f)
	go srv.Serve(ln)
	c := dial(t, config.Replica{Name: "py-1", Addr: ln.Addr().String(), MaxInflightBatches: 1, MaxBatchSize: 8})
	srv.Stop() // the replica dies after startup

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	start := time.Now()
	_, _, err := c.RetrieveBatch(ctx, queries("a"), false)
	if !errors.Is(err, rank.ErrUnavailable) {
		t.Fatalf("err = %v, want ErrUnavailable", err)
	}
	if took := time.Since(start); took > time.Second {
		t.Fatalf("took %s to notice a dead replica", took)
	}
}

// A replica restarting takes ~45s to rebuild its index. gRPC's default
// reconnect backoff would, by then, wait tens of seconds before trying again,
// so the replica would stay unused long after it was back.
func TestAReplicaBackAfterALongOutageIsFoundQuickly(t *testing.T) {
	if testing.Short() {
		t.Skip("waits out a multi-second outage")
	}
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	addr := ln.Addr().String()
	srv := grpc.NewServer()
	retrievalv1.RegisterRetrievalServiceServer(srv, newFakeReplica())
	go srv.Serve(ln)
	c := dial(t, config.Replica{Name: "py-1", Addr: addr, MaxInflightBatches: 1, MaxBatchSize: 8})
	srv.Stop()

	// Keep failing for a while, as a health probe would, so gRPC's backoff
	// grows: with the default it would be several seconds by the end.
	outage := time.Now().Add(6 * time.Second)
	for time.Now().Before(outage) {
		ctx, cancel := context.WithTimeout(context.Background(), 200*time.Millisecond)
		c.Ping(ctx)
		cancel()
		time.Sleep(100 * time.Millisecond)
	}

	ln, err = net.Listen("tcp", addr)
	if err != nil {
		t.Skipf("port %s was taken during the outage: %v", addr, err)
	}
	srv = grpc.NewServer()
	retrievalv1.RegisterRetrievalServiceServer(srv, newFakeReplica())
	go srv.Serve(ln)
	defer srv.Stop()
	back := time.Now()

	for {
		ctx, cancel := context.WithTimeout(context.Background(), 200*time.Millisecond)
		err := c.Ping(ctx)
		cancel()
		if err == nil {
			break
		}
		if time.Since(back) > 2*time.Second {
			t.Fatalf("replica back for %s and still unreachable: %v", time.Since(back).Round(time.Millisecond), err)
		}
		time.Sleep(50 * time.Millisecond)
	}
	t.Logf("found again %s after it came back", time.Since(back).Round(time.Millisecond))
}

func TestDialAllRequiresReplicasToAgree(t *testing.T) {
	a, b := newFakeReplica(), newFakeReplica()
	b.info.BundleVersion = "bundle-OLD"
	reps := []config.Replica{serve(t, a, "py-1"), serve(t, b, "py-2")}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	_, err := DialAll(ctx, reps)
	if err == nil || !strings.Contains(err.Error(), "replicas disagree") {
		t.Fatalf("err = %v", err)
	}
}

func TestDialAllConnectsToEveryReplica(t *testing.T) {
	reps := []config.Replica{serve(t, newFakeReplica(), "py-1"), serve(t, newFakeReplica(), "py-2")}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	clients, err := DialAll(ctx, reps)
	if err != nil {
		t.Fatal(err)
	}
	for i, c := range clients {
		if c.Name() != reps[i].Name {
			t.Errorf("client %d is %q, want %q", i, c.Name(), reps[i].Name)
		}
		c.Close()
	}
}

func TestHitsCarryWhatTheRankerNeeds(t *testing.T) {
	c := dial(t, serve(t, newFakeReplica(), "py-1"))
	results, _, err := c.RetrieveBatch(context.Background(), queries("shoes"), false)
	if err != nil {
		t.Fatal(err)
	}
	want := rank.Ad{AdID: "ad-shoes-1", Similarity: 0.9, BidCPMUSD: 1.5, Category: "footwear", AdvertiserID: "adv-1"}
	if got := results[0].Ads[1]; got != want {
		t.Errorf("ad = %+v, want %+v", got, want)
	}
}

// 0 is what an older replica, without the bid field, looks like.
func TestHitsWithoutAUsableBidFailTheBatch(t *testing.T) {
	for _, bid := range []float64{0, -1, math.NaN(), math.Inf(1)} {
		f := newFakeReplica()
		f.mutate = func(r *retrievalv1.RetrieveBatchResponse) { r.Results[1].Hits[1].BidCpmUsd = bid }
		c := dial(t, serve(t, f, "py-1"))
		if _, _, err := c.RetrieveBatch(context.Background(), queries("shoes", "tax"), false); !errors.Is(err, ErrInvalidBid) {
			t.Errorf("bid %v: err = %v, want ErrInvalidBid", bid, err)
		}
	}
}

func TestUnbatchedSpreadsRequestsAcrossReplicas(t *testing.T) {
	a, b := newFakeReplica(), newFakeReplica()
	clients := []*Client{dial(t, serve(t, a, "py-1")), dial(t, serve(t, b, "py-2"))}
	u, err := NewUnbatched(clients)
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 10; i++ {
		resp, err := u.Retrieve(context.Background(), rank.Request{ID: fmt.Sprint(i), Query: "shoes", K: 3})
		if err != nil {
			t.Fatal(err)
		}
		if resp.BundleVersion != "bundle-1" || len(resp.Ads) != 3 {
			t.Fatalf("resp = %+v", resp)
		}
	}
	if len(a.batches) != 5 || len(b.batches) != 5 {
		t.Errorf("batches per replica = %d and %d, want 5 and 5", len(a.batches), len(b.batches))
	}
	for _, batch := range append(a.batches, b.batches...) {
		if len(batch) != 1 {
			t.Errorf("Unbatched sent a batch of %d", len(batch))
		}
	}
}

func TestUnbatchedPassesOnAPerQueryRejection(t *testing.T) {
	u, _ := NewUnbatched([]*Client{dial(t, serve(t, newFakeReplica(), "py-1"))})
	_, err := u.Retrieve(context.Background(), rank.Request{ID: "1", Query: "", K: 3})
	var invalid *rank.InvalidQueryError
	if !errors.As(err, &invalid) {
		t.Fatalf("err = %v, want InvalidQueryError", err)
	}
}
