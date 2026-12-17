package batch

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math/rand/v2"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/Shofiya2003/ad-retrieval-ranking/serving/internal/rank"
	"github.com/Shofiya2003/ad-retrieval-ranking/serving/internal/retrieval"
)

// fakeReplica answers query q with k ads "ad-<q>-<j>", and rejects the query
// "bad" on its own, the way Python rejects an over-long query.
type fakeReplica struct {
	name string

	gate  chan struct{} // when set, every call waits until it's closed
	delay func() time.Duration
	down  atomic.Bool // calls and pings fail as unreachable

	inflight, maxInflight atomic.Int64

	mu      sync.Mutex
	batches [][]string // request ids per batch received
}

func newFake(name string) *fakeReplica { return &fakeReplica{name: name} }

func (f *fakeReplica) Name() string { return f.name }
func (f *fakeReplica) Info() retrieval.Info {
	return retrieval.Info{BundleVersion: "bundle-1", MaxBatchSize: 64}
}

func (f *fakeReplica) Ping(context.Context) error {
	if f.down.Load() {
		return fmt.Errorf("replica %s: %w", f.name, rank.ErrUnavailable)
	}
	return nil
}

func (f *fakeReplica) RetrieveBatch(ctx context.Context, qs []retrieval.Query, _ bool) ([]retrieval.Result, retrieval.Stats, error) {
	n := f.inflight.Add(1)
	defer f.inflight.Add(-1)
	for {
		m := f.maxInflight.Load()
		if n <= m || f.maxInflight.CompareAndSwap(m, n) {
			break
		}
	}

	ids := make([]string, len(qs))
	for i, q := range qs {
		ids[i] = q.RequestID
	}
	f.mu.Lock()
	f.batches = append(f.batches, ids)
	f.mu.Unlock()

	if f.down.Load() {
		return nil, retrieval.Stats{}, fmt.Errorf("replica %s: %w", f.name, rank.ErrUnavailable)
	}
	if f.gate != nil {
		select {
		case <-f.gate:
		case <-ctx.Done():
			return nil, retrieval.Stats{}, ctx.Err()
		}
	}
	if f.delay != nil {
		time.Sleep(f.delay())
	}

	out := make([]retrieval.Result, len(qs))
	for i, q := range qs {
		if q.Text == "bad" {
			out[i] = retrieval.Result{Err: &rank.InvalidQueryError{Reason: "query is 300 tokens"}}
			continue
		}
		ads := make([]rank.Ad, q.K)
		for j := range ads {
			ads[j] = rank.Ad{AdID: fmt.Sprintf("ad-%s-%d", q.Text, j)}
		}
		out[i] = retrieval.Result{Ads: ads}
	}
	return out, retrieval.Stats{Embed: 2 * time.Millisecond, Search: time.Millisecond, Total: 4 * time.Millisecond}, nil
}

func (f *fakeReplica) received() [][]string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([][]string(nil), f.batches...)
}

func testOptions() Options {
	o := DefaultOptions(1024)
	o.ProbeInterval = 5 * time.Millisecond
	o.ProbeMaxInterval = 20 * time.Millisecond
	o.ProbeTimeout = 50 * time.Millisecond
	return o
}

func start(t *testing.T, opts Options, backends ...Backend) *Batcher {
	t.Helper()
	b, err := New(backends, opts, slog.New(slog.NewTextHandler(io.Discard, nil)))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(b.Close)
	return b
}

func eventually(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for: %s", what)
		}
		time.Sleep(time.Millisecond)
	}
}

func req(id, query string, k int) rank.Request { return rank.Request{ID: id, Query: query, K: k} }

// rankAsync runs Rank on its own goroutine, like a handler would, and
// returns a channel with its answer.
type answer struct {
	resp rank.Response
	err  error
}

func rankAsync(b *Batcher, ctx context.Context, r rank.Request) <-chan answer {
	ch := make(chan answer, 1)
	go func() {
		resp, err := b.Retrieve(ctx, r)
		ch <- answer{resp, err}
	}()
	return ch
}

func checkAds(t *testing.T, a answer, query string, k int) {
	t.Helper()
	if a.err != nil {
		t.Fatalf("query %q: %v", query, a.err)
	}
	if len(a.resp.Ads) != k || a.resp.Ads[0].AdID != "ad-"+query+"-0" {
		t.Fatalf("query %q got %+v: someone else's answer", query, a.resp.Ads)
	}
	if a.resp.BundleVersion != "bundle-1" {
		t.Fatalf("bundle_version = %q", a.resp.BundleVersion)
	}
}

func TestALoneRequestIsSentAtOnceByItself(t *testing.T) {
	f := newFake("py-1")
	b := start(t, testOptions(), Backend{Replica: f, MaxInflight: 2, MaxBatch: 32})

	resp, err := b.Retrieve(context.Background(), req("r1", "shoes", 3))
	checkAds(t, answer{resp, err}, "shoes", 3)
	if got := f.received(); len(got) != 1 || len(got[0]) != 1 || got[0][0] != "r1" {
		t.Fatalf("batches = %v, want one batch of just r1", got)
	}
}

// The core behaviour: while the only slot is busy, requests queue; when it
// frees, the waiting requests go out together, up to the batch size.
func TestRequestsWaitingForASlotGoOutTogether(t *testing.T) {
	f := newFake("py-1")
	f.gate = make(chan struct{})
	b := start(t, testOptions(), Backend{Replica: f, MaxInflight: 1, MaxBatch: 8})

	first := rankAsync(b, context.Background(), req("r0", "q0", 2))
	eventually(t, "r0 to reach the replica", func() bool { return len(f.received()) == 1 })

	answers := make([]<-chan answer, 20)
	for i := range answers {
		answers[i] = rankAsync(b, context.Background(), req(fmt.Sprint("r", i+1), fmt.Sprint("q", i+1), 2))
	}
	// One waits in the collector's hand for the slot, 19 in the queue.
	eventually(t, "20 requests to be waiting", func() bool { return b.queue.len() == 19 })

	close(f.gate)
	checkAds(t, <-first, "q0", 2)
	for i, ch := range answers {
		checkAds(t, <-ch, fmt.Sprint("q", i+1), 2)
	}

	var sizes []int
	for _, batch := range f.received() {
		sizes = append(sizes, len(batch))
	}
	if fmt.Sprint(sizes) != "[1 8 8 4]" {
		t.Fatalf("batch sizes = %v, want [1 8 8 4]", sizes)
	}
	if s := b.Stats(); s.Batches != 4 || s.Queries != 21 {
		t.Fatalf("stats = %+v", s)
	}
}

// The reply-channel handoff: every handler goroutine gets exactly its own
// result back, whatever batch it rode in. Run with -race.
func TestEveryRequestGetsItsOwnAnswer(t *testing.T) {
	a, c := newFake("py-1"), newFake("py-2")
	jitter := func() time.Duration { return time.Duration(rand.IntN(2000)) * time.Microsecond }
	a.delay, c.delay = jitter, jitter
	b := start(t, testOptions(),
		Backend{Replica: a, MaxInflight: 2, MaxBatch: 16},
		Backend{Replica: c, MaxInflight: 2, MaxBatch: 16})

	const n = 1000
	var wg sync.WaitGroup
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			query, k := fmt.Sprint("q", i), 1+i%5
			resp, err := b.Retrieve(context.Background(), req(fmt.Sprint("r", i), query, k))
			checkAds(t, answer{resp, err}, query, k)
		}()
	}
	wg.Wait()

	s := b.Stats()
	if s.Queries != n {
		t.Fatalf("queries sent = %d, want %d", s.Queries, n)
	}
	if mean := float64(s.Queries) / float64(s.Batches); mean < 2 {
		t.Errorf("mean batch size %.1f under load; batching isn't happening", mean)
	}
	t.Logf("%d requests in %d batches (mean %.1f)", s.Queries, s.Batches, float64(s.Queries)/float64(s.Batches))
}

func TestPerReplicaLimitsAreRespected(t *testing.T) {
	f := newFake("py-1")
	f.delay = func() time.Duration { return 2 * time.Millisecond }
	b := start(t, testOptions(), Backend{Replica: f, MaxInflight: 2, MaxBatch: 4})

	var wg sync.WaitGroup
	for i := 0; i < 200; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			b.Retrieve(context.Background(), req(fmt.Sprint(i), "q", 1))
		}()
	}
	wg.Wait()

	for _, batch := range f.received() {
		if len(batch) > 4 {
			t.Fatalf("batch of %d, max is 4", len(batch))
		}
	}
	if m := f.maxInflight.Load(); m > 2 {
		t.Fatalf("%d batches in flight at once, max is 2", m)
	}
}

func TestAFullQueueTurnsRequestsAwayAtOnce(t *testing.T) {
	f := newFake("py-1")
	f.gate = make(chan struct{})
	opts := testOptions()
	opts.QueueSize = 2
	b := start(t, opts, Backend{Replica: f, MaxInflight: 1, MaxBatch: 8})
	defer close(f.gate)

	rankAsync(b, context.Background(), req("r0", "q", 1))
	eventually(t, "r0 in flight", func() bool { return len(f.received()) == 1 })
	rankAsync(b, context.Background(), req("r1", "q", 1))
	eventually(t, "r1 in the collector's hand", func() bool { return b.queue.taken() == 2 })
	rankAsync(b, context.Background(), req("r2", "q", 1))
	rankAsync(b, context.Background(), req("r3", "q", 1))
	eventually(t, "the queue to fill", func() bool { return b.queue.len() == 2 })

	start := time.Now()
	_, err := b.Retrieve(context.Background(), req("r4", "q", 1))
	if !errors.Is(err, rank.ErrOverloaded) {
		t.Fatalf("err = %v, want ErrOverloaded", err)
	}
	if time.Since(start) > 50*time.Millisecond {
		t.Fatal("a full queue should answer at once")
	}
	if b.Stats().Rejected != 1 {
		t.Fatalf("stats = %+v", b.Stats())
	}
}

func TestExpiredRequestsAreNeverSent(t *testing.T) {
	f := newFake("py-1")
	f.gate = make(chan struct{})
	b := start(t, testOptions(), Backend{Replica: f, MaxInflight: 1, MaxBatch: 8})

	first := rankAsync(b, context.Background(), req("r0", "q0", 1))
	eventually(t, "r0 in flight", func() bool { return len(f.received()) == 1 })

	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
	defer cancel()
	var late []<-chan answer
	for i := 0; i < 5; i++ {
		late = append(late, rankAsync(b, ctx, req(fmt.Sprint("late", i), "q", 1)))
	}
	for _, ch := range late {
		if a := <-ch; !errors.Is(a.err, context.DeadlineExceeded) {
			t.Fatalf("err = %v, want DeadlineExceeded", a.err)
		}
	}

	close(f.gate)
	checkAds(t, <-first, "q0", 1)
	resp, err := b.Retrieve(context.Background(), req("fresh", "q9", 1))
	checkAds(t, answer{resp, err}, "q9", 1)

	for _, batch := range f.received() {
		for _, id := range batch {
			if id != "r0" && id != "fresh" {
				t.Fatalf("expired request %s was sent", id)
			}
		}
	}
	if b.Stats().Expired != 5 {
		t.Fatalf("expired = %d, want 5", b.Stats().Expired)
	}
}

func TestAHandlerStopsWaitingAtItsDeadline(t *testing.T) {
	f := newFake("py-1")
	f.gate = make(chan struct{}) // never opens during the call
	b := start(t, testOptions(), Backend{Replica: f, MaxInflight: 1, MaxBatch: 8})
	defer close(f.gate)

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Millisecond)
	defer cancel()
	start := time.Now()
	_, err := b.Retrieve(ctx, req("r0", "q", 1))
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("err = %v", err)
	}
	if took := time.Since(start); took > 500*time.Millisecond {
		t.Fatalf("handler waited %s past a 30ms deadline", took)
	}
}

func TestARejectedQueryFailsAloneInsideItsBatch(t *testing.T) {
	f := newFake("py-1")
	f.gate = make(chan struct{})
	b := start(t, testOptions(), Backend{Replica: f, MaxInflight: 1, MaxBatch: 8})

	first := rankAsync(b, context.Background(), req("r0", "q0", 1))
	eventually(t, "r0 in flight", func() bool { return len(f.received()) == 1 })
	good1 := rankAsync(b, context.Background(), req("g1", "shoes", 2))
	bad := rankAsync(b, context.Background(), req("b", "bad", 2))
	good2 := rankAsync(b, context.Background(), req("g2", "tax", 2))
	eventually(t, "all three waiting", func() bool { return b.queue.len() == 2 })
	close(f.gate)

	<-first
	checkAds(t, <-good1, "shoes", 2)
	checkAds(t, <-good2, "tax", 2)
	var invalid *rank.InvalidQueryError
	if a := <-bad; !errors.As(a.err, &invalid) {
		t.Fatalf("err = %v, want InvalidQueryError", a.err)
	}
	if got := f.received(); len(got) != 2 || len(got[1]) != 3 {
		t.Fatalf("batches = %v, want the three in one batch", got)
	}
}

func TestADownReplicaIsSkippedAndItsRequestsRetried(t *testing.T) {
	down, up := newFake("py-1"), newFake("py-2")
	down.down.Store(true)
	b := start(t, testOptions(),
		Backend{Replica: down, MaxInflight: 2, MaxBatch: 8},
		Backend{Replica: up, MaxInflight: 2, MaxBatch: 8})

	for i := 0; i < 20; i++ {
		resp, err := b.Retrieve(context.Background(), req(fmt.Sprint(i), fmt.Sprint("q", i), 1))
		checkAds(t, answer{resp, err}, fmt.Sprint("q", i), 1)
	}
	// It only takes a batch per slot to learn the replica is down.
	if n := len(down.received()); n > 2 {
		t.Errorf("down replica got %d batches; its slots should have been taken out", n)
	}
	if b.Stats().Retried == 0 {
		t.Error("no request was retried")
	}
}

// Once one batch finds a replica unreachable, its other slots must not be
// used either: a retried request could otherwise hit the same dead replica
// on its last attempt and fail although a healthy replica was free.
func TestADeadReplicasOtherSlotsAreHeldBackToo(t *testing.T) {
	down, up := newFake("py-1"), newFake("py-2")
	down.down.Store(true)
	b := start(t, testOptions(),
		Backend{Replica: down, MaxInflight: 4, MaxBatch: 8},
		Backend{Replica: up, MaxInflight: 1, MaxBatch: 8})

	for i := 0; i < 30; i++ {
		resp, err := b.Retrieve(context.Background(), req(fmt.Sprint(i), fmt.Sprint("q", i), 1))
		checkAds(t, answer{resp, err}, fmt.Sprint("q", i), 1)
	}
	if n := len(down.received()); n != 1 {
		t.Fatalf("dead replica got %d batches, want only the one that found it dead", n)
	}
	eventually(t, "all four of its slots held back", func() bool { return b.live.Load() == 1 })
}

func TestAReplicaThatRecoversIsUsedAgain(t *testing.T) {
	flaky, steady := newFake("py-1"), newFake("py-2")
	flaky.down.Store(true)
	b := start(t, testOptions(),
		Backend{Replica: flaky, MaxInflight: 1, MaxBatch: 8},
		Backend{Replica: steady, MaxInflight: 1, MaxBatch: 8})

	for i := 0; i < 5; i++ {
		b.Retrieve(context.Background(), req(fmt.Sprint(i), "q", 1))
	}
	eventually(t, "flaky taken out", func() bool { return b.live.Load() == 1 })

	flaky.down.Store(false)
	eventually(t, "flaky back in rotation", func() bool { return b.live.Load() == 2 })
	before := len(flaky.received())
	for i := 0; i < 20; i++ {
		b.Retrieve(context.Background(), req(fmt.Sprint("after", i), "q", 1))
	}
	if len(flaky.received()) == before {
		t.Fatal("the recovered replica gets no traffic")
	}
}

func TestWithEveryReplicaDownRequestsFailFast(t *testing.T) {
	f := newFake("py-1")
	f.down.Store(true)
	b := start(t, testOptions(), Backend{Replica: f, MaxInflight: 1, MaxBatch: 8})

	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	if _, err := b.Retrieve(ctx, req("r0", "q", 1)); !errors.Is(err, rank.ErrUnavailable) {
		t.Fatalf("err = %v, want ErrUnavailable", err)
	}
	start := time.Now()
	if _, err := b.Retrieve(ctx, req("r1", "q", 1)); !errors.Is(err, rank.ErrUnavailable) {
		t.Fatalf("err = %v, want ErrUnavailable", err)
	}
	if time.Since(start) > 10*time.Millisecond {
		t.Fatal("with nothing in rotation, Rank should answer at once")
	}
}

func TestCloseFinishesInflightAndFailsTheRest(t *testing.T) {
	f := newFake("py-1")
	f.gate = make(chan struct{})
	b, err := New([]Backend{{Replica: f, MaxInflight: 1, MaxBatch: 8}}, testOptions(), slog.New(slog.NewTextHandler(io.Discard, nil)))
	if err != nil {
		t.Fatal(err)
	}

	inflight := rankAsync(b, context.Background(), req("r0", "q0", 1))
	eventually(t, "r0 in flight", func() bool { return len(f.received()) == 1 })
	var queued []<-chan answer
	for i := 1; i <= 3; i++ {
		queued = append(queued, rankAsync(b, context.Background(), req(fmt.Sprint("r", i), "q", 1)))
	}
	eventually(t, "three waiting", func() bool { return b.queue.len() == 2 })

	closed := make(chan struct{})
	go func() { b.Close(); close(closed) }()
	select {
	case <-closed:
		t.Fatal("Close returned while a batch was still in flight")
	case <-time.After(20 * time.Millisecond):
	}
	close(f.gate)
	<-closed

	checkAds(t, <-inflight, "q0", 1)
	for _, ch := range queued {
		if a := <-ch; !errors.Is(a.err, rank.ErrUnavailable) {
			t.Fatalf("queued request: err = %v, want ErrUnavailable", a.err)
		}
	}
	if _, err := b.Retrieve(context.Background(), req("after", "q", 1)); !errors.Is(err, rank.ErrUnavailable) {
		t.Fatalf("Rank after Close: err = %v", err)
	}
}

func TestNewRejectsBadSetups(t *testing.T) {
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	if _, err := New(nil, testOptions(), log); err == nil {
		t.Error("no replicas accepted")
	}
	if _, err := New([]Backend{{Replica: newFake("a"), MaxInflight: 0, MaxBatch: 8}}, testOptions(), log); err == nil {
		t.Error("zero inflight accepted")
	}
	bad := testOptions()
	bad.QueueSize = 0
	if _, err := New([]Backend{{Replica: newFake("a"), MaxInflight: 1, MaxBatch: 8}}, bad, log); err == nil {
		t.Error("zero queue accepted")
	}
}

// A request giving up must not free its replica's slot: the replica is still
// working on the batch, and sending it another would overload it.
func TestASlotStaysTakenUntilTheReplicaAnswers(t *testing.T) {
	f := newFake("py-1")
	f.gate = make(chan struct{})
	b := start(t, testOptions(), Backend{Replica: f, MaxInflight: 1, MaxBatch: 8})

	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
	defer cancel()
	if _, err := b.Retrieve(ctx, req("gave-up", "q0", 1)); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("err = %v", err)
	}

	next := rankAsync(b, context.Background(), req("next", "q1", 1))
	time.Sleep(50 * time.Millisecond)
	if n := len(f.received()); n != 1 {
		t.Fatalf("replica got %d batches while still busy with the first", n)
	}

	close(f.gate)
	checkAds(t, <-next, "q1", 1)
}

func TestRPCTimeoutFreesTheSlotOfAReplicaThatNeverAnswers(t *testing.T) {
	f := newFake("py-1")
	f.gate = make(chan struct{}) // never opened during the test
	defer close(f.gate)
	opts := testOptions()
	opts.RPCTimeout = 50 * time.Millisecond
	b := start(t, opts, Backend{Replica: f, MaxInflight: 1, MaxBatch: 8})

	first := rankAsync(b, context.Background(), req("r0", "q0", 1))
	if a := <-first; !errors.Is(a.err, context.DeadlineExceeded) {
		t.Fatalf("err = %v, want the call to time out", a.err)
	}
	rankAsync(b, context.Background(), req("r1", "q1", 1))
	eventually(t, "the slot freed and the next batch sent", func() bool { return len(f.received()) == 2 })
}

// While every slot is busy, a request that gives up must leave the queue at
// once, so the space goes to live requests instead of 503s.
func TestAnAbandonedRequestLeavesTheQueueAtOnce(t *testing.T) {
	f := newFake("py-1")
	f.gate = make(chan struct{})
	opts := testOptions()
	opts.QueueSize = 2
	b := start(t, opts, Backend{Replica: f, MaxInflight: 1, MaxBatch: 8})
	defer close(f.gate)

	rankAsync(b, context.Background(), req("r0", "q", 1))
	eventually(t, "r0 in flight", func() bool { return len(f.received()) == 1 })
	rankAsync(b, context.Background(), req("r1", "q", 1))
	eventually(t, "r1 in the collector's hand", func() bool { return b.queue.taken() == 2 })

	// Fill the queue with requests that time out (deadline) or whose client
	// leaves (cancel). The slot stays busy the whole time.
	short, cancelShort := context.WithTimeout(context.Background(), 20*time.Millisecond)
	defer cancelShort()
	gone, leave := context.WithCancel(context.Background())
	timedOut := rankAsync(b, short, req("dead-1", "q", 1))
	hungUp := rankAsync(b, gone, req("dead-2", "q", 1))
	eventually(t, "the queue to fill", func() bool { return b.queue.len() == 2 })
	leave()

	for _, ch := range []<-chan answer{timedOut, hungUp} {
		if a := <-ch; a.err == nil {
			t.Fatal("an abandoned request got an answer")
		}
	}
	if n := b.queue.len(); n != 0 {
		t.Fatalf("queue holds %d abandoned requests, want 0", n)
	}
	if s := b.Stats(); s.Expired != 2 || s.Rejected != 0 {
		t.Fatalf("stats = %+v", s)
	}

	// The space is free again for live requests.
	rankAsync(b, context.Background(), req("live-1", "q", 1))
	rankAsync(b, context.Background(), req("live-2", "q", 1))
	eventually(t, "both live requests queued", func() bool { return b.queue.len() == 2 })
	if b.Stats().Rejected != 0 {
		t.Fatal("a live request was turned away")
	}
}

func TestQueueRemoveAndPop(t *testing.T) {
	q := newQueue(3)
	ps := make([]*pending, 4)
	for i := range ps {
		ps[i] = &pending{ctx: context.Background(), req: req(fmt.Sprint(i), "q", 1)}
	}
	for _, p := range ps[:3] {
		if !q.push(p) {
			t.Fatal("push refused below the limit")
		}
	}
	if q.push(ps[3]) {
		t.Fatal("push accepted over the limit")
	}
	if !q.remove(ps[1]) || q.remove(ps[1]) {
		t.Fatal("remove should succeed once")
	}
	if !q.push(ps[3]) {
		t.Fatal("removing should free space")
	}
	got := q.pop(10)
	if len(got) != 3 || got[0] != ps[0] || got[1] != ps[2] || got[2] != ps[3] {
		t.Fatalf("pop order wrong: %v", got)
	}
	if q.remove(ps[0]) {
		t.Fatal("a popped entry can't be removed")
	}
	done, cancel := context.WithCancel(context.Background())
	cancel()
	if q.push(&pending{ctx: done}) {
		t.Fatal("a request whose context is done must not be queued")
	}
}
