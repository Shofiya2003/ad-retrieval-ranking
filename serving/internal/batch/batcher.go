// Package batch groups concurrent requests into batches for the Python
// retrieval replicas, and hands each result back to the request it belongs to.
//
// Three kinds of goroutine and two kinds of channel:
//
//	handler goroutine (one per HTTP request, from net/http)
//	   Retrieve: puts a *pending on the queue, then waits on its own reply
//	   channel or its deadline, whichever comes first. A request that gives
//	   up while still queued takes itself out of the queue at once.
//	        |
//	   queue (one, bounded): requests waiting to be batched (see queue.go)
//	        |
//	collector goroutine (one, lives as long as the Batcher)
//	   takes the first waiting request, then a slot token naming a replica
//	   with room for another batch, then whatever else is already queued,
//	   up to that replica's max batch size.
//	        |
//	sender goroutine (one per batch, exits when the batch is done)
//	   one RetrieveBatch call, then results[i] -> batch[i].reply, then the
//	   slot token goes back.
//
// Nothing waits on a timer. While every slot is busy the queue grows, and the
// next free slot takes everything waiting, so batches grow with load. At light
// load a request finds a free slot at once and travels alone.
//
// A replica that can't be reached is taken out of rotation: its slot tokens
// aren't handed back, so no new batch goes to it, and that batch's requests
// are queued again for another replica. A background probe returns the
// tokens once the replica answers again.
package batch

import (
	"container/list"
	"context"
	"errors"
	"fmt"
	"log/slog"
	"sync"
	"sync/atomic"
	"time"

	"github.com/Shofiya2003/ad-retrieval-ranking/serving/internal/rank"
	"github.com/Shofiya2003/ad-retrieval-ranking/serving/internal/retrieval"
)

// Replica is what the batcher needs from one retrieval server.
// *retrieval.Client implements it.
type Replica interface {
	Name() string
	Info() retrieval.Info
	RetrieveBatch(ctx context.Context, queries []retrieval.Query, exact bool) ([]retrieval.Result, retrieval.Stats, error)
	Ping(ctx context.Context) error
}

// Backend is a replica plus how much work the batcher may give it.
type Backend struct {
	Replica     Replica
	MaxInflight int // slot tokens: batches outstanding at once
	MaxBatch    int // queries per batch
}

// Options tune behaviour that tests need to change.
type Options struct {
	QueueSize int
	// MaxAttempts is how many replicas a request may be sent to before it
	// fails with rank.ErrUnavailable. 2 means one retry.
	MaxAttempts int
	// ProbeInterval is the first wait between health probes of a replica
	// that is out of rotation; it doubles up to ProbeMaxInterval.
	ProbeInterval    time.Duration
	ProbeMaxInterval time.Duration
	ProbeTimeout     time.Duration
	// TimingSamples is how many recent requests per outcome the timing
	// report keeps.
	TimingSamples int
	// RPCTimeout caps one batch call. Calls aren't cut at the requests'
	// deadlines (see send), so this is what frees a slot on a replica that
	// stopped answering.
	RPCTimeout time.Duration
}

func DefaultOptions(queueSize int) Options {
	return Options{
		QueueSize:        queueSize,
		MaxAttempts:      2,
		ProbeInterval:    100 * time.Millisecond,
		ProbeMaxInterval: 2 * time.Second,
		ProbeTimeout:     500 * time.Millisecond,
		TimingSamples:    100_000,
		RPCTimeout:       2 * time.Second,
	}
}

// pending is one request waiting for its answer.
type pending struct {
	ctx      context.Context // the request's own: carries its deadline
	req      rank.Request
	enqueued time.Time
	reply    chan outcome  // buffered(1): a sender never blocks on a request that gave up
	attempts int           // replicas tried so far; only touched by whoever holds p
	elem     *list.Element // p's place in the queue while queued; guarded by queue.mu
}

type outcome struct {
	resp rank.Response
	err  error
}

// replica is the batcher's view of one backend.
type replica struct {
	Backend
	bundle string

	mu         sync.Mutex
	retired    int  // slot tokens held back while the replica is out of rotation
	recovering bool // a probe goroutine is running

	inflight atomic.Int64 // batches currently being processed by this replica
}

type Batcher struct {
	opts     Options
	log      *slog.Logger
	replicas []*replica

	queue *queue
	ready chan *replica // slot tokens; each names the replica it belongs to
	// live is the number of tokens not held back, i.e. capacity in rotation.
	// Zero means every replica is down, so requests fail at once instead of
	// queueing until their deadline.
	live atomic.Int64

	stop      chan struct{}
	stopOnce  sync.Once
	collector sync.WaitGroup // the collector goroutine
	work      sync.WaitGroup // senders and probes

	stats   counters
	timings *recorder
}

// New starts the collector. Callers must Close the Batcher when done.
func New(backends []Backend, opts Options, log *slog.Logger) (*Batcher, error) {
	if len(backends) == 0 {
		return nil, errors.New("batch: no replicas")
	}
	if opts.QueueSize < 1 || opts.MaxAttempts < 1 || opts.ProbeInterval <= 0 ||
		opts.ProbeMaxInterval < opts.ProbeInterval || opts.ProbeTimeout <= 0 || opts.TimingSamples < 1 || opts.RPCTimeout <= 0 {
		return nil, fmt.Errorf("batch: invalid options %+v", opts)
	}

	tokens := 0
	replicas := make([]*replica, len(backends))
	for i, be := range backends {
		if be.MaxInflight < 1 || be.MaxBatch < 1 {
			return nil, fmt.Errorf("batch: replica %s needs max_inflight and max_batch of at least 1", be.Replica.Name())
		}
		replicas[i] = &replica{Backend: be, bundle: be.Replica.Info().BundleVersion}
		tokens += be.MaxInflight
	}

	b := &Batcher{
		opts:     opts,
		log:      log,
		replicas: replicas,
		queue:    newQueue(opts.QueueSize),
		ready:    make(chan *replica, tokens),
		stop:     make(chan struct{}),
		timings:  newRecorder(opts.TimingSamples),
	}
	// Interleave tokens across replicas so the first batches spread out
	// instead of filling one replica's slots before touching the next.
	for round := 0; ; round++ {
		added := false
		for _, r := range replicas {
			if round < r.MaxInflight {
				b.ready <- r
				added = true
			}
		}
		if !added {
			break
		}
	}
	b.live.Store(int64(tokens))

	b.collector.Add(1)
	go b.collect()
	return b, nil
}

// Retrieve implements rank.Retriever. It runs on the handler goroutine: it queues
// the request and waits for the sender goroutine to hand back its result.
func (b *Batcher) Retrieve(ctx context.Context, req rank.Request) (rank.Response, error) {
	select {
	case <-b.stop:
		return rank.Response{}, rank.ErrUnavailable
	default:
	}
	if b.live.Load() == 0 {
		b.stats.unavailable.Add(1)
		return rank.Response{}, rank.ErrUnavailable
	}
	p := &pending{ctx: ctx, req: req, enqueued: time.Now(), reply: make(chan outcome, 1)}

	// Never block on a full queue: answering 503 now beats queueing work that
	// can't start before its deadline.
	if !b.queue.push(p) {
		if err := ctx.Err(); err != nil {
			return rank.Response{}, err
		}
		b.stats.rejected.Add(1)
		return rank.Response{}, rank.ErrOverloaded
	}

	select {
	case o := <-p.reply:
		return o.resp, o.err
	case <-ctx.Done():
		// Still queued: take it out now, so it stops using queue space
		// that a live request could have.
		if b.queue.remove(p) {
			b.expire(p)
		}
		// Otherwise it's already in a batch, which may still run; its
		// result lands in the buffered reply channel and is dropped with p.
		return rank.Response{}, ctx.Err()
	}
}

// collect is the collector goroutine.
func (b *Batcher) collect() {
	defer b.collector.Done()
	for {
		// 1. Wait for at least one live request.
		var first *pending
		for first == nil {
			if got := b.queue.pop(1); len(got) == 1 {
				first = got[0]
				break
			}
			select {
			case <-b.queue.notify:
			case <-b.stop:
				return
			}
		}
		if b.expired(first) {
			continue
		}

		// 2. Wait for a free slot. While we wait, the queue keeps filling:
		// that's what turns load into bigger batches.
		r, ok := b.takeSlot()
		if !ok {
			first.reply <- outcome{err: rank.ErrUnavailable}
			return
		}

		// 3. Take whatever else is already waiting, without waiting for more.
		batch := make([]*pending, 0, r.MaxBatch)
		if !b.expired(first) { // it may have run out of time waiting for the slot
			batch = append(batch, first)
		}
		for len(batch) < r.MaxBatch {
			more := b.queue.pop(r.MaxBatch - len(batch))
			if len(more) == 0 {
				break
			}
			for _, p := range more {
				if !b.expired(p) {
					batch = append(batch, p)
				}
			}
		}

		if len(batch) == 0 {
			b.ready <- r // nothing left worth sending; give the slot back
			continue
		}
		b.work.Add(1)
		go b.send(r, batch)
	}
}

// takeSlot waits for a slot token on a replica that is in rotation. A token
// belonging to a replica already found unreachable is held back with the
// rest of that replica's tokens instead of being used: otherwise a request
// retried after a failure could land on the same dead replica again. It
// returns false if the Batcher is closing.
func (b *Batcher) takeSlot() (*replica, bool) {
	for {
		select {
		case r := <-b.ready:
			if !r.outOfRotation() {
				return r, true
			}
			b.retire(r, nil)
		case <-b.stop:
			return nil, false
		}
	}
}

func (r *replica) outOfRotation() bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.recovering
}

// expired drops p if its time is up, so no replica spends work on a request
// nobody is waiting for. Most such requests have already taken themselves out
// of the queue; this catches the ones the collector reached first, and the
// one it holds while waiting for a slot.
func (b *Batcher) expired(p *pending) bool {
	if p.ctx.Err() != nil {
		b.expire(p)
		return true
	}
	return false
}

// expire records p as dropped before it was sent.
func (b *Batcher) expire(p *pending) {
	b.stats.expired.Add(1)
	b.finish(p, outcome{err: p.ctx.Err()}, Expired, rank.Timing{}, batchContext{QueryBytes: len(p.req.Query)})
}

// pastDeadline reports whether ctx is done or its deadline has passed. The
// clock check matters: a batch's call times out at the same instant as its
// last request's deadline, and the two timers fire independently, so the
// request's own context can still look alive for a moment after the call
// has already failed because of that very deadline.
func pastDeadline(ctx context.Context) bool {
	if ctx.Err() != nil {
		return true
	}
	d, ok := ctx.Deadline()
	return ok && !time.Now().Before(d)
}

// finish hands p its outcome and records where its time went. Every path
// that answers a request after it was queued goes through here, so no
// outcome is missing from the timing report. A request that was answered
// after its deadline is recorded as Late whatever the outcome: its handler
// had already returned a 504.
func (b *Batcher) finish(p *pending, o outcome, kind Outcome, t rank.Timing, c batchContext) {
	total := time.Since(p.enqueued)
	if kind == Expired {
		t.Queue = total // never sent: all of its time was spent queued
	} else if pastDeadline(p.ctx) {
		kind = Late
	}
	b.timings.record(kind, sample{Timing: t, Total: total, batchContext: c})
	if o.err == nil {
		o.resp.Timing = &t
	}
	p.reply <- o
}

// send is a sender goroutine: one batch, one RPC, then every result goes to
// the request at the same position.
func (b *Batcher) send(r *replica, batch []*pending) {
	defer b.work.Done()

	queries := make([]retrieval.Query, len(batch))
	longest := 0
	for i, p := range batch {
		queries[i] = retrieval.Query{RequestID: p.req.ID, Text: p.req.Query, K: p.req.K}
		p.attempts++
		longest = max(longest, len(p.req.Query))
	}
	// The call waits for Python's real answer, not for the requests'
	// deadlines. Python doesn't stop a batch when the caller gives up, so
	// cancelling at the deadline would hand the slot back while the replica
	// is still busy with it, and the next batch would pile onto a replica
	// that has no room: more batches at once, each slower, more of them late.
	// Each request still stops waiting at its own deadline; only the slot
	// stays taken until the replica is actually free. RPCTimeout caps a
	// replica that never answers.
	ctx, cancel := context.WithTimeout(context.Background(), b.opts.RPCTimeout)
	defer cancel()
	inflight := r.inflight.Add(1)
	defer r.inflight.Add(-1)

	b.stats.batches.Add(1)
	b.stats.queries.Add(int64(len(batch)))
	sent := time.Now()
	results, stats, err := r.Replica.RetrieveBatch(ctx, queries, false)
	rpc := time.Since(sent)

	// Each request's timing: its own queue wait, and the batch's RPC, which
	// it shared with every other request in the batch.
	timing := func(p *pending) rank.Timing {
		return rank.Timing{
			Queue: sent.Sub(p.enqueued), RPC: rpc,
			Python: stats.Total, Embed: stats.Embed, Search: stats.Search,
			BatchSize: len(batch),
		}
	}
	// What else was true of this request's batch, for comparing late
	// requests with on-time ones.
	context := func(p *pending) batchContext {
		return batchContext{
			Replica: r.Replica.Name(), SentAt: sent, Inflight: int(inflight),
			QueryBytes: len(p.req.Query), LongestQueryBytes: longest,
		}
	}

	switch {
	case err == nil:
		for i, p := range batch {
			res := results[i]
			if res.Err != nil {
				b.finish(p, outcome{err: res.Err}, Rejected, timing(p), context(p))
				continue
			}
			b.finish(p, outcome{resp: rank.Response{BundleVersion: r.bundle, Ads: res.Ads}}, OK, timing(p), context(p))
		}
		b.ready <- r

	case errors.Is(err, rank.ErrUnavailable), errors.Is(err, retrieval.ErrBundleChanged):
		// The replica can't serve: hold its slot back, start probing it, and
		// give the batch's requests another replica if they have time.
		b.retire(r, err)
		for _, p := range batch {
			b.retry(p, err, timing(p), context(p))
		}

	default:
		// Deadline, a malformed response, or an error from Python. The
		// replica is still reachable, so its slot goes back.
		for _, p := range batch {
			b.finish(p, outcome{err: err}, Failed, timing(p), context(p))
		}
		b.ready <- r
	}
}

// retry queues p again if it has attempts and time left, else fails it.
// A retried request keeps its original enqueue time, so its queue time in
// the report includes the failed attempt.
func (b *Batcher) retry(p *pending, cause error, t rank.Timing, c batchContext) {
	if p.attempts >= b.opts.MaxAttempts || p.ctx.Err() != nil || b.live.Load() == 0 {
		b.finish(p, outcome{err: cause}, Failed, t, c)
		return
	}
	if b.queue.push(p) {
		b.stats.retried.Add(1)
		return
	}
	b.finish(p, outcome{err: cause}, Failed, t, c)
}

// retire takes one of r's slot tokens out of rotation and makes sure a probe
// goroutine is running to bring it back. cause is nil when the replica is
// already known to be out and this is just another of its tokens.
func (b *Batcher) retire(r *replica, cause error) {
	b.live.Add(-1)
	r.mu.Lock()
	r.retired++
	start := !r.recovering
	r.recovering = true
	r.mu.Unlock()

	if start {
		reason := "unknown"
		if cause != nil {
			reason = cause.Error()
		}
		b.log.Warn("replica out of rotation", "replica", r.Replica.Name(), "err", reason)
		b.work.Add(1)
		go b.probe(r)
	}
}

// probe pings r with backoff until it answers, then puts its held-back slot
// tokens back. It stops early if the Batcher is closed.
func (b *Batcher) probe(r *replica) {
	defer b.work.Done()
	wait := b.opts.ProbeInterval
	for {
		select {
		case <-time.After(wait):
		case <-b.stop:
			return
		}
		ctx, cancel := context.WithTimeout(context.Background(), b.opts.ProbeTimeout)
		err := r.Replica.Ping(ctx)
		cancel()
		if err == nil {
			break
		}
		wait = min(wait*2, b.opts.ProbeMaxInterval)
	}

	r.mu.Lock()
	n := r.retired
	r.retired = 0
	r.recovering = false
	r.mu.Unlock()

	for i := 0; i < n; i++ {
		b.ready <- r
	}
	b.live.Add(int64(n))
	b.log.Info("replica back in rotation", "replica", r.Replica.Name(), "slots", n)
}

// Close stops the collector, waits for batches in flight, and fails anything
// still queued. Call it after the HTTP server has stopped taking requests.
func (b *Batcher) Close() {
	b.stopOnce.Do(func() {
		close(b.stop)
		b.collector.Wait()
		b.work.Wait()
		for _, p := range b.queue.pop(b.opts.QueueSize) {
			p.reply <- outcome{err: rank.ErrUnavailable}
		}
	})
}

// Stats is a snapshot of what the batcher has done since it started.
type Stats struct {
	Batches     int64 `json:"batches"`     // RPCs sent
	Queries     int64 `json:"queries"`     // queries in those RPCs; Queries/Batches is the mean batch size
	Retried     int64 `json:"retried"`     // requests queued again after their replica failed
	Expired     int64 `json:"expired"`     // requests dropped before sending because their deadline had passed
	Rejected    int64 `json:"rejected"`    // requests turned away because the queue was full
	Unavailable int64 `json:"unavailable"` // requests turned away because no replica was in rotation
}

type counters struct {
	batches, queries, retried, expired, rejected, unavailable atomic.Int64
}

// Timings reports where requests spent their time since the batcher started
// or ResetTimings was last called, grouped by outcome.
func (b *Batcher) Timings() TimingReport { return b.timings.report() }

// ResetTimings starts a fresh measurement window, e.g. before a load run.
func (b *Batcher) ResetTimings() { b.timings.reset() }

// Samples returns every request the timing report is built from, one record
// each, for comparing late requests with on-time ones.
func (b *Batcher) Samples() []SampleRecord { return b.timings.records() }

// ReplicaStatus is one replica's state right now, for the status page.
type ReplicaStatus struct {
	Name          string `json:"name"`
	BundleVersion string `json:"bundle_version"`
	InRotation    bool   `json:"in_rotation"`
	Inflight      int64  `json:"inflight"` // batches being processed now
	MaxInflight   int    `json:"max_inflight"`
	MaxBatch      int    `json:"max_batch"`
}

// Replicas reports every replica's state, in config order.
func (b *Batcher) Replicas() []ReplicaStatus {
	out := make([]ReplicaStatus, len(b.replicas))
	for i, r := range b.replicas {
		out[i] = ReplicaStatus{
			Name:          r.Replica.Name(),
			BundleVersion: r.bundle,
			InRotation:    !r.outOfRotation(),
			Inflight:      r.inflight.Load(),
			MaxInflight:   r.MaxInflight,
			MaxBatch:      r.MaxBatch,
		}
	}
	return out
}

// Queued is how many requests are waiting for a slot right now.
func (b *Batcher) Queued() int { return b.queue.len() }

func (b *Batcher) Stats() Stats {
	return Stats{
		Batches:     b.stats.batches.Load(),
		Queries:     b.stats.queries.Load(),
		Retried:     b.stats.retried.Load(),
		Expired:     b.stats.expired.Load(),
		Rejected:    b.stats.rejected.Load(),
		Unavailable: b.stats.unavailable.Load(),
	}
}
