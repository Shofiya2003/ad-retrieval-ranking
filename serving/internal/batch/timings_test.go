package batch

import (
	"context"
	"errors"
	"fmt"
	"testing"
	"time"
)

func group(r TimingReport, o Outcome) (GroupReport, bool) {
	for _, g := range r.Groups {
		if g.Outcome == o {
			return g, true
		}
	}
	return GroupReport{}, false
}

func stage(g GroupReport, name string) StageReport {
	for _, s := range g.Stages {
		if s.Stage == name {
			return s
		}
	}
	return StageReport{}
}

func TestEachResponseCarriesItsStages(t *testing.T) {
	f := newFake("py-1")
	f.gate = make(chan struct{})
	b := start(t, testOptions(), Backend{Replica: f, MaxInflight: 1, MaxBatch: 8})

	first := rankAsync(b, context.Background(), req("r0", "q0", 1))
	eventually(t, "r0 in flight", func() bool { return len(f.received()) == 1 })
	waiting := rankAsync(b, context.Background(), req("r1", "q1", 1))
	// r2 sitting in the queue proves r1 was queued before it (the collector
	// holds r1 while it waits for the slot), so r1's wait starts no later
	// than this point.
	behind := rankAsync(b, context.Background(), req("r2", "q2", 1))
	eventually(t, "r2 queued behind r1", func() bool { return b.queue.len() == 1 })
	queuedFor := 60 * time.Millisecond
	time.Sleep(queuedFor)
	close(f.gate)

	<-first
	<-behind
	a := <-waiting
	if a.err != nil {
		t.Fatal(a.err)
	}
	tm := a.resp.Timing
	if tm == nil {
		t.Fatal("no timing on the response")
	}
	if tm.Queue < queuedFor {
		t.Errorf("queue = %s, but it waited at least %s for the slot", tm.Queue, queuedFor)
	}
	if tm.Embed != 2*time.Millisecond || tm.Search != time.Millisecond || tm.Python != 4*time.Millisecond {
		t.Errorf("python stages not passed through: %+v", tm)
	}
	if tm.RPC <= 0 || tm.BatchSize != 2 { // r1 and r2 went out together
		t.Errorf("timing = %+v", tm)
	}
}

func TestAnAnswerAfterTheDeadlineIsRecordedAsLate(t *testing.T) {
	f := newFake("py-1")
	f.gate = make(chan struct{})
	b := start(t, testOptions(), Backend{Replica: f, MaxInflight: 1, MaxBatch: 8})

	// Sent at once (the slot is free), but the replica holds the batch past
	// the request's deadline.
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Millisecond)
	defer cancel()
	if _, err := b.Retrieve(ctx, req("slow", "q", 1)); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("err = %v", err)
	}
	close(f.gate)
	eventually(t, "the late result recorded", func() bool {
		_, ok := group(b.Timings(), Late)
		return ok
	})

	g, _ := group(b.Timings(), Late)
	if g.Count != 1 {
		t.Fatalf("late count = %d", g.Count)
	}
	if q := stage(g, "queue"); q.Max > 10 {
		t.Errorf("queue = %vms; it was sent at once", q.Max)
	}
	// The deadline clock starts when the context is made, slightly before the
	// request is sent, so the call itself lasts a little under 30ms.
	if r := stage(g, "rpc"); r.Max < 20 {
		t.Errorf("rpc = %vms; the replica held it until the 30ms deadline", r.Max)
	}
	if _, ok := group(b.Timings(), OK); ok {
		t.Error("a late answer was counted as ok")
	}
}

func TestExpiredRequestsAreRecordedWithTheirQueueTime(t *testing.T) {
	f := newFake("py-1")
	f.gate = make(chan struct{})
	b := start(t, testOptions(), Backend{Replica: f, MaxInflight: 1, MaxBatch: 8})

	first := rankAsync(b, context.Background(), req("r0", "q0", 1))
	eventually(t, "r0 in flight", func() bool { return len(f.received()) == 1 })
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
	defer cancel()
	for i := 0; i < 3; i++ {
		rankAsync(b, ctx, req(fmt.Sprint("late", i), "q", 1))
	}
	time.Sleep(40 * time.Millisecond)
	close(f.gate)
	<-first

	eventually(t, "3 expired recorded", func() bool {
		g, _ := group(b.Timings(), Expired)
		return g.Count == 3
	})
	g, _ := group(b.Timings(), Expired)
	// All of an expired request's time is queue time. (Not asserted against
	// the full 20ms: the deadline clock starts before the request is queued.)
	if q := stage(g, "queue"); q.P50 <= 0 || q.P50 != stage(g, "total").P50 {
		t.Errorf("expired: queue p50 = %vms, total p50 = %vms; want equal and positive", q.P50, stage(g, "total").P50)
	}
	if r := stage(g, "rpc"); r.Max != 0 {
		t.Errorf("expired requests were never sent, but rpc = %vms", r.Max)
	}
}

func TestReportPercentilesAndDerivedStages(t *testing.T) {
	r := newRecorder(1000)
	for i := 1; i <= 100; i++ {
		r.record(OK, sample{Total: time.Duration(i) * time.Millisecond})
	}
	r.record(Late, sample{})
	g, _ := group(r.report(), OK)
	total := stage(g, "total")
	if g.Count != 100 || total.P50 != 50 || total.P90 != 90 || total.P99 != 99 || total.Max != 100 {
		t.Fatalf("count %d, total = %+v", g.Count, total)
	}

	r.reset()
	r.record(OK, sample{})
	r.record(OK, sample{})
	g, _ = group(r.report(), OK)
	if g.Count != 2 {
		t.Fatalf("after reset count = %d, want 2", g.Count)
	}
	if _, ok := group(r.report(), Late); ok {
		t.Fatal("reset kept the late group")
	}
}

func TestTheRecorderKeepsOnlyTheMostRecentSamples(t *testing.T) {
	r := newRecorder(3)
	for i := 1; i <= 5; i++ {
		r.record(OK, sample{Total: time.Duration(i) * time.Millisecond})
	}
	g, _ := group(r.report(), OK)
	if total := stage(g, "total"); g.Count != 3 || total.Max != 5 || total.P50 != 4 {
		t.Fatalf("count %d, total %+v; want the last three (3,4,5)", g.Count, total)
	}
}

func TestSamplesDescribeEachRequestsBatch(t *testing.T) {
	f := newFake("py-1")
	f.gate = make(chan struct{})
	b := start(t, testOptions(), Backend{Replica: f, MaxInflight: 1, MaxBatch: 8})

	first := rankAsync(b, context.Background(), req("r0", "q0", 1))
	eventually(t, "r0 in flight", func() bool { return len(f.received()) == 1 })
	short := rankAsync(b, context.Background(), req("r1", "ab", 1))
	long := rankAsync(b, context.Background(), req("r2", "a much longer query", 1))
	eventually(t, "both waiting", func() bool { return b.queue.len() == 1 })
	close(f.gate)
	<-first
	<-short
	<-long

	var found int
	for _, s := range b.Samples() {
		if s.BatchSize != 2 {
			continue
		}
		found++
		if s.Replica != "py-1" || s.Inflight != 1 || s.LongestQueryBytes != len("a much longer query") || s.SentAtUnixMS == 0 {
			t.Errorf("sample = %+v", s)
		}
		if s.QueryBytes != 2 && s.QueryBytes != len("a much longer query") {
			t.Errorf("query_bytes = %d", s.QueryBytes)
		}
	}
	if found != 2 {
		t.Fatalf("found %d samples from the batch of two", found)
	}
}
