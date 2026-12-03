package batch

import (
	"slices"
	"sync"
	"time"

	"github.com/Shofiya2003/ad-retrieval-ranking/serving/internal/rank"
)

// Outcome groups requests by how they ended, so the slow ones can be looked
// at on their own instead of disappearing into an average.
type Outcome string

const (
	// OK: answered before its deadline.
	OK Outcome = "ok"
	// Late: the answer came back after the request's deadline, so the user
	// already had a 504. These are the ones to explain.
	Late Outcome = "late"
	// Expired: its deadline passed while it was still queued, so it was
	// never sent. All of its time is queue time.
	Expired Outcome = "expired"
	// Rejected: Python refused this query (empty, too many tokens).
	Rejected Outcome = "rejected"
	// Failed: the batch call failed (replica unreachable after retries, a
	// malformed response, an error from Python).
	Failed Outcome = "failed"
)

var outcomes = []Outcome{OK, Late, Expired, Rejected, Failed}

// sample is one request's time, by stage, and what its batch looked like.
type sample struct {
	rank.Timing
	Total time.Duration // enqueue to result delivered (or dropped)
	batchContext
}

// batchContext is what else was true when a request's batch was sent, so
// late requests can be compared with on-time ones beyond their timings.
type batchContext struct {
	Replica           string
	SentAt            time.Time
	Inflight          int // batches on that replica at the time, this one included
	QueryBytes        int // this request's query
	LongestQueryBytes int // the batch's longest query: a batch is padded to it
}

// recorder keeps the most recent samples per outcome. Samples, not
// histograms, so percentiles are exact; the cap bounds memory (about 7 MB at
// the default). A production server would export histograms to a metrics
// system instead.
type recorder struct {
	mu      sync.Mutex
	cap     int
	since   time.Time
	samples map[Outcome][]sample
	next    map[Outcome]int // ring position once a group is full
}

func newRecorder(capacity int) *recorder {
	r := &recorder{cap: capacity}
	r.reset()
	return r
}

func (r *recorder) reset() {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.since = time.Now()
	r.samples = map[Outcome][]sample{}
	r.next = map[Outcome]int{}
}

func (r *recorder) record(o Outcome, s sample) {
	r.mu.Lock()
	defer r.mu.Unlock()
	group := r.samples[o]
	if len(group) < r.cap {
		r.samples[o] = append(group, s)
		return
	}
	group[r.next[o]] = s
	r.next[o] = (r.next[o] + 1) % r.cap
}

// TimingReport is a snapshot of where requests spent their time.
type TimingReport struct {
	Since  time.Time     `json:"since"`
	Groups []GroupReport `json:"groups"`
}

type GroupReport struct {
	Outcome Outcome       `json:"outcome"`
	Count   int           `json:"count"`
	Stages  []StageReport `json:"stages"`
}

// StageReport gives percentiles in milliseconds, except for batch_size,
// which is a count.
type StageReport struct {
	Stage string  `json:"stage"`
	P50   float64 `json:"p50"`
	P90   float64 `json:"p90"`
	P99   float64 `json:"p99"`
	Max   float64 `json:"max"`
}

// stages defines the report's rows. Derived stages are computed per request,
// so their percentiles are of the real per-request values, not differences
// of percentiles.
var stages = []struct {
	name string
	of   func(sample) float64
}{
	{"total", func(s sample) float64 { return ms(s.Total) }},
	{"queue", func(s sample) float64 { return ms(s.Queue) }},
	{"rpc", func(s sample) float64 { return ms(s.RPC) }},
	{"transport", func(s sample) float64 { return ms(s.RPC - s.Python) }},
	{"python", func(s sample) float64 { return ms(s.Python) }},
	{"embed", func(s sample) float64 { return ms(s.Embed) }},
	{"search", func(s sample) float64 { return ms(s.Search) }},
	{"python_other", func(s sample) float64 { return ms(s.Python - s.Embed - s.Search) }},
	{"batch_size", func(s sample) float64 { return float64(s.BatchSize) }},
}

func (r *recorder) report() TimingReport {
	r.mu.Lock()
	since := r.since
	copied := make(map[Outcome][]sample, len(r.samples))
	for o, group := range r.samples {
		copied[o] = slices.Clone(group)
	}
	r.mu.Unlock()

	out := TimingReport{Since: since}
	for _, o := range outcomes {
		group := copied[o]
		if len(group) == 0 {
			continue
		}
		g := GroupReport{Outcome: o, Count: len(group)}
		values := make([]float64, len(group))
		for _, st := range stages {
			for i, s := range group {
				values[i] = st.of(s)
			}
			slices.Sort(values)
			g.Stages = append(g.Stages, StageReport{
				Stage: st.name,
				P50:   percentile(values, 0.50),
				P90:   percentile(values, 0.90),
				P99:   percentile(values, 0.99),
				Max:   values[len(values)-1],
			})
		}
		out.Groups = append(out.Groups, g)
	}
	return out
}

// percentile uses the nearest-rank method on sorted values.
func percentile(sorted []float64, q float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	i := int(q*float64(len(sorted))+0.999999) - 1
	return sorted[max(0, min(i, len(sorted)-1))]
}

// SampleRecord is one request as /debug/samples reports it.
type SampleRecord struct {
	Outcome           Outcome `json:"outcome"`
	SentAtUnixMS      float64 `json:"sent_at_unix_ms,omitempty"`
	Replica           string  `json:"replica,omitempty"`
	Inflight          int     `json:"inflight,omitempty"`
	BatchSize         int     `json:"batch_size"`
	QueryBytes        int     `json:"query_bytes"`
	LongestQueryBytes int     `json:"longest_query_bytes,omitempty"`
	TotalMS           float64 `json:"total_ms"`
	QueueMS           float64 `json:"queue_ms"`
	RPCMS             float64 `json:"rpc_ms"`
	PythonMS          float64 `json:"python_ms"`
	EmbedMS           float64 `json:"embed_ms"`
	SearchMS          float64 `json:"search_ms"`
}

// records returns every kept request, for analysis outside the server.
func (r *recorder) records() []SampleRecord {
	r.mu.Lock()
	defer r.mu.Unlock()
	var out []SampleRecord
	for _, o := range outcomes {
		for _, s := range r.samples[o] {
			rec := SampleRecord{
				Outcome: o, Replica: s.Replica, Inflight: s.Inflight, BatchSize: s.BatchSize,
				QueryBytes: s.QueryBytes, LongestQueryBytes: s.LongestQueryBytes,
				TotalMS: ms(s.Total), QueueMS: ms(s.Queue), RPCMS: ms(s.RPC),
				PythonMS: ms(s.Python), EmbedMS: ms(s.Embed), SearchMS: ms(s.Search),
			}
			if !s.SentAt.IsZero() {
				rec.SentAtUnixMS = float64(s.SentAt.UnixMicro()) / 1000
			}
			out = append(out, rec)
		}
	}
	return out
}

func ms(d time.Duration) float64 { return float64(d.Microseconds()) / 1000 }
