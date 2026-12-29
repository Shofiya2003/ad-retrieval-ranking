package rank

import (
	"context"
	"fmt"
	"hash/fnv"
	"time"
)

// Fake answers without calling Python: k made-up ads whose ids depend only on
// the query, so the same query always gets the same answer. It stands in for
// the real ranker in tests and when running the API without replicas.
type Fake struct {
	// Latency is how long each call takes, to exercise deadlines.
	Latency time.Duration
}

const FakeBundleVersion = "fake"

func (f Fake) Rank(ctx context.Context, req Request) (Response, error) {
	if f.Latency > 0 {
		t := time.NewTimer(f.Latency)
		defer t.Stop()
		select {
		case <-t.C:
		case <-ctx.Done():
			return Response{}, ctx.Err()
		}
	}

	h := fnv.New32a()
	h.Write([]byte(req.Query))
	seed := h.Sum32()

	ads := make([]Ad, req.K)
	for i := range ads {
		similarity := 1 - float32(i)/float32(req.K+1) // strictly decreasing, best first
		ads[i] = Ad{
			AdID:         fmt.Sprintf("fake-%08x-%03d", seed, i),
			Score:        float64(similarity), // similarity x a bid of 1
			Similarity:   similarity,
			BidCPMUSD:    1,
			Category:     "fake",
			AdvertiserID: "fake",
		}
		if req.IncludeText {
			ads[i].Headline = fmt.Sprintf("Fake ad %d for %q", i, req.Query)
		}
	}
	return Response{BundleVersion: FakeBundleVersion, Ads: ads}, nil
}
