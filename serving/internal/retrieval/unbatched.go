package retrieval

import (
	"context"
	"errors"
	"sync/atomic"
	"time"

	"github.com/Shofiya2003/ad-retrieval-ranking/serving/internal/rank"
)

// Unbatched is the simplest rank.Retriever over the replicas: every request becomes
// its own batch of one, sent to the replicas in turn. It does no batching,
// no load-aware routing and no retries.
//
// It exists as the baseline the batcher is measured against: same replicas,
// same queries, one RPC per request instead of one per batch.
type Unbatched struct {
	clients []*Client
	next    atomic.Uint64
}

func NewUnbatched(clients []*Client) (*Unbatched, error) {
	if len(clients) == 0 {
		return nil, errors.New("retrieval: no replicas")
	}
	return &Unbatched{clients: clients}, nil
}

func (u *Unbatched) Retrieve(ctx context.Context, req rank.Request) (rank.Response, error) {
	c := u.clients[u.next.Add(1)%uint64(len(u.clients))]
	sent := time.Now()
	results, stats, err := c.RetrieveBatch(ctx, []Query{{RequestID: req.ID, Text: req.Query, K: req.K}}, false)
	if err != nil {
		return rank.Response{}, err
	}
	if results[0].Err != nil {
		return rank.Response{}, results[0].Err
	}
	timing := &rank.Timing{
		RPC: time.Since(sent), Python: stats.Total, Embed: stats.Embed, Search: stats.Search, BatchSize: 1,
	}
	return rank.Response{BundleVersion: c.Info().BundleVersion, Ads: results[0].Ads, Timing: timing}, nil
}
