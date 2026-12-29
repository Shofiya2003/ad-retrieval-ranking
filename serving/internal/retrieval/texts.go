package retrieval

import (
	"context"
	"errors"
	"sync/atomic"

	"github.com/Shofiya2003/ad-retrieval-ranking/serving/internal/rank"
)

// TextLookup is the rank.TextSource over the replicas: each call starts at
// the next replica in turn and tries the others if it can't be reached.
// Every replica serves the same bundle (DialAll checks), so any of them can
// answer. It goes around the batcher: it's one small call per displayed
// result, off the hot path, and only when a request asks for text.
type TextLookup struct {
	clients []*Client
	next    atomic.Uint64
}

func NewTextLookup(clients []*Client) (*TextLookup, error) {
	if len(clients) == 0 {
		return nil, errors.New("retrieval: no replicas")
	}
	return &TextLookup{clients: clients}, nil
}

func (t *TextLookup) AdTexts(ctx context.Context, bundle string, ids []string) ([]rank.AdText, error) {
	start := t.next.Add(1)
	var err error
	for i := range t.clients {
		c := t.clients[(start+uint64(i))%uint64(len(t.clients))]
		var texts []rank.AdText
		if texts, err = c.GetAds(ctx, bundle, ids); err == nil {
			return texts, nil
		}
		// Only an unreachable replica is worth trying the next one for; a
		// refused request or an ended context would fail everywhere.
		if !errors.Is(err, rank.ErrUnavailable) {
			return nil, err
		}
	}
	return nil, err
}
