// Package ranking decides which of the ads retrieval found are worth showing.
//
// Retrieval answers "which ads are about this query?". Ranking answers "which
// of those should win?", and that depends on the bid too. So the Pipeline asks
// retrieval for more ads than the caller wants, drops the ones that aren't
// relevant enough, scores the rest on relevance and bid, and returns the top k.
package ranking

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"slices"

	"github.com/Shofiya2003/ad-retrieval-ranking/serving/internal/config"
	"github.com/Shofiya2003/ad-retrieval-ranking/serving/internal/rank"
)

// Pipeline is the rank.Ranker the API uses: retrieve, filter, score, top k.
// It holds no per-request state, so any number of requests can share it.
type Pipeline struct {
	retriever rank.Retriever
	cfg       config.Ranking
	texts     rank.TextSource // nil: requests for text get none
}

func New(retriever rank.Retriever, cfg config.Ranking) (*Pipeline, error) {
	if retriever == nil {
		return nil, errors.New("ranking: no retriever")
	}
	if err := cfg.Validate(); err != nil {
		return nil, fmt.Errorf("ranking: %w", err)
	}
	return &Pipeline{retriever: retriever, cfg: cfg}, nil
}

// WithTexts sets where ad text comes from for requests that ask for it.
func (p *Pipeline) WithTexts(t rank.TextSource) *Pipeline {
	p.texts = t
	return p
}

// Rank returns the top req.K ads by Score, best first. It returns fewer, or
// none, when not enough ads are relevant: an empty slot is better than an ad
// about something else.
func (p *Pipeline) Rank(ctx context.Context, req rank.Request) (rank.Response, error) {
	k := req.K
	req.K = max(k, p.cfg.Candidates)
	resp, err := p.retriever.Retrieve(ctx, req)
	if err != nil {
		return rank.Response{}, err
	}
	resp.Ads = top(resp.Ads, k, float32(p.cfg.MinSimilarity))
	if req.IncludeText && len(resp.Ads) > 0 {
		p.addText(ctx, &resp)
	}
	return resp, nil
}

// addText fills in the final ads' text, within the request's deadline. On
// failure the ads go out without it, and resp.TextError says why.
func (p *Pipeline) addText(ctx context.Context, resp *rank.Response) {
	if p.texts == nil {
		resp.TextError = "ad text is not available from this server"
		return
	}
	ids := make([]string, len(resp.Ads))
	for i, ad := range resp.Ads {
		ids[i] = ad.AdID
	}
	texts, err := p.texts.AdTexts(ctx, resp.BundleVersion, ids)
	if err != nil {
		resp.TextError = err.Error()
		return
	}
	for i := range resp.Ads {
		resp.Ads[i].Headline = texts[i].Headline
		resp.Ads[i].Description = texts[i].Description
	}
}

// top filters, scores and orders candidates. It builds a new slice, so the
// retriever's own is left as it was.
func top(candidates []rank.Ad, k int, minSimilarity float32) []rank.Ad {
	ads := make([]rank.Ad, 0, len(candidates))
	for _, ad := range candidates {
		if ad.Similarity >= minSimilarity {
			ad.Score = score(ad)
			ads = append(ads, ad)
		}
	}
	slices.SortFunc(ads, func(a, b rank.Ad) int {
		return cmp.Or(
			cmp.Compare(b.Score, a.Score),
			cmp.Compare(b.Similarity, a.Similarity), // same value: the more relevant ad
			cmp.Compare(a.AdID, b.AdID),             // and a fixed order after that
		)
	})
	return ads[:min(k, len(ads))]
}

// score is the ad's expected value per impression: bid x predicted click
// rate. There is no click data to train a click model on, so similarity
// stands in for the click rate. That makes scores comparable with each other
// but not an amount of money.
//
// Bids vary about 100x and similarity among candidates about 2x, so the bid
// dominates. The minimum similarity is what keeps a high bid on an unrelated
// ad from winning.
func score(ad rank.Ad) float64 {
	return float64(ad.Similarity) * ad.BidCPMUSD
}
