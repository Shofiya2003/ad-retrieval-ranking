package ranking

import (
	"context"
	"errors"
	"reflect"
	"slices"
	"testing"

	"github.com/Shofiya2003/ad-retrieval-ranking/serving/internal/config"
	"github.com/Shofiya2003/ad-retrieval-ranking/serving/internal/rank"
)

// stubRetriever returns fixed ads and remembers what it was asked for.
type stubRetriever struct {
	resp rank.Response
	err  error
	got  rank.Request
}

func (s *stubRetriever) Retrieve(_ context.Context, req rank.Request) (rank.Response, error) {
	s.got = req
	return s.resp, s.err
}

func ad(id string, similarity float32, bid float64) rank.Ad {
	return rank.Ad{AdID: id, Similarity: similarity, BidCPMUSD: bid, Category: "c-" + id, AdvertiserID: "adv-" + id}
}

func ids(ads []rank.Ad) []string {
	out := make([]string, len(ads))
	for i, a := range ads {
		out[i] = a.AdID
	}
	return out
}

func pipeline(t *testing.T, r rank.Retriever) *Pipeline {
	t.Helper()
	p, err := New(r, config.Ranking{Candidates: 100, MinSimilarity: 0.4})
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func TestOrder(t *testing.T) {
	cases := []struct {
		name string
		ads  []rank.Ad
		k    int
		want []string
	}{
		{"a higher bid beats slightly better relevance", []rank.Ad{ad("a", 0.8, 1), ad("b", 0.7, 2)}, 2, []string{"b", "a"}},
		{"relevance wins when bids are equal", []rank.Ad{ad("a", 0.6, 2), ad("b", 0.9, 2)}, 2, []string{"b", "a"}},
		{"relevance wins when it outweighs the bid gap", []rank.Ad{ad("a", 0.5, 2.2), ad("b", 0.9, 2)}, 2, []string{"b", "a"}},
		{"a huge bid can't rescue an irrelevant ad", []rank.Ad{ad("a", 0.5, 1), ad("b", 0.39, 28)}, 2, []string{"a"}},
		{"the minimum itself is allowed", []rank.Ad{ad("a", 0.4, 1)}, 1, []string{"a"}},
		{"cut to k after ranking, not before", []rank.Ad{ad("a", 0.9, 1), ad("b", 0.8, 1), ad("c", 0.5, 9)}, 1, []string{"c"}},
		{"equal scores: more relevant first", []rank.Ad{ad("a", 0.5, 2), ad("b", 1, 1)}, 2, []string{"b", "a"}},
		{"equal in everything: by id", []rank.Ad{ad("b", 0.5, 2), ad("a", 0.5, 2)}, 2, []string{"a", "b"}},
		{"nothing relevant", []rank.Ad{ad("a", 0.1, 5), ad("b", -0.2, 5)}, 2, []string{}},
		{"nothing retrieved", nil, 2, []string{}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			before := slices.Clone(tc.ads)
			resp, err := pipeline(t, &stubRetriever{resp: rank.Response{Ads: tc.ads}}).
				Rank(context.Background(), rank.Request{K: tc.k})
			if err != nil {
				t.Fatal(err)
			}
			if got := ids(resp.Ads); !slices.Equal(got, tc.want) {
				t.Errorf("order = %v, want %v", got, tc.want)
			}
			if !slices.Equal(tc.ads, before) {
				t.Error("the retriever's slice was changed")
			}
		})
	}
}

func TestScoreIsSimilarityTimesBidAndTheRestIsKept(t *testing.T) {
	timing := &rank.Timing{BatchSize: 3}
	resp, err := pipeline(t, &stubRetriever{resp: rank.Response{
		BundleVersion: "v1", Degraded: true, Timing: timing, Ads: []rank.Ad{ad("a", 0.5, 3)},
	}}).Rank(context.Background(), rank.Request{K: 1})
	if err != nil {
		t.Fatal(err)
	}
	want := ad("a", 0.5, 3)
	want.Score = 1.5
	if !reflect.DeepEqual(resp, rank.Response{BundleVersion: "v1", Degraded: true, Timing: timing, Ads: []rank.Ad{want}}) {
		t.Errorf("resp = %+v", resp)
	}
}

func TestAsksForMoreCandidatesThanTheCallerWants(t *testing.T) {
	for _, tc := range []struct{ k, want int }{{10, 100}, {100, 100}, {250, 250}} {
		r := &stubRetriever{}
		if _, err := pipeline(t, r).Rank(context.Background(), rank.Request{ID: "r1", Query: "shoes", K: tc.k}); err != nil {
			t.Fatal(err)
		}
		if want := (rank.Request{ID: "r1", Query: "shoes", K: tc.want}); r.got != want {
			t.Errorf("k=%d: asked for %+v, want %+v", tc.k, r.got, want)
		}
	}
}

// The API maps errors to status codes with errors.Is and errors.As.
func TestRetrieverErrorsPassThrough(t *testing.T) {
	for _, want := range []error{rank.ErrOverloaded, rank.ErrUnavailable, context.DeadlineExceeded, &rank.InvalidQueryError{Reason: "x"}} {
		_, err := pipeline(t, &stubRetriever{err: want}).Rank(context.Background(), rank.Request{K: 1})
		if !errors.Is(err, want) {
			t.Errorf("err = %v, want %v", err, want)
		}
	}
}

func TestNewRejectsBadSettings(t *testing.T) {
	if _, err := New(nil, config.Default().Ranking); err == nil {
		t.Error("accepted no retriever")
	}
	if _, err := New(&stubRetriever{}, config.Ranking{}); err == nil {
		t.Error("accepted zero candidates")
	}
}

// stubTexts answers with "text of <id>" and remembers what it was asked.
type stubTexts struct {
	err    error
	bundle string
	ids    []string
}

func (s *stubTexts) AdTexts(_ context.Context, bundle string, ids []string) ([]rank.AdText, error) {
	s.bundle, s.ids = bundle, ids
	if s.err != nil {
		return nil, s.err
	}
	out := make([]rank.AdText, len(ids))
	for i, id := range ids {
		out[i] = rank.AdText{Headline: "text of " + id, Description: "about " + id}
	}
	return out, nil
}

func TestTextIsFetchedForTheFinalAdsOnly(t *testing.T) {
	r := &stubRetriever{resp: rank.Response{BundleVersion: "b1", Ads: []rank.Ad{ad("a", 0.9, 1), ad("b", 0.8, 3), ad("c", 0.2, 50)}}}
	texts := &stubTexts{}
	resp, err := pipeline(t, r).WithTexts(texts).Rank(context.Background(), rank.Request{Query: "q", K: 1, IncludeText: true})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(texts.ids, []string{"b"}) || texts.bundle != "b1" {
		t.Fatalf("looked up %v from %q, want [b] from b1", texts.ids, texts.bundle)
	}
	if resp.Ads[0].Headline != "text of b" || resp.Ads[0].Description != "about b" || resp.TextError != "" {
		t.Errorf("got %+v, text error %q", resp.Ads[0], resp.TextError)
	}
}

func TestNoTextUnlessAsked(t *testing.T) {
	r := &stubRetriever{resp: rank.Response{Ads: []rank.Ad{ad("a", 0.9, 1)}}}
	texts := &stubTexts{}
	resp, err := pipeline(t, r).WithTexts(texts).Rank(context.Background(), rank.Request{Query: "q", K: 1})
	if err != nil {
		t.Fatal(err)
	}
	if texts.ids != nil || resp.Ads[0].Headline != "" {
		t.Errorf("text fetched without being asked: %v %+v", texts.ids, resp.Ads[0])
	}
}

func TestFailedTextLookupStillReturnsTheAds(t *testing.T) {
	r := &stubRetriever{resp: rank.Response{Ads: []rank.Ad{ad("a", 0.9, 1)}}}
	for name, p := range map[string]*Pipeline{
		"lookup fails": pipeline(t, r).WithTexts(&stubTexts{err: errors.New("replica down")}),
		"no source":    pipeline(t, r),
	} {
		resp, err := p.Rank(context.Background(), rank.Request{Query: "q", K: 1, IncludeText: true})
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if len(resp.Ads) != 1 || resp.Ads[0].Headline != "" || resp.TextError == "" {
			t.Errorf("%s: got %+v, text error %q", name, resp.Ads, resp.TextError)
		}
	}
}
