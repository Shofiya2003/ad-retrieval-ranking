// Command loadgen sends closed-loop load to POST /v1/rank: -c workers each
// send requests back to back for -d, every query different. It prints
// successful requests per second, latency percentiles of the successful
// ones, and a count of every status code.
//
// If the server exposes /debug/timings (it does when batching), loadgen
// resets it before the run and prints where requests spent their time
// afterwards, split by outcome, so the slow requests can be compared with
// the ones that made their deadline.
//
//	go run ./cmd/loadgen -c 64 -d 10s
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"net/http"
	"net/url"
	"os"
	"strings"
	"time"

	"github.com/Shofiya2003/ad-retrieval-ranking/serving/internal/loadtest"
)

func main() {
	target := flag.String("url", "http://127.0.0.1:8080/v1/rank", "endpoint to load")
	c := flag.Int("c", 64, "concurrent workers")
	d := flag.Duration("d", 10*time.Second, "duration")
	timingsURL := flag.String("timings", "", "timing report endpoint (default: /debug/timings on the same host; \"off\" to skip)")
	flag.Parse()

	if *timingsURL == "" {
		u, err := url.Parse(*target)
		if err != nil {
			fmt.Fprintln(os.Stderr, "loadgen:", err)
			os.Exit(2)
		}
		u.Path = "/debug/timings"
		*timingsURL = u.String()
	}
	client := &http.Client{Timeout: 5 * time.Second}
	withTimings := *timingsURL != "off" && resetTimings(client, *timingsURL)

	s, err := loadtest.Run(context.Background(), loadtest.Options{URL: *target, Clients: *c, Duration: *d})
	if err != nil {
		fmt.Fprintln(os.Stderr, "loadgen:", err)
		os.Exit(2)
	}
	fmt.Printf("workers=%d  ok/s=%.0f  p50=%.1fms p95=%.1fms p99=%.1fms  statuses=%v\n",
		s.Clients, s.OKPerSec, s.P50MS, s.P95MS, s.P99MS, s.Statuses)

	if withTimings {
		printTimings(client, *timingsURL)
	}
}

// resetTimings starts a fresh window on the server. False means the server
// has no timing endpoint (e.g. running -unbatched), and the report is skipped.
func resetTimings(client *http.Client, u string) bool {
	req, _ := http.NewRequest(http.MethodDelete, u, nil)
	resp, err := client.Do(req)
	if err != nil {
		return false
	}
	resp.Body.Close()
	return resp.StatusCode == http.StatusNoContent
}

type report struct {
	Groups []struct {
		Outcome string `json:"outcome"`
		Count   int    `json:"count"`
		Stages  []struct {
			Stage string  `json:"stage"`
			P50   float64 `json:"p50"`
			P90   float64 `json:"p90"`
			P99   float64 `json:"p99"`
			Max   float64 `json:"max"`
		} `json:"stages"`
	} `json:"groups"`
}

// printTimings prints one row per stage and, per outcome, p50 / p99 in ms.
func printTimings(client *http.Client, u string) {
	resp, err := client.Get(u)
	if err != nil {
		fmt.Fprintln(os.Stderr, "loadgen: timings:", err)
		return
	}
	defer resp.Body.Close()
	var r report
	if err := json.NewDecoder(resp.Body).Decode(&r); err != nil {
		fmt.Fprintln(os.Stderr, "loadgen: timings:", err)
		return
	}
	if len(r.Groups) == 0 {
		return
	}

	fmt.Printf("\n%-13s", "stage (ms)")
	for _, g := range r.Groups {
		fmt.Printf(" | %-20s", fmt.Sprintf("%s n=%d", g.Outcome, g.Count))
	}
	fmt.Printf("\n%-13s", "")
	for range r.Groups {
		fmt.Printf(" | %6s %6s %6s", "p50", "p99", "max")
	}
	fmt.Println("\n" + strings.Repeat("-", 13+23*len(r.Groups)))
	for i, st := range r.Groups[0].Stages {
		fmt.Printf("%-13s", st.Stage)
		for _, g := range r.Groups {
			s := g.Stages[i]
			fmt.Printf(" | %6.1f %6.1f %6.1f", s.P50, s.P99, s.Max)
		}
		fmt.Println()
	}
}
