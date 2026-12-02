// Command loadgen sends closed-loop load to POST /v1/rank: -c workers each
// send requests back to back for -d, every query different. It prints
// successful requests per second, latency percentiles of the successful
// ones, and a count of every status code.
//
//	go run ./cmd/loadgen -c 64 -d 10s
package main

import (
	"bytes"
	"flag"
	"fmt"
	"io"
	"net/http"
	"slices"
	"sync"
	"time"
)

func main() {
	url := flag.String("url", "http://127.0.0.1:8080/v1/rank", "endpoint to load")
	c := flag.Int("c", 64, "concurrent workers")
	d := flag.Duration("d", 10*time.Second, "duration")
	flag.Parse()
	words := []string{"tax", "jacket", "flights", "dog food", "headphones", "python course", "running shoes", "meal kit", "laptop", "yoga mat"}
	client := &http.Client{Transport: &http.Transport{MaxIdleConnsPerHost: *c}, Timeout: 5 * time.Second}

	var mu sync.Mutex
	var lat []time.Duration
	codes := map[int]int{}
	stop := time.Now().Add(*d)
	var wg sync.WaitGroup
	for w := 0; w < *c; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; time.Now().Before(stop); i++ {
				body := fmt.Sprintf(`{"query":"cheap %s deal %d-%d","k":10}`, words[(w+i)%len(words)], w, i)
				t := time.Now()
				resp, err := client.Post(*url, "application/json", bytes.NewBufferString(body))
				el := time.Since(t)
				code := -1
				if err == nil {
					io.Copy(io.Discard, resp.Body)
					resp.Body.Close()
					code = resp.StatusCode
				}
				mu.Lock()
				codes[code]++
				if code == 200 {
					lat = append(lat, el)
				}
				mu.Unlock()
			}
		}()
	}
	wg.Wait()
	slices.Sort(lat)
	p := func(q float64) time.Duration {
		if len(lat) == 0 {
			return 0
		}
		return lat[int(q*float64(len(lat)-1))].Round(100 * time.Microsecond)
	}
	total := 0
	for _, n := range codes {
		total += n
	}
	fmt.Printf("workers=%d  ok/s=%.0f  p50=%v p95=%v p99=%v  statuses=%v\n",
		*c, float64(len(lat))/d.Seconds(), p(0.50), p(0.95), p(0.99), codes)
}
