package loadtest

import (
	"context"
	"errors"
	"sync"
	"time"
)

// ErrBusy means a run is already going: two runs at once would each measure
// the other's load.
var ErrBusy = errors.New("loadtest: a run is already in progress")

// MaxDuration caps one run started from the status page.
const MaxDuration = 60 * time.Second

// State is what the status page polls while a run goes on.
type State struct {
	Running   bool      `json:"running"`
	Clients   int       `json:"clients"`
	Seconds   float64   `json:"seconds"` // the run's planned length
	StartedAt time.Time `json:"started_at"`
	Points    []Point   `json:"points"`
	Summary   *Summary  `json:"summary,omitempty"` // set once the run ends
	Error     string    `json:"error,omitempty"`
}

// Runner runs one load test at a time in the background, keeping the last
// run's state until the next one starts.
type Runner struct {
	url    string
	before func() // called just before a run starts, e.g. to reset timings

	mu     sync.Mutex
	state  State
	cancel context.CancelFunc
}

func NewRunner(url string, before func()) *Runner {
	return &Runner{url: url, before: before}
}

func (r *Runner) Start(clients int, duration time.Duration) error {
	if duration <= 0 || duration > MaxDuration {
		return errors.New("loadtest: seconds must be between 1 and 60")
	}
	if clients < 1 || clients > MaxClients {
		return errors.New("loadtest: clients must be between 1 and 1024")
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.state.Running {
		return ErrBusy
	}
	ctx, cancel := context.WithCancel(context.Background())
	r.cancel = cancel
	r.state = State{Running: true, Clients: clients, Seconds: duration.Seconds(), StartedAt: time.Now()}
	if r.before != nil {
		r.before()
	}
	go func() {
		defer cancel()
		s, err := Run(ctx, Options{
			URL: r.url, Clients: clients, Duration: duration, Tick: 500 * time.Millisecond,
			OnTick: func(p Point) {
				r.mu.Lock()
				r.state.Points = append(r.state.Points, p)
				r.mu.Unlock()
			},
		})
		r.mu.Lock()
		defer r.mu.Unlock()
		r.state.Running = false
		if err != nil {
			r.state.Error = err.Error()
			return
		}
		r.state.Summary = &s
	}()
	return nil
}

// Stop ends the current run early; its summary covers what ran.
func (r *Runner) Stop() {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.cancel != nil {
		r.cancel()
	}
}

func (r *Runner) State() State {
	r.mu.Lock()
	defer r.mu.Unlock()
	s := r.state
	s.Points = append([]Point(nil), r.state.Points...)
	return s
}
