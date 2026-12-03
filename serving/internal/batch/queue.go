package batch

import (
	"container/list"
	"sync"
)

// queue holds requests waiting to be batched. It is a list under a lock
// rather than a channel so that a handler whose request times out (or whose
// client hangs up) can take its own entry out the moment it gives up.
//
// With a channel, an abandoned request stays in the buffer until the
// collector gets to it. When Python stalls, the collector is stuck waiting
// for a slot, so the buffer fills with requests nobody is waiting for, and
// live requests are turned away with 503s even though the server isn't
// really full. Here, the queue's length only ever counts requests whose
// handler is still waiting, so the size limit means what it says.
//
// Ownership: whoever removes an entry under the lock owns it. If the
// collector popped it first, the handler's remove fails and the sender will
// answer into the buffered reply channel; if the handler removed it first,
// the collector never sees it.
type queue struct {
	mu    sync.Mutex
	items list.List // of *pending
	limit int
	// notify wakes the collector when the queue goes from empty to not
	// empty. Buffered(1), so a push never blocks and a wakeup sent while the
	// collector is busy is not lost.
	notify chan struct{}
	popped int // requests taken by the collector so far; lets tests tell "taken" from "not queued yet"
}

func newQueue(limit int) *queue {
	return &queue{limit: limit, notify: make(chan struct{}, 1)}
}

// push adds p at the back. It returns false if the queue is full, or if p's
// context is already done: checked under the lock, so a request whose
// handler has already left can't be put back by a retry.
func (q *queue) push(p *pending) bool {
	q.mu.Lock()
	if q.items.Len() >= q.limit || p.ctx.Err() != nil {
		q.mu.Unlock()
		return false
	}
	p.elem = q.items.PushBack(p)
	q.mu.Unlock()

	select {
	case q.notify <- struct{}{}:
	default: // a wakeup is already pending
	}
	return true
}

// remove takes p out if it is still queued, and reports whether it was.
func (q *queue) remove(p *pending) bool {
	q.mu.Lock()
	defer q.mu.Unlock()
	if p.elem == nil {
		return false
	}
	q.items.Remove(p.elem)
	p.elem = nil
	return true
}

// pop takes up to n requests from the front, oldest first.
func (q *queue) pop(n int) []*pending {
	q.mu.Lock()
	defer q.mu.Unlock()
	var out []*pending
	for len(out) < n {
		e := q.items.Front()
		if e == nil {
			break
		}
		p := q.items.Remove(e).(*pending)
		p.elem = nil
		out = append(out, p)
	}
	q.popped += len(out)
	return out
}

func (q *queue) taken() int {
	q.mu.Lock()
	defer q.mu.Unlock()
	return q.popped
}

func (q *queue) len() int {
	q.mu.Lock()
	defer q.mu.Unlock()
	return q.items.Len()
}
