package nn

import (
	"sync"
	"sync/atomic"
)

// The goroutines that compute large layers in parallel are started once
// and shared by all networks: starting new goroutines for every layer of
// every update cost more time in waking and parking them than the
// computation saved, and allocated on every update. The workers wait for
// work on a channel; there are at most as many as the largest number of
// workers any update asked for, minus one, since the calling goroutine
// computes a part itself. Idle workers use no CPU.

// jobKind is the kernel a job runs.
type jobKind int

const (
	jobForward  jobKind = iota // forwardRows over outputs
	jobGradient                // gradientRows over outputs
	jobBack                    // backRows over samples
)

// job is the arguments of a kernel for one parallel call. It lives in the
// trainState of a network, so a parallel call allocates nothing.
type job struct {
	kind                               jobKind
	l                                  *Layer
	in, out, delta, prev, mask, gw, gb []float64
	b                                  int
	act                                Activation

	n, chunk int // the range [0, n) in chunks of this size
	p        *par
}

func (j *job) run(lo, hi int) {
	switch j.kind {
	case jobForward:
		forwardRows(j.l, j.in, j.out, j.b, lo, hi)
	case jobGradient:
		gradientRows(j.l, j.in, j.delta, j.gw, j.gb, j.b, lo, hi)
	case jobBack:
		backRows(j.l, j.act, j.in, j.delta, j.prev, j.mask, lo, hi)
	}
}

// par is the shared state of a parallel call: the next chunk to run and
// the helpers to wait for.
type par struct {
	next atomic.Int32
	wg   sync.WaitGroup
}

var workers struct {
	mu      sync.Mutex
	started atomic.Int32
	tasks   chan *job
}

// ensureWorkers starts workers until there are at least n.
func ensureWorkers(n int) {
	if int(workers.started.Load()) >= n {
		return
	}
	workers.mu.Lock()
	defer workers.mu.Unlock()
	if workers.tasks == nil {
		workers.tasks = make(chan *job, 256)
	}
	for int(workers.started.Load()) < n {
		workers.started.Add(1)
		go func() {
			for j := range workers.tasks {
				p := j.p
				j.claim()
				p.wg.Done()
			}
		}()
	}
}

// claim runs chunks of the job until none is left.
func (j *job) claim() {
	for {
		c := int(j.p.next.Add(1)) - 1
		lo := c * j.chunk
		if lo >= j.n {
			return
		}
		j.run(lo, min(lo+j.chunk, j.n))
	}
}

// runParallel runs j on contiguous chunks of [0, n) on up to w goroutines,
// the caller included. Each index is handled by exactly one chunk and in
// the same order of operations as without parallelism, so the results do
// not depend on the number of workers; the chunks are the same as those of
// the goroutines nn started for every call before v0.21. The caller takes
// chunks itself, so a busy machine slows the computation down but never
// leaves a chunk waiting for a worker that is not scheduled.
func runParallel(j *job, p *par, n, w int) {
	j.n, j.chunk, j.p = n, (n+w-1)/w, p
	p.next.Store(0)
	helpers := (n+j.chunk-1)/j.chunk - 1
	ensureWorkers(helpers)
	p.wg.Add(helpers)
	for range helpers {
		workers.tasks <- j
	}
	j.claim()
	p.wg.Wait()
}
