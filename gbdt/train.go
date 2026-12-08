package gbdt

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"runtime"
	"slices"
	"sort"
	"sync"

	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/nn"
)

// Fit trains a model on a classification or regression set.
func Fit(set *learn.Set, cfg Config) (*Model, error) {
	if set == nil || set.Len() < 2 {
		return nil, errors.New("gbdt: need at least two samples")
	}
	if err := set.Validate(0, 0); err != nil {
		return nil, fmt.Errorf("gbdt: %w", err)
	}
	cfg = cfg.withDefaults()
	if err := cfg.validate(); err != nil {
		return nil, err
	}
	d := set.InputSize()
	m := &Model{Task: set.Task, Inputs: d, Outputs: 1, Gain: make([]float64, d)}
	if len(set.Features) == d {
		m.Features = slices.Clone(set.Features)
	}
	switch set.Task {
	case nn.Regression:
	case nn.Classification:
		if len(set.Labels) < 2 {
			return nil, errors.New("gbdt: classification needs at least two classes")
		}
		m.Labels = slices.Clone(set.Labels)
		if len(m.Labels) > 2 {
			m.Outputs = len(m.Labels)
		}
	default:
		return nil, fmt.Errorf("gbdt: invalid task %v", set.Task)
	}
	if v := cfg.Validation; v != nil {
		if v.Task != set.Task || v.Len() == 0 || v.InputSize() != d {
			return nil, errors.New("gbdt: validation set must have the task and inputs of the training set")
		}
		if set.Task == nn.Classification && !slices.Equal(v.Labels, set.Labels) {
			return nil, errors.New("gbdt: validation set has other labels")
		}
	}
	workers := cfg.Workers
	if workers == 0 {
		workers = runtime.GOMAXPROCS(0)
	}
	t := newTrainer(set, cfg, m, workers)
	t.run()
	return m, nil
}

// binned holds the training data with every value replaced by the index of
// its value range, column by column.
type binned struct {
	n, d  int
	bins  []uint8 // d × n, column-major
	edges [][]float64
}

// binData cuts every feature into at most maxBins ranges at quantiles of
// its values. A value v falls into bin b if edges[b-1] < v <= edges[b].
func binData(samples []*learn.Sample, maxBins, workers int) *binned {
	n, d := len(samples), len(samples[0].Vector)
	b := &binned{n: n, d: d, bins: make([]uint8, n*d), edges: make([][]float64, d)}
	parallel(d, workers, n*d*8, func(lo, hi int) {
		col := make([]float64, n)
		for j := lo; j < hi; j++ {
			for i, s := range samples {
				col[i] = s.Vector[j]
			}
			sorted := slices.Clone(col)
			slices.Sort(sorted)
			distinct := slices.Compact(sorted)
			var edges []float64
			if len(distinct) <= maxBins {
				// one bin per value, cut in the middle between neighbors
				for k := 1; k < len(distinct); k++ {
					edges = append(edges, distinct[k-1]+(distinct[k]-distinct[k-1])/2)
				}
			} else {
				// cut at quantiles of all values (not of the distinct ones)
				all := slices.Clone(col)
				slices.Sort(all)
				for k := 1; k < maxBins; k++ {
					q := all[k*n/maxBins]
					if len(edges) == 0 || q > edges[len(edges)-1] {
						edges = append(edges, q)
					}
				}
				if len(edges) > 0 && edges[len(edges)-1] >= all[n-1] {
					edges = edges[:len(edges)-1] // the last bin must not be empty
				}
			}
			b.edges[j] = edges
			out := b.bins[j*n : (j+1)*n]
			for i, v := range col {
				out[i] = uint8(sort.SearchFloat64s(edges, v))
			}
		}
	})
	return b
}

// parallel splits [0, n) into chunks for up to workers goroutines if the
// work is large enough. Callers only parallelize independent iterations,
// so the result never depends on the chunks.
func parallel(n, workers, work int, fn func(lo, hi int)) {
	if workers <= 1 || n < 2 || work < 1<<15 {
		fn(0, n)
		return
	}
	chunks := min(workers, n)
	var wg sync.WaitGroup
	for c := range chunks {
		lo, hi := c*n/chunks, (c+1)*n/chunks
		wg.Add(1)
		go func() {
			defer wg.Done()
			fn(lo, hi)
		}()
	}
	wg.Wait()
}

// bucket sums the gradients and Hessians of the samples in one bin.
type bucket struct {
	g, h float64
	n    int
}

// trainer holds the state of one training run.
type trainer struct {
	cfg     Config
	m       *Model
	set     *learn.Set
	data    *binned
	workers int
	rng     *rand.Rand

	k       int         // outputs
	scores  [][]float64 // per output, per sample
	grad    [][]float64
	hess    [][]float64
	vscores [][]float64 // validation scores
	scratch []int32
	free    [][]bucket // reusable histograms

	// the tree being built
	tree     *Tree
	binSplit []uint8
	cols     []int
}

func newTrainer(set *learn.Set, cfg Config, m *Model, workers int) *trainer {
	t := &trainer{cfg: cfg, m: m, set: set, workers: workers, k: m.Outputs}
	t.rng = rand.New(rand.NewPCG(cfg.Seed, cfg.Seed^0x9bd7))
	t.data = binData(set.Samples, cfg.Bins, workers)
	n := set.Len()
	t.scratch = make([]int32, n)
	t.m.Base = t.base()
	alloc := func(rows int, fill bool) [][]float64 {
		out := make([][]float64, t.k)
		for o := range out {
			out[o] = make([]float64, rows)
			if fill {
				for i := range out[o] {
					out[o][i] = t.m.Base[o]
				}
			}
		}
		return out
	}
	t.scores, t.grad, t.hess = alloc(n, true), alloc(n, false), alloc(n, false)
	if cfg.Validation != nil {
		t.vscores = alloc(cfg.Validation.Len(), true)
	}
	return t
}

// base returns the best constant score: the mean for regression, the log
// odds or log priors of the classes for classification.
func (t *trainer) base() []float64 {
	n := float64(t.set.Len())
	if t.set.Task == nn.Regression {
		var sum float64
		for _, s := range t.set.Samples {
			sum += s.Value
		}
		return []float64{sum / n}
	}
	counts := make([]float64, len(t.m.Labels))
	for _, s := range t.set.Samples {
		counts[s.Class]++
	}
	clamp := func(p float64) float64 { return min(max(p, 1e-6), 1-1e-6) }
	if t.k == 1 {
		p := clamp(counts[1] / n)
		return []float64{math.Log(p / (1 - p))}
	}
	base := make([]float64, t.k)
	for c := range base {
		base[c] = math.Log(clamp(counts[c] / n))
	}
	return base
}

// gradients computes the first and second derivatives of the loss with
// respect to the scores: squared error for regression, cross-entropy with
// the logistic or softmax link for classification.
func (t *trainer) gradients() {
	samples := t.set.Samples
	parallel(len(samples), t.workers, len(samples)*t.k*8, func(lo, hi int) {
		p := make([]float64, t.k)
		for i := lo; i < hi; i++ {
			s := samples[i]
			switch {
			case t.set.Task == nn.Regression:
				t.grad[0][i], t.hess[0][i] = t.scores[0][i]-s.Value, 1
			case t.k == 1:
				q := sigmoid(t.scores[0][i])
				y := 0.0
				if s.Class == 1 {
					y = 1
				}
				t.grad[0][i], t.hess[0][i] = q-y, max(q*(1-q), 1e-16)
			default:
				for c := range p {
					p[c] = t.scores[c][i]
				}
				softmax(p)
				for c, q := range p {
					y := 0.0
					if s.Class == c {
						y = 1
					}
					t.grad[c][i], t.hess[c][i] = q-y, max(q*(1-q), 1e-16)
				}
			}
		}
	})
}

// loss returns the mean loss of scores for a set.
func loss(task nn.Task, k int, set *learn.Set, scores [][]float64) float64 {
	var sum float64
	p := make([]float64, k)
	for i, s := range set.Samples {
		switch {
		case task == nn.Regression:
			d := scores[0][i] - s.Value
			sum += d * d
		case k == 1:
			q := sigmoid(scores[0][i])
			if s.Class == 1 {
				sum -= math.Log(max(q, 1e-15))
			} else {
				sum -= math.Log(max(1-q, 1e-15))
			}
		default:
			for c := range p {
				p[c] = scores[c][i]
			}
			softmax(p)
			sum -= math.Log(max(p[s.Class], 1e-15))
		}
	}
	return sum / float64(set.Len())
}

func (t *trainer) run() {
	n, d := t.set.Len(), t.data.d
	best, bestRound := math.Inf(1), 0
	all := make([]int32, n)
	for i := range all {
		all[i] = int32(i)
	}
	for round := 1; round <= t.cfg.Trees; round++ {
		t.gradients()
		rows := all
		if t.cfg.Subsample < 1 {
			rows = t.sampleRows(n)
		}
		t.cols = t.sampleCols(d)
		for o := range t.k {
			idx := t.scratchCopy(rows)
			tree := t.grow(idx, t.grad[o], t.hess[o])
			t.m.Trees = append(t.m.Trees, *tree)
			t.apply(tree, t.scores[o])
			if t.vscores != nil {
				for i, s := range t.cfg.Validation.Samples {
					t.vscores[o][i] += tree.leaf(s.Vector)
				}
			}
		}
		if t.vscores == nil {
			continue
		}
		l := loss(t.set.Task, t.k, t.cfg.Validation, t.vscores)
		if l < best {
			best, bestRound = l, round
		} else if round-bestRound >= t.cfg.EarlyStopping {
			break
		}
	}
	t.m.Rounds = len(t.m.Trees) / t.k
	if t.vscores != nil {
		t.m.Rounds, t.m.BestLoss = bestRound, best
		t.m.Trees = t.m.Trees[:bestRound*t.k]
		// the gain counts only the kept trees
		clear(t.m.Gain)
		for i := range t.m.Trees {
			t.addGain(&t.m.Trees[i])
		}
	}
}

// sampleRows draws Subsample·n rows without replacement, in index order.
func (t *trainer) sampleRows(n int) []int32 {
	k := max(1, int(math.Round(t.cfg.Subsample*float64(n))))
	perm := t.rng.Perm(n)[:k]
	rows := make([]int32, k)
	for i, p := range perm {
		rows[i] = int32(p)
	}
	slices.Sort(rows)
	return rows
}

// sampleCols draws ColSample·d features, in index order.
func (t *trainer) sampleCols(d int) []int {
	if t.cfg.ColSample >= 1 {
		cols := make([]int, d)
		for j := range cols {
			cols[j] = j
		}
		return cols
	}
	k := max(1, int(math.Round(t.cfg.ColSample*float64(d))))
	cols := t.rng.Perm(d)[:k]
	slices.Sort(cols)
	return cols
}

func (t *trainer) scratchCopy(rows []int32) []int32 {
	idx := make([]int32, len(rows))
	copy(idx, rows)
	return idx
}

// hist returns a histogram buffer for all features.
func (t *trainer) hist() []bucket {
	if n := len(t.free); n > 0 {
		h := t.free[n-1]
		t.free = t.free[:n-1]
		return h
	}
	return make([]bucket, t.data.d*256)
}

func (t *trainer) release(h []bucket) { t.free = append(t.free, h) }

// buildHist sums the gradients of the samples idx per feature and bin.
func (t *trainer) buildHist(h []bucket, idx []int32, g, hs []float64) {
	n := t.data.n
	parallel(len(t.cols), t.workers, len(idx)*len(t.cols), func(lo, hi int) {
		for _, j := range t.cols[lo:hi] {
			hj := h[j*256 : j*256+256]
			clear(hj[:len(t.data.edges[j])+1])
			col := t.data.bins[j*n : (j+1)*n]
			for _, i := range idx {
				b := &hj[col[i]]
				b.g += g[i]
				b.h += hs[i]
				b.n++
			}
		}
	})
}

// subtract sets dst = parent - child for the sampled features.
func (t *trainer) subtract(dst, parent, child []bucket) {
	for _, j := range t.cols {
		for b := range len(t.data.edges[j]) + 1 {
			p, c := parent[j*256+b], child[j*256+b]
			dst[j*256+b] = bucket{p.g - c.g, p.h - c.h, p.n - c.n}
		}
	}
}

type split struct {
	gain    float64
	feature int
	bin     int
}

// best finds the split with the largest gain, or gain 0 if there is none.
func (t *trainer) best(h []bucket, G, H float64, n int) split {
	lambda := t.cfg.L2
	score := func(g, h float64) float64 { return g * g / (h + lambda) }
	parent := score(G, H)
	var s split
	for _, j := range t.cols {
		var gl, hl float64
		nl := 0
		bins := len(t.data.edges[j]) + 1
		for b := range bins - 1 {
			x := h[j*256+b]
			gl, hl, nl = gl+x.g, hl+x.h, nl+x.n
			if nl < t.cfg.MinLeaf || hl < t.cfg.MinHessian {
				continue
			}
			nr, hr := n-nl, H-hl
			if nr < t.cfg.MinLeaf {
				break
			}
			if hr < t.cfg.MinHessian {
				continue
			}
			gain := score(gl, hl) + score(G-gl, hr) - parent
			if gain > s.gain && gain > t.cfg.MinGain {
				s = split{gain, j, b}
			}
		}
	}
	return s
}

// grow builds one tree on the samples idx.
func (t *trainer) grow(idx []int32, g, hs []float64) *Tree {
	t.tree = &Tree{}
	t.binSplit = t.binSplit[:0]
	h := t.hist()
	t.buildHist(h, idx, g, hs)
	var G, H float64
	for _, i := range idx {
		G += g[i]
		H += hs[i]
	}
	t.node(idx, g, hs, h, G, H, 0)
	return t.tree
}

// node adds a node for the samples idx with histogram h and returns its
// index. It takes ownership of h and releases it.
func (t *trainer) node(idx []int32, g, hs []float64, h []bucket, G, H float64, depth int) int32 {
	tr := t.tree
	id := int32(len(tr.Feature))
	tr.Feature = append(tr.Feature, -1)
	tr.Threshold = append(tr.Threshold, 0)
	tr.Left = append(tr.Left, 0)
	tr.Right = append(tr.Right, 0)
	tr.Value = append(tr.Value, -G/(H+t.cfg.L2)*t.cfg.LearningRate)
	tr.Gain = append(tr.Gain, 0)
	t.binSplit = append(t.binSplit, 0)
	n := len(idx)
	if depth >= t.cfg.MaxDepth || n < 2*t.cfg.MinLeaf {
		t.release(h)
		return id
	}
	s := t.best(h, G, H, n)
	if s.gain <= 0 {
		t.release(h)
		return id
	}
	// stable partition: left samples first, both in index order
	col := t.data.bins[s.feature*t.data.n : (s.feature+1)*t.data.n]
	right := t.scratch[:0]
	nl := 0
	var gl, hl float64
	for _, i := range idx {
		if int(col[i]) <= s.bin {
			idx[nl] = i
			nl++
			gl += g[i]
			hl += hs[i]
		} else {
			right = append(right, i)
		}
	}
	copy(idx[nl:], right)
	left, rightIdx := idx[:nl], idx[nl:]

	tr.Feature[id] = int32(s.feature)
	tr.Threshold[id] = t.data.edges[s.feature][s.bin]
	tr.Value[id] = 0
	tr.Gain[id] = s.gain
	t.binSplit[id] = uint8(s.bin)
	t.m.Gain[s.feature] += s.gain

	// histogram of the smaller child, the larger one by subtraction
	small, large := t.hist(), t.hist()
	if len(left) <= len(rightIdx) {
		t.buildHist(small, left, g, hs)
		t.subtract(large, h, small)
		t.release(h)
		tr.Left[id] = t.node(left, g, hs, small, gl, hl, depth+1)
		tr.Right[id] = t.node(rightIdx, g, hs, large, G-gl, H-hl, depth+1)
	} else {
		t.buildHist(small, rightIdx, g, hs)
		t.subtract(large, h, small)
		t.release(h)
		tr.Left[id] = t.node(left, g, hs, large, gl, hl, depth+1)
		tr.Right[id] = t.node(rightIdx, g, hs, small, G-gl, H-hl, depth+1)
	}
	return id
}

// apply adds the tree's leaf values to the training scores, using the bins.
func (t *trainer) apply(tree *Tree, scores []float64) {
	n := t.data.n
	bins, split := t.data.bins, t.binSplit
	parallel(n, t.workers, n*8, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			v := int32(0)
			for tree.Feature[v] >= 0 {
				if bins[int(tree.Feature[v])*n+i] <= split[v] {
					v = tree.Left[v]
				} else {
					v = tree.Right[v]
				}
			}
			scores[i] += tree.Value[v]
		}
	})
}

// addGain adds the split gains of a tree to the model's feature gain.
func (t *trainer) addGain(tree *Tree) {
	for i, f := range tree.Feature {
		if f >= 0 {
			t.m.Gain[f] += tree.Gain[i]
		}
	}
}
