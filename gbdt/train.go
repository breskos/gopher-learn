package gbdt

import (
	"cmp"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"runtime"
	"slices"
	"sync"
	"sync/atomic"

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
		m.Loss, m.Alpha = cfg.Loss, cfg.Alpha
	case nn.Classification:
		if cfg.Loss != SquaredError {
			return nil, errors.New("gbdt: Loss Quantile needs a regression set")
		}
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
	if slices.ContainsFunc(cfg.Monotone, func(v int) bool { return v != 0 }) {
		switch {
		case len(cfg.Monotone) != d:
			return nil, fmt.Errorf("gbdt: Monotone has %d values for %d inputs", len(cfg.Monotone), d)
		case m.Outputs > 1:
			return nil, errors.New("gbdt: Monotone needs regression or two classes")
		}
		m.Monotone = slices.Clone(cfg.Monotone)
	}
	if len(cfg.Categorical) > 0 {
		seen := make([]bool, d)
		for _, j := range cfg.Categorical {
			switch {
			case j < 0 || j >= d || seen[j]:
				return nil, fmt.Errorf("gbdt: Categorical holds %d for %d inputs, or twice", j, d)
			case m.Monotone != nil && m.Monotone[j] != 0:
				return nil, fmt.Errorf("gbdt: feature %d is categorical and monotone", j)
			}
			seen[j] = true
		}
		if err := checkCategories(set.Samples, cfg.Categorical); err != nil {
			return nil, err
		}
		m.Categorical = slices.Sorted(slices.Values(cfg.Categorical))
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
	m.compile()
	return m, nil
}

// binned holds the training data with every value replaced by the index of
// its value range, column by column: one byte per value.
type binned struct {
	n, d  int
	bins  []uint8 // d × n, column-major
	edges [][]float64
	// missing marks the features with NaN; their missing values fall into
	// the bin after the value bins, valueBins(j)
	missing []bool
	// cats is the number of categories of a categorical feature, whose
	// codes are its bins, and 0 for a numeric feature
	cats []int
}

// valueBins is the number of bins of feature j without the missing bin;
// the missing bin, if any, has this index.
func (b *binned) valueBins(j int) int {
	if b.cats[j] > 0 {
		return b.cats[j]
	}
	return len(b.edges[j]) + 1
}

// width is the number of bins of feature j, the missing bin included.
func (b *binned) width(j int) int {
	w := b.valueBins(j)
	if b.missing[j] {
		w++
	}
	return w
}

// maxCategories is the number of categories a categorical feature may have:
// codes 0 to 254, one bin left for missing values.
const maxCategories = 255

// checkCategories returns an error unless every value of the categorical
// features is a code 0 to 254 or NaN.
func checkCategories(samples []*learn.Sample, categorical []int) error {
	for _, j := range categorical {
		for i, s := range samples {
			v := s.Vector[j]
			if !math.IsNaN(v) && (v < 0 || v >= maxCategories || v != math.Trunc(v)) {
				return fmt.Errorf("gbdt: sample %d: categorical feature %d is %v, want a code 0 to %d or NaN", i, j, v, maxCategories-1)
			}
		}
	}
	return nil
}

// binSample is the number of values the edges of a feature are computed
// from; larger data is sampled evenly.
const binSample = 50_000

// binData cuts every feature into at most maxBins ranges at quantiles of
// its values. A value v falls into bin b if edges[b-1] < v <= edges[b].
func binData(samples []*learn.Sample, maxBins, workers int, categorical []int) *binned {
	n, d := len(samples), len(samples[0].Vector)
	b := &binned{n: n, d: d, bins: make([]uint8, n*d), edges: make([][]float64, d), missing: make([]bool, d), cats: make([]int, d)}
	for _, j := range categorical {
		// codes as bins: the number of categories is the largest code + 1
		b.cats[j] = 1
		for _, s := range samples {
			if v := s.Vector[j]; !math.IsNaN(v) {
				b.cats[j] = max(b.cats[j], int(v)+1)
			}
		}
	}
	stride := max(1, (n+binSample-1)/binSample)
	buffers := sync.Pool{New: func() any { s := make([]float64, 0, (n+stride-1)/stride); return &s }}
	parallelEach(d, workers, n*d*8, func(j int) {
		buf := buffers.Get().(*[]float64)
		defer buffers.Put(buf)
		sorted := *buf
		{
			for _, s := range samples {
				if math.IsNaN(s.Vector[j]) {
					b.missing[j] = true
					break
				}
			}
			if b.cats[j] > 0 {
				out := b.bins[j*n : (j+1)*n]
				for i, s := range samples {
					if v := s.Vector[j]; math.IsNaN(v) {
						out[i] = uint8(b.cats[j])
					} else {
						out[i] = uint8(v)
					}
				}
				return
			}
			for i := 0; i < n; i += stride {
				if v := samples[i].Vector[j]; !math.IsNaN(v) {
					sorted = append(sorted, v)
				}
			}
			maxBins := maxBins
			if b.missing[j] {
				maxBins = min(maxBins, 255) // one bin for the missing values
			}
			slices.Sort(sorted)
			m := len(sorted)
			if m == 0 {
				// all sampled values missing: one value bin, no edges
				out := b.bins[j*n : (j+1)*n]
				for i, s := range samples {
					out[i] = 0
					if math.IsNaN(s.Vector[j]) {
						out[i] = 1
					}
				}
				return
			}
			var edges []float64
			// cut at quantiles of all values (not only of the distinct ones)
			for k := 1; k < maxBins; k++ {
				q := sorted[k*m/maxBins]
				if len(edges) == 0 || q > edges[len(edges)-1] {
					edges = append(edges, q)
				}
			}
			if len(edges) > 0 && edges[len(edges)-1] >= sorted[m-1] {
				edges = edges[:len(edges)-1] // the last bin must not be empty
			}
			if distinct := slices.Compact(sorted); len(distinct) <= maxBins {
				// few values: one bin per value, cut in the middle between neighbors
				edges = edges[:0]
				for k := 1; k < len(distinct); k++ {
					edges = append(edges, distinct[k-1]+(distinct[k]-distinct[k-1])/2)
				}
			}
			b.edges[j] = slices.Clip(edges)
			out := b.bins[j*n : (j+1)*n]
			miss := uint8(len(edges) + 1)
			for i, s := range samples {
				if v := s.Vector[j]; math.IsNaN(v) {
					out[i] = miss
				} else {
					out[i] = uint8(lowerBound(edges, v))
				}
			}
		}
	})
	return b
}

// parallelWork is the amount of work (roughly: values touched) below which
// a step runs on one goroutine; starting goroutines costs more than it
// saves for small nodes.
const parallelWork = 1 << 17

// parallel splits [0, n) into chunks for up to workers goroutines if the
// work is large enough. Callers only parallelize independent iterations,
// so the result never depends on the chunks.
func parallel(n, workers, work int, fn func(lo, hi int)) {
	if workers <= 1 || n < 2 || work < parallelWork {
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

// parallelEach calls fn for every i in [0, n). With enough work, up to
// workers goroutines take the next i from a shared counter, so fast and
// slow cores stay busy until the end. The iterations must be independent.
func parallelEach(n, workers, work int, fn func(i int)) {
	if workers <= 1 || n < 2 || work < parallelWork {
		for i := range n {
			fn(i)
		}
		return
	}
	var next atomic.Int64
	var wg sync.WaitGroup
	for range min(workers, n) {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				i := int(next.Add(1)) - 1
				if i >= n {
					return
				}
				fn(i)
			}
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
	weights []float64 // the sample weights, nil if all are 1
	data    *binned
	workers int
	rng     *rand.Rand

	k      int         // outputs
	scores [][]float64 // per output, per sample
	// gh holds the gradient and Hessian of every sample, interleaved, per
	// output. float32 halves the memory traffic; the sums are float64.
	gh      [][]float32
	vscores [][]float64 // validation scores
	idx     []int32     // the samples of the tree, partitioned by node
	scratch []int32
	ordered []float32 // the gradients of a node's samples, in node order
	lefts   []int     // per partition chunk
	off     []int     // start of every feature's bins in a histogram
	free    [][]bucket

	// the tree being built
	tree      *Tree
	g         []float32 // gradients of the current output
	cur       []float64 // scores of the current output
	direct    bool      // leaves update cur for their samples
	cols      []int
	splitMask []mask // per node: the bins that go left
}

func newTrainer(set *learn.Set, cfg Config, m *Model, workers int) *trainer {
	t := &trainer{cfg: cfg, m: m, set: set, workers: workers, k: m.Outputs}
	for i, s := range set.Samples {
		if s.W() != 1 && t.weights == nil {
			t.weights = make([]float64, set.Len())
			for j := range i {
				t.weights[j] = 1
			}
		}
		if t.weights != nil {
			t.weights[i] = s.W()
		}
	}
	t.rng = rand.New(rand.NewPCG(cfg.Seed, cfg.Seed^0x9bd7))
	t.data = binData(set.Samples, cfg.Bins, workers, cfg.Categorical)
	// histograms hold only the bins a feature has
	t.off = make([]int, t.data.d+1)
	for j := range t.data.edges {
		t.off[j+1] = t.off[j] + t.data.width(j)
	}
	n := set.Len()
	t.idx, t.scratch, t.ordered = make([]int32, n), make([]int32, n), make([]float32, 2*n)
	t.m.Base = t.base()
	scores := func(rows int) [][]float64 {
		out := make([][]float64, t.k)
		for o := range out {
			out[o] = make([]float64, rows)
			for i := range out[o] {
				out[o][i] = t.m.Base[o]
			}
		}
		return out
	}
	t.scores = scores(n)
	t.gh = make([][]float32, t.k)
	for o := range t.gh {
		t.gh[o] = make([]float32, 2*n)
	}
	if cfg.Validation != nil {
		t.vscores = scores(cfg.Validation.Len())
	}
	return t
}

// base returns the best constant score: the mean for regression, the log
// odds or log priors of the classes for classification.
func (t *trainer) base() []float64 {
	var n float64
	for _, s := range t.set.Samples {
		n += s.W()
	}
	if t.set.Task == nn.Regression {
		if t.cfg.Loss == Quantile {
			idx := make([]int32, t.set.Len())
			for i := range idx {
				idx[i] = int32(i)
			}
			return []float64{t.quantile(idx, nil)}
		}
		var sum float64
		for _, s := range t.set.Samples {
			sum += s.W() * s.Value
		}
		return []float64{sum / n}
	}
	counts := make([]float64, len(t.m.Labels))
	for _, s := range t.set.Samples {
		counts[s.Class] += s.W()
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

// quantile returns the weighted quantile Alpha of the residuals of the
// samples idx: target minus score, or the target itself if scores is nil.
func (t *trainer) quantile(idx []int32, scores []float64) float64 {
	type rw struct{ r, w float64 }
	rs := make([]rw, len(idx))
	var total float64
	for k, i := range idx {
		s := t.set.Samples[i]
		r := s.Value
		if scores != nil {
			r -= scores[i]
		}
		rs[k] = rw{r, s.W()}
		total += rs[k].w
	}
	slices.SortFunc(rs, func(a, b rw) int {
		switch {
		case a.r < b.r:
			return -1
		case a.r > b.r:
			return 1
		}
		return 0
	})
	// the smallest residual with at least Alpha of the weight at or below it
	target, cum := t.cfg.Alpha*total, 0.0
	for _, x := range rs {
		cum += x.w
		if cum >= target {
			return x.r
		}
	}
	return rs[len(rs)-1].r
}

// cover returns the weight of the samples idx.
func (t *trainer) cover(idx []int32) float64 {
	if t.weights == nil {
		return float64(len(idx))
	}
	var c float64
	for _, i := range idx {
		c += t.weights[i]
	}
	return c
}

// gradients computes the first and second derivatives of the loss with
// respect to the scores: squared error or the pinball loss for regression
// (whose second derivative is taken as 1, the leaves get the quantile of
// their residuals), cross-entropy with the logistic or softmax link for
// classification, all multiplied by the weight of the sample.
func (t *trainer) gradients() {
	samples := t.set.Samples
	parallel(len(samples), t.workers, len(samples)*t.k*8, func(lo, hi int) {
		p := make([]float64, t.k)
		for i := lo; i < hi; i++ {
			s := samples[i]
			w := s.W()
			switch {
			case t.set.Task == nn.Regression && t.cfg.Loss == Quantile:
				g := 1 - t.cfg.Alpha
				if s.Value > t.scores[0][i] {
					g = -t.cfg.Alpha
				}
				t.gh[0][2*i], t.gh[0][2*i+1] = float32(w*g), float32(w)
			case t.set.Task == nn.Regression:
				t.gh[0][2*i], t.gh[0][2*i+1] = float32(w*(t.scores[0][i]-s.Value)), float32(w)
			case t.k == 1:
				q := sigmoid(t.scores[0][i])
				y := 0.0
				if s.Class == 1 {
					y = 1
				}
				t.gh[0][2*i], t.gh[0][2*i+1] = float32(w*(q-y)), float32(w*max(q*(1-q), 1e-16))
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
					t.gh[c][2*i], t.gh[c][2*i+1] = float32(w*(q-y)), float32(w*max(q*(1-q), 1e-16))
				}
			}
		}
	})
}

// loss returns the mean loss of scores for a set, weighted by the weights
// of the samples.
func loss(task nn.Task, k int, cfg Config, set *learn.Set, scores [][]float64) float64 {
	var sum, total float64
	p := make([]float64, k)
	for i, s := range set.Samples {
		var l float64
		switch {
		case task == nn.Regression && cfg.Loss == Quantile:
			if d := s.Value - scores[0][i]; d > 0 {
				l = cfg.Alpha * d
			} else {
				l = (cfg.Alpha - 1) * d
			}
		case task == nn.Regression:
			d := scores[0][i] - s.Value
			l = d * d
		case k == 1:
			q := sigmoid(scores[0][i])
			if s.Class == 1 {
				l = -math.Log(max(q, 1e-15))
			} else {
				l = -math.Log(max(1-q, 1e-15))
			}
		default:
			for c := range p {
				p[c] = scores[c][i]
			}
			softmax(p)
			l = -math.Log(max(p[s.Class], 1e-15))
		}
		w := s.W()
		sum += w * l
		total += w
	}
	return sum / total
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
			idx := t.idx[:len(rows)]
			copy(idx, rows)
			t.g, t.cur, t.direct = t.gh[o], t.scores[o], len(rows) == n
			tree := t.grow(idx)
			if !t.direct {
				t.apply(tree, t.scores[o])
			}
			t.m.Trees = append(t.m.Trees, *tree)
			if t.vscores != nil {
				for i, s := range t.cfg.Validation.Samples {
					t.vscores[o][i] += tree.leaf(s.Vector)
				}
			}
		}
		if t.vscores == nil {
			continue
		}
		l := loss(t.set.Task, t.k, t.cfg, t.cfg.Validation, t.vscores)
		if l < best {
			best, bestRound = l, round
		} else if round-bestRound >= t.cfg.EarlyStopping {
			break
		}
	}
	t.m.Rounds = len(t.m.Trees) / t.k
	if t.vscores != nil {
		t.m.Rounds, t.m.BestLoss = bestRound, best
		t.m.Trees = slices.Clip(t.m.Trees[:bestRound*t.k])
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
		if len(t.cols) == d {
			return t.cols
		}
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

// hist returns a histogram buffer for all features.
func (t *trainer) hist() []bucket {
	if n := len(t.free); n > 0 {
		h := t.free[n-1]
		t.free = t.free[:n-1]
		return h
	}
	return make([]bucket, t.off[len(t.off)-1])
}

func (t *trainer) release(h []bucket) {
	if h != nil {
		t.free = append(t.free, h)
	}
}

// buildHist sums the gradients of the samples idx per feature and bin. The
// gradients are first gathered in node order, so the loop over every
// feature reads them sequentially.
func (t *trainer) buildHist(idx []int32) []bucket {
	h := t.hist()
	ord := t.ordered[:2*len(idx)]
	parallel(len(idx), t.workers, len(idx)*4, func(lo, hi int) {
		for k := lo; k < hi; k++ {
			i := idx[k]
			ord[2*k], ord[2*k+1] = t.g[2*i], t.g[2*i+1]
		}
	})
	n := t.data.n
	parallelEach(len(t.cols), t.workers, len(idx)*len(t.cols), func(c int) {
		{
			j := t.cols[c]
			hj := h[t.off[j]:t.off[j+1]]
			clear(hj)
			col := t.data.bins[j*n : (j+1)*n]
			ord := ord[:2*len(idx)]
			for k, i := range idx {
				b := &hj[col[i]]
				gh := ord[2*k : 2*k+2 : 2*k+2]
				b.g += float64(gh[0])
				b.h += float64(gh[1])
				b.n++
			}
		}
	})
	return h
}

// subtract returns parent - child for the sampled features.
func (t *trainer) subtract(parent, child []bucket) []bucket {
	dst := t.hist()
	for _, j := range t.cols {
		for b := range t.data.width(j) {
			p, c := parent[t.off[j]+b], child[t.off[j]+b]
			dst[t.off[j]+b] = bucket{p.g - c.g, p.h - c.h, p.n - c.n}
		}
	}
	return dst
}

type split struct {
	gain    float64
	feature int
	bin     int
	// gl and hl are the gradient and Hessian sums of the left side
	gl, hl float64
	// wl and wr are the leaf values of both sides within the bounds of
	// the node (with monotone constraints)
	wl, wr float64
	// missLeft sends the missing values left; nl is the number of samples
	// on the left, missing ones included
	missLeft bool
	nl       int
	// cats is the set of categories (bins) that go left, for a split on a
	// categorical feature
	cats        mask
	categorical bool
}

// mask is a set of bins.
type mask [4]uint64

func (m *mask) add(b int)         { m[b>>6] |= 1 << (b & 63) }
func (m *mask) has(b uint8) bool  { return m[b>>6]>>(b&63)&1 != 0 }
func (m *mask) hasInt(b int) bool { return m[b>>6]>>(b&63)&1 != 0 }

// catSmooth smooths the ratio of gradient to Hessian by which categories
// are ordered, and catL2 is the extra L2 of categorical splits; both keep
// rare categories from deciding splits, as in LightGBM.
const (
	catSmooth = 10
	catL2     = 10
	// maxOneHot is the number of categories up to which every category is
	// tried alone against the rest instead of in order.
	maxOneHot = 4
	// maxCatSide is the largest number of categories that go left.
	maxCatSide = 32
)

// categories calls try for the splits of a categorical feature j: with few
// categories every one against the rest, otherwise the categories sorted
// by their ratio of gradient to Hessian and every prefix of them against
// the rest; each with the missing values on both sides, as candidates does.
func (t *trainer) categories(h []bucket, j, n int, try func(l side, cats mask, missLeft bool)) {
	bins := t.data.valueBins(j)
	var miss bucket
	if t.data.missing[j] {
		miss = h[t.off[j]+bins]
	}
	var present [maxCategories]int
	k := 0
	for c := range bins {
		// as in LightGBM: categories with fewer samples than catSmooth are
		// not ordered; they stay on the right with the unseen ones
		if h[t.off[j]+c].n >= catSmooth {
			present[k] = c
			k++
		}
	}
	if k < 2 {
		return
	}
	order := present[:k]
	both := func(l side, cats mask) {
		if miss.n == 0 {
			try(l, cats, t.data.missing[j] && 2*l.n >= n)
			return
		}
		try(l, cats, false)
		try(side{l.g + miss.g, l.h + miss.h, l.n + miss.n}, cats, true)
	}
	if k <= maxOneHot {
		for _, c := range order {
			x := h[t.off[j]+c]
			var cats mask
			cats.add(c)
			both(side(x), cats)
		}
		return
	}
	ratio := func(c int) float64 { x := h[t.off[j]+c]; return x.g / (x.h + catSmooth) }
	slices.SortStableFunc(order, func(a, b int) int { return cmp.Compare(ratio(a), ratio(b)) })
	// prefixes from both ends, at most maxCatSide categories on the left
	for _, dir := range [2]int{1, -1} {
		var l side
		var cats mask
		for i := range min(k-1, maxCatSide) {
			c := order[i]
			if dir < 0 {
				c = order[k-1-i]
			}
			x := h[t.off[j]+c]
			l.g, l.h, l.n = l.g+x.g, l.h+x.h, l.n+x.n
			cats.add(c)
			both(l, cats)
		}
	}
}

// side holds the sums of one side of a candidate split.
type side struct {
	g, h float64
	n    int
}

// candidates calls try for every split of feature j in histogram h: the
// sums of the left side with the missing values on the right, and, if the
// node has missing values in j, also with them on the left. A node without
// missing values in a feature that has them elsewhere sends them to the side
// with more samples.
func (t *trainer) candidates(h []bucket, j, n int, try func(bin int, l side, missLeft bool)) {
	bins := t.data.valueBins(j)
	var miss bucket
	if t.data.missing[j] {
		miss = h[t.off[j]+bins]
	}
	var l side
	for b := range bins - 1 {
		x := h[t.off[j]+b]
		l.g, l.h, l.n = l.g+x.g, l.h+x.h, l.n+x.n
		if miss.n == 0 {
			// with missing values elsewhere but not here, they go where
			// most samples go; without any, right, as in older models
			try(b, l, t.data.missing[j] && 2*l.n >= n)
			continue
		}
		try(b, l, false)
		try(b, side{l.g + miss.g, l.h + miss.h, l.n + miss.n}, true)
	}
}

// bounds are the lowest and highest leaf value a node may have, before
// the learning rate; monotone constraints narrow them.
type bounds struct{ lo, hi float64 }

var free = bounds{math.Inf(-1), math.Inf(1)}

func (b bounds) clip(w float64) float64 { return math.Max(b.lo, math.Min(b.hi, w)) }

// bestMonotone finds the best split whose leaf values respect the bounds
// of the node and the monotone constraints. The gain is that of the
// clipped values: the reduction of G·w + (H+λ)·w²/2.
func (t *trainer) bestMonotone(h []bucket, G, H float64, n int, b bounds) split {
	lambda := t.cfg.L2
	score := func(g, h, w float64) float64 { return -(2*g*w + (h+lambda)*w*w) }
	weight := func(g, h float64) float64 { return b.clip(-g / (h + lambda)) }
	parent := score(G, H, weight(G, H))
	var s split
	for _, j := range t.cols {
		if t.data.cats[j] > 0 {
			// not constrained itself, but within the bounds of the node
			t.categories(h, j, n, func(l side, cats mask, missLeft bool) {
				hr := H - l.h
				if l.n < t.cfg.MinLeaf || n-l.n < t.cfg.MinLeaf || l.h < t.cfg.MinHessian || hr < t.cfg.MinHessian {
					return
				}
				wl, wr := b.clip(-l.g/(l.h+lambda)), b.clip(-(G-l.g)/(hr+lambda))
				gain := score(l.g, l.h, wl) + score(G-l.g, hr, wr) - parent
				if gain > s.gain && gain > t.cfg.MinGain {
					s = split{gain: gain, feature: j, gl: l.g, hl: l.h, wl: wl, wr: wr, missLeft: missLeft, nl: l.n, cats: cats, categorical: true}
				}
			})
			continue
		}
		c := t.m.Monotone[j]
		t.candidates(h, j, n, func(bin int, l side, missLeft bool) {
			hr := H - l.h
			if l.n < t.cfg.MinLeaf || n-l.n < t.cfg.MinLeaf || l.h < t.cfg.MinHessian || hr < t.cfg.MinHessian {
				return
			}
			wl, wr := weight(l.g, l.h), weight(G-l.g, hr)
			if c > 0 && wl > wr || c < 0 && wl < wr {
				return
			}
			gain := score(l.g, l.h, wl) + score(G-l.g, hr, wr) - parent
			if gain > s.gain && gain > t.cfg.MinGain {
				s = split{gain: gain, feature: j, bin: bin, gl: l.g, hl: l.h, wl: wl, wr: wr, missLeft: missLeft, nl: l.n}
			}
		})
	}
	return s
}

// best finds the split with the largest gain, or gain 0 if there is none.
func (t *trainer) best(h []bucket, G, H float64, n int) split {
	lambda := t.cfg.L2
	score := func(g, h float64) float64 { return g * g / (h + lambda) }
	parent := score(G, H)
	var s split
	for _, j := range t.cols {
		if t.data.cats[j] > 0 {
			lc := lambda + catL2
			sc := func(g, h float64) float64 { return g * g / (h + lc) }
			pc := sc(G, H)
			t.categories(h, j, n, func(l side, cats mask, missLeft bool) {
				hr := H - l.h
				if l.n < t.cfg.MinLeaf || n-l.n < t.cfg.MinLeaf || l.h < t.cfg.MinHessian || hr < t.cfg.MinHessian {
					return
				}
				gain := sc(l.g, l.h) + sc(G-l.g, hr) - pc
				if gain > s.gain && gain > t.cfg.MinGain {
					s = split{gain: gain, feature: j, gl: l.g, hl: l.h, missLeft: missLeft, nl: l.n, cats: cats, categorical: true}
				}
			})
			continue
		}
		if t.data.missing[j] {
			t.candidates(h, j, n, func(bin int, l side, missLeft bool) {
				hr := H - l.h
				if l.n < t.cfg.MinLeaf || n-l.n < t.cfg.MinLeaf || l.h < t.cfg.MinHessian || hr < t.cfg.MinHessian {
					return
				}
				gain := score(l.g, l.h) + score(G-l.g, hr) - parent
				if gain > s.gain && gain > t.cfg.MinGain {
					s = split{gain: gain, feature: j, bin: bin, gl: l.g, hl: l.h, missLeft: missLeft, nl: l.n}
				}
			})
			continue
		}
		var gl, hl float64
		nl := 0
		bins := len(t.data.edges[j]) + 1
		for b := range bins - 1 {
			x := h[t.off[j]+b]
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
				s = split{gain: gain, feature: j, bin: b, gl: gl, hl: hl, nl: nl}
			}
		}
	}
	return s
}

// grow builds one tree on the samples idx.
func (t *trainer) grow(idx []int32) *Tree {
	t.tree = &Tree{}
	t.splitMask = t.splitMask[:0]
	var G, H float64
	for _, i := range idx {
		G += float64(t.g[2*i])
		H += float64(t.g[2*i+1])
	}
	var h []bucket
	if t.splittable(len(idx), 0) {
		h = t.buildHist(idx)
	}
	t.node(idx, h, G, H, 0, free)
	return t.tree
}

// splittable reports whether a node of n samples at a depth may be split;
// only then is its histogram needed.
func (t *trainer) splittable(n, depth int) bool {
	return depth < t.cfg.MaxDepth && n >= 2*t.cfg.MinLeaf
}

// node adds a node for the samples idx with histogram h (nil if the node
// cannot be split) and returns its index. It releases h. Nodes are added
// in preorder, so a left child always follows its parent.
func (t *trainer) node(idx []int32, h []bucket, G, H float64, depth int, b bounds) int32 {
	tr := t.tree
	id := int32(len(tr.Feature))
	tr.Feature = append(tr.Feature, -1)
	tr.Threshold = append(tr.Threshold, 0)
	tr.Left = append(tr.Left, 0)
	tr.Right = append(tr.Right, 0)
	tr.Gain = append(tr.Gain, 0)
	tr.Cover = append(tr.Cover, t.cover(idx))
	if tr.MissingLeft != nil {
		tr.MissingLeft = append(tr.MissingLeft, false)
	}
	if tr.Categories != nil {
		tr.Categories = append(tr.Categories, nil)
	}
	t.splitMask = append(t.splitMask, mask{})
	value := b.clip(-G/(H+t.cfg.L2)) * t.cfg.LearningRate
	tr.Value = append(tr.Value, value)
	var s split
	if h != nil {
		if t.m.Monotone != nil {
			s = t.bestMonotone(h, G, H, len(idx), b)
		} else {
			s = t.best(h, G, H, len(idx))
		}
	}
	if s.gain <= 0 {
		if t.cfg.Loss == Quantile {
			value = b.clip(t.quantile(idx, t.cur)) * t.cfg.LearningRate
			tr.Value[id] = value
		}
		t.release(h)
		if t.direct {
			for _, i := range idx {
				t.cur[i] += value
			}
		}
		return id
	}

	// the bins that go left: a set of categories, or every bin up to the
	// split; plus the missing bin if missing values go left
	m := s.cats
	if !s.categorical {
		for b := range s.bin + 1 {
			m.add(b)
		}
	}
	if s.missLeft && t.data.missing[s.feature] {
		m.add(t.data.valueBins(s.feature))
	}
	upTo := -1 // a plain split: the bins up to upTo go left
	if !s.categorical && (!s.missLeft || !t.data.missing[s.feature]) {
		upTo = s.bin
	}
	nl := t.partition(idx, s.feature, &m, upTo)
	left, rightIdx := idx[:nl], idx[nl:]
	gl, hl := s.gl, s.hl

	tr.Feature[id] = int32(s.feature)
	tr.Value[id] = 0
	tr.Gain[id] = s.gain
	t.splitMask[id] = m
	if s.categorical {
		if tr.Categories == nil {
			tr.Categories = make([][]int32, len(tr.Feature))
		}
		for c := range t.data.cats[s.feature] {
			if s.cats.hasInt(c) {
				tr.Categories[id] = append(tr.Categories[id], int32(c))
			}
		}
	} else {
		tr.Threshold[id] = t.data.edges[s.feature][s.bin]
	}
	if s.missLeft {
		if tr.MissingLeft == nil {
			tr.MissingLeft = make([]bool, len(tr.Feature))
		}
		tr.MissingLeft[id] = true
	}
	t.m.Gain[s.feature] += s.gain

	// Histograms only for children that can split. The smaller one is
	// built, the larger one derived by subtraction from the parent.
	var hLeft, hRight []bucket
	splitL, splitR := t.splittable(len(left), depth+1), t.splittable(len(rightIdx), depth+1)
	if splitL || splitR {
		leftSmaller := len(left) <= len(rightIdx)
		small := left
		if !leftSmaller {
			small = rightIdx
		}
		built := t.buildHist(small)
		var derived []bucket
		if leftSmaller && splitR || !leftSmaller && splitL {
			derived = t.subtract(h, built)
		}
		if leftSmaller {
			hLeft, hRight = built, derived
		} else {
			hLeft, hRight = derived, built
		}
		if !splitL {
			t.release(hLeft)
			hLeft = nil
		}
		if !splitR {
			t.release(hRight)
			hRight = nil
		}
	}
	t.release(h)
	// a constrained split divides the range of values between its sides
	bl, br := b, b
	if t.m.Monotone != nil {
		mid := (s.wl + s.wr) / 2
		switch t.m.Monotone[s.feature] {
		case 1:
			bl.hi, br.lo = mid, mid
		case -1:
			bl.lo, br.hi = mid, mid
		}
	}
	tr.Left[id] = t.node(left, hLeft, gl, hl, depth+1, bl)
	tr.Right[id] = t.node(rightIdx, hRight, G-gl, H-hl, depth+1, br)
	return id
}

// partitionChunk is the number of samples one goroutine partitions.
const partitionChunk = 1 << 14

// partition reorders idx stably so that the samples whose bin in feature f
// is in left (or, if upTo >= 0, at most upTo) come first, and returns their
// number. Large nodes are split
// into chunks partitioned in parallel and then joined in order, which
// gives the same result as the sequential loop.
func (t *trainer) partition(idx []int32, f int, left *mask, upTo int) int {
	col := t.data.bins[f*t.data.n : (f+1)*t.data.n]
	chunks := (len(idx) + partitionChunk - 1) / partitionChunk
	if cap(t.lefts) < chunks {
		t.lefts = make([]int, chunks)
	}
	lefts := t.lefts[:chunks]
	scratch := t.scratch[:len(idx)]
	parallel(chunks, t.workers, len(idx)*2, func(clo, chi int) {
		for c := clo; c < chi; c++ {
			lo, hi := c*partitionChunk, min((c+1)*partitionChunk, len(idx))
			nl, nr := lo, lo
			if upTo >= 0 {
				bin := uint8(upTo)
				for _, i := range idx[lo:hi] {
					if col[i] <= bin {
						idx[nl] = i
						nl++
					} else {
						scratch[nr] = i
						nr++
					}
				}
			} else {
				for _, i := range idx[lo:hi] {
					if left.has(col[i]) {
						idx[nl] = i
						nl++
					} else {
						scratch[nr] = i
						nr++
					}
				}
			}
			lefts[c] = nl - lo
		}
	})
	// join: all left parts, then all right parts, in chunk order
	n := 0
	for c := range chunks {
		lo := c * partitionChunk
		n += copy(idx[n:], idx[lo:lo+lefts[c]])
	}
	nl := n
	for c := range chunks {
		lo, hi := c*partitionChunk, min((c+1)*partitionChunk, len(idx))
		n += copy(idx[n:], scratch[lo:hi-lefts[c]])
	}
	return nl
}

// apply adds the tree's leaf values to the training scores, using the bins.
// It is needed only for samples a subsampled tree did not see.
func (t *trainer) apply(tree *Tree, scores []float64) {
	n := t.data.n
	bins, split := t.data.bins, t.splitMask
	parallel(n, t.workers, n*8, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			v := int32(0)
			for tree.Feature[v] >= 0 {
				if split[v].has(bins[int(tree.Feature[v])*n+i]) {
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

// lowerBound returns the index of the first edge >= v, as
// sort.SearchFloat64s does, without its closure: the binning of large sets
// spends most of its time here.
func lowerBound(edges []float64, v float64) int {
	lo, hi := 0, len(edges)
	for lo < hi {
		mid := int(uint(lo+hi) >> 1)
		if edges[mid] < v {
			lo = mid + 1
		} else {
			hi = mid
		}
	}
	return lo
}
