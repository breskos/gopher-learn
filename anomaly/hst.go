package anomaly

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"sort"
	"sync"

	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/nn"
)

// ErrNotReady is returned by Score before the detector has learned its
// first window of records.
var ErrNotReady = errors.New("anomaly: the detector has not learned a full window yet")

// Config configures a Detector. The zero value uses the defaults.
type Config struct {
	// Trees is the number of half-space trees. Default 25.
	Trees int
	// Depth is the depth of every tree, at most 16. Default 8.
	Depth int
	// Window is the number of records of a window: the detector compares a
	// record with the last full window, so it forgets what came before it
	// and follows a drifting normal within two windows. Larger windows
	// score more finely and forget more slowly. Default 256.
	Window int
	// Share is the expected share of anomalies: Threshold is 1 - Share.
	// Default 0.01.
	Share float64
	// Seed drives the random half-spaces. Zero uses 1.
	Seed uint64
}

func (c Config) withDefaults() Config {
	if c.Trees == 0 {
		c.Trees = 25
	}
	if c.Depth == 0 {
		c.Depth = 8
	}
	if c.Window == 0 {
		c.Window = 256
	}
	if c.Share == 0 {
		c.Share = 0.01
	}
	if c.Seed == 0 {
		c.Seed = 1
	}
	return c
}

func (c Config) validate() error {
	switch {
	case c.Trees < 1 || c.Trees > 1000:
		return fmt.Errorf("anomaly: Trees %d must be in [1, 1000]", c.Trees)
	case c.Depth < 1 || c.Depth > 16:
		return fmt.Errorf("anomaly: Depth %d must be in [1, 16]", c.Depth)
	case c.Window < 10 || c.Window > 1<<20:
		return fmt.Errorf("anomaly: Window %d must be in [10, %d]", c.Window, 1<<20)
	case !(c.Share > 0 && c.Share < 0.5):
		return fmt.Errorf("anomaly: Share %v must be in (0, 0.5)", c.Share)
	case c.Trees<<c.Depth > 1<<22:
		return fmt.Errorf("anomaly: %d trees of depth %d have more than 2^22 leaves", c.Trees, c.Depth)
	}
	return nil
}

// Detector finds anomalies in a stream of records with Half-Space Trees
// (Tan, Ting and Liu 2011). Each tree cuts the space around the data in
// half again and again, in random dimensions; a record that lands in
// regions where few records of the last window landed is an anomaly.
//
// The detector learns one record at a time with bounded memory: two
// windows of records and the masses of the trees. When a window is full,
// it becomes the reference the next records are scored against, so the
// detector forgets the old normal. If most records of a window lie far
// outside the space the trees were built for, it builds new trees around
// them.
//
// A Detector is safe for concurrent use.
type Detector struct {
	mu   sync.RWMutex
	cfg  Config
	dims int

	builds uint64    // the number of the current set of trees, for its seed
	lo, hi []float64 // the range of the data the trees were built for

	internal int       // internal nodes per tree, 2^Depth - 1
	nodes    int       // nodes per tree, 2^(Depth+1) - 1
	dim      []int32   // split dimension of every internal node, tree by tree
	split    []float64 // split value of every internal node
	mass     []uint32  // records of the reference window in every node

	ref    []float64 // the reference window, record after record (Window × dims)
	cur    []float64 // the window being filled
	scores []float64 // the sorted leave-one-out scores of the reference records
	seen   int64     // records learned
}

// New returns a detector for records with dims numbers.
func New(dims int, cfg Config) (*Detector, error) {
	cfg = cfg.withDefaults()
	if err := cfg.validate(); err != nil {
		return nil, err
	}
	if dims < 1 || dims*cfg.Window > 1<<26 {
		return nil, fmt.Errorf("anomaly: %d dimensions with a window of %d", dims, cfg.Window)
	}
	d := &Detector{cfg: cfg, dims: dims}
	d.internal, d.nodes = 1<<cfg.Depth-1, 1<<(cfg.Depth+1)-1
	return d, nil
}

// Fit returns a detector that has learned the samples of a set in their
// order, for example the history before a stream.
func Fit(set *learn.Set, cfg Config) (*Detector, error) {
	if set == nil || set.Len() == 0 {
		return nil, errors.New("anomaly: empty set")
	}
	if err := set.CheckComplete(); err != nil {
		return nil, err
	}
	d, err := New(len(set.Samples[0].Vector), cfg)
	if err != nil {
		return nil, err
	}
	for i, s := range set.Samples {
		if err := d.Learn(s.Vector); err != nil {
			return nil, fmt.Errorf("anomaly: sample %d: %w", i, err)
		}
	}
	return d, nil
}

// Dims returns the number of numbers of a record.
func (d *Detector) Dims() int { return d.dims }

// Config returns the configuration with the defaults filled in.
func (d *Detector) Config() Config { return d.cfg }

// Ready reports whether the detector has learned a full window and scores.
func (d *Detector) Ready() bool {
	d.mu.RLock()
	defer d.mu.RUnlock()
	return d.ref != nil
}

// Seen returns the number of records the detector has learned.
func (d *Detector) Seen() int64 {
	d.mu.RLock()
	defer d.mu.RUnlock()
	return d.seen
}

// Threshold returns the score above which a record counts as an anomaly,
// 1 - Config.Share.
func (d *Detector) Threshold() float64 { return 1 - d.cfg.Share }

func (d *Detector) check(x []float64) error {
	if len(x) != d.dims {
		return fmt.Errorf("%w: record has %d values, detector expects %d", nn.ErrDimension, len(x), d.dims)
	}
	for _, v := range x {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return errors.New("anomaly: record has a value that is not a finite number")
		}
	}
	return nil
}

// Learn adds a record to the window being filled. When the window is full,
// it becomes the reference for the following records.
func (d *Detector) Learn(x []float64) error {
	if err := d.check(x); err != nil {
		return err
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.cur == nil {
		d.cur = make([]float64, 0, d.cfg.Window*d.dims)
	}
	d.cur = append(d.cur, x...)
	d.seen++
	if len(d.cur) < d.cfg.Window*d.dims {
		return nil
	}
	if d.ref == nil || d.outside() {
		d.build()
	}
	d.ref, d.cur = d.cur, d.ref
	if d.cur == nil {
		d.cur = make([]float64, 0, d.cfg.Window*d.dims)
	}
	d.cur = d.cur[:0]
	d.count()
	return nil
}

// outside reports whether more than half of the full window lies far
// outside the range the trees were built for: by more than half of its
// width in some dimension.
func (d *Detector) outside() bool {
	far := 0
	for i := 0; i < len(d.cur); i += d.dims {
		for q, v := range d.cur[i : i+d.dims] {
			if m := (d.hi[q] - d.lo[q]) / 2; v < d.lo[q]-m || v > d.hi[q]+m {
				far++
				break
			}
		}
	}
	return far > d.cfg.Window/2
}

// build builds new trees around the records of the full window: the first
// one, or the later half of a window that has moved away (the drift came
// in its first half, so the later half holds only the new normal).
func (d *Detector) build() {
	from := 0
	if d.ref != nil {
		from = d.cfg.Window / 2 * d.dims
	}
	d.lo, d.hi = make([]float64, d.dims), make([]float64, d.dims)
	for q := range d.dims {
		d.lo[q], d.hi[q] = math.Inf(1), math.Inf(-1)
	}
	for i := from; i < len(d.cur); i += d.dims {
		for q, v := range d.cur[i : i+d.dims] {
			d.lo[q], d.hi[q] = min(d.lo[q], v), max(d.hi[q], v)
		}
	}
	d.builds++
	d.grow()
}

// grow draws the half-spaces of the trees for the range lo to hi, from
// the seed and the number of the build.
func (d *Detector) grow() {
	rng := rand.New(rand.NewPCG(d.cfg.Seed, d.builds))
	d.dim = make([]int32, d.cfg.Trees*d.internal)
	d.split = make([]float64, d.cfg.Trees*d.internal)
	d.mass = make([]uint32, d.cfg.Trees*d.nodes)
	lo, hi := make([]float64, d.dims), make([]float64, d.dims)
	for t := range d.cfg.Trees {
		// a random work space that holds the data (Tan et al.): around a
		// random point s, twice the larger distance to the ends of the range
		for q := range d.dims {
			span := d.hi[q] - d.lo[q]
			if span == 0 {
				span = max(math.Abs(d.lo[q]), 1)
			}
			u := rng.Float64()
			s, ext := d.lo[q]+u*span, 2*max(u, 1-u)*span
			lo[q], hi[q] = s-ext, s+ext
		}
		d.node(rng, t*d.internal, 0, lo, hi)
	}
}

// node draws the split of internal node i of a tree whose internal nodes
// start at base, and of the nodes below it.
func (d *Detector) node(rng *rand.Rand, base, i int, lo, hi []float64) {
	if i >= d.internal {
		return
	}
	q := rng.IntN(d.dims)
	mid := (lo[q] + hi[q]) / 2
	d.dim[base+i], d.split[base+i] = int32(q), mid
	h, l := hi[q], lo[q]
	hi[q] = mid
	d.node(rng, base, 2*i+1, lo, hi)
	hi[q], lo[q] = h, mid
	d.node(rng, base, 2*i+2, lo, hi)
	lo[q] = l
}

// count sets the masses from the reference window and the sorted scores
// of its records.
func (d *Detector) count() {
	clear(d.mass)
	for i := 0; i < len(d.ref); i += d.dims {
		x := d.ref[i : i+d.dims]
		for t := range d.cfg.Trees {
			n, ib, mb := 0, t*d.internal, t*d.nodes
			for {
				d.mass[mb+n]++
				if n >= d.internal {
					break
				}
				if x[d.dim[ib+n]] >= d.split[ib+n] {
					n = 2*n + 2
				} else {
					n = 2*n + 1
				}
			}
		}
	}
	if d.scores == nil {
		d.scores = make([]float64, d.cfg.Window)
	}
	for k := range d.cfg.Window {
		d.scores[k] = d.raw(d.ref[k*d.dims:(k+1)*d.dims], 1)
	}
	slices.Sort(d.scores)
}

// raw returns the mass score of Tan et al.: over the trees, the mass of
// the node where x stops times 2 to the depth of the node. A record stops
// in a leaf or in the first node with fewer than a hundredth of a window
// (Tan et al. stop at a tenth; a hundredth separates the anomalies a
// little better on the test streams and does not let a record far out
// share the mass of a large node with the edge of the data). self is 1 for
// a record of the reference window, which leaves it out of its own masses.
func (d *Detector) raw(x []float64, self uint32) float64 {
	limit := uint32(d.cfg.Window / 100)
	var sum float64
	for t := range d.cfg.Trees {
		n, k, ib, mb := 0, 0, t*d.internal, t*d.nodes
		for {
			m := d.mass[mb+n] - self
			if m < limit || n >= d.internal {
				sum += float64(m) * float64(uint32(1)<<k)
				break
			}
			if x[d.dim[ib+n]] >= d.split[ib+n] {
				n = 2*n + 2
			} else {
				n = 2*n + 1
			}
			k++
		}
	}
	return sum
}

// Score returns how unusual x is next to the records of the last full
// window, between 0 and 1: the share of those records that look at least
// as normal as x. Half of the records of a stream that
// does not change score below 0.5 and about Config.Share of them above
// Threshold, most of them anomalies; an anomaly scores near 1. The score
// moves in steps of 1/Window. Score does not learn x; call Learn for that.
// It takes about a microsecond and allocates nothing.
func (d *Detector) Score(x []float64) (float64, error) {
	if err := d.check(x); err != nil {
		return 0, err
	}
	d.mu.RLock()
	defer d.mu.RUnlock()
	if d.ref == nil {
		return 0, ErrNotReady
	}
	// the records with a mass score at least that of x look at least as
	// normal
	below := sort.SearchFloat64s(d.scores, d.raw(x, 0))
	return float64(len(d.scores)-below) / float64(len(d.scores)), nil
}

// state is the JSON form of a detector: the trees are drawn again from the
// seed, the number of the build and the range, the masses counted again
// from the reference window.
type state struct {
	Trees  int       `json:"trees"`
	Depth  int       `json:"depth"`
	Window int       `json:"window"`
	Share  float64   `json:"share"`
	Seed   uint64    `json:"seed"`
	Dims   int       `json:"dims"`
	Builds uint64    `json:"builds,omitempty"`
	Lo     []float64 `json:"lo,omitempty"`
	Hi     []float64 `json:"hi,omitempty"`
	Ref    []float64 `json:"reference,omitempty"`
	Cur    []float64 `json:"current,omitempty"`
	Seen   int64     `json:"seen"`
}

// MarshalJSON saves the detector with both windows: a detector read back
// scores and learns exactly like this one.
func (d *Detector) MarshalJSON() ([]byte, error) {
	d.mu.RLock()
	defer d.mu.RUnlock()
	c := d.cfg
	return json.Marshal(state{Trees: c.Trees, Depth: c.Depth, Window: c.Window, Share: c.Share, Seed: c.Seed, Dims: d.dims,
		Builds: d.builds, Lo: d.lo, Hi: d.hi, Ref: d.ref, Cur: d.cur, Seen: d.seen})
}

// UnmarshalJSON restores a detector saved with MarshalJSON and checks it.
func (d *Detector) UnmarshalJSON(data []byte) error {
	var s state
	if err := json.Unmarshal(data, &s); err != nil {
		return err
	}
	n, err := New(s.Dims, Config{Trees: s.Trees, Depth: s.Depth, Window: s.Window, Share: s.Share, Seed: s.Seed})
	if err != nil {
		return err
	}
	if n.cfg != (Config{Trees: s.Trees, Depth: s.Depth, Window: s.Window, Share: s.Share, Seed: s.Seed}) {
		return errors.New("anomaly: incomplete configuration")
	}
	full := s.Window * s.Dims
	switch {
	case len(s.Cur)%s.Dims != 0 || len(s.Cur) >= full:
		return fmt.Errorf("anomaly: current window of %d values", len(s.Cur))
	case s.Ref == nil && (s.Lo != nil || s.Hi != nil || s.Builds != 0):
		return errors.New("anomaly: trees without a reference window")
	case s.Ref != nil && (len(s.Ref) != full || len(s.Lo) != s.Dims || len(s.Hi) != s.Dims || s.Builds == 0):
		return errors.New("anomaly: reference window or range of the wrong size")
	case s.Seen < int64(len(s.Cur)/s.Dims+len(s.Ref)/s.Dims):
		return errors.New("anomaly: fewer records seen than in the windows")
	}
	for _, vs := range [][]float64{s.Lo, s.Hi, s.Ref, s.Cur} {
		for _, v := range vs {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				return errors.New("anomaly: value that is not a finite number")
			}
		}
	}
	for q := range s.Lo {
		if !(s.Lo[q] <= s.Hi[q]) {
			return errors.New("anomaly: range with low above high")
		}
	}
	n.builds, n.lo, n.hi, n.seen = s.Builds, s.Lo, s.Hi, s.Seen
	if len(s.Cur) > 0 {
		n.cur = append(make([]float64, 0, full), s.Cur...)
	}
	if s.Ref != nil {
		n.ref = s.Ref
		n.grow()
		n.count()
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	d.cfg, d.dims, d.builds, d.lo, d.hi = n.cfg, n.dims, n.builds, n.lo, n.hi
	d.internal, d.nodes, d.dim, d.split, d.mass = n.internal, n.nodes, n.dim, n.split, n.mass
	d.ref, d.cur, d.scores, d.seen = n.ref, n.cur, n.scores, n.seen
	return nil
}
