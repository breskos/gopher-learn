package hoeffding

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"

	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/nn"
)

// Leaves selects what a leaf predicts.
type Leaves int

const (
	// Adaptive leaves predict with the leaf model (Naive Bayes, or a linear
	// model for regression) once it has been more accurate on the samples
	// the leaf saw than the plain majority class or mean, and with those
	// before. This is the default.
	Adaptive Leaves = iota
	// Mean leaves predict the class distribution or the mean of their
	// samples.
	Mean
	// ModelLeaves always predict with Naive Bayes or the linear model.
	ModelLeaves
)

// Config controls a Hoeffding tree.
type Config struct {
	// Task is nn.Classification or nn.Regression.
	Task nn.Task `json:"task"`
	// Inputs is the number of features.
	Inputs int `json:"inputs"`
	// Labels are the classes (classification).
	Labels []string `json:"labels,omitempty"`
	// Grace is the number of samples a leaf sees between two attempts to
	// split. Default 200.
	Grace int `json:"grace"`
	// Delta is the probability that a split differs from the one infinite
	// data would choose (the Hoeffding bound). Default 1e-7.
	Delta float64 `json:"delta"`
	// Tie splits on the best candidate once the bound is below Tie, when
	// two candidates are too close to tell apart. Default 0.05.
	Tie float64 `json:"tie"`
	// Bins is the number of bins per feature and leaf, the split candidates.
	// Default 32.
	Bins int `json:"bins"`
	// MaxDepth limits the depth. Default 20.
	MaxDepth int `json:"max_depth"`
	// MaxLeaves limits the number of leaves, and with it the memory: a
	// leaf holds Bins numbers per feature and class (classification) or
	// three per feature (regression). Default 1000.
	MaxLeaves int `json:"max_leaves"`
	// MinBranch is the least share of the weight of a leaf on each side of
	// a split. Default 0.01.
	MinBranch float64 `json:"min_branch"`
	// Leaves selects what a leaf predicts. Default Adaptive.
	Leaves Leaves `json:"leaves"`
	// Features is the number of features every leaf considers for its
	// split, chosen at random per leaf; 0 means all. A forest sets it.
	Features int `json:"features,omitempty"`
	// LearningRate is the step of the linear models of regression leaves
	// (normalized least mean squares). Default 0.1.
	LearningRate float64 `json:"learning_rate"`
	// Seed makes the choice of features reproducible.
	Seed uint64 `json:"seed"`
}

// DefaultConfig returns the default configuration for a task.
func DefaultConfig(task nn.Task, inputs int, labels []string) Config {
	return Config{Task: task, Inputs: inputs, Labels: slices.Clone(labels), Grace: 200, Delta: 1e-7, Tie: 0.05, Bins: 32,
		MaxDepth: 20, MaxLeaves: 1000, MinBranch: 0.01, LearningRate: 0.1}
}

func (c *Config) defaults() {
	d := DefaultConfig(c.Task, c.Inputs, c.Labels)
	if c.Grace <= 0 {
		c.Grace = d.Grace
	}
	if c.Delta <= 0 {
		c.Delta = d.Delta
	}
	if c.Tie <= 0 {
		c.Tie = d.Tie
	}
	if c.Bins <= 1 {
		c.Bins = d.Bins
	}
	if c.MaxDepth <= 0 {
		c.MaxDepth = d.MaxDepth
	}
	if c.MaxLeaves <= 0 {
		c.MaxLeaves = d.MaxLeaves
	}
	if c.MinBranch <= 0 {
		c.MinBranch = d.MinBranch
	}
	if c.LearningRate <= 0 {
		c.LearningRate = d.LearningRate
	}
}

func (c Config) validate() error {
	switch {
	case c.Inputs <= 0:
		return errors.New("hoeffding: no inputs")
	case c.Task == nn.Classification && len(c.Labels) < 2:
		return errors.New("hoeffding: classification needs at least two labels")
	case c.Task != nn.Classification && c.Task != nn.Regression:
		return fmt.Errorf("hoeffding: unknown task %v", c.Task)
	case c.Features < 0 || c.Features > c.Inputs:
		return fmt.Errorf("hoeffding: %d features of %d inputs", c.Features, c.Inputs)
	case c.MinBranch >= 0.5:
		return errors.New("hoeffding: MinBranch must be below 0.5")
	case c.Leaves < Adaptive || c.Leaves > ModelLeaves:
		return fmt.Errorf("hoeffding: unknown leaves %d", c.Leaves)
	case c.Inputs > 1_000_000 || len(c.Labels) > 100_000:
		return errors.New("hoeffding: too many inputs or labels")
	// the defaults fill zeros; these bounds keep a file read from an
	// untrusted source from asking for absurd memory or time
	case c.Grace < 1 || c.Bins < 2 || c.Bins > 4096 || c.MaxDepth < 1 || c.MaxDepth > 1000 || c.MaxLeaves < 1:
		return errors.New("hoeffding: need Grace >= 1, 2 <= Bins <= 4096, 1 <= MaxDepth <= 1000 and MaxLeaves >= 1")
	case !(c.Delta > 0 && c.Delta < 1) || !(c.Tie >= 0 && c.Tie < 1) || !(c.MinBranch >= 0):
		return errors.New("hoeffding: need 0 < Delta < 1, 0 <= Tie < 1 and MinBranch >= 0")
	case !(c.LearningRate > 0 && c.LearningRate <= 10):
		return errors.New("hoeffding: need 0 < LearningRate <= 10")
	}
	if slices.ContainsFunc(c.Labels, func(l string) bool { return l == "" }) {
		return errors.New("hoeffding: empty label")
	}
	return nil
}

// Tree is a Hoeffding tree (VFDT): a decision tree that learns from a
// stream, one sample at a time, and splits a leaf once the Hoeffding bound
// shows, with confidence 1-Delta, that the best split would also be the
// best on infinite data. Memory is bounded by Config.MaxLeaves.
type Tree struct {
	// Config is the configuration the tree was made with, defaults filled
	// in; Root is the root node.
	Config Config `json:"config"`
	Root   *Node  `json:"root"`
	// NumLeaves and NumSplits count the leaves and the inner nodes.
	NumLeaves int `json:"leaves"`
	NumSplits int `json:"splits"`
	// Samples counts the samples learned.
	Samples int `json:"samples"`
	// Inputs and Target are running statistics of the features and the
	// target (regression); the linear leaves standardize with them.
	Inputs []Moments `json:"inputs"`
	Target Moments   `json:"target"`
	// Edges are the split candidates per feature, from the first Grace
	// samples; until they are known, the samples wait in Buffer.
	Edges    [][]float64 `json:"edges,omitempty"`
	Discrete []bool      `json:"discrete,omitempty"`
	Buffer   []Stored    `json:"buffer,omitempty"`

	index map[string]int
	pcg   *rand.PCG
	rng   *rand.Rand
}

// Stored is a sample waiting for the edges of the tree: its features X,
// its class index (classification) or target Y (regression) and its
// weight.
type Stored struct {
	X      []float64 `json:"x"`
	Class  int       `json:"class"`
	Y      float64   `json:"y"`
	Weight float64   `json:"weight"`
}

// Moments are weighted running statistics (Welford): the total weight W,
// the mean and M2, the weighted sum of squared deviations from the mean.
type Moments struct {
	W    float64 `json:"w"`
	Mean float64 `json:"mean"`
	M2   float64 `json:"m2"`
}

func (m *Moments) add(x, w float64) {
	m.W += w
	d := x - m.Mean
	m.Mean += w / m.W * d
	m.M2 += w * d * (x - m.Mean)
}

// Std is the standard deviation, 1 while it is unknown or zero.
func (m Moments) Std() float64 {
	if m.W <= 1 || m.M2 <= 0 {
		return 1
	}
	return math.Sqrt(m.M2 / m.W)
}

// Node is a node of a tree: a split on Feature at Threshold (x <= Threshold
// goes Left), or a leaf (Leaf is set). Depth is 0 at the root.
type Node struct {
	Feature   int     `json:"feature"`
	Threshold float64 `json:"threshold"`
	Left      *Node   `json:"left,omitempty"`
	Right     *Node   `json:"right,omitempty"`
	Depth     int     `json:"depth"`
	Leaf      *Leaf   `json:"leaf,omitempty"`
}

// Leaf holds what a leaf learned.
type Leaf struct {
	// Count is the number of samples since the leaf was created, Seen since
	// the last attempt to split.
	Count int `json:"count"`
	Seen  int `json:"seen"`
	// Classes holds the weight per class (classification); N, Sum and
	// SumSq the weight, sum and sum of squares of the target (regression).
	Classes []float64 `json:"classes,omitempty"`
	N       float64   `json:"n,omitempty"`
	Sum     float64   `json:"sum,omitempty"`
	SumSq   float64   `json:"sum_sq,omitempty"`
	Hists   []*Hist   `json:"hists,omitempty"`
	// MeanError and ModelError are the errors of the two predictions on
	// the samples the leaf saw, for Adaptive leaves.
	MeanError  float64 `json:"mean_error"`
	ModelError float64 `json:"model_error"`
	// W and B are the linear model of a regression leaf, on standardized
	// inputs and target.
	W []float64 `json:"w,omitempty"`
	B float64   `json:"b,omitempty"`
}

// New returns an empty tree.
func New(cfg Config) (*Tree, error) {
	cfg.defaults()
	if err := cfg.validate(); err != nil {
		return nil, err
	}
	t := &Tree{Config: cfg, Inputs: make([]Moments, cfg.Inputs), NumLeaves: 1}
	t.init()
	t.Root = &Node{Leaf: t.newLeaf(nil)}
	return t, nil
}

func (t *Tree) init() {
	t.pcg = rand.NewPCG(t.Config.Seed, t.Config.Seed^0x9e3779b97f4a7c15)
	t.rng = rand.New(t.pcg)
	t.index = map[string]int{}
	for i, l := range t.Config.Labels {
		t.index[l] = i
	}
}

func (t *Tree) classification() bool { return t.Config.Task == nn.Classification }

func (t *Tree) stride() int {
	if t.classification() {
		return len(t.Config.Labels)
	}
	return 3
}

// newLeaf returns a leaf that starts with the linear model of parent.
func (t *Tree) newLeaf(parent *Leaf) *Leaf {
	l := &Leaf{}
	if t.classification() {
		l.Classes = make([]float64, len(t.Config.Labels))
	} else {
		l.W = make([]float64, t.Config.Inputs)
		if parent != nil {
			copy(l.W, parent.W)
			l.B = parent.B
		}
	}
	return l
}

// features returns the features a new leaf considers.
func (t *Tree) features() []int {
	n := t.Config.Inputs
	if t.Config.Features == 0 || t.Config.Features >= n {
		out := make([]int, n)
		for i := range out {
			out[i] = i
		}
		return out
	}
	out := t.rng.Perm(n)[:t.Config.Features]
	slices.Sort(out)
	return out
}

// target reads class or value of a sample.
func (t *Tree) target(s *learn.Sample) (int, float64, error) {
	for _, x := range s.Vector {
		if math.IsNaN(x) || math.IsInf(x, 0) {
			return 0, 0, errors.New("hoeffding: input is not finite")
		}
	}
	if len(s.Vector) != t.Config.Inputs {
		return 0, 0, fmt.Errorf("hoeffding: %d inputs, want %d", len(s.Vector), t.Config.Inputs)
	}
	if !t.classification() {
		if math.IsNaN(s.Value) || math.IsInf(s.Value, 0) {
			return 0, 0, errors.New("hoeffding: target is not finite")
		}
		return 0, s.Value, nil
	}
	if s.Label != "" {
		c, ok := t.index[s.Label]
		if !ok {
			return 0, 0, fmt.Errorf("hoeffding: unknown label %q", s.Label)
		}
		return c, 0, nil
	}
	if s.Class < 0 || s.Class >= len(t.Config.Labels) {
		return 0, 0, fmt.Errorf("hoeffding: class %d of %d", s.Class, len(t.Config.Labels))
	}
	return s.Class, 0, nil
}

// Learn trains the tree on one sample, with the sample's weight.
func (t *Tree) Learn(s *learn.Sample) error { return t.LearnWeighted(s, s.W()) }

// LearnWeighted trains the tree on one sample with weight w, like w copies
// of it (online bagging draws w).
func (t *Tree) LearnWeighted(s *learn.Sample, w float64) error {
	class, y, err := t.target(s)
	if err != nil {
		return err
	}
	if !(w > 0) || math.IsInf(w, 0) {
		return fmt.Errorf("hoeffding: weight %v", w)
	}
	t.learn(s.Vector, class, y, w)
	return nil
}

func (t *Tree) learn(x []float64, class int, y, w float64) {
	t.Samples++
	for j, v := range x {
		t.Inputs[j].add(v, w)
	}
	if !t.classification() {
		t.Target.add(y, w)
	}
	n := t.Root
	for n.Leaf == nil {
		if x[n.Feature] <= n.Threshold {
			n = n.Left
		} else {
			n = n.Right
		}
	}
	t.learnLeaf(n, x, class, y, w)
	if t.Edges == nil {
		t.Buffer = append(t.Buffer, Stored{X: slices.Clone(x), Class: class, Y: y, Weight: w})
		if len(t.Buffer) >= t.Config.Grace {
			t.fixEdges()
		}
		return
	}
	l := n.Leaf
	if l.Seen >= t.Config.Grace && n.Depth < t.Config.MaxDepth && t.NumLeaves < t.Config.MaxLeaves {
		l.Seen = 0
		t.trySplit(n)
	}
}

// fixEdges sets the split candidates from the buffered samples and fills
// the histograms of the root with them.
func (t *Tree) fixEdges() {
	t.Edges = make([][]float64, t.Config.Inputs)
	t.Discrete = make([]bool, t.Config.Inputs)
	values := make([]float64, len(t.Buffer))
	for j := range t.Config.Inputs {
		for i, s := range t.Buffer {
			values[i] = s.X[j]
		}
		t.Edges[j], t.Discrete[j] = quantileEdges(values, t.Config.Bins)
	}
	l := t.Root.Leaf
	t.addHists(l, nil, -1, -1, false)
	for _, s := range t.Buffer {
		for _, h := range l.Hists {
			h.add(s.X[h.Feature], s.Class, s.Y, s.Weight)
		}
	}
	t.Buffer = nil
}

// addHists gives a leaf its histograms: for the features the parent had,
// edges spread over the parent's values (of the side of the split, the
// bin cut of histogram hist, for its feature); for the others the edges of
// the tree.
func (t *Tree) addHists(l *Leaf, parent *Leaf, hist, cut int, left bool) {
	classes := 0
	if t.classification() {
		classes = len(t.Config.Labels)
	}
	split := -1
	if parent != nil && hist >= 0 {
		split = parent.Hists[hist].Feature
	}
	for _, f := range t.features() {
		edges, discrete := t.Edges[f], t.Discrete[f]
		if parent != nil {
			if i := slices.IndexFunc(parent.Hists, func(h *Hist) bool { return h.Feature == f }); i >= 0 {
				c := -1
				if f == split {
					c = cut
				}
				edges, discrete = parent.Hists[i].childEdges(c, left, t.Config.Bins, t.stride())
			}
		}
		l.Hists = append(l.Hists, newHist(f, slices.Clone(edges), discrete, t.stride(), classes))
	}
}

// learnLeaf updates a leaf: first the errors of its predictions, then its
// statistics, histograms and linear model.
func (t *Tree) learnLeaf(n *Node, x []float64, class int, y, w float64) {
	l := n.Leaf
	l.Count++
	l.Seen++
	if t.classification() {
		if t.Config.Leaves == Adaptive && l.Count > 1 {
			if argmax(l.Classes) != class {
				l.MeanError += w
			}
			if l.Hists != nil && argmax(t.naiveBayes(l, x)) != class {
				l.ModelError += w
			}
		}
		l.Classes[class] += w
	} else {
		xs := t.standardize(x)
		sd := t.Target.Std()
		ys := (y - t.Target.Mean) / sd
		model := l.B
		for j, v := range xs {
			model += l.W[j] * v
		}
		if t.Config.Leaves == Adaptive {
			mean := t.Target.Mean
			if l.N > 0 {
				mean = l.Sum / l.N
			}
			const decay = 0.995
			l.MeanError = decay*l.MeanError + math.Abs(y-mean)
			l.ModelError = decay*l.ModelError + math.Abs(y-(t.Target.Mean+sd*model))
		}
		// normalized least mean squares on the standardized values
		norm := 1.0
		for _, v := range xs {
			norm += v * v
		}
		step := t.Config.LearningRate * math.Min(w, 1) * (ys - model) / norm
		for j, v := range xs {
			l.W[j] += step * v
		}
		l.B += step
		l.N += w
		l.Sum += w * y
		l.SumSq += w * y * y
	}
	for _, h := range l.Hists {
		h.add(x[h.Feature], class, y, w)
	}
}

func (t *Tree) standardize(x []float64) []float64 {
	xs := make([]float64, len(x))
	for j, v := range x {
		z := (v - t.Inputs[j].Mean) / t.Inputs[j].Std()
		xs[j] = math.Max(-5, math.Min(5, z))
	}
	return xs
}

// trySplit splits a leaf if the Hoeffding bound allows it.
func (t *Tree) trySplit(n *Node) {
	l := n.Leaf
	var best, second split
	best.merit, second.merit = 0, 0 // not splitting has merit 0
	found := false
	for i, h := range l.Hists {
		s, ok := h.bestSplit(t.Config.MinBranch)
		if !ok {
			continue
		}
		s.feature = i // index of the histogram
		if s.merit > best.merit {
			if found {
				second = best
			}
			best, found = s, true
		} else if s.merit > second.merit {
			second = s
		}
	}
	if !found {
		return
	}
	r := 1.0
	if t.classification() {
		r = math.Log2(float64(len(t.Config.Labels)))
	}
	eps := math.Sqrt(r * r * math.Log(1/t.Config.Delta) / (2 * float64(l.Count)))
	if best.merit-second.merit <= eps && eps >= t.Config.Tie {
		return
	}
	h := l.Hists[best.feature]
	n.Feature, n.Threshold = h.Feature, h.Edges[best.cut]
	n.Left, n.Right = &Node{Depth: n.Depth + 1}, &Node{Depth: n.Depth + 1}
	for _, c := range []struct {
		node *Node
		left bool
	}{{n.Left, true}, {n.Right, false}} {
		child := t.newLeaf(l)
		side := h.side(best.cut, c.left)
		if t.classification() {
			copy(child.Classes, side)
		} else {
			child.N, child.Sum, child.SumSq = side[0], side[1], side[2]
		}
		child.MeanError, child.ModelError = l.MeanError/2, l.ModelError/2
		t.addHists(child, l, best.feature, best.cut, c.left)
		c.node.Leaf = child
	}
	n.Leaf = nil
	t.NumLeaves++
	t.NumSplits++
}

// Predict returns the class probabilities (classification) or the value
// (regression, one element).
func (t *Tree) Predict(x []float64) ([]float64, error) {
	if len(x) != t.Config.Inputs {
		return nil, fmt.Errorf("hoeffding: %d inputs, want %d", len(x), t.Config.Inputs)
	}
	for _, v := range x {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return nil, errors.New("hoeffding: input is not finite")
		}
	}
	return t.predict(x), nil
}

func (t *Tree) predict(x []float64) []float64 {
	n := t.Root
	for n.Leaf == nil {
		if x[n.Feature] <= n.Threshold {
			n = n.Left
		} else {
			n = n.Right
		}
	}
	l := n.Leaf
	useModel := t.Config.Leaves == ModelLeaves || t.Config.Leaves == Adaptive && l.ModelError < l.MeanError
	if t.classification() {
		if useModel && l.Hists != nil {
			return t.naiveBayes(l, x)
		}
		p := slices.Clone(l.Classes)
		normalize(p)
		return p
	}
	if useModel {
		v := l.B
		for j, z := range t.standardize(x) {
			v += l.W[j] * z
		}
		return []float64{t.Target.Mean + t.Target.Std()*v}
	}
	if l.N > 0 {
		return []float64{l.Sum / l.N}
	}
	return []float64{t.Target.Mean}
}

// naiveBayes returns the class probabilities of Naive Bayes on the bins of
// the leaf, with Laplace smoothing.
func (t *Tree) naiveBayes(l *Leaf, x []float64) []float64 {
	k := len(t.Config.Labels)
	p := make([]float64, k)
	total := 0.0
	for _, w := range l.Classes {
		total += w
	}
	for c := range k {
		p[c] = (l.Classes[c] + 1) / (total + float64(k))
	}
	// products instead of sums of logarithms, rescaled before they
	// underflow: every factor is at least 1/(weight+bins)
	for _, h := range l.Hists {
		b := h.bin(x[h.Feature])
		bins := float64(h.bins())
		largest := 0.0
		for c := range k {
			p[c] *= (h.Counts[b*k+c] + 1) / (h.Totals[c] + bins)
			largest = math.Max(largest, p[c])
		}
		if largest < 1e-150 {
			for c := range p {
				p[c] /= largest
			}
		}
	}
	normalize(p)
	return p
}

func normalize(p []float64) {
	s := 0.0
	for _, v := range p {
		s += v
	}
	if s <= 0 {
		for i := range p {
			p[i] = 1 / float64(len(p))
		}
		return
	}
	for i := range p {
		p[i] /= s
	}
}

func argmax(p []float64) int {
	best := 0
	for i, v := range p {
		if v > p[best] {
			best = i
		}
	}
	return best
}

// Depth returns the depth of the deepest leaf.
func (t *Tree) Depth() int {
	var walk func(n *Node) int
	walk = func(n *Node) int {
		if n.Leaf != nil {
			return n.Depth
		}
		return max(walk(n.Left), walk(n.Right))
	}
	return walk(t.Root)
}

// Size returns the number of floats the tree holds, a measure of its
// memory (8 bytes each).
func (t *Tree) Size() int {
	size := len(t.Inputs)*3 + 3
	var walk func(n *Node)
	walk = func(n *Node) {
		if n.Leaf == nil {
			size += 2
			walk(n.Left)
			walk(n.Right)
			return
		}
		l := n.Leaf
		size += len(l.Classes) + len(l.W) + 6
		for _, h := range l.Hists {
			size += len(h.Edges) + len(h.Counts) + len(h.Totals) + 2
		}
	}
	walk(t.Root)
	for _, s := range t.Buffer {
		size += len(s.X) + 3
	}
	return size
}

type treeJSON Tree

// MarshalJSON writes the tree with the state of its random numbers.
func (t *Tree) MarshalJSON() ([]byte, error) {
	state, err := t.pcg.MarshalBinary()
	if err != nil {
		return nil, err
	}
	return json.Marshal(struct {
		*treeJSON
		RNG []byte `json:"rng"`
	}{(*treeJSON)(t), state})
}

// UnmarshalJSON reads a tree written by MarshalJSON.
func (t *Tree) UnmarshalJSON(b []byte) error {
	var v struct {
		*treeJSON
		RNG []byte `json:"rng"`
	}
	v.treeJSON = (*treeJSON)(t)
	if err := json.Unmarshal(b, &v); err != nil {
		return err
	}
	if err := t.Config.validate(); err != nil {
		return err
	}
	if t.Root == nil || len(t.Inputs) != t.Config.Inputs {
		return errors.New("hoeffding: incomplete tree")
	}
	t.init()
	if len(v.RNG) > 0 {
		if err := t.pcg.UnmarshalBinary(v.RNG); err != nil {
			return err
		}
	}
	return t.check()
}

// check validates a tree read from a file, so that a broken file cannot
// make Predict or Learn panic.
func (t *Tree) check() error {
	stride := t.stride()
	var walk func(n *Node, depth int) error
	walk = func(n *Node, depth int) error {
		if n == nil || depth > 10_000 {
			return errors.New("hoeffding: broken node")
		}
		if n.Leaf == nil {
			if n.Feature < 0 || n.Feature >= t.Config.Inputs {
				return fmt.Errorf("hoeffding: split on feature %d of %d", n.Feature, t.Config.Inputs)
			}
			if err := walk(n.Left, depth+1); err != nil {
				return err
			}
			return walk(n.Right, depth+1)
		}
		l := n.Leaf
		if t.classification() && len(l.Classes) != len(t.Config.Labels) || !t.classification() && len(l.W) != t.Config.Inputs {
			return errors.New("hoeffding: broken leaf")
		}
		for _, h := range l.Hists {
			if h == nil || h.Feature < 0 || h.Feature >= t.Config.Inputs || len(h.Counts) != (len(h.Edges)+1)*stride ||
				t.classification() && len(h.Totals) != stride || !slices.IsSorted(h.Edges) {
				return errors.New("hoeffding: broken histogram")
			}
		}
		return nil
	}
	if err := walk(t.Root, 0); err != nil {
		return err
	}
	for _, s := range t.Buffer {
		if len(s.X) != t.Config.Inputs || s.Class < 0 || t.classification() && s.Class >= stride {
			return errors.New("hoeffding: broken buffer")
		}
	}
	if t.Edges != nil && len(t.Edges) != t.Config.Inputs {
		return errors.New("hoeffding: broken edges")
	}
	return nil
}
