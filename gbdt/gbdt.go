package gbdt

import (
	"errors"
	"fmt"
	"math"
	"slices"

	"github.com/breskos/gopher-learn/evaluation"
	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/nn"
)

// Config configures Fit. Zero values select the defaults.
type Config struct {
	// Trees is the number of boosting rounds. Default 200. With several
	// classes, every round adds one tree per class.
	Trees int
	// LearningRate shrinks every tree (shrinkage). Default 0.1. Smaller
	// values need more trees and generalize better.
	LearningRate float64
	// MaxDepth bounds the depth of every tree. Default 6.
	MaxDepth int
	// MinLeaf is the minimum number of samples in a leaf. Default 20.
	MinLeaf int
	// MinHessian is the minimum sum of second derivatives in a leaf, which
	// stops splits on samples the model is already sure about. Default 1e-3.
	MinHessian float64
	// L2 regularizes the leaf values (lambda). Default 1.
	L2 float64
	// MinGain is the minimum loss reduction of a split (gamma). Default 0.
	MinGain float64
	// Subsample is the share of samples drawn (without replacement) for
	// every tree. Default 1 (all).
	Subsample float64
	// ColSample is the share of features available to every tree. Default 1.
	ColSample float64
	// Bins is the maximum number of value ranges per feature, 2 to 256.
	// Default 256.
	Bins int
	// Validation, if set, is evaluated after every round. Training stops
	// when its loss has not improved for EarlyStopping rounds, and the
	// model keeps the trees up to the best round.
	Validation *learn.Set
	// EarlyStopping is the patience in rounds. Default 20 with a
	// Validation set.
	EarlyStopping int
	// Workers is the number of goroutines. Zero uses GOMAXPROCS. The
	// result does not depend on it.
	Workers int
	// Seed drives Subsample and ColSample.
	Seed uint64
	// Loss is the loss of regression: SquaredError (the default) learns
	// the mean of the target, Quantile the quantile Alpha, for example the
	// bounds of a prediction interval. Classification always uses the log
	// loss.
	Loss Loss
	// Alpha is the level of Loss Quantile, in (0, 1). Default 0.5, the
	// median.
	Alpha float64
	// Monotone constrains the score per feature: +1 never falls when the
	// feature grows (all other features fixed), -1 never rises, 0 is free.
	// Nil or empty leaves every feature free. The length must be the number
	// of inputs. For regression and two classes (the log odds); several
	// classes have no single score to constrain.
	Monotone []int
}

// Loss is the loss a regression model learns.
type Loss int

const (
	// SquaredError learns the mean of the target.
	SquaredError Loss = iota
	// Quantile learns the quantile Config.Alpha with the pinball loss: the
	// leaves get the quantile of the residuals they hold.
	Quantile
)

// String returns the name of the loss.
func (l Loss) String() string {
	switch l {
	case SquaredError:
		return "squared-error"
	case Quantile:
		return "quantile"
	}
	return fmt.Sprintf("Loss(%d)", int(l))
}

func (c Config) withDefaults() Config {
	if c.Trees == 0 {
		c.Trees = 200
	}
	if c.LearningRate == 0 {
		c.LearningRate = 0.1
	}
	if c.MaxDepth == 0 {
		c.MaxDepth = 6
	}
	if c.MinLeaf == 0 {
		c.MinLeaf = 20
	}
	if c.MinHessian == 0 {
		c.MinHessian = 1e-3
	}
	if c.L2 == 0 {
		c.L2 = 1
	}
	if c.Subsample == 0 {
		c.Subsample = 1
	}
	if c.ColSample == 0 {
		c.ColSample = 1
	}
	if c.Bins == 0 {
		c.Bins = 256
	}
	if c.EarlyStopping == 0 && c.Validation != nil {
		c.EarlyStopping = 20
	}
	if c.Loss == Quantile && c.Alpha == 0 {
		c.Alpha = 0.5
	}
	return c
}

func (c Config) validate() error {
	switch {
	case c.Trees < 1 || c.MaxDepth < 1 || c.MaxDepth > 30 || c.MinLeaf < 1:
		return errors.New("gbdt: need Trees >= 1, 1 <= MaxDepth <= 30 and MinLeaf >= 1")
	case !(c.LearningRate > 0 && c.LearningRate <= 1):
		return errors.New("gbdt: LearningRate must be in (0, 1]")
	case !(c.L2 >= 0) || !(c.MinGain >= 0) || !(c.MinHessian >= 0):
		return errors.New("gbdt: L2, MinGain and MinHessian must not be negative")
	case !(c.Subsample > 0 && c.Subsample <= 1) || !(c.ColSample > 0 && c.ColSample <= 1):
		return errors.New("gbdt: Subsample and ColSample must be in (0, 1]")
	case c.Bins < 2 || c.Bins > 256:
		return errors.New("gbdt: Bins must be in [2, 256]")
	case c.EarlyStopping < 0 || c.Workers < 0:
		return errors.New("gbdt: EarlyStopping and Workers must not be negative")
	case c.Loss != SquaredError && c.Loss != Quantile:
		return fmt.Errorf("gbdt: invalid loss %v", c.Loss)
	case c.Loss == Quantile && !(c.Alpha > 0 && c.Alpha < 1):
		return fmt.Errorf("gbdt: Alpha %v must be in (0, 1)", c.Alpha)
	case c.Loss == SquaredError && c.Alpha != 0:
		return errors.New("gbdt: Alpha needs Loss Quantile")
	case slices.ContainsFunc(c.Monotone, func(v int) bool { return v < -1 || v > 1 }):
		return errors.New("gbdt: Monotone holds -1, 0 or +1 per feature")
	}
	return nil
}

// Tree is a binary decision tree in flat arrays. Node 0 is the root. A node
// with Feature < 0 is a leaf with the value Value; otherwise a sample goes
// to Left if x[Feature] <= Threshold, else to Right.
type Tree struct {
	// Feature is the split feature of every node, or -1 for a leaf.
	Feature []int32 `json:"feature"`
	// Threshold is the split value of every node.
	Threshold []float64 `json:"threshold"`
	// Left and Right are the child nodes of every split.
	Left  []int32 `json:"left"`
	Right []int32 `json:"right"`
	// Value is the score of every leaf.
	Value []float64 `json:"value"`
	// Gain is the loss reduction of every split (0 for leaves).
	Gain []float64 `json:"gain,omitempty"`
	// Cover is the weight of the training samples that reached every node
	// (their number without weights). Explanations (Contributions) need it;
	// models saved before v0.15 have none.
	Cover []float64 `json:"cover,omitempty"`
	// MissingLeft sends a missing value (NaN) of the split feature to Left
	// instead of Right, per node. The training learns the side from the
	// missing values of the node, or picks the side with more samples if
	// the feature has missing values elsewhere but not in the node. A
	// feature without missing values in the training data sends them right,
	// as do models saved before v0.17 (nil).
	MissingLeft []bool `json:"missing_left,omitempty"`
}

// goesLeft reports whether value v of the split feature of node n goes to
// the left child.
func (t *Tree) goesLeft(n int32, v float64) bool {
	if v <= t.Threshold[n] {
		return true
	}
	return v != v && t.MissingLeft != nil && t.MissingLeft[n]
}

// leaf returns the value of the leaf x falls into.
func (t *Tree) leaf(x []float64) float64 {
	n := int32(0)
	for {
		f := t.Feature[n]
		if f < 0 {
			return t.Value[n]
		}
		if t.goesLeft(n, x[f]) {
			n = t.Left[n]
		} else {
			n = t.Right[n]
		}
	}
}

// Depth returns the depth of the tree (a single leaf has depth 0).
func (t *Tree) Depth() int {
	var depth func(n int32) int
	depth = func(n int32) int {
		if t.Feature[n] < 0 {
			return 0
		}
		return 1 + max(depth(t.Left[n]), depth(t.Right[n]))
	}
	return depth(0)
}

// Model is a trained ensemble of trees.
type Model struct {
	// Task is classification or regression.
	Task nn.Task `json:"task"`
	// Labels are the classes (classification).
	Labels []string `json:"labels,omitempty"`
	// Features names the inputs, if the training set had names.
	Features []string `json:"features,omitempty"`
	// Inputs is the length of the feature vectors.
	Inputs int `json:"inputs"`
	// Outputs is the number of raw scores: 1 for regression and two
	// classes, one per class otherwise.
	Outputs int `json:"outputs"`
	// Base is the starting score per output.
	Base []float64 `json:"base"`
	// Trees adds up to the scores; tree i belongs to output i % Outputs.
	// The learning rate is already applied to the leaf values.
	Trees []Tree `json:"trees"`
	// Gain is the total loss reduction of the splits on each feature, a
	// measure of feature importance.
	Gain []float64 `json:"gain"`
	// Rounds is the number of boosting rounds kept, BestLoss the
	// validation loss there (0 without a validation set).
	Rounds   int     `json:"rounds"`
	BestLoss float64 `json:"best_loss"`
	// Loss and Alpha are the loss of a regression model and its quantile
	// level (see Config.Loss); empty for squared error.
	Loss  Loss    `json:"loss,omitempty"`
	Alpha float64 `json:"alpha,omitempty"`
	// Monotone is the constraint per feature the model was trained with
	// (see Config.Monotone), nil without one.
	Monotone []int `json:"monotone,omitempty"`

	// flat holds all trees in a compact form for prediction, built by Fit
	// and Validate: nodes in preorder, so a left child follows its parent.
	flat  []flatNode
	roots []int32
}

// flatNode is 16 bytes, four per cache line. For a leaf, feature is -1 and
// value the leaf value; otherwise value is the threshold. A split that sends
// missing values left stores -2-feature (below -1).
type flatNode struct {
	value   float64
	feature int32
	right   int32
}

// compile builds the compact form of the trees.
func (m *Model) compile() {
	n := 0
	for i := range m.Trees {
		n += len(m.Trees[i].Feature)
	}
	flat := make([]flatNode, 0, n)
	roots := make([]int32, len(m.Trees))
	var emit func(t *Tree, v int32)
	emit = func(t *Tree, v int32) {
		at := len(flat)
		if t.Feature[v] < 0 {
			flat = append(flat, flatNode{value: t.Value[v], feature: -1})
			return
		}
		f := t.Feature[v]
		if t.MissingLeft != nil && t.MissingLeft[v] {
			f = -2 - f
		}
		flat = append(flat, flatNode{value: t.Threshold[v], feature: f})
		emit(t, t.Left[v])
		flat[at].right = int32(len(flat))
		emit(t, t.Right[v])
	}
	for i := range m.Trees {
		roots[i] = int32(len(flat))
		emit(&m.Trees[i], 0)
	}
	m.flat, m.roots = flat, roots
}

// Validate checks the model, e.g. after decoding it.
func (m *Model) Validate() error {
	switch m.Task {
	case nn.Regression:
		if m.Outputs != 1 || len(m.Labels) != 0 {
			return errors.New("gbdt: regression model needs one output and no labels")
		}
	case nn.Classification:
		want := len(m.Labels)
		if want == 2 {
			want = 1
		}
		if len(m.Labels) < 2 || m.Outputs != want {
			return fmt.Errorf("gbdt: %d outputs for %d labels", m.Outputs, len(m.Labels))
		}
	default:
		return fmt.Errorf("gbdt: invalid task %v", m.Task)
	}
	if m.Inputs < 1 || len(m.Features) > 0 && len(m.Features) != m.Inputs || len(m.Gain) != m.Inputs {
		return errors.New("gbdt: invalid inputs, feature names or gain")
	}
	if err := m.validateMonotone(); err != nil {
		return err
	}
	switch {
	case m.Loss == SquaredError && m.Alpha != 0, m.Loss == Quantile && (m.Task != nn.Regression || !(m.Alpha > 0 && m.Alpha < 1)), m.Loss != SquaredError && m.Loss != Quantile:
		return fmt.Errorf("gbdt: invalid loss %v with alpha %v", m.Loss, m.Alpha)
	}
	if len(m.Base) != m.Outputs || len(m.Trees)%m.Outputs != 0 {
		return errors.New("gbdt: base scores or tree count do not match the outputs")
	}
	for _, v := range m.Base {
		if !finite(v) {
			return errors.New("gbdt: non-finite base score")
		}
	}
	for i := range m.Trees {
		if err := m.Trees[i].validate(m.Inputs); err != nil {
			return fmt.Errorf("gbdt: tree %d: %w", i, err)
		}
	}
	m.compile()
	return nil
}

// validate checks that the tree is a proper binary tree: every node except
// the root has exactly one parent, children come after their parent (so
// there are no cycles), and all values are finite.
func (m *Model) validateMonotone() error {
	if m.Monotone == nil {
		return nil
	}
	if len(m.Monotone) != m.Inputs || m.Outputs != 1 || slices.ContainsFunc(m.Monotone, func(v int) bool { return v < -1 || v > 1 }) {
		return errors.New("gbdt: invalid monotone constraints")
	}
	return nil
}

func (t *Tree) validate(inputs int) error {
	n := len(t.Feature)
	if n == 0 || len(t.Threshold) != n || len(t.Left) != n || len(t.Right) != n || len(t.Value) != n || len(t.Gain) != 0 && len(t.Gain) != n || len(t.Cover) != 0 && len(t.Cover) != n || len(t.MissingLeft) != 0 && len(t.MissingLeft) != n {
		return errors.New("arrays of different length")
	}
	for _, c := range t.Cover {
		if !(c >= 0) || math.IsInf(c, 0) {
			return errors.New("invalid cover")
		}
	}
	parents := make([]int, n)
	for i := range n {
		f := t.Feature[i]
		if f < 0 {
			if !finite(t.Value[i]) {
				return errors.New("non-finite leaf value")
			}
			continue
		}
		if int(f) >= inputs || !finite(t.Threshold[i]) {
			return fmt.Errorf("node %d has invalid feature %d or threshold", i, f)
		}
		for _, c := range []int32{t.Left[i], t.Right[i]} {
			if int(c) <= i || int(c) >= n {
				return fmt.Errorf("node %d has invalid child %d", i, c)
			}
			parents[c]++
		}
	}
	for i := 1; i < n; i++ {
		if parents[i] != 1 {
			return fmt.Errorf("node %d has %d parents", i, parents[i])
		}
	}
	return nil
}

func finite(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }

// ScoresInto writes the raw scores of x (before the link function) into
// dst, which must have Outputs entries, without allocating.
func (m *Model) ScoresInto(dst, x []float64) error {
	if len(dst) != m.Outputs {
		return fmt.Errorf("%w: dst has %d values for %d outputs", nn.ErrDimension, len(dst), m.Outputs)
	}
	if len(x) != m.Inputs {
		return fmt.Errorf("%w: input has %d values, model expects %d", nn.ErrDimension, len(x), m.Inputs)
	}
	copy(dst, m.Base)
	if len(m.roots) != len(m.Trees) {
		// not compiled, e.g. a model built by hand without Validate
		for i := range m.Trees {
			dst[i%m.Outputs] += m.Trees[i].leaf(x)
		}
		return nil
	}
	flat := m.flat
	for i, root := range m.roots {
		n := root
		for {
			nd := &flat[n]
			if nd.feature < 0 {
				if nd.feature == -1 {
					dst[i%m.Outputs] += nd.value
					break
				}
				// missing values go left
				if v := x[-2-nd.feature]; v <= nd.value || v != v {
					n++
				} else {
					n = nd.right
				}
				continue
			}
			if x[nd.feature] <= nd.value {
				n++
			} else {
				n = nd.right
			}
		}
	}
	return nil
}

// Predict returns the predicted value of a regression model.
func (m *Model) Predict(x []float64) (float64, error) {
	if m.Task != nn.Regression {
		return 0, errors.New("gbdt: Predict needs a regression model, use Classify or Probabilities")
	}
	var v [1]float64
	err := m.ScoresInto(v[:], x)
	return v[0], err
}

// ProbabilitiesInto writes the class probabilities of x into dst, which
// must have one entry per label, without allocating.
func (m *Model) ProbabilitiesInto(dst, x []float64) error {
	if m.Task != nn.Classification {
		return errors.New("gbdt: probabilities need a classification model")
	}
	if len(dst) != len(m.Labels) {
		return fmt.Errorf("%w: dst has %d values for %d classes", nn.ErrDimension, len(dst), len(m.Labels))
	}
	if m.Outputs == 1 {
		var s [1]float64
		if err := m.ScoresInto(s[:], x); err != nil {
			return err
		}
		p := sigmoid(s[0])
		dst[0], dst[1] = 1-p, p
		return nil
	}
	if err := m.ScoresInto(dst, x); err != nil {
		return err
	}
	softmax(dst)
	return nil
}

// Probabilities returns the class probabilities of x in the order of Labels.
func (m *Model) Probabilities(x []float64) ([]float64, error) {
	p := make([]float64, len(m.Labels))
	if err := m.ProbabilitiesInto(p, x); err != nil {
		return nil, err
	}
	return p, nil
}

// Classify returns the most probable class of x.
func (m *Model) Classify(x []float64) (string, error) {
	p, err := m.Probabilities(x)
	if err != nil {
		return "", err
	}
	return m.Labels[nn.ArgMax(p)], nil
}

// Evaluate predicts every sample of a set and records the results. For
// classification, the set's labels must match the model's; threshold is
// the maximum error of a correct regression prediction.
func (m *Model) Evaluate(set *learn.Set, threshold float64) (*evaluation.Evaluation, error) {
	if set == nil || set.Task != m.Task {
		return nil, errors.New("gbdt: set has another task")
	}
	if m.Task == nn.Classification && !slices.Equal(set.Labels, m.Labels) {
		return nil, fmt.Errorf("gbdt: set labels %v differ from model labels %v", set.Labels, m.Labels)
	}
	e := evaluation.New(m.Task, m.Labels)
	e.Threshold = threshold
	p := make([]float64, max(len(m.Labels), 1))
	for i, s := range set.Samples {
		if m.Task == nn.Regression {
			v, err := m.Predict(s.Vector)
			if err != nil {
				return nil, fmt.Errorf("gbdt: sample %d: %w", i, err)
			}
			e.AddRegression(s.Value, v)
			continue
		}
		if err := m.ProbabilitiesInto(p, s.Vector); err != nil {
			return nil, fmt.Errorf("gbdt: sample %d: %w", i, err)
		}
		e.Add(s.Label, m.Labels[nn.ArgMax(p)])
		if err := e.AddScores(p, s.Class); err != nil {
			return nil, err
		}
	}
	return e, nil
}

// Importance returns the gain of every feature as a share of the total,
// largest first, with the feature names if the model has them.
func (m *Model) Importance() []FeatureGain {
	var total float64
	for _, g := range m.Gain {
		total += g
	}
	out := make([]FeatureGain, len(m.Gain))
	for j, g := range m.Gain {
		out[j] = FeatureGain{Index: j, Gain: g}
		if total > 0 {
			out[j].Share = g / total
		}
		if len(m.Features) == len(m.Gain) {
			out[j].Name = m.Features[j]
		}
	}
	slices.SortStableFunc(out, func(a, b FeatureGain) int {
		switch {
		case a.Gain > b.Gain:
			return -1
		case a.Gain < b.Gain:
			return 1
		}
		return 0
	})
	return out
}

// FeatureGain is the importance of one feature.
type FeatureGain struct {
	// Index is the position of the feature in the input vector.
	Index int
	// Name is the feature name, if the training set had names.
	Name string
	// Gain is the total loss reduction of its splits, Share its part of all gain.
	Gain, Share float64
}

func sigmoid(x float64) float64 { return 1 / (1 + math.Exp(-x)) }

func softmax(v []float64) {
	mx := math.Inf(-1)
	for _, x := range v {
		mx = max(mx, x)
	}
	var sum float64
	for i, x := range v {
		v[i] = math.Exp(x - mx)
		sum += v[i]
	}
	for i := range v {
		v[i] /= sum
	}
}
