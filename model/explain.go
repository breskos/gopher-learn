package model

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"

	"github.com/breskos/gopher-learn/gbdt"
	"github.com/breskos/gopher-learn/nn"
)

// Explanation says how much every column of a record moved one prediction:
// Base plus the Value of all Contributions is Value, up to rounding.
type Explanation struct {
	// Label is the class whose score is explained, the class Predict
	// returns; empty for regression.
	Label string `json:"label,omitempty"`
	// Scale is what Base and Value are: "value" (the prediction of a
	// regression), "log-odds" of Label (trees and logistic regression with
	// two classes), "score" (the class score before the softmax of trees
	// and logistic regression with more classes) or "probability" of Label
	// (networks and ensembles). Calibration and thresholds are not part of
	// it.
	Scale string `json:"scale"`
	// Base is the output without knowing the record: for trees the mean
	// output over the training records, for the other models the output for
	// the mean of the training features.
	Base float64 `json:"base"`
	// Value is the output explained, on Scale.
	Value float64 `json:"value"`
	// Contributions holds one entry per column the model reads, in the
	// order of the columns: the part of Value - Base that the column is
	// responsible for, all features of the column (indicators, encodings,
	// parts) together.
	Contributions []Contribution `json:"contributions"`
	// Exact reports whether the contributions are exact Shapley values (see
	// Model.Explain) rather than an estimate from sampled orders.
	Exact bool `json:"exact"`
}

// Contribution is the part of a prediction one column is responsible for;
// positive values raise it.
type Contribution struct {
	Column string  `json:"column"`
	Value  float64 `json:"value"`
}

// exactColumns is the largest number of columns whose Shapley values
// Explain computes over all subsets of them; with more it samples orders.
const exactColumns = 10

// explainPermutations is the number of orders of the columns Explain
// samples for more than exactColumns columns, half of them reversed.
const explainPermutations = 64

// ErrNoMeans is returned by Explain for a model trained before v0.15 that
// needs the means of its features (every learner but trees): train it
// again, or call SetBackground with records like the training data.
var ErrNoMeans = errors.New("model: the model has no feature means; train it again or call SetBackground to explain it")

// hint is an error with its own message that still matches the error it
// replaces with errors.Is.
type hint struct {
	msg string
	err error
}

func (h hint) Error() string { return h.msg }
func (h hint) Unwrap() error { return h.err }

// Explain says how much every column contributed to the prediction of a
// record, as Shapley values that add up to the prediction (see
// Explanation).
//
// Trees are explained exactly with TreeSHAP: the expected output when only
// some columns are known is taken over the training records as the trees
// split them. Linear and logistic regression are explained exactly too: a
// column contributes its coefficients times the distance of its features
// to their mean. Networks and ensembles are explained against the mean of
// the training features: the contribution of a column is how much the
// output changes on average when its features take their value in the
// record instead of the mean, over the orders in which the columns could
// be revealed. With up to ten columns Explain goes through all of them
// exactly; with more it samples 64 orders with a fixed seed, so the same
// record gets the same explanation, and the contributions still add up.
//
// Only the point prediction is explained, not intervals. Explain is safe
// for concurrent use.
func (m *Model) Explain(r Record) (*Explanation, error) {
	p, err := m.Predict(r)
	if err != nil {
		return nil, err
	}
	e := &Explanation{Label: p.Label, Scale: "value"}
	cols := make([]string, len(m.Columns))
	for i, c := range m.Columns {
		cols[i] = c.Name
	}
	var phi []float64
	switch {
	case m.Ensemble != nil:
		phi, err = m.explainEnsemble(r, e)
	case m.Trees != nil:
		phi, err = m.explainTrees(r, e)
	case m.Linear != nil || m.Logistic != nil:
		phi, err = m.explainLinear(r, e)
	default:
		phi, err = m.explainNetwork(r, e)
	}
	if err != nil {
		return nil, err
	}
	e.Contributions = make([]Contribution, len(cols))
	for i, c := range cols {
		e.Contributions[i] = Contribution{Column: c, Value: phi[i]}
	}
	return e, nil
}

// featureColumns returns the index in m.Columns of every encoded feature.
func (m *Model) featureColumns() ([]int, error) {
	var out []int
	for i, c := range m.Columns {
		if c.numericPart() {
			for range c.width() {
				out = append(out, i)
			}
		}
	}
	for i, c := range m.Columns {
		for _, key := range c.encoded() {
			if m.Encoder == nil {
				return nil, fmt.Errorf("model: %v column %q without encoder", c.Kind, c.Name)
			}
			d, ok := m.Encoder.Dimensions[key]
			if !ok || d.Model == nil {
				return nil, fmt.Errorf("model: column %q is not fitted", key)
			}
			for range d.Model.Dimensions() {
				out = append(out, i)
			}
		}
	}
	return out, nil
}

// group sums the contributions of the features per column.
func (m *Model) group(phi []float64) ([]float64, error) {
	cols, err := m.featureColumns()
	if err != nil {
		return nil, err
	}
	if len(cols) != len(phi) {
		return nil, fmt.Errorf("%w: %d contributions for %d features", nn.ErrDimension, len(phi), len(cols))
	}
	out := make([]float64, len(m.Columns))
	for j, c := range cols {
		out[c] += phi[j]
	}
	return out, nil
}

// classIndex returns the index of the explained class in labels.
func classIndex(labels []string, label string) (int, error) {
	k := slices.Index(labels, label)
	if k < 0 {
		return 0, fmt.Errorf("model: class %q is not among the classes of the learner", label)
	}
	return k, nil
}

func (m *Model) explainTrees(r Record, e *Explanation) ([]float64, error) {
	x, err := m.Encode(r)
	if err != nil {
		return nil, err
	}
	output, sign := 0, 1.0
	if m.Task == nn.Classification {
		k, err := classIndex(m.Trees.Labels, e.Label)
		if err != nil {
			return nil, err
		}
		if m.Trees.Outputs == 1 {
			// one score, the log-odds of the second class
			e.Scale = "log-odds"
			if k == 0 {
				sign = -1
			}
		} else {
			e.Scale, output = "score", k
		}
	}
	base, phi, err := m.Trees.Contributions(x, output)
	if errors.Is(err, gbdt.ErrNoCover) && m.Means != nil {
		// a model whose trees lost their cover: against the means
		return m.explainNetwork(r, e)
	}
	if errors.Is(err, gbdt.ErrNoCover) {
		return nil, hint{"model: the trees have no cover; train the model again or call SetBackground to explain it", err}
	}
	if err != nil {
		return nil, err
	}
	e.Base, e.Value, e.Exact = sign*base, sign*base, true
	for j := range phi {
		phi[j] *= sign
		e.Value += phi[j]
	}
	return m.group(phi)
}

func (m *Model) explainLinear(r Record, e *Explanation) ([]float64, error) {
	if m.Means == nil {
		return nil, ErrNoMeans
	}
	x, err := m.Encode(r)
	if err != nil {
		return nil, err
	}
	var w []float64
	var b float64
	if m.Linear != nil {
		w, b = m.Linear.Weights, m.Linear.Bias
	} else {
		k, err := classIndex(m.Logistic.Labels, e.Label)
		if err != nil {
			return nil, err
		}
		w, b, e.Scale = m.Logistic.Weights[k], m.Logistic.Biases[k], "score"
		if len(m.Logistic.Labels) == 2 {
			// the log-odds: the difference of the two scores
			o := 1 - k
			w = slices.Clone(w)
			for j := range w {
				w[j] -= m.Logistic.Weights[o][j]
			}
			b -= m.Logistic.Biases[o]
			e.Scale = "log-odds"
		}
	}
	if len(w) != len(x) || len(m.Means) != len(x) {
		return nil, fmt.Errorf("%w: %d weights and %d means for %d features", nn.ErrDimension, len(w), len(m.Means), len(x))
	}
	phi := make([]float64, len(x))
	e.Base, e.Exact = b, true
	for j, wj := range w {
		e.Base += wj * m.Means[j]
		phi[j] = wj * (x[j] - m.Means[j])
	}
	e.Value = e.Base
	for _, v := range phi {
		e.Value += v
	}
	return m.group(phi)
}

// output returns the explained output of a prediction.
func output(p Prediction, label string) float64 {
	if label == "" {
		return p.Value
	}
	return p.Scores[label]
}

// masked is one model's view of the column game: the record encoded, the
// means and the column of every feature.
type masked struct {
	m        *Model
	x, means []float64
	cols     []int // index into the columns of the explained model
}

func (m *Model) masked(r Record, columns []Column) (*masked, error) {
	if m.Means == nil {
		return nil, ErrNoMeans
	}
	x, err := m.Encode(r)
	if err != nil {
		return nil, err
	}
	cols, err := m.featureColumns()
	if err != nil {
		return nil, err
	}
	if len(m.Means) != len(x) || len(cols) != len(x) {
		return nil, fmt.Errorf("%w: %d means for %d features", nn.ErrDimension, len(m.Means), len(x))
	}
	for j, c := range cols {
		k := slices.IndexFunc(columns, func(o Column) bool { return o.Name == m.Columns[c].Name })
		if k < 0 {
			return nil, fmt.Errorf("model: column %q of a member is not a column of the ensemble", m.Columns[c].Name)
		}
		cols[j] = k
	}
	return &masked{m: m, x: x, means: m.Means, cols: cols}, nil
}

// predict predicts the record with the features of the unknown columns set
// to their means.
func (v *masked) predict(known []bool, buf []float64) (Prediction, error) {
	for j, c := range v.cols {
		if known[c] {
			buf[j] = v.x[j]
		} else {
			buf[j] = v.means[j]
		}
	}
	return v.m.predictEncoded(buf)
}

func (m *Model) explainNetwork(r Record, e *Explanation) ([]float64, error) {
	v, err := m.masked(r, m.Columns)
	if err != nil {
		return nil, err
	}
	if m.Task == nn.Classification {
		e.Scale = "probability"
	}
	buf := make([]float64, len(v.x))
	return shapley(len(m.Columns), e, func(known []bool) (float64, error) {
		p, err := v.predict(known, buf)
		return output(p, e.Label), err
	})
}

func (m *Model) explainEnsemble(r Record, e *Explanation) ([]float64, error) {
	members := make([]*masked, len(m.Ensemble.Members))
	bufs := make([][]float64, len(members))
	for k, member := range m.Ensemble.Members {
		var err error
		if members[k], err = member.masked(r, m.Columns); err != nil {
			return nil, err
		}
		bufs[k] = make([]float64, len(members[k].x))
	}
	if m.Task == nn.Classification {
		e.Scale = "probability"
	}
	preds := make([]Prediction, len(members))
	return shapley(len(m.Columns), e, func(known []bool) (float64, error) {
		for k, v := range members {
			p, err := v.predict(known, bufs[k])
			if err != nil {
				return 0, err
			}
			if preds[k], err = v.m.finish(p); err != nil {
				return 0, err
			}
		}
		p, err := m.Ensemble.Combine(preds)
		return output(p, e.Label), err
	})
}

// shapley computes the Shapley values of n columns for the game value, the
// output with the known columns: over all subsets for up to exactColumns
// columns, else from explainPermutations sampled orders (half of them the
// reverse of the other half). It sets the base, the value and Exact of e.
func shapley(n int, e *Explanation, value func(known []bool) (float64, error)) ([]float64, error) {
	phi := make([]float64, n)
	known := make([]bool, n)
	base, err := value(known)
	if err != nil {
		return nil, err
	}
	for i := range known {
		known[i] = true
	}
	full, err := value(known)
	if err != nil {
		return nil, err
	}
	e.Base, e.Value = base, full
	if n == 0 {
		e.Exact = true
		return phi, nil
	}
	if n <= exactColumns {
		e.Exact = true
		v := make([]float64, 1<<n)
		for s := range v {
			for i := range known {
				known[i] = s&(1<<i) != 0
			}
			if v[s], err = value(known); err != nil {
				return nil, err
			}
		}
		// weight[k] = k! (n-k-1)! / n!
		weight := make([]float64, n)
		for k := range n {
			w := 1.0 / float64(n)
			for j := 1; j <= k; j++ {
				w *= float64(j) / float64(n-j)
			}
			weight[k] = w
		}
		for s := range v {
			size := popcount(s)
			for i := range n {
				if s&(1<<i) == 0 {
					phi[i] += weight[size] * (v[s|1<<i] - v[s])
				}
			}
		}
		return phi, nil
	}
	rng := rand.New(rand.NewPCG(1, 2))
	order := make([]int, n)
	for i := range order {
		order[i] = i
	}
	for t := range explainPermutations {
		if t%2 == 0 {
			rng.Shuffle(n, func(i, j int) { order[i], order[j] = order[j], order[i] })
		} else {
			slices.Reverse(order)
		}
		clear(known)
		prev := base
		for k, i := range order {
			known[i] = true
			cur := full
			if k < n-1 {
				if cur, err = value(known); err != nil {
					return nil, err
				}
			}
			phi[i] += (cur - prev) / explainPermutations
			prev = cur
		}
	}
	return phi, nil
}

func popcount(s int) int {
	c := 0
	for ; s != 0; s &= s - 1 {
		c++
	}
	return c
}

// SetBackground sets what Explain compares a record with, from records:
// Means, the mean of every encoded feature, and for trees the share of the
// records that reaches every node (gbdt.Tree.Cover). Training sets both
// from the training records; models without them, such as models read from
// ONNX or saved before v0.15, can be explained after SetBackground with
// records like the training data. The records need the input columns, not
// the target. For an ensemble it sets the background of every member.
func (m *Model) SetBackground(records []Record) error {
	if len(records) == 0 {
		return errors.New("model: SetBackground needs records")
	}
	if m.Ensemble != nil {
		for i, member := range m.Ensemble.Members {
			if err := member.SetBackground(records); err != nil {
				return fmt.Errorf("model: member %d: %w", i, err)
			}
		}
		return nil
	}
	x := make([][]float64, len(records))
	for i, r := range records {
		v, err := m.Encode(r)
		if err != nil {
			return fmt.Errorf("model: record %d: %w", i, err)
		}
		x[i] = v
	}
	means, counts := make([]float64, len(x[0])), make([]float64, len(x[0]))
	for _, v := range x {
		for j, f := range v {
			if !math.IsNaN(f) { // a missing value of a column with Gaps
				means[j] += f
				counts[j]++
			}
		}
	}
	for j := range means {
		if counts[j] > 0 {
			means[j] /= counts[j]
		}
	}
	if m.Trees != nil {
		if err := m.Trees.SetCover(x, nil); err != nil {
			return err
		}
	}
	m.Means = means
	return nil
}
