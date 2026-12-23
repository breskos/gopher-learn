package gbdt

import (
	"errors"
	"fmt"
	"math"

	"github.com/breskos/gopher-learn/nn"
)

// ErrNoCover is returned by Contributions for a model whose trees have no
// Cover, such as models saved before v0.15 or read from ONNX: train it
// again, or call SetCover with samples like the training data.
var ErrNoCover = errors.New("gbdt: the trees have no cover; train the model again or call SetCover to explain it")

// Contributions explains the raw score of one output for x with TreeSHAP
// (Lundberg et al. 2020): phi[j] is the part of the score that feature j
// contributes, and base, the mean score over the training data, plus all of
// phi is exactly the score (see ScoresInto). The values are Shapley values
// of the expected score given the features known so far, with the
// expectation taken over the training samples as the trees split them
// (Cover). output is 0 for regression and two classes (the log-odds of the
// second class), else the class.
func (m *Model) Contributions(x []float64, output int) (base float64, phi []float64, err error) {
	if len(x) != m.Inputs {
		return 0, nil, fmt.Errorf("%w: input has %d values, model expects %d", nn.ErrDimension, len(x), m.Inputs)
	}
	if output < 0 || output >= m.Outputs {
		return 0, nil, fmt.Errorf("gbdt: output %d of %d", output, m.Outputs)
	}
	phi = make([]float64, m.Inputs)
	base = m.Base[output]
	var path []pathElem
	for i := output; i < len(m.Trees); i += m.Outputs {
		t := &m.Trees[i]
		if len(t.Cover) != len(t.Feature) || t.Cover[0] <= 0 {
			return 0, nil, ErrNoCover
		}
		base += t.expected(0)
		if d := t.Depth(); len(path) < (d+3)*(d+4)/2 {
			path = make([]pathElem, (d+3)*(d+4)/2)
		}
		t.shap(x, phi, 0, 0, path, 1, 1, -1)
	}
	return base, phi, nil
}

// expected returns the mean of the leaves below node n, weighted by cover.
func (t *Tree) expected(n int32) float64 {
	if t.Feature[n] < 0 {
		return t.Value[n]
	}
	l, r := t.Left[n], t.Right[n]
	return (t.Cover[l]*t.expected(l) + t.Cover[r]*t.expected(r)) / (t.Cover[l] + t.Cover[r])
}

// pathElem is one feature on the path of TreeSHAP: the share of the
// training samples that follow the path (zero) and whether x follows it
// (one), and the weight of the permutations.
type pathElem struct {
	feature   int32
	zero, one float64
	weight    float64
}

// shap is the recursion of TreeSHAP (Algorithm 2 of Lundberg et al.). The
// path of a node lives in buf right after the path of its parent.
func (t *Tree) shap(x, phi []float64, n int32, depth int, parent []pathElem, zero, one float64, feature int32) {
	path := parent[depth+1:]
	copy(path[:depth+1], parent[:depth+1])
	extend(path, depth, zero, one, feature)
	f := t.Feature[n]
	if f < 0 {
		for i := 1; i <= depth; i++ {
			w := unwoundSum(path, depth, i)
			e := path[i]
			phi[e.feature] += w * (e.one - e.zero) * t.Value[n]
		}
		return
	}
	hot, cold := t.Left[n], t.Right[n]
	if x[f] > t.Threshold[n] {
		hot, cold = cold, hot
	}
	inZero, inOne := 1.0, 1.0
	k := 0
	for ; k <= depth; k++ {
		if path[k].feature == f {
			break
		}
	}
	if k <= depth {
		// the feature was split on before: undo it, the fractions multiply
		inZero, inOne = path[k].zero, path[k].one
		unwind(path, depth, k)
		depth--
	}
	cover := t.Cover[n]
	t.shap(x, phi, hot, depth+1, path, inZero*t.Cover[hot]/cover, inOne, f)
	t.shap(x, phi, cold, depth+1, path, inZero*t.Cover[cold]/cover, 0, f)
}

func extend(path []pathElem, depth int, zero, one float64, feature int32) {
	w := 0.0
	if depth == 0 {
		w = 1
	}
	path[depth] = pathElem{feature: feature, zero: zero, one: one, weight: w}
	d := float64(depth + 1)
	for i := depth - 1; i >= 0; i-- {
		path[i+1].weight += one * path[i].weight * float64(i+1) / d
		path[i].weight = zero * path[i].weight * float64(depth-i) / d
	}
}

func unwind(path []pathElem, depth, k int) {
	one, zero := path[k].one, path[k].zero
	next := path[depth].weight
	d := float64(depth + 1)
	for i := depth - 1; i >= 0; i-- {
		if one != 0 {
			tmp := path[i].weight
			path[i].weight = next * d / (float64(i+1) * one)
			next = tmp - path[i].weight*zero*float64(depth-i)/d
		} else {
			path[i].weight = path[i].weight * d / (zero * float64(depth-i))
		}
	}
	for i := k; i < depth; i++ {
		path[i].feature, path[i].zero, path[i].one = path[i+1].feature, path[i+1].zero, path[i+1].one
	}
}

// unwoundSum returns the total weight of the path without element k.
func unwoundSum(path []pathElem, depth, k int) float64 {
	one, zero := path[k].one, path[k].zero
	next := path[depth].weight
	d := float64(depth + 1)
	var total float64
	for i := depth - 1; i >= 0; i-- {
		if one != 0 {
			tmp := next * d / (float64(i+1) * one)
			total += tmp
			next = path[i].weight - tmp*zero*float64(depth-i)/d
		} else if zero != 0 {
			total += path[i].weight / zero / (float64(depth-i) / d)
		}
	}
	return total
}

// SetCover sets the Cover of every tree from the samples x, the data that
// explanations take the expectation over: the number of samples (or their
// weight, if weights is not nil) that reach every node. Models that come
// without covers, read from ONNX for example, can be explained after it.
// A leaf no sample reaches gets a weight of 10⁻⁹ of the total, so that
// every node keeps a positive cover. x must not be empty.
func (m *Model) SetCover(x [][]float64, weights []float64) error {
	if len(x) == 0 {
		return errors.New("gbdt: SetCover needs samples")
	}
	if weights != nil && len(weights) != len(x) {
		return fmt.Errorf("%w: %d weights for %d samples", nn.ErrDimension, len(weights), len(x))
	}
	var total float64
	for i, v := range x {
		if len(v) != m.Inputs {
			return fmt.Errorf("%w: sample %d has %d values, model expects %d", nn.ErrDimension, i, len(v), m.Inputs)
		}
		w := 1.0
		if weights != nil {
			w = weights[i]
			if !(w >= 0) || math.IsInf(w, 1) {
				return fmt.Errorf("gbdt: weight %v of sample %d", w, i)
			}
		}
		total += w
	}
	if !(total > 0) {
		return errors.New("gbdt: SetCover needs samples with positive weight")
	}
	for ti := range m.Trees {
		t := &m.Trees[ti]
		cover := make([]float64, len(t.Feature))
		for i, v := range x {
			w := 1.0
			if weights != nil {
				w = weights[i]
			}
			n := int32(0)
			for t.Feature[n] >= 0 {
				if v[t.Feature[n]] <= t.Threshold[n] {
					n = t.Left[n]
				} else {
					n = t.Right[n]
				}
			}
			cover[n] += w
		}
		// leaves without samples get a tiny weight; splits sum their children
		var sum func(n int32) float64
		sum = func(n int32) float64 {
			if t.Feature[n] < 0 {
				if cover[n] == 0 {
					cover[n] = 1e-9 * total
				}
				return cover[n]
			}
			cover[n] = sum(t.Left[n]) + sum(t.Right[n])
			return cover[n]
		}
		sum(0)
		t.Cover = cover
	}
	return nil
}
