package gbdt

import (
	"errors"
	"fmt"

	"github.com/breskos/gopher-learn/nn"
)

// ErrNoCover is returned by Contributions for a model whose trees have no
// Cover, such as models saved before v0.15: train it again to explain it.
var ErrNoCover = errors.New("gbdt: the trees have no cover; train the model again to explain it")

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
