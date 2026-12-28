package onnx

import (
	"errors"
	"math"
	"strings"
	"testing"
)

// stump is one tree: node 0 splits feature 0 at 0.5 into the leaves 1
// and 2.
func stump() *onnxTrees {
	return &onnxTrees{
		treeIDs: []int64{0, 0, 0}, nodeIDs: []int64{0, 1, 2}, features: []int64{0, 0, 0},
		yes: []int64{1, 0, 0}, no: []int64{2, 0, 0}, modes: []string{"BRANCH_LEQ", "LEAF", "LEAF"},
		values: []float64{0.5, 0, 0},
		wTree:  []int64{0, 0}, wNode: []int64{1, 2}, wID: []int64{0, 0}, weights: []float64{1, 2},
	}
}

// regressorFile writes input [N, 2] → TreeEnsembleRegressor with the
// attributes of e and extra ones.
func regressorFile(e *onnxTrees, extra ...attr) []byte {
	g := newFGraph()
	g.input("input", typeFloat, 2)
	g.mlop("TreeEnsembleRegressor", []string{"input"}, []string{"value"}, append(e.attrs("target_"), extra...)...)
	g.output("value", typeFloat, 1)
	return g.bytes()
}

func TestReadTreeRefusals(t *testing.T) {
	change := func(fn func(e *onnxTrees)) *onnxTrees { e := stump(); fn(e); return e }
	for _, c := range []struct {
		name, want string
		file       []byte
	}{
		{"missing tracks", "nodes_missing_value_tracks_true has 1 values", regressorFile(stump(), ais("nodes_missing_value_tracks_true", []int64{1}))},
		{"negative feature", "splits on feature -1", regressorFile(change(func(e *onnxTrees) { e.features[0] = -1 }))},
		{"weight of a far target", "weight for target", regressorFile(change(func(e *onnxTrees) { e.wID[0] = 1 << 21 }))},
		{"no targets", "has 0 targets", regressorFile(stump(), ai("n_targets", 0))},
		{"base values", "2 base values for 1 scores", regressorFile(change(func(e *onnxTrees) { e.base = []float64{1, 2} }))},
		{"infinite base", "base value", regressorFile(change(func(e *onnxTrees) { e.base = []float64{math.Inf(1)} }))},
		{"two roots", "has 2 roots", regressorFile(change(func(e *onnxTrees) {
			e.treeIDs, e.nodeIDs, e.features = append(e.treeIDs, 0), append(e.nodeIDs, 3), append(e.features, 0)
			e.modes, e.values = append(e.modes, "LEAF"), append(e.values, 0)
			e.yes, e.no = append(e.yes, 0), append(e.no, 0)
		}))},
		{"too deep", "too deep or has a cycle", regressorFile(chain(1002))},
	} {
		_, _, err := readAs("model", c.file)
		if !errors.Is(err, ErrUnsupported) || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: got %v, want %q", c.name, err, c.want)
		}
	}
	// the classifier read at its label
	g := newFGraph()
	g.input("input", typeFloat, 2)
	e := stump()
	g.mlop("TreeEnsembleClassifier", []string{"input"}, []string{"label", "probabilities"}, append(e.attrs("class_"), ais("classlabels_int64s", []int64{0, 1}))...)
	g.output("label", typeFloat, 1)
	if _, _, err := readAs("model", g.bytes()); !errors.Is(err, ErrUnsupported) || !strings.Contains(err.Error(), "not the label") {
		t.Errorf("classifier at its label: %v", err)
	}
}

// chain is one tree of n splits, each with a leaf on its yes side.
func chain(n int) *onnxTrees {
	e := &onnxTrees{}
	for i := range n {
		split, leaf := int64(2*i), int64(2*i+1)
		next := int64(2*i + 2)
		e.treeIDs = append(e.treeIDs, 0, 0)
		e.nodeIDs = append(e.nodeIDs, split, leaf)
		e.features = append(e.features, 0, 0)
		e.modes = append(e.modes, "BRANCH_LEQ", "LEAF")
		e.values = append(e.values, float64(i), 0)
		e.yes = append(e.yes, leaf, 0)
		e.no = append(e.no, next, 0)
		e.wTree, e.wNode, e.wID, e.weights = append(e.wTree, 0), append(e.wNode, leaf), append(e.wID, 0), append(e.weights, 1)
	}
	last := int64(2 * n)
	e.treeIDs, e.nodeIDs, e.features = append(e.treeIDs, 0), append(e.nodeIDs, last), append(e.features, 0)
	e.modes, e.values, e.yes, e.no = append(e.modes, "LEAF"), append(e.values, 0), append(e.yes, 0), append(e.no, 0)
	e.wTree, e.wNode, e.wID, e.weights = append(e.wTree, 0), append(e.wNode, last), append(e.wID, 0), append(e.weights, 1)
	return e
}
