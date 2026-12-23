package onnx

import (
	"bytes"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-learn/gbdt"
	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/nn"
)

// TestMissingExport checks that the side of missing values survives the
// export: nodes_missing_value_tracks_true, read back the same.
func TestMissingExport(t *testing.T) {
	rng := rand.New(rand.NewPCG(9, 9))
	set := learn.NewSet(nn.Regression)
	set.Missing = true
	for range 3000 {
		x := []float64{rng.Float64()*4 - 2, rng.Float64()*4 - 2}
		y := 3*x[0] + x[1]*x[1]
		if x[0] > 1 && rng.Float64() < 0.8 {
			x[0] = math.NaN()
		}
		if rng.Float64() < 0.2 {
			x[1] = math.NaN()
		}
		_ = set.Add(learn.NewRegressionSample(x, y))
	}
	m, err := gbdt.Fit(set, gbdt.Config{Seed: 1, Trees: 50})
	if err != nil {
		t.Fatal(err)
	}
	var b bytes.Buffer
	if err := GBDT(&b, m); err != nil {
		t.Fatal(err)
	}
	if !bytes.Contains(b.Bytes(), []byte("nodes_missing_value_tracks_true")) {
		t.Fatal("no missing-value side in the export")
	}
	got, err := ReadGBDT(&b)
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range set.Samples[:500] {
		p, _ := m.Predict(s.Vector)
		q, _ := got.Predict(s.Vector)
		if math.Abs(p-q) > 1e-4*(1+math.Abs(p)) {
			t.Fatalf("%v: %v before, %v after the export", s.Vector, p, q)
		}
	}
	// a model without missing values exports as before
	full, _ := gbdt.Fit(regSet(300, 3, 1), gbdt.Config{Trees: 5})
	b.Reset()
	if err := GBDT(&b, full); err != nil {
		t.Fatal(err)
	}
	if bytes.Contains(b.Bytes(), []byte("nodes_missing_value_tracks_true")) {
		t.Fatal("missing-value side in the export of a model without")
	}
}

// TestMissingBuild checks the side of NaN for every split mode, with the
// missing values on yes and on no.
func TestMissingBuild(t *testing.T) {
	for _, mode := range []string{"BRANCH_LEQ", "BRANCH_LT", "BRANCH_GTE", "BRANCH_GT"} {
		for _, missYes := range []bool{false, true} {
			tr := &onnxTree{nodes: map[int64]*treeNode{
				0: {feature: 0, mode: mode, value: 0.5, yes: 1, no: 2, known: true, missYes: missYes},
				1: {mode: "LEAF", known: true, weights: map[int64]float64{0: 10}},
				2: {mode: "LEAF", known: true, weights: map[int64]float64{0: 20}},
			}}
			d := &treeDraft{double: true}
			out, err := d.build(tr, func(w map[int64]float64) float64 { return w[0] }, nil)
			if err != nil {
				t.Fatal(err)
			}
			m := &gbdt.Model{Task: nn.Regression, Inputs: 1, Outputs: 1, Base: []float64{0}, Gain: []float64{0}, Trees: []gbdt.Tree{out}}
			if err := m.Validate(); err != nil {
				t.Fatal(err)
			}
			want := 20.0
			if missYes {
				want = 10
			}
			if p, _ := m.Predict([]float64{math.NaN()}); p != want {
				t.Errorf("%s, missing on yes %v: NaN gives %v, want %v", mode, missYes, p, want)
			}
		}
	}
}

func TestCategoricalExportRefused(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 3))
	set := learn.NewSet(nn.Regression)
	for range 1000 {
		c := rng.IntN(10)
		_ = set.Add(learn.NewRegressionSample([]float64{float64(c), rng.Float64()}, float64(c%3)))
	}
	m, err := gbdt.Fit(set, gbdt.Config{Trees: 10, Categorical: []int{0}})
	if err != nil {
		t.Fatal(err)
	}
	if err := GBDT(&bytes.Buffer{}, m); err == nil {
		t.Fatal("categorical splits exported")
	}
}
