package nn

import (
	"math"
	"testing"
)

// TestDiagnoseEdges diagnoses empty, ragged and non-finite inputs and
// histories of one epoch: findings, never a panic.
func TestDiagnoseEdges(t *testing.T) {
	net, err := New(Config{Inputs: 2, Hidden: []int{3}, Outputs: 2})
	if err != nil {
		t.Fatal(err)
	}
	nan := math.NaN()
	for name, c := range map[string]struct {
		n    *Network
		h    *History
		data Data
	}{
		"nothing":           {},
		"no network":        {h: &History{Epochs: []EpochStats{{TrainLoss: 1}}}, data: Data{X: [][]float64{{1, 2}}, Y: [][]float64{{1, 0}}}},
		"one epoch":         {n: net, h: &History{Epochs: []EpochStats{{TrainLoss: 1, ValLoss: 2}}}},
		"nan epochs":        {n: net, h: &History{Epochs: []EpochStats{{TrainLoss: nan, ValLoss: nan}, {TrainLoss: nan}}}},
		"ragged rows":       {n: net, data: Data{X: [][]float64{{1, 2}, {1}, {1, 2, 3}}, Y: [][]float64{{1, 0}, {0, 1}, {1, 0}}}},
		"nan inputs":        {n: net, data: Data{X: [][]float64{{nan, 2}, {1, math.Inf(1)}}, Y: [][]float64{{1, 0}, {0, 1}}}},
		"no targets":        {n: net, data: Data{X: [][]float64{{1, 2}, {3, 4}}}},
		"short targets":     {n: net, data: Data{X: [][]float64{{1, 2}, {3, 4}}, Y: [][]float64{{1}, {}}}},
		"wrong width":       {n: net, data: Data{X: [][]float64{{1, 2, 3}}, Y: [][]float64{{1, 0}}}},
		"empty rows":        {n: net, data: Data{X: [][]float64{{}, {}}, Y: [][]float64{{1, 0}, {0, 1}}}},
		"best out of range": {n: net, h: &History{Epochs: []EpochStats{{TrainLoss: 1}, {TrainLoss: 0.5}}, BestEpoch: 7}},
	} {
		func() {
			defer func() {
				if p := recover(); p != nil {
					t.Errorf("%s: panic %v", name, p)
				}
			}()
			_ = Diagnose(c.n, c.h, c.data)
		}()
	}
}

// TestDiagnoseSignedTargets: one output for two classes with targets -1
// and 1, as tanh networks use.
func TestDiagnoseSignedTargets(t *testing.T) {
	net, err := New(Config{Inputs: 1, Outputs: 1})
	if err != nil {
		t.Fatal(err)
	}
	net.Labels = []string{"no", "yes"}
	ys := [][]float64{{-1}, {1}, {-1}, {-1}, {-1}, {-1}, {-1}, {-1}, {-1}, {-1}}
	xs := make([][]float64, len(ys))
	for i := range xs {
		xs[i] = []float64{float64(i)}
	}
	defer func() {
		if p := recover(); p != nil {
			t.Fatalf("panic %v", p)
		}
	}()
	var imbalanced bool
	for _, f := range Diagnose(net, nil, Data{X: xs, Y: ys}) {
		imbalanced = imbalanced || f.Check == "imbalanced"
	}
	if !imbalanced {
		t.Error("one yes in ten: not imbalanced")
	}
}
