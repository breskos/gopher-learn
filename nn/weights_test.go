package nn

import (
	"context"
	"math"
	"math/rand/v2"
	"testing"
)

// TestTrainBatchWeighted checks that a sample of weight 2 counts like two
// copies: one SGD step on [a·2, b] with learning rate 2r equals one step on
// [a, a, b] with learning rate 3r, because both average over the batch.
func TestTrainBatchWeighted(t *testing.T) {
	for _, hidden := range []int{4, 40} { // per sample and batched
		for _, out := range []Activation{Softmax, Linear} {
			cfg := Config{Inputs: 8, Hidden: []int{hidden}, Outputs: 3, HiddenActivation: Tanh, OutputActivation: out, Rand: rand.New(rand.NewPCG(1, 2))}
			a, err := New(cfg)
			if err != nil {
				t.Fatal(err)
			}
			b := a.Clone()
			rng := rand.New(rand.NewPCG(3, 4))
			x := func() []float64 {
				v := make([]float64, 8)
				for i := range v {
					v[i] = rng.NormFloat64()
				}
				return v
			}
			x1, x2 := x(), x()
			y1, y2 := []float64{1, 0, 0}, []float64{0, 0, 1}
			if out == Linear {
				y1, y2 = []float64{0.5, -1, 2}, []float64{1, 1, 0}
			}
			lw, err := a.TrainBatchWeighted([][]float64{x1, x2}, [][]float64{y1, y2}, []float64{2, 1}, Step{Optimizer: SGD(), LearningRate: 0.02})
			if err != nil {
				t.Fatal(err)
			}
			ld, err := b.TrainBatchWith([][]float64{x1, x1, x2}, [][]float64{y1, y1, y2}, Step{Optimizer: SGD(), LearningRate: 0.03})
			if err != nil {
				t.Fatal(err)
			}
			// the losses are means over 2 and 3 samples of the same sum
			if math.Abs(lw*2-ld*3) > 1e-12 {
				t.Errorf("hidden %d %v: loss %v·2 against %v·3", hidden, out, lw, ld)
			}
			for i := range a.Layers {
				for j, w := range a.Layers[i].Weights {
					if d := math.Abs(w - b.Layers[i].Weights[j]); d > 1e-12 {
						t.Fatalf("hidden %d %v: layer %d weight %d differs by %g", hidden, out, i, j, d)
					}
				}
			}
		}
	}
	n, _ := New(Config{Inputs: 1, Hidden: []int{2}, Outputs: 1})
	for _, w := range [][]float64{{1}, {-1, 1}, {math.NaN(), 1}} {
		if _, err := n.TrainBatchWeighted([][]float64{{1}, {2}}, [][]float64{{1}, {2}}, w, Step{Optimizer: SGD(), LearningRate: 0.1}); err == nil {
			t.Errorf("weights %v accepted", w)
		}
	}
}

// TestFitWeights checks that Fit scales the weights to a mean of 1: weights
// that are all 3 train exactly like no weights, and that a weighted
// validation loss is the weighted mean.
func TestFitWeights(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 6))
	var d Data
	for range 60 {
		x := []float64{rng.NormFloat64(), rng.NormFloat64()}
		d.X = append(d.X, x)
		d.Y = append(d.Y, []float64{x[0] - 2*x[1]})
	}
	cfg := Config{Inputs: 2, Hidden: []int{5}, Outputs: 1, OutputActivation: Linear, Rand: rand.New(rand.NewPCG(7, 8))}
	a, _ := New(cfg)
	b := a.Clone()
	fit := FitConfig{Epochs: 5, BatchSize: 8, LearningRate: 0.05}
	fit.Rand = rand.New(rand.NewPCG(9, 9))
	if _, err := Fit(context.Background(), a, d, Data{}, fit); err != nil {
		t.Fatal(err)
	}
	w := d
	w.W = make([]float64, len(d.X))
	for i := range w.W {
		w.W[i] = 3
	}
	fit.Rand = rand.New(rand.NewPCG(9, 9))
	if _, err := Fit(context.Background(), b, w, Data{}, fit); err != nil {
		t.Fatal(err)
	}
	for i := range a.Layers {
		for j, v := range a.Layers[i].Weights {
			if v != b.Layers[i].Weights[j] {
				t.Fatalf("weights 3 train differently: layer %d weight %d %v %v", i, j, v, b.Layers[i].Weights[j])
			}
		}
	}
	// weighted validation loss: weights 1 and 3 on two samples
	val := Data{X: d.X[:2], Y: d.Y[:2], W: []float64{1, 3}}
	l0, _ := a.Loss(d.X[:1], d.Y[:1])
	l1, _ := a.Loss(d.X[1:2], d.Y[1:2])
	got, err := a.loss(val.X, val.Y, val.W)
	if err != nil || math.Abs(got-(l0+3*l1)/4) > 1e-12 {
		t.Errorf("weighted loss %v, want %v (%v)", got, (l0+3*l1)/4, err)
	}
	// validation weights all 0: the plain mean
	plain, _ := a.loss(val.X, val.Y, nil)
	if got, err := a.loss(val.X, val.Y, []float64{0, 0}); err != nil || got != plain {
		t.Errorf("weights 0: loss %v, plain %v (%v)", got, plain, err)
	}
	for _, bad := range []Data{{X: d.X, Y: d.Y, W: []float64{1}}, {X: d.X[:1], Y: d.Y[:1], W: []float64{0}}, {X: d.X[:1], Y: d.Y[:1], W: []float64{-1}}} {
		if _, err := Fit(context.Background(), a, bad, Data{}, fit); err == nil {
			t.Errorf("weights %v accepted", bad.W)
		}
	}
	for _, w := range [][]float64{{-1, 1}, {math.NaN(), 1}, {math.Inf(1), 1}} {
		if _, err := Fit(context.Background(), a, d, Data{X: d.X[:2], Y: d.Y[:2], W: w}, fit); err == nil {
			t.Errorf("validation weights %v accepted", w)
		}
	}
}
