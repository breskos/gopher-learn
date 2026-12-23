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

// TestMonotoneExport checks that a constrained model is still monotone
// after the export to ONNX, with float32 thresholds and leaves, as read back.
func TestMonotoneExport(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 7))
	set := learn.NewSet(nn.Regression)
	for range 3000 {
		x := []float64{rng.Float64()*4 - 2, rng.Float64()*4 - 2}
		y := 2*x[0] + math.Sin(5*x[0]) - x[1] + 0.6*math.Sin(6*x[1]) + 0.2*rng.NormFloat64()
		_ = set.Add(learn.NewRegressionSample(x, y))
	}
	m, err := gbdt.Fit(set, gbdt.Config{Seed: 1, Monotone: []int{1, -1}})
	if err != nil {
		t.Fatal(err)
	}
	var b bytes.Buffer
	if err := GBDT(&b, m); err != nil {
		t.Fatal(err)
	}
	got, err := ReadGBDT(&b)
	if err != nil {
		t.Fatal(err)
	}
	for _, mod := range []*gbdt.Model{m, got} {
		for range 200 {
			x := []float64{rng.Float64()*4 - 2, rng.Float64()*4 - 2}
			for j, sign := range []float64{1, -1} {
				prev := math.Inf(-int(sign))
				for k := range 301 {
					x[j] = -2.5 + 5*float64(k)/300
					p, err := mod.Predict(x)
					if err != nil {
						t.Fatal(err)
					}
					if sign*(p-prev) < 0 {
						t.Fatalf("feature %d at %v: %v after %v", j, x[j], p, prev)
					}
					prev = p
				}
			}
		}
	}
}
