package learn

import (
	"errors"
	"math"
	"testing"

	"github.com/breskos/gopher-learn/nn"
)

func TestSampleWeights(t *testing.T) {
	if w := (&Sample{}).W(); w != 1 {
		t.Errorf("no weight: %v", w)
	}
	if w := (&Sample{Weight: 2.5}).W(); w != 2.5 {
		t.Errorf("weight 2.5: %v", w)
	}
	s := NewSet(nn.Regression)
	for _, w := range []float64{0, 1, 0} {
		sm := NewRegressionSample([]float64{1}, 2)
		sm.Weight = w
		if err := s.Add(sm); err != nil {
			t.Fatal(err)
		}
	}
	if d := s.Data(); d.W != nil || len(d.X) != 3 {
		t.Errorf("weights 1: %v", d.W)
	}
	s.Samples[2].Weight = 3
	if d := s.Data(); len(d.W) != 3 || d.W[0] != 1 || d.W[2] != 3 {
		t.Errorf("weights %v", d.W)
	}
	for _, w := range []float64{-1, math.NaN(), math.Inf(1)} {
		sm := NewRegressionSample([]float64{1}, 2)
		sm.Weight = w
		if err := s.Add(sm); !errors.Is(err, ErrNonFinite) {
			t.Errorf("weight %v: %v", w, err)
		}
	}
	s.Samples[0].Weight = -2
	if s.Validate(0, 0) == nil {
		t.Error("negative weight is valid")
	}
}
