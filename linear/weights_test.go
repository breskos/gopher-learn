package linear

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/nn"
)

// weighted returns a set with random weights 0 to 3 and the same set with
// every sample repeated as often as its weight says.
func weighted(task nn.Task, seed uint64) (*learn.Set, *learn.Set) {
	rng := rand.New(rand.NewPCG(seed, 1))
	w, dup := learn.NewSet(task), learn.NewSet(task)
	if task == nn.Classification {
		for _, l := range []string{"no", "yes"} {
			if w.AddClass(l) != nil || dup.AddClass(l) != nil {
				panic(l)
			}
		}
	}
	for range 120 {
		x := []float64{rng.NormFloat64(), 3 * rng.NormFloat64(), rng.Float64()}
		k := rng.IntN(4)
		mk := func() *learn.Sample {
			if task == nn.Regression {
				return learn.NewRegressionSample(x, 2*x[0]-x[1]+5*x[2]+rng.NormFloat64())
			}
			label := "no"
			if x[0]+0.5*x[1]+rng.NormFloat64() > 0 {
				label = "yes"
			}
			return learn.NewClassificationSample(x, label)
		}
		s := mk()
		for range k {
			c := *s
			if err := dup.Add(&c); err != nil {
				panic(err)
			}
		}
		s.Weight = float64(k)
		if k == 0 {
			s.Weight = 1e-300 // 0 would mean 1; a tiny weight is as good as none
		}
		if err := w.Add(s); err != nil {
			panic(err)
		}
	}
	return w, dup
}

func TestRegressionWeights(t *testing.T) {
	w, dup := weighted(nn.Regression, 1)
	a, err := FitRegression(w, RegressionConfig{})
	if err != nil {
		t.Fatal(err)
	}
	b, err := FitRegression(dup, RegressionConfig{})
	if err != nil {
		t.Fatal(err)
	}
	for j := range a.Weights {
		if math.Abs(a.Weights[j]-b.Weights[j]) > 1e-9 {
			t.Errorf("weight %d: %v, duplicated %v", j, a.Weights[j], b.Weights[j])
		}
	}
	if math.Abs(a.Bias-b.Bias) > 1e-9 {
		t.Errorf("bias %v, duplicated %v", a.Bias, b.Bias)
	}
	t.Logf("weights %v, bias %.4f", a.Weights, a.Bias)
}

func TestLogisticWeights(t *testing.T) {
	w, dup := weighted(nn.Classification, 2)
	cfg := LogisticConfig{L2: -1, Tolerance: 1e-10, MaxIter: 1000} // no penalty: the same optimum
	a, err := FitLogistic(w, cfg)
	if err != nil {
		t.Fatal(err)
	}
	b, err := FitLogistic(dup, cfg)
	if err != nil {
		t.Fatal(err)
	}
	for c := range a.Weights {
		for j := range a.Weights[c] {
			if math.Abs(a.Weights[c][j]-b.Weights[c][j]) > 1e-5 {
				t.Errorf("class %d weight %d: %v, duplicated %v", c, j, a.Weights[c][j], b.Weights[c][j])
			}
		}
	}
	t.Logf("weights %v", a.Weights)
}
