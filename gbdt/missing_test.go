package gbdt

import (
	"bytes"
	"encoding/json"
	"errors"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-learn/engine"
	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/nn"
)

// gappy returns regression data on four features. x0 is missing in a
// share of the rows; where informative, a missing x0 means a high target
// (as a sensor that fails when it is hot). x3 is always missing.
func gappy(rng *rand.Rand, n int, share float64, informative bool) *learn.Set {
	set := learn.NewSet(nn.Regression)
	set.Missing = true
	for range n {
		x := []float64{rng.Float64()*4 - 2, rng.Float64()*4 - 2, rng.Float64()*4 - 2, math.NaN()}
		y := 3*x[0] + x[1]*x[1] - x[2] + 0.2*rng.NormFloat64()
		if informative && x[0] > 1 && rng.Float64() < 0.8 || !informative && rng.Float64() < share {
			x[0] = math.NaN()
		}
		if err := set.Add(learn.NewRegressionSample(x, y)); err != nil {
			panic(err)
		}
	}
	return set
}

// impute returns a copy of the set with every missing value replaced by
// the median of its feature in ref (0 for a feature without values).
func impute(set, ref *learn.Set) *learn.Set {
	d := set.InputSize()
	medians := make([]float64, d)
	for j := range d {
		var vs []float64
		for _, s := range ref.Samples {
			if !math.IsNaN(s.Vector[j]) {
				vs = append(vs, s.Vector[j])
			}
		}
		if len(vs) > 0 {
			medians[j] = quickMedian(vs)
		}
	}
	out := learn.NewSet(set.Task)
	for _, s := range set.Samples {
		x := append([]float64(nil), s.Vector...)
		for j := range x {
			if math.IsNaN(x[j]) {
				x[j] = medians[j]
			}
		}
		_ = out.Add(learn.NewRegressionSample(x, s.Value))
	}
	return out
}

func quickMedian(vs []float64) float64 {
	s := append([]float64(nil), vs...)
	for i := range s {
		for j := i + 1; j < len(s); j++ {
			if s[j] < s[i] {
				s[i], s[j] = s[j], s[i]
			}
		}
		if i > len(s)/2 {
			break
		}
	}
	return s[len(s)/2]
}

func rmse(t *testing.T, m *Model, set *learn.Set) float64 {
	t.Helper()
	var sum float64
	for _, s := range set.Samples {
		p, err := m.Predict(s.Vector)
		if err != nil {
			t.Fatal(err)
		}
		sum += (p - s.Value) * (p - s.Value)
	}
	return math.Sqrt(sum / float64(set.Len()))
}

func TestMissing(t *testing.T) {
	for _, c := range []struct {
		name        string
		informative bool
		share       float64
	}{{"informative", true, 0}, {"at random", false, 0.3}} {
		rng := rand.New(rand.NewPCG(1, 2))
		train, test := gappy(rng, 4000, c.share, c.informative), gappy(rng, 2000, c.share, c.informative)
		native, err := Fit(train, Config{Seed: 1})
		if err != nil {
			t.Fatal(err)
		}
		imputed, err := Fit(impute(train, train), Config{Seed: 1})
		if err != nil {
			t.Fatal(err)
		}
		rn, ri := rmse(t, native, test), rmse(t, imputed, impute(test, train))
		t.Logf("%s: RMSE %.4f in the trees, %.4f with the median", c.name, rn, ri)
		if c.informative && rn >= ri || !c.informative && rn > 1.02*ri {
			t.Errorf("%s: RMSE %.4f in the trees against %.4f with the median", c.name, rn, ri)
		}
		left := 0
		for _, tr := range native.Trees {
			for _, l := range tr.MissingLeft {
				if l {
					left++
				}
			}
		}
		if left == 0 {
			t.Errorf("%s: no split sends missing values left", c.name)
		}

		// the compiled form, the trees, JSON and the explanations agree
		var buf bytes.Buffer
		if err := json.NewEncoder(&buf).Encode(native); err != nil {
			t.Fatal(err)
		}
		var back Model
		if err := json.NewDecoder(&buf).Decode(&back); err != nil {
			t.Fatal(err)
		}
		if err := back.Validate(); err != nil {
			t.Fatal(err)
		}
		for _, s := range test.Samples[:300] {
			x := append([]float64(nil), s.Vector...)
			if rng.IntN(3) == 0 {
				x[1] = math.NaN() // never missing in training
			}
			p, _ := native.Predict(x)
			q, _ := back.Predict(x)
			r := native.Base[0]
			for i := range native.Trees {
				r += native.Trees[i].leaf(x)
			}
			sum, phi, err := native.Contributions(x, 0)
			if err != nil {
				t.Fatal(err)
			}
			for _, v := range phi {
				sum += v
			}
			if math.IsNaN(p) || p != q || math.Abs(p-r) > 1e-9 || math.Abs(p-sum) > 1e-6 {
				t.Fatalf("%v: compiled %v, read %v, trees %v, base and contributions %v", x, p, q, r, sum)
			}
		}
	}
}

func TestMissingSets(t *testing.T) {
	set := learn.NewSet(nn.Regression)
	if err := set.Add(learn.NewRegressionSample([]float64{math.NaN()}, 1)); !errors.Is(err, learn.ErrNonFinite) {
		t.Fatalf("NaN without Missing: %v", err)
	}
	set.Missing = true
	if err := set.Add(learn.NewRegressionSample([]float64{math.Inf(1)}, 1)); !errors.Is(err, learn.ErrNonFinite) {
		t.Fatalf("Inf with Missing: %v", err)
	}
	rng := rand.New(rand.NewPCG(3, 3))
	gaps := gappy(rng, 200, 0.3, false)
	if _, err := engine.New(gaps, []int{4}, engine.DefaultConfig()); !errors.Is(err, learn.ErrMissing) {
		t.Fatalf("network on a set with gaps: %v", err)
	}
	// a set with Missing but without NaN trains like any other
	full := learn.NewSet(nn.Regression)
	full.Missing = true
	for range 300 {
		x := []float64{rng.Float64(), rng.Float64()}
		_ = full.Add(learn.NewRegressionSample(x, x[0]+x[1]))
	}
	if _, err := Fit(full, Config{Trees: 10}); err != nil {
		t.Fatal(err)
	}
	// subsampled trees use the bins of the missing values for the rows
	// they did not see
	if _, err := Fit(gaps, Config{Trees: 30, Subsample: 0.5, ColSample: 0.75, Seed: 4}); err != nil {
		t.Fatal(err)
	}
	// the scores the trainer keeps for rows a subsampled tree did not see
	// (apply, on bins) are the scores of the model
	cfg := Config{Trees: 30, Subsample: 0.5, ColSample: 0.75, Seed: 4}.withDefaults()
	mm := &Model{Task: gaps.Task, Inputs: gaps.InputSize(), Outputs: 1, Gain: make([]float64, gaps.InputSize())}
	tr := newTrainer(gaps, cfg, mm, 2)
	tr.run()
	mm.compile()
	out := make([]float64, 1)
	for i, s := range gaps.Samples {
		_ = mm.ScoresInto(out, s.Vector)
		if math.Abs(out[0]-tr.scores[0][i]) > 1e-9 {
			t.Fatalf("row %d %v: the trainer has %v, the model %v", i, s.Vector, tr.scores[0][i], out[0])
		}
	}
	// a model saved before v0.17 sends missing values right
	old := Model{Task: nn.Regression, Inputs: 1, Outputs: 1, Base: []float64{0}, Gain: []float64{0},
		Trees: []Tree{{Feature: []int32{0, -1, -1}, Threshold: []float64{0.5, 0, 0}, Left: []int32{1, 0, 0}, Right: []int32{2, 0, 0}, Value: []float64{0, -1, 1}}}}
	if err := old.Validate(); err != nil {
		t.Fatal(err)
	}
	if p, _ := old.Predict([]float64{math.NaN()}); p != 1 {
		t.Errorf("an old model sends NaN to %v", p)
	}
	old.Trees[0].MissingLeft = []bool{true}
	if old.Validate() == nil {
		t.Error("MissingLeft of the wrong length accepted")
	}
}
