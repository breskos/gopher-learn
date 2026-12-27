package gbdt

import (
	"bytes"
	"encoding/json"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/nn"
)

// shops returns regression data whose target depends on one of k shops,
// each with an effect of its own in no order, plus a numeric feature. The
// shop is coded 0 to k-1; oneHot adds one feature per shop instead.
func shops(rng *rand.Rand, n, k int, effects []float64, oneHot bool) *learn.Set {
	set := learn.NewSet(nn.Regression)
	set.Missing = true
	for range n {
		shop := rng.IntN(k)
		x := rng.Float64()*4 - 2
		y := effects[shop] + x*x + 0.3*rng.NormFloat64()
		v := []float64{float64(shop), x}
		if rng.IntN(25) == 0 {
			v[0] = math.NaN()
			y = 5 + x*x // a missing shop means something
		}
		if oneHot {
			hot := make([]float64, k+1)
			if !math.IsNaN(v[0]) { // a missing shop: all zeros
				hot[shop] = 1
			}
			hot[k] = x
			v = hot
		}
		_ = set.Add(learn.NewRegressionSample(v, y))
	}
	return set
}

func TestCategorical(t *testing.T) {
	const k = 60
	rng := rand.New(rand.NewPCG(5, 5))
	effects := make([]float64, k)
	for i := range effects {
		effects[i] = rng.NormFloat64() * 2
	}
	seed := func() *rand.Rand { return rand.New(rand.NewPCG(6, 6)) }
	train, test := shops(seed(), 6000, k, effects, false), shops(rand.New(rand.NewPCG(7, 7)), 3000, k, effects, false)
	trainHot, testHot := shops(seed(), 6000, k, effects, true), shops(rand.New(rand.NewPCG(7, 7)), 3000, k, effects, true)
	cfg := Config{Seed: 1, Trees: 100, MaxDepth: 4}
	codes, err := Fit(train, cfg)
	if err != nil {
		t.Fatal(err)
	}
	hot, _ := Fit(trainHot, cfg)
	cfg.Categorical = []int{0}
	cat, err := Fit(train, cfg)
	if err != nil {
		t.Fatal(err)
	}
	rc, rh, rs := rmse(t, codes, test), rmse(t, hot, testHot), rmse(t, cat, test)
	t.Logf("RMSE %.4f with categorical splits, %.4f with the codes as numbers, %.4f one-hot (%d features)", rs, rc, rh, trainHot.InputSize())
	if rs > 0.9*rc || rs > 0.9*rh {
		t.Errorf("categorical splits %.4f, codes %.4f, one-hot %.4f", rs, rc, rh)
	}
	sets := 0
	for _, tr := range cat.Trees {
		for _, cs := range tr.Categories {
			if len(cs) > 1 {
				sets++
			}
		}
	}
	if sets == 0 {
		t.Error("no split sends a set of categories left")
	}

	// compiled, trees, JSON and contributions agree, also for unknown codes
	var buf bytes.Buffer
	_ = json.NewEncoder(&buf).Encode(cat)
	var back Model
	if err := json.NewDecoder(&buf).Decode(&back); err != nil {
		t.Fatal(err)
	}
	if err := back.Validate(); err != nil {
		t.Fatal(err)
	}
	for i, s := range test.Samples[:400] {
		x := append([]float64(nil), s.Vector...)
		switch i % 5 {
		case 0:
			x[0] = 200 // a code the training did not see
		case 1:
			x[0] = 3.5 // not a code
		case 2:
			x[0] = -1
		}
		p, _ := cat.Predict(x)
		q, _ := back.Predict(x)
		r := cat.Base[0]
		for j := range cat.Trees {
			r += cat.Trees[j].leaf(x)
		}
		sum, phi, err := cat.Contributions(x, 0)
		if err != nil {
			t.Fatal(err)
		}
		for _, v := range phi {
			sum += v
		}
		if p != q || math.Abs(p-r) > 1e-9 || math.Abs(p-sum) > 1e-6 {
			t.Fatalf("%v: compiled %v, read %v, trees %v, contributions %v", x, p, q, r, sum)
		}
	}

	// subsampled trees route the rows they did not see by the sets too
	c := Config{Trees: 20, Subsample: 0.5, Seed: 3, Categorical: []int{0}}.withDefaults()
	mm := &Model{Task: train.Task, Inputs: 2, Outputs: 1, Gain: make([]float64, 2), Categorical: []int{0}}
	tr := newTrainer(train, c, mm, 2)
	tr.run()
	mm.compile()
	out := make([]float64, 1)
	for i, s := range train.Samples {
		_ = mm.ScoresInto(out, s.Vector)
		if math.Abs(out[0]-tr.scores[0][i]) > 1e-9 {
			t.Fatalf("row %d: the trainer has %v, the model %v", i, tr.scores[0][i], out[0])
		}
	}
}

func TestCategoricalClassification(t *testing.T) {
	// few categories: each one against the rest; with a monotone feature
	rng := rand.New(rand.NewPCG(8, 8))
	set := learn.NewSet(nn.Classification)
	_ = set.AddClass("no")
	_ = set.AddClass("yes")
	for range 3000 {
		c, x := rng.IntN(3), rng.Float64()
		p := []float64{0.2, 0.8, 0.5}[c] * x
		label := "no"
		if rng.Float64() < p {
			label = "yes"
		}
		_ = set.Add(learn.NewClassificationSample([]float64{float64(c), x}, label))
	}
	m, err := Fit(set, Config{Seed: 1, Categorical: []int{0}, Monotone: []int{0, 1}})
	if err != nil {
		t.Fatal(err)
	}
	for c := range 3 {
		prev := math.Inf(-1)
		for k := range 101 {
			p, _ := m.Probabilities([]float64{float64(c), float64(k) / 100})
			if p[1] < prev {
				t.Fatalf("category %d: not monotone at %v", c, float64(k)/100)
			}
			prev = p[1]
		}
	}
	p0, _ := m.Probabilities([]float64{0, 0.9})
	p1, _ := m.Probabilities([]float64{1, 0.9})
	if !(p1[1] > p0[1]+0.3) {
		t.Errorf("category 1 %v, category 0 %v", p1[1], p0[1])
	}
}

func TestCategoricalErrors(t *testing.T) {
	rng := rand.New(rand.NewPCG(9, 9))
	set := shops(rng, 200, 5, []float64{1, 2, 3, 4, 5}, false)
	for name, c := range map[string]Config{
		"range":    {Categorical: []int{2}},
		"twice":    {Categorical: []int{0, 0}},
		"monotone": {Categorical: []int{0}, Monotone: []int{1, 0}},
		"codes":    {Categorical: []int{1}}, // x is not a code
	} {
		if _, err := Fit(set, c); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	big := learn.NewSet(nn.Regression)
	for i := range 300 {
		_ = big.Add(learn.NewRegressionSample([]float64{float64(i)}, float64(i)))
	}
	if _, err := Fit(big, Config{Categorical: []int{0}}); err == nil {
		t.Error("code 299 accepted")
	}
	m, _ := Fit(set, Config{Trees: 5, Categorical: []int{0}})
	bad := *m
	bad.Categorical = nil
	if bad.Validate() == nil {
		t.Error("a split by categories on a numeric feature accepted")
	}
}
