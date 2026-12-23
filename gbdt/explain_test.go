package gbdt

import (
	"errors"
	"math"
	"math/bits"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/nn"
)

// expectedGiven is E[f(X) | X_S = x_S] of one tree: a known feature follows
// x, an unknown one averages its children by cover.
func (t *Tree) expectedGiven(x []float64, known uint, n int32) float64 {
	f := t.Feature[n]
	if f < 0 {
		return t.Value[n]
	}
	l, r := t.Left[n], t.Right[n]
	if known&(1<<uint(f)) != 0 {
		if x[f] <= t.Threshold[n] {
			return t.expectedGiven(x, known, l)
		}
		return t.expectedGiven(x, known, r)
	}
	return (t.Cover[l]*t.expectedGiven(x, known, l) + t.Cover[r]*t.expectedGiven(x, known, r)) / t.Cover[n]
}

// bruteShapley computes the Shapley values of output o over all subsets.
func bruteShapley(m *Model, x []float64, o int) []float64 {
	d := m.Inputs
	v := func(s uint) float64 {
		sum := m.Base[o]
		for i := o; i < len(m.Trees); i += m.Outputs {
			sum += m.Trees[i].expectedGiven(x, s, 0)
		}
		return sum
	}
	fact := func(n int) float64 {
		f := 1.0
		for i := 2; i <= n; i++ {
			f *= float64(i)
		}
		return f
	}
	phi := make([]float64, d)
	for j := range d {
		for s := uint(0); s < 1<<uint(d); s++ {
			if s&(1<<uint(j)) != 0 {
				continue
			}
			k := bits.OnesCount(s)
			w := fact(k) * fact(d-k-1) / fact(d)
			phi[j] += w * (v(s|1<<uint(j)) - v(s))
		}
	}
	return phi
}

// TestContributionsMatchBruteForce compares TreeSHAP with the Shapley
// values over all subsets on small models: regression, weighted, two and
// three classes, features used several times on a path.
func TestContributionsMatchBruteForce(t *testing.T) {
	weighted := friedman(300, 4)
	for i, s := range weighted.Samples {
		s.Weight = float64(1 + i%3)
	}
	cases := []struct {
		name string
		set  *learn.Set
		cfg  Config
	}{
		{"regression", friedman(400, 1), Config{Trees: 20, MaxDepth: 4, MinLeaf: 5}},
		{"deep", friedman(400, 2), Config{Trees: 5, MaxDepth: 7, MinLeaf: 3}},
		{"weighted", weighted, Config{Trees: 10, MaxDepth: 3, MinLeaf: 5}},
		{"subsampled", friedman(400, 3), Config{Trees: 10, MaxDepth: 4, MinLeaf: 5, Subsample: 0.5, Seed: 1}},
		{"quantile", friedman(400, 5), Config{Trees: 10, MaxDepth: 4, MinLeaf: 5, Loss: Quantile, Alpha: 0.9}},
		{"two classes", rings(400, 2, 1), Config{Trees: 10, MaxDepth: 4, MinLeaf: 5}},
		{"three classes", rings(400, 3, 2), Config{Trees: 10, MaxDepth: 4, MinLeaf: 5}},
	}
	for _, c := range cases {
		m, err := Fit(c.set, c.cfg)
		if err != nil {
			t.Fatal(err)
		}
		rng := rand.New(rand.NewPCG(9, 9))
		for range 5 {
			x := c.set.Samples[rng.IntN(c.set.Len())].Vector
			scores := make([]float64, m.Outputs)
			if err := m.ScoresInto(scores, x); err != nil {
				t.Fatal(err)
			}
			for o := range m.Outputs {
				base, phi, err := m.Contributions(x, o)
				if err != nil {
					t.Fatal(err)
				}
				sum := base
				for _, p := range phi {
					sum += p
				}
				if math.Abs(sum-scores[o]) > 1e-9*max(1, math.Abs(scores[o])) {
					t.Fatalf("%s: base %v + contributions %v = %v, score %v", c.name, base, phi, sum, scores[o])
				}
				brute := bruteShapley(m, x, o)
				for j := range phi {
					if math.Abs(phi[j]-brute[j]) > 1e-9*max(1, math.Abs(brute[j])) {
						t.Fatalf("%s output %d feature %d: TreeSHAP %v, brute force %v", c.name, o, j, phi[j], brute[j])
					}
				}
			}
		}
	}
}

// TestContributionsFindTheFeatures checks that features the target does
// not depend on get almost nothing.
func TestContributionsFindTheFeatures(t *testing.T) {
	set := friedman(2000, 6)
	m, err := Fit(set, Config{Trees: 100, MaxDepth: 4})
	if err != nil {
		t.Fatal(err)
	}
	mean := make([]float64, 10)
	for _, s := range set.Samples[:500] {
		_, phi, err := m.Contributions(s.Vector, 0)
		if err != nil {
			t.Fatal(err)
		}
		for j, p := range phi {
			mean[j] += math.Abs(p) / 500
		}
	}
	t.Logf("mean |contribution| per feature: %.3f", mean)
	for j := 5; j < 10; j++ {
		if mean[j] > 0.1*mean[3] {
			t.Errorf("irrelevant feature %d contributes %.3f, x4 %.3f", j, mean[j], mean[3])
		}
	}
}

func TestContributionsErrors(t *testing.T) {
	m, err := Fit(friedman(200, 7), Config{Trees: 3})
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := m.Contributions(make([]float64, 3), 0); !errors.Is(err, nn.ErrDimension) {
		t.Errorf("short input: %v", err)
	}
	if _, _, err := m.Contributions(make([]float64, 10), 1); err == nil {
		t.Error("output 1 of a regression model")
	}
	old := *m
	old.Trees = append([]Tree(nil), m.Trees...)
	old.Trees[0].Cover = nil
	if _, _, err := old.Contributions(make([]float64, 10), 0); !errors.Is(err, ErrNoCover) {
		t.Errorf("no cover: %v", err)
	}
}

// TestQuantileLoss checks that the quantile models of noise that grows with
// x cover the share they should on new samples and that the interval
// widens with the noise.
func TestQuantileLoss(t *testing.T) {
	noisy := func(n int, seed uint64) *learn.Set {
		rng := rand.New(rand.NewPCG(seed, seed))
		s := learn.NewSet(nn.Regression)
		for range n {
			x := rng.Float64() * 3
			_ = s.Add(learn.NewRegressionSample([]float64{x, rng.Float64()}, math.Sin(x)+(0.1+0.5*x)*rng.NormFloat64()))
		}
		return s
	}
	train, test := noisy(4000, 1), noisy(4000, 2)
	fit := func(alpha float64) *Model {
		m, err := Fit(train, Config{Trees: 200, MaxDepth: 3, Loss: Quantile, Alpha: alpha, Validation: noisy(1000, 3)})
		if err != nil {
			t.Fatal(err)
		}
		if m.Loss != Quantile || m.Alpha != alpha {
			t.Fatalf("model loss %v alpha %v", m.Loss, m.Alpha)
		}
		return m
	}
	for _, alpha := range []float64{0.1, 0.5, 0.9} {
		m := fit(alpha)
		below := 0
		for _, s := range test.Samples {
			if p, _ := m.Predict(s.Vector); s.Value <= p {
				below++
			}
		}
		share := float64(below) / float64(test.Len())
		t.Logf("alpha %.1f: %.3f of new samples below, %d rounds", alpha, share, m.Rounds)
		if math.Abs(share-alpha) > 0.04 {
			t.Errorf("alpha %v: %.3f of the samples below", alpha, share)
		}
	}
	lo, hi := fit(0.1), fit(0.9)
	width := func(x float64) float64 {
		a, _ := lo.Predict([]float64{x, 0.5})
		b, _ := hi.Predict([]float64{x, 0.5})
		return b - a
	}
	t.Logf("width at 0.3: %.2f (true %.2f), at 2.7: %.2f (true %.2f)", width(0.3), 2*1.2816*0.25, width(2.7), 2*1.2816*1.45)
	if width(2.7) < 3*width(0.3) {
		t.Error("the interval does not widen with the noise")
	}
	for _, c := range []Config{{Loss: Quantile, Alpha: 1}, {Loss: Quantile, Alpha: -0.1}, {Alpha: 0.5}, {Loss: 7}} {
		if _, err := Fit(train, c); err == nil {
			t.Errorf("no error for %+v", c)
		}
	}
	if _, err := Fit(rings(100, 2, 1), Config{Loss: Quantile}); err == nil {
		t.Error("quantile loss for classification")
	}
	bad := *lo
	bad.Alpha = 2
	if err := bad.Validate(); err == nil {
		t.Error("invalid alpha validates")
	}
	if Quantile.String() != "quantile" || SquaredError.String() != "squared-error" || Loss(9).String() != "Loss(9)" {
		t.Error("String")
	}
}

// TestSetCover recomputes the covers of trained trees from the training
// samples: they equal the covers of training, and the explanations stay.
func TestSetCover(t *testing.T) {
	for _, set := range []*learn.Set{friedman(800, 3), rings(600, 3, 4)} {
		m, err := Fit(set, Config{Trees: 30, MaxDepth: 4, Seed: 1})
		if err != nil {
			t.Fatal(err)
		}
		x := make([][]float64, len(set.Samples))
		for i, s := range set.Samples {
			x[i] = s.Vector
		}
		want := make([][]float64, len(m.Trees))
		for i := range m.Trees {
			want[i] = m.Trees[i].Cover
			m.Trees[i].Cover = nil
		}
		if _, _, err := m.Contributions(x[0], 0); !errors.Is(err, ErrNoCover) {
			t.Fatalf("without cover: %v", err)
		}
		if err := m.SetCover(x, nil); err != nil {
			t.Fatal(err)
		}
		for i := range m.Trees {
			for n, c := range m.Trees[i].Cover {
				if math.Abs(c-want[i][n]) > 1e-6 {
					t.Fatalf("tree %d node %d: cover %v, want %v", i, n, c, want[i][n])
				}
			}
		}
		base, phi, err := m.Contributions(x[1], 0)
		if err != nil {
			t.Fatal(err)
		}
		s := make([]float64, m.Outputs)
		if err := m.ScoresInto(s, x[1]); err != nil {
			t.Fatal(err)
		}
		sum := base
		for _, p := range phi {
			sum += p
		}
		if math.Abs(sum-s[0]) > 1e-9 {
			t.Fatalf("base + contributions %v, score %v", sum, s[0])
		}
	}
	// a few samples leave leaves empty: the covers stay positive and sum up
	m, _ := Fit(friedman(500, 5), Config{Trees: 5, MaxDepth: 5, Seed: 1})
	if err := m.SetCover([][]float64{make([]float64, m.Inputs)}, nil); err != nil {
		t.Fatal(err)
	}
	for _, tr := range m.Trees {
		for n, c := range tr.Cover {
			if !(c > 0) {
				t.Fatalf("node %d has cover %v", n, c)
			}
			if tr.Feature[n] >= 0 && math.Abs(c-tr.Cover[tr.Left[n]]-tr.Cover[tr.Right[n]]) > 1e-12 {
				t.Fatalf("node %d: cover %v is not the sum of its children", n, c)
			}
		}
	}
	if _, _, err := m.Contributions(make([]float64, m.Inputs), 0); err != nil {
		t.Fatal(err)
	}
	for name, err := range map[string]error{
		"empty":    m.SetCover(nil, nil),
		"width":    m.SetCover([][]float64{{1}}, nil),
		"weights":  m.SetCover([][]float64{make([]float64, m.Inputs)}, []float64{1, 2}),
		"negative": m.SetCover([][]float64{make([]float64, m.Inputs)}, []float64{-1}),
		"all zero": m.SetCover([][]float64{make([]float64, m.Inputs)}, []float64{0}),
	} {
		if err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}
