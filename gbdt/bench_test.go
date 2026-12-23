package gbdt

import (
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/nn"
)

// BenchmarkFit trains 100 trees of depth 6 on 10,000 samples × 20 features.
func BenchmarkFit(b *testing.B) {
	rng := rand.New(rand.NewPCG(1, 1))
	s := learn.NewSet(nn.Regression)
	for range 10000 {
		x := make([]float64, 20)
		for j := range x {
			x[j] = rng.NormFloat64()
		}
		_ = s.Add(learn.NewRegressionSample(x, x[0]*x[1]+x[2]+rng.NormFloat64()))
	}
	b.ReportAllocs()
	for b.Loop() {
		if _, err := Fit(s, Config{Trees: 100}); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkProbabilitiesInto predicts with 100 trees of depth 6 per class
// for 4 classes.
func BenchmarkProbabilitiesInto(b *testing.B) {
	m, err := Fit(rings(4000, 4, 1), Config{Trees: 100})
	if err != nil {
		b.Fatal(err)
	}
	x, p := []float64{0.5, 1.2, 0}, make([]float64, 4)
	b.ReportAllocs()
	for b.Loop() {
		_ = m.ProbabilitiesInto(p, x)
	}
}

func BenchmarkPredict(b *testing.B) {
	m, err := Fit(friedman(5000, 1), Config{Trees: 200})
	if err != nil {
		b.Fatal(err)
	}
	x := make([]float64, 10)
	b.ReportAllocs()
	for b.Loop() {
		_, _ = m.Predict(x)
	}
}

// BenchmarkFitLarge trains 100 trees of depth 6 on 200,000 samples × 20 features.
func BenchmarkFitLarge(b *testing.B) {
	rng := rand.New(rand.NewPCG(2, 2))
	s := learn.NewSet(nn.Regression)
	for range 200_000 {
		x := make([]float64, 20)
		for j := range x {
			x[j] = rng.NormFloat64()
		}
		_ = s.Add(learn.NewRegressionSample(x, x[0]*x[1]+x[2]+rng.NormFloat64()))
	}
	b.ReportAllocs()
	for b.Loop() {
		if _, err := Fit(s, Config{Trees: 100}); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkContributions explains one sample of 200 trees of depth 5
// (NFR-04 of v0.15: below 1 ms).
func BenchmarkContributions(b *testing.B) {
	set := friedman(5000, 1)
	m, err := Fit(set, Config{Trees: 200, MaxDepth: 5, MinLeaf: 5})
	if err != nil {
		b.Fatal(err)
	}
	x := set.Samples[0].Vector
	b.ReportAllocs()
	for b.Loop() {
		if _, _, err := m.Contributions(x, 0); err != nil {
			b.Fatal(err)
		}
	}
}
