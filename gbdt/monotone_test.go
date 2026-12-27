package gbdt

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/nn"
)

// wavy is regression data that rises in x0 and falls in x1 on the whole,
// with wiggles that break monotonicity locally and noise.
func wavy(rng *rand.Rand, n int, classify bool) *learn.Set {
	set := learn.NewSet(nn.Regression)
	if classify {
		set = learn.NewSet(nn.Classification)
		_ = set.AddClass("no")
		_ = set.AddClass("yes")
	}
	for range n {
		x := []float64{rng.Float64()*4 - 2, rng.Float64()*4 - 2, rng.Float64()*4 - 2}
		y := 2*x[0] + 0.8*math.Sin(4*x[0]) - x[1] + 0.5*math.Sin(5*x[1]) + x[2]*x[2] + 0.3*rng.NormFloat64()
		s := learn.NewRegressionSample(x, y)
		if classify {
			label := "no"
			if y > 0.5 {
				label = "yes"
			}
			s = learn.NewClassificationSample(x, label)
		}
		if err := set.Add(s); err != nil {
			panic(err)
		}
	}
	return set
}

// checkMonotone walks a grid over every constrained feature from random
// points and fails on any step against the constraint.
func checkMonotone(t *testing.T, m *Model, monotone []int, rng *rand.Rand) {
	t.Helper()
	out := make([]float64, m.Outputs)
	for range 300 {
		x := []float64{rng.Float64()*4 - 2, rng.Float64()*4 - 2, rng.Float64()*4 - 2}
		for j, c := range monotone {
			if c == 0 {
				continue
			}
			prev := math.Inf(-c)
			for k := range 201 {
				x[j] = -2.5 + 5*float64(k)/200
				if err := m.ScoresInto(out, x); err != nil {
					t.Fatal(err)
				}
				if float64(c)*(out[0]-prev) < 0 {
					t.Fatalf("feature %d (constraint %+d): the score goes from %v to %v at %v", j, c, prev, out[0], x[j])
				}
				prev = out[0]
			}
		}
	}
}

func TestMonotone(t *testing.T) {
	for _, classify := range []bool{false, true} {
		rng := rand.New(rand.NewPCG(1, 2))
		train, test := wavy(rng, 4000, classify), wavy(rng, 2000, classify)
		free, err := Fit(train, Config{Seed: 1})
		if err != nil {
			t.Fatal(err)
		}
		mono := []int{1, -1, 0}
		m, err := Fit(train, Config{Seed: 1, Monotone: mono})
		if err != nil {
			t.Fatal(err)
		}
		checkMonotone(t, m, mono, rng)
		// without the constraint the wiggles show
		violated := false
		out := make([]float64, 1)
		for range 200 {
			x := []float64{0, rng.Float64()*4 - 2, rng.Float64()*4 - 2}
			prev := math.Inf(-1)
			for k := range 201 {
				x[0] = -2.5 + 5*float64(k)/200
				_ = free.ScoresInto(out, x)
				violated = violated || out[0] < prev
				prev = out[0]
			}
		}
		ef, _ := free.Evaluate(test, 0)
		em, _ := m.Evaluate(test, 0)
		if classify {
			t.Logf("classification: accuracy %.4f free, %.4f monotone", ef.CorrectRatio(), em.CorrectRatio())
			if em.CorrectRatio() < ef.CorrectRatio()-0.03 {
				t.Errorf("the constraint costs too much: %.4f against %.4f", em.CorrectRatio(), ef.CorrectRatio())
			}
		} else {
			t.Logf("regression: R² %.4f free, %.4f monotone", ef.R2(), em.R2())
			if em.R2() < ef.R2()-0.05 {
				t.Errorf("the constraint costs too much: %.4f against %.4f", em.R2(), ef.R2())
			}
		}
		if !violated {
			t.Error("the free model is monotone too: the test data does not test the constraint")
		}
		if len(m.Monotone) != 3 || free.Monotone != nil {
			t.Errorf("monotone %v and %v", m.Monotone, free.Monotone)
		}
	}
}

func TestMonotoneQuantile(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	mono := []int{1, -1, 0}
	m, err := Fit(wavy(rng, 3000, false), Config{Seed: 2, Monotone: mono, Loss: Quantile, Alpha: 0.9})
	if err != nil {
		t.Fatal(err)
	}
	checkMonotone(t, m, mono, rng)
}

func TestMonotoneErrors(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 6))
	set := wavy(rng, 200, false)
	for name, mono := range map[string][]int{"length": {1, 0}, "value": {2, 0, 0}} {
		if _, err := Fit(set, Config{Monotone: mono}); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	three := learn.NewSet(nn.Classification)
	for _, l := range []string{"a", "b", "c"} {
		_ = three.AddClass(l)
	}
	for i := range 90 {
		_ = three.Add(learn.NewClassificationSample([]float64{float64(i), 0, 0}, []string{"a", "b", "c"}[i%3]))
	}
	if _, err := Fit(three, Config{Monotone: []int{1, 0, 0}}); err == nil {
		t.Error("three classes accepted")
	}
	// all zero is no constraint
	if m, err := Fit(set, Config{Monotone: []int{0, 0, 0}}); err != nil || m.Monotone != nil {
		t.Errorf("all free: %v %v", m.Monotone, err)
	}
}
