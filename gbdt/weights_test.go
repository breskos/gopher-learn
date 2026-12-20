package gbdt

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/nn"
)

// TestWeights checks that a sample of weight k trains like k copies of it.
// The features have few values, so the bins are the same with and without
// the copies; early stopping on a weighted validation set matches the
// duplicated one too.
func TestWeights(t *testing.T) {
	for _, task := range []nn.Task{nn.Regression, nn.Classification} {
		rng := rand.New(rand.NewPCG(1, uint64(task)))
		mk := func() *learn.Set {
			s := learn.NewSet(task)
			if task == nn.Classification {
				for _, l := range []string{"a", "b", "c"} {
					_ = s.AddClass(l)
				}
			}
			return s
		}
		w, dup, vw, vdup := mk(), mk(), mk(), mk()
		for i := range 400 {
			x := []float64{float64(rng.IntN(8)), float64(rng.IntN(5)), float64(rng.IntN(3))}
			var s *learn.Sample
			if task == nn.Regression {
				s = learn.NewRegressionSample(x, x[0]*x[1]-3*x[2]+rng.NormFloat64())
			} else {
				s = learn.NewClassificationSample(x, []string{"a", "b", "c"}[(int(x[0])+int(x[1])+rng.IntN(2))%3])
			}
			k := 1 + rng.IntN(3)
			into, intoDup := w, dup
			if i%4 == 0 {
				into, intoDup = vw, vdup
			}
			for range k {
				c := *s
				if err := intoDup.Add(&c); err != nil {
					t.Fatal(err)
				}
			}
			s.Weight = float64(k)
			if err := into.Add(s); err != nil {
				t.Fatal(err)
			}
		}
		cfg := Config{Trees: 60, MaxDepth: 3, LearningRate: 0.2, MinLeaf: 1, Workers: 1, Seed: 3}
		cfg.Validation = vw
		a, err := Fit(w, cfg)
		if err != nil {
			t.Fatal(err)
		}
		cfg.Validation = vdup
		b, err := Fit(dup, cfg)
		if err != nil {
			t.Fatal(err)
		}
		if a.Rounds != b.Rounds || math.Abs(a.BestLoss-b.BestLoss) > 1e-6 {
			t.Errorf("%v: %d rounds, loss %v; duplicated %d, %v", task, a.Rounds, a.BestLoss, b.Rounds, b.BestLoss)
		}
		var most float64
		for _, s := range vdup.Samples {
			pa, pb := make([]float64, a.Outputs), make([]float64, b.Outputs)
			if err := a.ScoresInto(pa, s.Vector); err != nil {
				t.Fatal(err)
			}
			if err := b.ScoresInto(pb, s.Vector); err != nil {
				t.Fatal(err)
			}
			for o := range pa {
				most = max(most, math.Abs(pa[o]-pb[o]))
			}
		}
		if most > 1e-4 {
			t.Errorf("%v: predictions differ by up to %g", task, most)
		}
		t.Logf("%v: %d rounds, scores within %.2g of the duplicated set", task, a.Rounds, most)
	}
}

// TestEqualValidationWeights checks that a validation set whose weights are
// all 2 stops early as without weights, for two classes: the weighted mean
// is the plain mean.
func TestEqualValidationWeights(t *testing.T) {
	rng := rand.New(rand.NewPCG(4, 4))
	mk := func() *learn.Set {
		s := learn.NewSet(nn.Classification)
		_ = s.AddClass("a")
		_ = s.AddClass("b")
		return s
	}
	train, plain, twice := mk(), mk(), mk()
	for i := range 600 {
		x := []float64{rng.Float64(), rng.Float64()}
		label := "a"
		if x[0]+0.3*rng.NormFloat64() > 0.5 {
			label = "b"
		}
		s := learn.NewClassificationSample(x, label)
		if i%3 != 0 {
			_ = train.Add(s)
			continue
		}
		_ = plain.Add(s)
		z := *s
		z.Weight = 2
		if err := twice.Add(&z); err != nil {
			t.Fatal(err)
		}
	}
	cfg := Config{Trees: 200, MaxDepth: 4, LearningRate: 0.3, Workers: 1, Seed: 1, EarlyStopping: 10, Validation: plain}
	a, err := Fit(train, cfg)
	if err != nil {
		t.Fatal(err)
	}
	cfg.Validation = twice
	b, err := Fit(train, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if a.Rounds == 0 || a.Rounds != b.Rounds || math.Abs(a.BestLoss-b.BestLoss) > 1e-12 {
		t.Errorf("plain %d rounds, loss %v; weights 2: %d, %v", a.Rounds, a.BestLoss, b.Rounds, b.BestLoss)
	}
	t.Logf("%d rounds, validation loss %.4f", a.Rounds, a.BestLoss)
}
