package tune

import (
	"context"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/breskos/gopher-learn/evaluation"
	"github.com/breskos/gopher-learn/gbdt"
	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/linear"
	"github.com/breskos/gopher-learn/nn"
)

// sparse returns a regression set with y = x0 - x1 plus noise and 18 more
// features of noise: on few samples, an L2 penalty helps.
func sparse(n int, seed uint64) *learn.Set {
	rng := rand.New(rand.NewPCG(seed, seed))
	s := learn.NewSet(nn.Regression)
	for range n {
		x := make([]float64, 20)
		for j := range x {
			x[j] = rng.NormFloat64()
		}
		_ = s.Add(learn.NewRegressionSample(x, x[0]-x[1]+0.5*rng.NormFloat64()))
	}
	return s
}

// xor returns points labeled by the sign of x·y, which needs an interaction
// of both features.
func xor(n int, seed uint64) *learn.Set {
	rng := rand.New(rand.NewPCG(seed, seed))
	s := learn.NewSet(nn.Classification)
	_ = s.AddClass("neg")
	_ = s.AddClass("pos")
	for range n {
		x, y := rng.Float64()*2-1, rng.Float64()*2-1
		label := "pos"
		if x*y < 0 {
			label = "neg"
		}
		_ = s.Add(learn.NewClassificationSample([]float64{x, y}, label))
	}
	return s
}

func TestTreesSpace(t *testing.T) {
	s := TreesSpace{MaxDepth: []int{2, 3, 4}, LearningRate: []float64{0.05, 0.1}}
	grid := s.Grid()
	if s.Size() != 6 || len(grid) != 6 {
		t.Fatalf("size %d, %d configs", s.Size(), len(grid))
	}
	seen := map[string]bool{}
	for _, c := range grid {
		if c.Trees != 0 || c.MinLeaf != 0 || c.L2 != 0 || c.Subsample != 0 {
			t.Fatalf("defaults not left to gbdt: %+v", c)
		}
		seen[TreesString(c)] = true
	}
	if len(seen) != 6 || !seen["depth=3 lr=0.05"] || TreesString(gbdt.Config{}) != "defaults" {
		t.Fatalf("%v", seen)
	}
	r := s.Random(4, rand.New(rand.NewPCG(1, 1)))
	if len(r) != 4 || len(s.Random(10, nil)) != 6 {
		t.Fatalf("random %d", len(r))
	}
	for i := range r {
		for j := range i {
			if TreesString(r[i]) == TreesString(r[j]) {
				t.Fatal("random repeats a combination")
			}
		}
	}
	if !slices.Equal(LinearSpace{}.Grid(), []float64{0}) || !slices.Equal(LinearSpace{L2: []float64{1, 2}}.Grid(), []float64{1, 2}) {
		t.Fatal("linear space")
	}
}

// TestSearchTreesByHand trains every fold again with gbdt directly, on the
// folds Search uses, and compares the scores.
func TestSearchTreesByHand(t *testing.T) {
	set := xor(300, 2)
	configs := TreesSpace{MaxDepth: []int{1, 3}, Trees: []int{40}}.Grid()
	cfg := Config{Folds: 3, Seed: 7, Workers: 2}
	out, err := SearchTrees(context.Background(), set, configs, cfg)
	if err != nil {
		t.Fatal(err)
	}
	full := cfg.withDefaults(set.Task)
	rng := rand.New(rand.NewPCG(full.Seed, full.Seed+1))
	splits, _ := set.KFold(full.Folds, rng)
	type part struct{ train, val, test *learn.Set }
	var parts []part
	for _, s := range splits {
		tr, val, err := s.Train.StratifiedSplit(1-full.ValidationRatio, rng)
		if err != nil {
			t.Fatal(err)
		}
		parts = append(parts, part{tr, val, s.Test})
	}
	for i, c := range configs {
		for k, p := range parts {
			c := c
			c.Validation, c.Seed = p.val, full.Seed^uint64(i)<<20^uint64(k+1)*0x9e3779b97f4a7c15
			m, err := gbdt.Fit(p.train, c)
			if err != nil {
				t.Fatal(err)
			}
			e, _ := m.Evaluate(p.test, 0)
			if got := out.Trials[i].Scores[k]; got != evaluation.Accuracy.Value(e) {
				t.Fatalf("config %d fold %d: %v, by hand %v", i, k, got, evaluation.Accuracy.Value(e))
			}
		}
	}
	// stumps add up one feature at a time and cannot learn xor; depth 3 can
	if out.BestIndex != 1 || out.Trials[0].Mean > 0.8 || out.Trials[1].Mean < 0.9 {
		t.Fatalf("%+v", out.Trials)
	}
	if r := out.Ranked(); r[0].Config.MaxDepth != 3 || out.Best().Config.MaxDepth != 3 {
		t.Fatalf("ranked %+v", r)
	}
	// the result does not depend on the workers
	again, err := SearchTrees(context.Background(), set, configs, Config{Folds: 3, Seed: 7, Workers: 1})
	if err != nil || !slices.Equal(again.Trials[1].Scores, out.Trials[1].Scores) {
		t.Fatalf("workers change the scores: %v %v", again.Trials[1].Scores, out.Trials[1].Scores)
	}
}

func TestSearchLinearByHand(t *testing.T) {
	set := sparse(40, 3)
	l2 := LinearSpace{L2: []float64{0, 1, 10, 1000}}.Grid()
	out, err := SearchLinear(context.Background(), set, l2, Config{Folds: 4, Seed: 9})
	if err != nil {
		t.Fatal(err)
	}
	full := Config{Folds: 4, Seed: 9}.withDefaults(set.Task)
	splits, _ := set.KFold(full.Folds, rand.New(rand.NewPCG(full.Seed, full.Seed+1)))
	for i, p := range l2 {
		for k, s := range splits {
			m, err := linear.FitRegression(s.Train, linear.RegressionConfig{L2: p})
			if err != nil {
				t.Fatal(err)
			}
			e, _ := m.Evaluate(s.Test, 0)
			if got := out.Trials[i].Scores[k]; got != e.RMSE() {
				t.Fatalf("l2 %v fold %d: %v, by hand %v", p, k, got, e.RMSE())
			}
		}
	}
	for _, tr := range out.Trials {
		t.Logf("l2 %-5v rmse %.4f ± %.4f", tr.Config, tr.Mean, tr.Std)
	}
	// 18 noise features on 30 training samples: a penalty helps, a huge
	// one flattens the model
	if b := out.Best().Config; b == 0 || b == 1000 {
		t.Errorf("best penalty %v", b)
	}
	if out.Trials[3].Mean < out.Trials[0].Mean {
		t.Errorf("l2 1000 beats no penalty")
	}
	// classification uses logistic regression
	cls, err := SearchLinear(context.Background(), rings(100, 4), []float64{0.01}, Config{Folds: 2, Seed: 1})
	if err != nil || cls.Metric != "accuracy" || len(cls.Trials[0].Scores) != 2 {
		t.Fatalf("%+v %v", cls, err)
	}
	if _, err := SearchLinear(context.Background(), set, nil, Config{}); err == nil {
		t.Error("no configurations accepted")
	}
	if _, err := SearchTrees(context.Background(), nil, []gbdt.Config{{}}, Config{}); err == nil {
		t.Error("no data accepted")
	}
}

// walk returns n samples in time order whose target is a random walk over
// time: the input is the time, so models fitted on random folds look up
// the neighbors of a test sample and models fitted on the past cannot.
func walk(n int, seed uint64) *learn.Set {
	rng := rand.New(rand.NewPCG(seed, 3))
	set := learn.NewSet(nn.Regression)
	level := 0.0
	for i := range n {
		level += rng.NormFloat64()
		if err := set.Add(learn.NewRegressionSample([]float64{float64(i), rng.Float64()}, level+0.1*rng.NormFloat64())); err != nil {
			panic(err)
		}
	}
	return set
}

func TestSearchOrderedByHand(t *testing.T) {
	set := walk(600, 1)
	configs := TreesSpace{MaxDepth: []int{4}, Trees: []int{60}}.Grid()
	cfg := Config{Folds: 4, Seed: 3, Ordered: true, Gap: 10}
	out, err := SearchTrees(context.Background(), set, configs, cfg)
	if err != nil {
		t.Fatal(err)
	}
	// by hand: growing windows, the last 10 % of every training part for
	// early stopping
	full := cfg.withDefaults(set.Task)
	folds, err := set.TimeFolds(4, 10)
	if err != nil {
		t.Fatal(err)
	}
	for k, f := range folds {
		tr, val, err := f.Train.SplitOrdered(0.9)
		if err != nil {
			t.Fatal(err)
		}
		c := configs[0]
		c.Validation, c.Seed = val, full.Seed^uint64(0)<<20^uint64(k+1)*0x9e3779b97f4a7c15
		m, err := gbdt.Fit(tr, c)
		if err != nil {
			t.Fatal(err)
		}
		e, _ := m.Evaluate(f.Test, 0)
		if got := out.Trials[0].Scores[k]; got != evaluation.RMSE.Value(e) {
			t.Fatalf("fold %d: %v, by hand %v", k, got, evaluation.RMSE.Value(e))
		}
	}
	// random folds overestimate: they score the interpolation between
	// neighbors in time, not the forecast
	random, err := SearchTrees(context.Background(), set, configs, Config{Folds: 4, Seed: 3})
	if err != nil {
		t.Fatal(err)
	}
	ordered, shuffled := out.Trials[0].Mean, random.Trials[0].Mean
	t.Logf("RMSE on random folds %.3f, in time order %.3f", shuffled, ordered)
	if ordered < 3*shuffled {
		t.Errorf("random folds %.3f are not clearly too optimistic against %.3f", shuffled, ordered)
	}
	// linear models too
	lin, err := SearchLinear(context.Background(), set, LinearSpace{L2: []float64{0.1}}.Grid(), Config{Folds: 4, Ordered: true})
	if err != nil {
		t.Fatal(err)
	}
	if len(lin.Trials[0].Scores) != 4 {
		t.Fatalf("linear: %d folds", len(lin.Trials[0].Scores))
	}
	if _, err := SearchTrees(context.Background(), walk(20, 1), configs, Config{Folds: 4, Ordered: true, Gap: 5}); err == nil {
		t.Error("gap larger than the first block accepted")
	}
}
