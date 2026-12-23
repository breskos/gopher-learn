package hoeffding

import (
	"encoding/json"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/nn"
)

// learner is a tree or a forest.
type learner interface {
	Learn(s *learn.Sample) error
	Predict(x []float64) ([]float64, error)
}

// boxes is a classification stream: three classes in boxes of the first
// two of five features, with label noise.
func boxes(rng *rand.Rand, noise float64) *learn.Sample {
	x := make([]float64, 5)
	for i := range x {
		x[i] = rng.Float64()*2 - 1
	}
	label := "a"
	switch {
	case x[0] > 0.3 && x[1] < 0.2:
		label = "b"
	case x[0] <= 0.3 && x[1] > -0.4:
		label = "c"
	}
	if rng.Float64() < noise {
		label = []string{"a", "b", "c"}[rng.IntN(3)]
	}
	return learn.NewClassificationSample(x, label)
}

// friedman is the regression stream of Friedman (1991) with noise 1.
func friedman(rng *rand.Rand) *learn.Sample {
	x := make([]float64, 10)
	for i := range x {
		x[i] = rng.Float64()
	}
	y := 10*math.Sin(math.Pi*x[0]*x[1]) + 20*(x[2]-0.5)*(x[2]-0.5) + 10*x[3] + 5*x[4] + rng.NormFloat64()
	return learn.NewRegressionSample(x, y)
}

// prequential learns n samples with test then train and returns the
// accuracy or the mean absolute error of the last quarter.
func prequential(t *testing.T, l learner, next func() *learn.Sample, n int, labels []string) float64 {
	t.Helper()
	score, count := 0.0, 0
	for i := range n {
		s := next()
		p, err := l.Predict(s.Vector)
		if err != nil {
			t.Fatal(err)
		}
		if i >= n*3/4 {
			count++
			if labels != nil {
				if labels[argmax(p)] == s.Label {
					score++
				}
			} else {
				score += math.Abs(p[0] - s.Value)
			}
		}
		if err := l.Learn(s); err != nil {
			t.Fatal(err)
		}
	}
	return score / float64(count)
}

func TestTreeClassification(t *testing.T) {
	labels := []string{"a", "b", "c"}
	for _, leaves := range []Leaves{Adaptive, Mean, ModelLeaves} {
		cfg := DefaultConfig(nn.Classification, 5, labels)
		cfg.Leaves = leaves
		tree, err := New(cfg)
		if err != nil {
			t.Fatal(err)
		}
		rng := rand.New(rand.NewPCG(1, 2))
		acc := prequential(t, tree, func() *learn.Sample { return boxes(rng, 0.05) }, 20000, labels)
		t.Logf("leaves %d: accuracy %.4f, %d leaves, depth %d", leaves, acc, tree.NumLeaves, tree.Depth())
		// 5 % noise of which a third keeps its label: at most 96.7 %
		if acc < 0.9 {
			t.Errorf("leaves %d: accuracy %.4f", leaves, acc)
		}
		if tree.NumLeaves != tree.NumSplits+1 || tree.NumLeaves < 3 {
			t.Errorf("%d leaves, %d splits", tree.NumLeaves, tree.NumSplits)
		}
	}
}

func TestTreeRegression(t *testing.T) {
	for _, c := range []struct {
		leaves Leaves
		mae    float64
	}{{Adaptive, 1.9}, {Mean, 2.6}, {ModelLeaves, 2.2}} {
		cfg := DefaultConfig(nn.Regression, 10, nil)
		cfg.Leaves = c.leaves
		tree, _ := New(cfg)
		rng := rand.New(rand.NewPCG(3, 4))
		mae := prequential(t, tree, func() *learn.Sample { return friedman(rng) }, 40000, nil)
		t.Logf("leaves %d: MAE %.3f, %d leaves", c.leaves, mae, tree.NumLeaves)
		// the noise alone has an MAE of 0.80, the mean 4.0
		if mae > c.mae {
			t.Errorf("leaves %d: MAE %.3f, want below %.1f", c.leaves, mae, c.mae)
		}
	}
}

func TestTreeBounded(t *testing.T) {
	cfg := DefaultConfig(nn.Regression, 10, nil)
	cfg.MaxLeaves, cfg.Grace = 20, 50
	tree, _ := New(cfg)
	rng := rand.New(rand.NewPCG(5, 6))
	sizes := []int{}
	for i := range 100_000 {
		if err := tree.Learn(friedman(rng)); err != nil {
			t.Fatal(err)
		}
		if i%20000 == 19999 {
			sizes = append(sizes, tree.Size())
		}
	}
	if tree.NumLeaves > 20 {
		t.Fatalf("%d leaves", tree.NumLeaves)
	}
	if sizes[len(sizes)-1] != sizes[len(sizes)-2] {
		t.Fatalf("the size grows after the last split: %v", sizes)
	}
	t.Logf("sizes %v floats", sizes)
}

func TestTreeJSON(t *testing.T) {
	labels := []string{"a", "b", "c"}
	for _, task := range []nn.Task{nn.Classification, nn.Regression} {
		inputs, ls := 5, labels
		next := func(rng *rand.Rand) *learn.Sample { return boxes(rng, 0.1) }
		if task == nn.Regression {
			inputs, ls = 10, nil
			next = friedman
		}
		cfg := DefaultConfig(task, inputs, ls)
		cfg.Features = 3
		cfg.Seed = 9
		a, _ := New(cfg)
		rng := rand.New(rand.NewPCG(7, 8))
		for range 3000 {
			_ = a.Learn(next(rng))
		}
		b, err := json.Marshal(a)
		if err != nil {
			t.Fatal(err)
		}
		var c Tree
		if err := json.Unmarshal(b, &c); err != nil {
			t.Fatal(err)
		}
		// both go on alike, the choice of features included
		for range 3000 {
			s := next(rng)
			pa, _ := a.Predict(s.Vector)
			pc, _ := c.Predict(s.Vector)
			if !slices.Equal(pa, pc) {
				t.Fatalf("%v: %v, read back %v", task, pa, pc)
			}
			_ = a.Learn(s)
			_ = c.Learn(s)
		}
		if a.NumLeaves != c.NumLeaves || a.NumLeaves < 2 {
			t.Fatalf("%d and %d leaves", a.NumLeaves, c.NumLeaves)
		}
	}
	// broken files fail instead of panicking later
	for _, broken := range []string{
		`{}`,
		`{"config":{"task":0,"inputs":2,"labels":["a","b"]},"inputs":[{},{}]}`,
		`{"config":{"task":0,"inputs":2,"labels":["a","b"]},"inputs":[{},{}],"root":{"feature":5,"left":{"leaf":{}},"right":{"leaf":{}}}}`,
		`{"config":{"task":0,"inputs":2,"labels":["a","b"]},"inputs":[{},{}],"root":{"leaf":{"classes":[0]}}}`,
		`{"config":{"task":0,"inputs":2,"labels":["a","b"]},"inputs":[{},{}],"root":{"leaf":{"classes":[0,0],"hists":[{"feature":0,"edges":[1],"counts":[0]}]}}}`,
	} {
		var tr Tree
		if err := json.Unmarshal([]byte(broken), &tr); err == nil {
			t.Errorf("accepted %s", broken)
		}
	}
}

func TestTreeErrors(t *testing.T) {
	for name, cfg := range map[string]Config{
		"no inputs":    {Task: nn.Regression},
		"one label":    {Task: nn.Classification, Inputs: 2, Labels: []string{"a"}},
		"empty label":  {Task: nn.Classification, Inputs: 2, Labels: []string{"a", ""}},
		"features":     {Task: nn.Regression, Inputs: 2, Features: 3},
		"min branch":   {Task: nn.Regression, Inputs: 2, MinBranch: 0.5},
		"leaves":       {Task: nn.Regression, Inputs: 2, Leaves: 7},
		"unknown task": {Task: 9, Inputs: 2},
	} {
		if _, err := New(cfg); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	tree, _ := New(DefaultConfig(nn.Classification, 2, []string{"a", "b"}))
	for _, s := range []*learn.Sample{
		learn.NewClassificationSample([]float64{1}, "a"),
		learn.NewClassificationSample([]float64{1, math.NaN()}, "a"),
		learn.NewClassificationSample([]float64{1, 2}, "z"),
		{Vector: []float64{1, 2}, Class: 5},
	} {
		if err := tree.Learn(s); err == nil {
			t.Errorf("learned %+v", s)
		}
	}
	if err := tree.LearnWeighted(learn.NewClassificationSample([]float64{1, 2}, "a"), math.Inf(1)); err == nil {
		t.Error("infinite weight accepted")
	}
	if _, err := tree.Predict([]float64{1}); err == nil || !strings.Contains(err.Error(), "inputs") {
		t.Errorf("Predict: %v", err)
	}
	reg, _ := New(DefaultConfig(nn.Regression, 1, nil))
	if err := reg.Learn(learn.NewRegressionSample([]float64{1}, math.Inf(1))); err == nil {
		t.Error("infinite target accepted")
	}
	// an empty tree predicts uniform probabilities or zero
	p, _ := tree.Predict([]float64{0, 0})
	if p[0] != 0.5 {
		t.Errorf("empty tree: %v", p)
	}
}
