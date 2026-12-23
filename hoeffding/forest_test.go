package hoeffding

import (
	"encoding/json"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/nn"
)

// flipped swaps the classes b and c of boxes, an abrupt drift.
func flipped(rng *rand.Rand) *learn.Sample {
	s := boxes(rng, 0.05)
	switch s.Label {
	case "b":
		s.Label = "c"
	case "c":
		s.Label = "b"
	}
	return s
}

func TestForestDrift(t *testing.T) {
	labels := []string{"a", "b", "c"}
	cfg := DefaultForestConfig(nn.Classification, 5, labels)
	cfg.Seed = 1
	f, err := NewForest(cfg)
	if err != nil {
		t.Fatal(err)
	}
	tree, _ := New(DefaultConfig(nn.Classification, 5, labels))
	rng := rand.New(rand.NewPCG(2, 3))
	before := prequential(t, f, func() *learn.Sample { return boxes(rng, 0.05) }, 10000, labels)
	rng = rand.New(rand.NewPCG(2, 3))
	treeBefore := prequential(t, tree, func() *learn.Sample { return boxes(rng, 0.05) }, 10000, labels)
	after := prequential(t, f, func() *learn.Sample { return flipped(rng) }, 10000, labels)
	rng = rand.New(rand.NewPCG(4, 5))
	treeAfter := prequential(t, tree, func() *learn.Sample { return flipped(rng) }, 10000, labels)
	t.Logf("forest %.4f → %.4f (%d trees replaced, %d leaves), tree %.4f → %.4f", before, after, f.Replaced, f.Leaves(), treeBefore, treeAfter)
	if before < 0.9 || after < 0.9 {
		t.Errorf("forest: accuracy %.4f before and %.4f after the drift", before, after)
	}
	if f.Replaced == 0 {
		t.Error("no tree was replaced after the drift")
	}
	// a single tree without detectors keeps the old concept in its leaves
	if treeAfter > after {
		t.Errorf("the tree recovers better (%.4f) than the forest (%.4f)", treeAfter, after)
	}
}

func TestForestRegression(t *testing.T) {
	cfg := DefaultForestConfig(nn.Regression, 10, nil)
	cfg.Seed = 3
	f, _ := NewForest(cfg)
	rng := rand.New(rand.NewPCG(3, 4))
	mae := prequential(t, f, func() *learn.Sample { return friedman(rng) }, 40000, nil)
	t.Logf("MAE %.3f, %d leaves, %d replaced", mae, f.Leaves(), f.Replaced)
	if mae > 1.9 {
		t.Errorf("MAE %.3f", mae)
	}
}

func TestForestJSON(t *testing.T) {
	cfg := DefaultForestConfig(nn.Classification, 5, []string{"a", "b", "c"})
	cfg.Trees, cfg.Seed = 4, 7
	a, _ := NewForest(cfg)
	rng := rand.New(rand.NewPCG(8, 9))
	for range 3000 {
		_ = a.Learn(boxes(rng, 0.1))
	}
	b, err := json.Marshal(a)
	if err != nil {
		t.Fatal(err)
	}
	var c Forest
	if err := json.Unmarshal(b, &c); err != nil {
		t.Fatal(err)
	}
	for range 5000 {
		s := flipped(rng)
		pa, _ := a.Predict(s.Vector)
		pc, _ := c.Predict(s.Vector)
		if !slices.Equal(pa, pc) {
			t.Fatalf("%v, read back %v", pa, pc)
		}
		_ = a.Learn(s)
		_ = c.Learn(s)
	}
	if a.Replaced != c.Replaced || a.Leaves() != c.Leaves() {
		t.Fatalf("replaced %d and %d, leaves %d and %d", a.Replaced, c.Replaced, a.Leaves(), c.Leaves())
	}
	for _, broken := range []string{`{}`, `{"config":{"tree":{"inputs":5}},"members":[null]}`, `{"config":{"tree":{"inputs":5}},"members":[{"tree":{}}]}`} {
		var f Forest
		if err := json.Unmarshal([]byte(broken), &f); err == nil {
			t.Errorf("accepted %s", broken)
		}
	}
}

func TestForestErrors(t *testing.T) {
	if _, err := NewForest(ForestConfig{}); err == nil {
		t.Error("no inputs accepted")
	}
	cfg := DefaultForestConfig(nn.Regression, 2, nil)
	cfg.Lambda = 1000
	if _, err := NewForest(cfg); err == nil {
		t.Error("lambda 1000 accepted")
	}
	f, _ := NewForest(DefaultForestConfig(nn.Regression, 2, nil))
	if err := f.Learn(learn.NewRegressionSample([]float64{1}, 1)); err == nil {
		t.Error("short sample accepted")
	}
	if _, err := f.Predict([]float64{1}); err == nil {
		t.Error("short input accepted")
	}
	if err := f.Learn(&learn.Sample{Vector: []float64{1, 2}, Value: 1, Weight: -1}); err == nil {
		t.Error("negative weight accepted")
	}
}

// TestClone checks that a clone goes on like the original and shares no
// memory with it.
func TestClone(t *testing.T) {
	cfg := DefaultForestConfig(nn.Classification, 5, []string{"a", "b", "c"})
	cfg.Trees, cfg.Seed = 4, 7
	a, _ := NewForest(cfg)
	rng := rand.New(rand.NewPCG(8, 9))
	for range 4000 {
		_ = a.Learn(boxes(rng, 0.1))
	}
	before, _ := json.Marshal(a)
	c := a.Clone()
	for range 4000 {
		s := flipped(rng)
		pa, _ := a.Predict(s.Vector)
		pc, _ := c.Predict(s.Vector)
		if !slices.Equal(pa, pc) {
			t.Fatalf("%v, clone %v", pa, pc)
		}
		_ = a.Learn(s)
		_ = c.Learn(s)
	}
	// learning on the clone alone leaves the original as it was
	d := a.Clone()
	frozen, _ := json.Marshal(a)
	for range 2000 {
		_ = d.Learn(boxes(rng, 0.1))
	}
	if after, _ := json.Marshal(a); string(after) != string(frozen) || string(before) == string(frozen) {
		t.Fatal("the clone shares memory with the original")
	}
	tr, _ := New(DefaultConfig(nn.Regression, 10, nil))
	for range 100 { // the buffer is not full yet
		_ = tr.Learn(friedman(rng))
	}
	tc := tr.Clone()
	for range 3000 {
		s := friedman(rng)
		_ = tr.Learn(s)
		_ = tc.Learn(s)
	}
	x := friedman(rng).Vector
	pa, _ := tr.Predict(x)
	pc, _ := tc.Predict(x)
	if pa[0] != pc[0] || tr.NumLeaves != tc.NumLeaves {
		t.Fatalf("tree clone: %v and %v", pa, pc)
	}
}
