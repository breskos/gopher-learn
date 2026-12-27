package hoeffding

import (
	"math/rand/v2"
	"testing"
	"time"

	"github.com/breskos/gopher-learn/nn"
)

// bound is the most floats a tree can hold: per leaf its statistics and a
// histogram of every feature it considers, per split two numbers.
func bound(cfg Config) int {
	stride := 3
	if cfg.Task == nn.Classification {
		stride = len(cfg.Labels)
	}
	features := cfg.Inputs
	if cfg.Features > 0 {
		features = cfg.Features
	}
	hist := (cfg.Bins - 1) + cfg.Bins*stride + stride + 2
	leaf := stride + cfg.Inputs + 6 + features*hist
	return cfg.MaxLeaves*leaf + cfg.MaxLeaves*2 + cfg.Inputs*3 + 3
}

// TestBoundedMemory learns a million records: the tree never holds more
// than its bound, and the time per record stays flat.
func TestBoundedMemory(t *testing.T) {
	if testing.Short() {
		t.Skip("a million records")
	}
	cfg := DefaultConfig(nn.Regression, 10, nil)
	cfg.MaxLeaves = 200
	tree, _ := New(cfg)
	rng := rand.New(rand.NewPCG(1, 1))
	limit := bound(tree.Config)
	var times []time.Duration
	start := time.Now()
	for i := range 1_000_000 {
		if err := tree.Learn(friedman(rng)); err != nil {
			t.Fatal(err)
		}
		if i%250_000 == 249_999 {
			times = append(times, time.Since(start))
			start = time.Now()
			if size := tree.Size(); size > limit {
				t.Fatalf("after %d records: %d floats, bound %d", i+1, size, limit)
			}
		}
	}
	t.Logf("%d leaves, %d of at most %d floats; time per 250,000 records %v", tree.NumLeaves, tree.Size(), limit, times)
	if tree.NumLeaves > cfg.MaxLeaves {
		t.Fatalf("%d leaves", tree.NumLeaves)
	}
	// the last quarter is not much slower than the second (the first
	// includes the growth)
	if times[3] > 2*times[1]+50*time.Millisecond {
		t.Errorf("slower over time: %v", times)
	}

	fc := DefaultForestConfig(nn.Classification, 5, []string{"a", "b", "c"})
	fc.Tree.MaxLeaves, fc.Seed = 100, 2
	f, _ := NewForest(fc)
	// every member may hold a tree and a background tree
	flimit := 2 * fc.Trees * bound(f.Members[0].Tree.Config)
	for i := range 300_000 {
		s := boxes(rng, 0.05)
		if i/50_000%2 == 1 {
			s = flipped(rng)
		}
		if err := f.Learn(s); err != nil {
			t.Fatal(err)
		}
		if i%50_000 == 49_999 && f.Size() > flimit {
			t.Fatalf("forest after %d records: %d floats, bound %d", i+1, f.Size(), flimit)
		}
	}
	t.Logf("forest: %d floats of at most %d, %d trees replaced", f.Size(), flimit, f.Replaced)
}
