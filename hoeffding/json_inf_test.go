package hoeffding

import (
	"encoding/json"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-learn/learn"
)

// TestSaveAfterSplit saves a forest after every sample: a split leaves new
// leaves with histograms that have seen no value yet.
func TestSaveAfterSplit(t *testing.T) {
	f, err := NewForest(ForestConfig{Trees: 3, Tree: Config{Inputs: 2, Labels: []string{"a", "b"}, Grace: 20}})
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(1, 2))
	splits := 0
	for i := range 3000 {
		x := []float64{rng.NormFloat64(), rng.NormFloat64()}
		label := "a"
		if x[0] > 0 {
			label = "b"
		}
		if err := f.Learn(&learn.Sample{Vector: x, Label: label}); err != nil {
			t.Fatal(err)
		}
		b, err := json.Marshal(f)
		if err != nil {
			t.Fatalf("sample %d: %v", i, err)
		}
		var g Forest
		if err := json.Unmarshal(b, &g); err != nil {
			t.Fatalf("sample %d: read back: %v", i, err)
		}
		if c, err := json.Marshal(&g); err != nil || string(c) != string(b) {
			t.Fatalf("sample %d: the forest read back is another: %v", i, err)
		}
		splits = max(splits, f.Members[0].Tree.Depth())
	}
	if splits < 1 {
		t.Fatal("the trees did not split")
	}
}
