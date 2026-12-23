package hoeffding

import (
	"encoding/json"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/nn"
)

// FuzzReadForest reads broken forests and trees: none may make reading,
// Predict or Learn panic.
func FuzzReadForest(f *testing.F) {
	rng := rand.New(rand.NewPCG(1, 1))
	cfg := DefaultForestConfig(nn.Classification, 5, []string{"a", "b", "c"})
	cfg.Trees, cfg.Tree.Grace = 2, 20
	forest, _ := NewForest(cfg)
	for range 300 {
		_ = forest.Learn(boxes(rng, 0.1))
	}
	b, _ := json.Marshal(forest)
	f.Add(b)
	tree, _ := New(DefaultConfig(nn.Regression, 2, nil))
	for range 50 {
		_ = tree.Learn(learn.NewRegressionSample([]float64{rng.Float64(), rng.Float64()}, rng.Float64()))
	}
	b, _ = json.Marshal(tree)
	f.Add(b)
	f.Fuzz(func(t *testing.T, data []byte) {
		x := []float64{0.1, -0.2, 0.3, 0.4, -0.5}
		var fo Forest
		if json.Unmarshal(data, &fo) == nil {
			if _, err := fo.Predict(x); err == nil {
				_ = fo.Learn(learn.NewClassificationSample(x, "a"))
				_ = fo.Learn(learn.NewRegressionSample(x, 1))
				_ = fo.Clone()
			}
		}
		var tr Tree
		if json.Unmarshal(data, &tr) == nil {
			if _, err := tr.Predict(x[:tr.Config.Inputs%6]); err == nil {
				_ = tr.Learn(learn.NewRegressionSample(x[:tr.Config.Inputs%6], 1))
				_ = tr.Clone()
			}
		}
	})
}
