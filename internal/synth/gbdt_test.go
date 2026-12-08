package synth_test

import (
	"testing"
	"time"

	"github.com/breskos/gopher-learn/evaluation"
	"github.com/breskos/gopher-learn/gbdt"
	"github.com/breskos/gopher-learn/linear"
	"github.com/breskos/gopher-learn/nn"
)

// TestBoostedTrees checks gradient-boosted trees on the synthetic data and
// compares them with the classic baselines.
func TestBoostedTrees(t *testing.T) {
	if testing.Short() {
		t.Skip("quality tests train real models")
	}
	cases := []struct {
		path   string
		rows   int
		cfg    gbdt.Config
		metric evaluation.Metric
		min    float64
	}{
		{"classification/blobs.csv", 4000, gbdt.Config{}, evaluation.Accuracy, 0.99},
		{"classification/imbalanced.csv", 6000, gbdt.Config{}, evaluation.MacroAUC, 0.95},
		{"classification/spirals.csv", 4000, gbdt.Config{Trees: 300}, evaluation.Accuracy, 0.97},
		{"classification/high-dim.csv", 4000, gbdt.Config{ColSample: 0.5}, evaluation.Accuracy, 0.85},
		{"regression/friedman1.csv", 6000, gbdt.Config{Trees: 500, MaxDepth: 4, LearningRate: 0.05}, evaluation.R2, 0.9},
		{"regression/unscaled.csv", 6000, gbdt.Config{}, evaluation.R2, 0.93},
	}
	for _, c := range cases {
		t.Run(c.path, func(t *testing.T) {
			train, test := split(t, dataset(t, c.path, c.rows))
			c.cfg.Seed = 1
			start := time.Now()
			m, err := gbdt.Fit(train, c.cfg)
			if err != nil {
				t.Fatal(err)
			}
			took := time.Since(start)
			e, err := m.Evaluate(test, 0.05)
			if err != nil {
				t.Fatal(err)
			}
			got := c.metric.Value(e)
			// the classic baseline on the same split
			var base float64
			if train.Task == nn.Regression {
				r, _ := linear.FitRegression(train, linear.RegressionConfig{})
				eb, _ := r.Evaluate(test, 0.05)
				base = c.metric.Value(eb)
			} else {
				l, _ := linear.FitLogistic(train, linear.LogisticConfig{})
				eb, _ := l.Evaluate(test)
				base = c.metric.Value(eb)
			}
			t.Logf("%s %s: trees %.3f, linear %.3f, %d trees in %v", c.path, c.metric.Name, got, base, len(m.Trees), took.Round(time.Millisecond))
			if got < c.min {
				t.Fatalf("%s %.3f below %.3f", c.metric.Name, got, c.min)
			}
		})
	}
}
