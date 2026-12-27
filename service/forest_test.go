package service

import (
	"bytes"
	"math/rand/v2"
	"path/filepath"
	"testing"

	"github.com/breskos/gopher-learn/hoeffding"
	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-learn/persist"
)

func newForest(t testing.TB, task nn.Task) *hoeffding.Forest {
	t.Helper()
	var labels []string
	if task == nn.Classification {
		labels = []string{"A", "B"}
	}
	cfg := hoeffding.DefaultForestConfig(task, 2, labels)
	cfg.Seed = 3
	f, err := hoeffding.NewForest(cfg)
	if err != nil {
		t.Fatal(err)
	}
	return f
}

// forestAccuracy measures the live forest on fresh points of a concept.
func forestAccuracy(t testing.TB, s *Service, flipped bool) float64 {
	t.Helper()
	rng := rand.New(rand.NewPCG(99, 99))
	correct := 0
	for range 1000 {
		x, label := concept(rng, flipped)
		p, err := s.Live().Forest.Predict(x)
		if err != nil {
			t.Fatal(err)
		}
		if s.labels[nn.ArgMax(p)] == label {
			correct++
		}
	}
	return float64(correct) / 1000
}

func TestForestService(t *testing.T) {
	cfg := DefaultConfig()
	cfg.Seed = 4
	cfg.Holdout = 200
	cfg.SnapshotDir = t.TempDir()
	s, err := NewForest(newForest(t, nn.Classification), cfg)
	if err != nil {
		t.Fatal(err)
	}
	if s.Live().Network != nil || s.Live().Forest == nil {
		t.Fatal("version 1 is no forest")
	}
	rng := rand.New(rand.NewPCG(5, 6))
	delayed(t, s, rng, 6000, 50, func(int) bool { return false })
	before := forestAccuracy(t, s, false)
	// the concept flips; the forest replaces its trees, the guardrail
	// follows on the rolling holdout set
	delayed(t, s, rng, 12000, 50, func(int) bool { return true })
	after := forestAccuracy(t, s, true)
	st := s.Stats()
	t.Logf("accuracy %.3f, after the flip %.3f; %d versions, %d rollbacks, trees replaced %d", before, after, st.Published, st.Rollbacks, s.Live().Forest.Replaced)
	if before < 0.95 || after < 0.95 {
		t.Errorf("accuracy %.3f before and %.3f after the flip", before, after)
	}
	if st.Published < 2 || s.Live().Forest.Replaced == 0 {
		t.Errorf("%d versions published, %d trees replaced", st.Published, s.Live().Forest.Replaced)
	}
	// snapshots are forests
	files, _ := filepath.Glob(filepath.Join(cfg.SnapshotDir, "forest-*.json"))
	if len(files) == 0 || len(files) > cfg.History {
		t.Fatalf("%d snapshots", len(files))
	}
	if _, err := persist.LoadForest(files[len(files)-1]); err != nil {
		t.Fatal(err)
	}
	// the live forest is a copy: learning goes on in the shadow
	live := s.Live().Forest
	n := live.Samples
	delayed(t, s, rng, 50, 0, func(int) bool { return true })
	if live.Samples != n {
		t.Fatal("the live forest learned")
	}
	if _, err := s.Rollback(); err != nil {
		t.Fatal(err)
	}
	// a restart with the state keeps the pending predictions
	p, _ := s.Predict([]float64{1, 1})
	var buf bytes.Buffer
	if err := s.WriteState(&buf); err != nil {
		t.Fatal(err)
	}
	stt, err := ReadState(&buf)
	if err != nil {
		t.Fatal(err)
	}
	cfg.State, cfg.SnapshotDir = stt, ""
	r, err := NewForest(s.Live().Forest, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := r.Feedback(p.ID, "A"); err != nil {
		t.Fatalf("feedback after the restart: %v", err)
	}
}

func TestForestServiceRegression(t *testing.T) {
	cfg := DefaultConfig()
	cfg.Seed = 7
	s, err := NewForest(newForest(t, nn.Regression), cfg)
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(8, 8))
	f := func(x []float64) float64 { return 2*x[0] - x[1] }
	sum := 0.0
	for i := range 8000 {
		x := []float64{rng.NormFloat64(), rng.NormFloat64()}
		p, err := s.Predict(x)
		if err != nil {
			t.Fatal(err)
		}
		if i >= 7000 {
			d := p.Value - f(x)
			sum += d * d
		}
		if _, err := s.FeedbackValue(p.ID, f(x)+0.1*rng.NormFloat64()); err != nil {
			t.Fatal(err)
		}
	}
	mse := sum / 1000
	t.Logf("MSE %.4f of the last 1000 predictions", mse)
	if mse > 0.1 {
		t.Errorf("MSE %.4f", mse)
	}
}

func TestNewForestErrors(t *testing.T) {
	if _, err := NewForest(nil, DefaultConfig()); err == nil {
		t.Error("nil forest accepted")
	}
	cfg := DefaultConfig()
	cfg.Optimizer = func() nn.Optimizer { return nn.SGD() }
	if _, err := NewForest(newForest(t, nn.Classification), cfg); err == nil {
		t.Error("optimizer accepted")
	}
	cfg = DefaultConfig()
	cfg.Inputs = make([]Range, 3)
	if _, err := NewForest(newForest(t, nn.Classification), cfg); err == nil {
		t.Error("3 input ranges for 2 inputs accepted")
	}
}
