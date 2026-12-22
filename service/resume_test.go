package service

import (
	"fmt"
	"math/rand/v2"
	"path/filepath"
	"testing"

	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-learn/persist"
)

// TestSnapshotOptimizer checks that every snapshot holds the state of the
// optimizer at the moment of the version, that old states are removed with
// their versions and that Resume starts a new service with it.
func TestSnapshotOptimizer(t *testing.T) {
	cfg := DefaultConfig()
	cfg.Seed = 3
	cfg.LearningRate = 0.01
	cfg.Optimizer = nn.DefaultAdam
	cfg.SnapshotDir = t.TempDir()
	cfg.SnapshotOptimizer = true
	cfg.History = 3
	states := map[int]string{}
	var s *Service
	cfg.OnPublish = func(v Version) {
		data, err := nn.MarshalOptimizer(s.opt)
		if err != nil {
			t.Fatal(err)
		}
		states[v.Number] = string(data)
	}
	var err error
	if s, err = New(classifierNet(t, 3), nn.Classification, cfg); err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(4, 4))
	for range 800 {
		x, label := concept(rng, false)
		p, _ := s.Predict(x)
		_, _ = s.Feedback(p.ID, label)
	}
	live := s.Live().Number
	if live < 4 {
		t.Fatalf("only %d versions", live)
	}
	models, _ := filepath.Glob(filepath.Join(cfg.SnapshotDir, "model-*.json"))
	opts, _ := filepath.Glob(filepath.Join(cfg.SnapshotDir, "optimizer-*.json"))
	if len(models) != cfg.History || len(opts) != cfg.History {
		t.Fatalf("%d model and %d optimizer files, want %d each", len(models), len(opts), cfg.History)
	}
	path := filepath.Join(cfg.SnapshotDir, fmt.Sprintf("optimizer-%06d.json", live))
	opt, err := persist.LoadOptimizer(path)
	if err != nil {
		t.Fatal(err)
	}
	data, _ := nn.MarshalOptimizer(opt)
	if string(data) != states[live] {
		t.Fatal("the saved state is not the state at the time of the version")
	}
	net, err := persist.LoadNetwork(filepath.Join(cfg.SnapshotDir, fmt.Sprintf("model-%06d.json", live)))
	if err != nil {
		t.Fatal(err)
	}
	restart := cfg
	restart.SnapshotDir, restart.SnapshotOptimizer, restart.OnPublish, restart.Resume = "", false, nil, opt
	r, err := New(net, nn.Classification, restart)
	if err != nil {
		t.Fatal(err)
	}
	if r.opt != opt {
		t.Fatal("Resume is not the optimizer of the shadow network")
	}

	// an optimizer of its own: no state file, no snapshot error
	own := DefaultConfig()
	own.SnapshotDir = t.TempDir()
	own.SnapshotOptimizer = true
	own.Optimizer = func() nn.Optimizer { return struct{ nn.Optimizer }{nn.SGD()} }
	o, err := New(classifierNet(t, 5), nn.Classification, own)
	if err != nil {
		t.Fatal(err)
	}
	o.Publish()
	if o.Stats().SnapshotErrors != 0 {
		t.Fatal("snapshot error")
	}
	if files, _ := filepath.Glob(filepath.Join(own.SnapshotDir, "optimizer-*.json")); len(files) != 0 {
		t.Fatalf("state files of an own optimizer: %v", files)
	}
	if files, _ := filepath.Glob(filepath.Join(own.SnapshotDir, "model-*.json")); len(files) != o.Live().Number {
		t.Fatalf("model files %v", files)
	}
}

// TestSnapshotOptimizerOff checks that without SnapshotOptimizer the
// snapshots hold the networks only, as before, and that the switch needs a
// directory.
func TestSnapshotOptimizerOff(t *testing.T) {
	cfg := DefaultConfig()
	cfg.Optimizer = nn.DefaultAdam
	cfg.SnapshotDir = t.TempDir()
	s, err := New(classifierNet(t, 6), nn.Classification, cfg)
	if err != nil {
		t.Fatal(err)
	}
	s.Publish()
	if files, _ := filepath.Glob(filepath.Join(cfg.SnapshotDir, "optimizer-*.json")); len(files) != 0 {
		t.Fatalf("optimizer files without SnapshotOptimizer: %v", files)
	}
	if files, _ := filepath.Glob(filepath.Join(cfg.SnapshotDir, "model-*.json")); len(files) != s.Live().Number {
		t.Fatalf("model files %v", files)
	}
	bad := DefaultConfig()
	bad.SnapshotOptimizer = true
	if _, err := New(classifierNet(t, 6), nn.Classification, bad); err == nil {
		t.Error("SnapshotOptimizer without SnapshotDir")
	}
}
