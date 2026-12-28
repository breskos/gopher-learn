package service

import (
	"bytes"
	"log/slog"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-learn/online"
)

func TestConfigEdges(t *testing.T) {
	if _, err := New(classifierNet(t, 1), nn.Classification, Config{DriftDelta: -1}); err == nil || !strings.Contains(err.Error(), "DriftDelta") {
		t.Errorf("negative DriftDelta: %v", err)
	}
	empty := learn.NewSet(nn.Classification)
	for _, l := range []string{"A", "B"} {
		if err := empty.AddClass(l); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := New(classifierNet(t, 1), nn.Classification, Config{Reference: empty}); err == nil || !strings.Contains(err.Error(), "empty reference set") {
		t.Errorf("empty reference: %v", err)
	}
}

// TestPageHinkleyAndLogger runs feedback through the Page-Hinkley detector
// with a logger of the caller.
func TestPageHinkleyAndLogger(t *testing.T) {
	var log bytes.Buffer
	s, err := New(classifierNet(t, 1), nn.Classification, Config{Drift: online.PageHinkley, Logger: slog.New(slog.NewTextHandler(&log, nil))})
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(3, 3))
	delayed(t, s, rng, 300, 0, func(i int) bool { return i >= 150 })
	if s.logger() == nil || s.ph == nil {
		t.Fatal("no Page-Hinkley detector")
	}
}

func TestPassesWithNaN(t *testing.T) {
	s := &Service{}
	if s.passes(math.NaN(), 0.5) || !s.passes(0.5, math.NaN()) {
		t.Fatal("a NaN score must fail, a NaN live score must let the candidate pass")
	}
}

// TestStateWithMorePendingThanRoom resumes a state with more waiting
// predictions than PendingSize: the oldest are dropped.
func TestStateWithMorePendingThanRoom(t *testing.T) {
	s, err := New(classifierNet(t, 1), nn.Classification, Config{})
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(4, 4))
	for range 5 {
		x, _ := concept(rng, false)
		if _, err := s.Predict(x); err != nil {
			t.Fatal(err)
		}
	}
	r, err := New(classifierNet(t, 1), nn.Classification, Config{PendingSize: 2, State: s.State()})
	if err != nil {
		t.Fatal(err)
	}
	if r.Pending() != 2 {
		t.Fatalf("%d pending, want 2", r.Pending())
	}
}
