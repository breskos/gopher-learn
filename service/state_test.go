package service

import (
	"bytes"
	"errors"
	"math/rand/v2"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/breskos/gopher-learn/nn"
)

// TestStateSurvivesRestart saves the state of a running service and starts
// a new one with it: feedback for the events of before the restart is
// accepted, corrections reach the replayed samples, new event IDs do not
// collide with old ones, and the state reads back as it was.
func TestStateSurvivesRestart(t *testing.T) {
	now := time.Unix(10_000, 0)
	cfg := DefaultConfig()
	cfg.Seed = 5
	cfg.Holdout = 40
	cfg.ReplaySize = 100
	cfg.PendingTTL = time.Hour
	cfg.Now = func() time.Time { return now }
	s, err := New(classifierNet(t, 2), nn.Classification, cfg)
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(6, 6))
	var labeled []string
	for range 300 {
		x, label := concept(rng, false)
		p, _ := s.Predict(x)
		if _, err := s.Feedback(p.ID, label); err != nil {
			t.Fatal(err)
		}
		labeled = append(labeled, p.ID)
	}
	waiting := map[string]string{}
	for range 20 {
		x, label := concept(rng, false)
		p, _ := s.Predict(x)
		waiting[p.ID] = label
		now = now.Add(time.Minute)
	}
	var buf bytes.Buffer
	if err := s.WriteState(&buf); err != nil {
		t.Fatal(err)
	}
	saved := s.State()
	if len(saved.Pending) != 20 || len(saved.Replay) != 100 || len(saved.Holdout) == 0 {
		t.Fatalf("%d pending, %d replay, %d holdout", len(saved.Pending), len(saved.Replay), len(saved.Holdout))
	}

	// the restart: 50 minutes later, with the live network
	now = now.Add(50 * time.Minute)
	st, err := ReadState(&buf)
	if err != nil {
		t.Fatal(err)
	}
	cfg.State = st
	r, err := New(s.Live().Network, nn.Classification, cfg)
	if err != nil {
		t.Fatal(err)
	}
	again := r.State()
	// the events that expired meanwhile are gone, the rest is equal
	var kept []PendingEvent
	for _, p := range saved.Pending {
		if now.Before(p.Expires) {
			kept = append(kept, p)
		}
	}
	if len(kept) == 0 || len(kept) == len(saved.Pending) {
		t.Fatalf("%d of %d events kept: the test needs some to expire", len(kept), len(saved.Pending))
	}
	saved.Pending = kept
	for _, x := range []*State{saved, again} {
		for i := range x.Pending {
			x.Pending[i].Expires = x.Pending[i].Expires.UTC()
		}
	}
	if !reflect.DeepEqual(saved, again) {
		t.Fatal("the restored state differs from the saved one")
	}
	for id, label := range waiting {
		_, err := r.Feedback(id, label)
		expired := !slicesContainsID(kept, id)
		if expired != errors.Is(err, ErrUnknownEvent) || !expired && err != nil {
			t.Fatalf("event %s (expired %v): %v", id, expired, err)
		}
	}
	// a correction of a sample in the replay buffer
	if _, err := r.Feedback(labeled[len(labeled)-1], "B"); err != nil {
		t.Fatalf("correction after the restart: %v", err)
	}
	p, _ := r.Predict([]float64{1, 1})
	if _, ok := waiting[p.ID]; ok || strings.HasPrefix(p.ID, saved.Prefix) != true {
		t.Fatalf("new ID %q collides or has another prefix than %q", p.ID, saved.Prefix)
	}
	for _, id := range labeled {
		if id == p.ID {
			t.Fatalf("new ID %q was used before the restart", p.ID)
		}
	}
}

func slicesContainsID(events []PendingEvent, id string) bool {
	for _, e := range events {
		if e.ID == id {
			return true
		}
	}
	return false
}

// TestStateRegression keeps the value statistics of the outlier filter.
func TestStateRegression(t *testing.T) {
	cfg := DefaultConfig()
	cfg.Seed = 7
	s, _ := New(regressorNet(t), nn.Regression, cfg)
	rng := rand.New(rand.NewPCG(8, 8))
	for range 400 {
		x := []float64{rng.NormFloat64(), rng.NormFloat64()}
		p, _ := s.Predict(x)
		if _, err := s.FeedbackValue(p.ID, 2*x[0]-x[1]); err != nil {
			t.Fatal(err)
		}
	}
	cfg.State = s.State()
	r, err := New(s.Live().Network, nn.Regression, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if r.values != s.values || r.State().Values.N < 100 {
		t.Fatalf("value statistics %+v, want %+v", r.values, s.values)
	}
	// the restored filter rejects an outlier at once, without a warm-up
	p, _ := r.Predict([]float64{0, 0})
	if _, err := r.FeedbackValue(p.ID, 1e6); !errors.Is(err, ErrOutlier) {
		t.Fatalf("outlier after the restart: %v", err)
	}
}

// TestStateErrors refuses states that do not fit the service.
func TestStateErrors(t *testing.T) {
	cfg := DefaultConfig()
	s, _ := New(classifierNet(t, 1), nn.Classification, cfg)
	rng := rand.New(rand.NewPCG(9, 9))
	for range 50 {
		x, label := concept(rng, false)
		p, _ := s.Predict(x)
		_, _ = s.Feedback(p.ID, label)
	}
	_, _ = s.Predict([]float64{1, 2})
	good := s.State()
	if len(good.Replay) == 0 || len(good.Pending) == 0 {
		t.Fatal("empty state")
	}
	for name, change := range map[string]func(st *State){
		"format":         func(st *State) { st.Format = 99 },
		"task":           func(st *State) { st.Task = "regression" },
		"inputs":         func(st *State) { st.Inputs = 3 },
		"labels":         func(st *State) { st.Labels = []string{"A", "C"} },
		"short sample":   func(st *State) { st.Replay[0].Input = []float64{1} },
		"unknown label":  func(st *State) { st.Replay[0].Label = "Z" },
		"twice":          func(st *State) { st.Replay[1].ID = st.Replay[0].ID },
		"event twice":    func(st *State) { st.Pending[0].ID = st.Replay[0].ID },
		"short output":   func(st *State) { st.Pending[0].Output = []float64{1} },
		"bad statistics": func(st *State) { st.Values.Dev = -1 },
	} {
		var buf bytes.Buffer
		_ = s.WriteState(&buf)
		st, err := ReadState(&buf)
		if err != nil {
			t.Fatal(err)
		}
		change(st)
		cfg.State = st
		if _, err := New(classifierNet(t, 1), nn.Classification, cfg); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	if _, err := ReadState(strings.NewReader(`{"format": 2}`)); err == nil {
		t.Error("ReadState: format 2 accepted")
	}
	if _, err := ReadState(strings.NewReader(`{`)); err == nil {
		t.Error("ReadState: broken JSON accepted")
	}
}
