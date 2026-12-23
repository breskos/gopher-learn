package service

import (
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-learn/anomaly"
	"github.com/breskos/gopher-learn/nn"
)

// TestAnomaly checks that a service with a detector scores every input,
// flags the inputs far from the others, counts them and keeps learning.
func TestAnomaly(t *testing.T) {
	d, err := anomaly.New(2, anomaly.Config{Window: 100})
	if err != nil {
		t.Fatal(err)
	}
	cfg := DefaultConfig()
	cfg.Anomaly = d
	s, err := New(classifierNet(t, 1), nn.Classification, cfg)
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(1, 1))
	for i := range 99 {
		x, _ := concept(rng, false)
		p, err := s.Predict(x)
		if err != nil {
			t.Fatal(err)
		}
		if p.Anomaly != 0 || p.Anomalous {
			t.Fatalf("input %d scored before the first window: %+v", i, p)
		}
	}
	for range 200 {
		x, _ := concept(rng, false)
		if _, err := s.Predict(x); err != nil {
			t.Fatal(err)
		}
	}
	far, err := s.Predict([]float64{9, -9})
	if err != nil {
		t.Fatal(err)
	}
	near, _ := s.Predict([]float64{0.1, 0})
	if !far.Anomalous || far.Anomaly != 1 || near.Anomalous || near.Anomaly > 0.8 {
		t.Errorf("far %v %v, near %v %v", far.Anomaly, far.Anomalous, near.Anomaly, near.Anomalous)
	}
	if st := s.Stats(); st.Anomalies < 1 || st.Anomalies > 10 {
		t.Errorf("%d anomalies counted", st.Anomalies)
	}
	if d.Seen() != 301 {
		t.Errorf("the detector learned %d inputs, want 301", d.Seen())
	}
	if _, err := s.Predict([]float64{1}); err == nil {
		t.Error("short input")
	}
	other, _ := anomaly.New(3, anomaly.Config{})
	cfg.Anomaly = other
	if _, err := New(classifierNet(t, 1), nn.Classification, cfg); err == nil {
		t.Error("detector with three inputs for a network with two")
	}
}
