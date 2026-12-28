package anomaly

import (
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/nn"
)

func TestTooManyLeaves(t *testing.T) {
	if _, err := New(2, Config{Trees: 1000, Depth: 16}); err == nil || !strings.Contains(err.Error(), "2^22") {
		t.Fatalf("err %v", err)
	}
}

func TestFitErrors(t *testing.T) {
	set := &learn.Set{Task: nn.Regression, Samples: []*learn.Sample{
		learn.NewRegressionSample([]float64{1, 2}, 0),
		learn.NewRegressionSample([]float64{1}, 0),
	}}
	if _, err := Fit(set, Config{Trees: 2000}); err == nil || !strings.Contains(err.Error(), "Trees") {
		t.Fatalf("invalid config: err %v", err)
	}
	if _, err := Fit(set, Config{}); err == nil || !strings.Contains(err.Error(), "sample 1") {
		t.Fatalf("short sample: err %v", err)
	}
}
