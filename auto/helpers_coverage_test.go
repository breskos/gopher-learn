package auto

import (
	"math"
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/evaluation"
)

func TestEntityIsTarget(t *testing.T) {
	if _, err := (Config{Target: "y", Entity: "y"}).withDefaults(); err == nil || !strings.Contains(err.Error(), "entity column") {
		t.Fatalf("err %v", err)
	}
}

func TestSearchHelpers(t *testing.T) {
	if q := quantile([]float64{1, 2, 3}, 1); q != 3 {
		t.Errorf("quantile 1: %v", q)
	}
	if m, s := meanStd([]float64{4}); m != 4 || s != 0 {
		t.Errorf("one score: %v %v", m, s)
	}
	s := &search{metric: evaluation.Accuracy}
	if !s.better(0.5, math.NaN()) || s.better(math.NaN(), 0.5) {
		t.Error("NaN must lose")
	}
	if g := s.gap(math.NaN(), 0.9); !math.IsInf(g, 1) {
		t.Errorf("gap of NaN %v", g)
	}
	if got := s.prune([]int{3}); len(got) != 1 || got[0] != 3 {
		t.Errorf("prune of one %v", got)
	}
	if or(0, 7) != 7 || or(2, 7) != 2 {
		t.Error("or")
	}
}
