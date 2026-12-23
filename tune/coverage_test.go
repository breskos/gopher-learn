package tune

import (
	"context"
	"errors"
	"math"
	"slices"
	"testing"

	"github.com/breskos/gopher-learn/gbdt"
	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/nn"
)

func TestRanked(t *testing.T) {
	r := &Result{Higher: true, Trials: []Trial{{Mean: 0.5}, {Mean: 0.9}, {Mean: 0.5}, {Mean: 0.7}}}
	var means []float64
	for _, tr := range r.Ranked() {
		means = append(means, tr.Mean)
	}
	if !slices.Equal(means, []float64{0.9, 0.7, 0.5, 0.5}) {
		t.Errorf("ranked %v", means)
	}
	o := &Outcome[float64]{Higher: false, Trials: []Scored[float64]{{Config: 1, Mean: 3}, {Config: 2, Mean: 1}, {Config: 3, Mean: 3}}}
	var configs []float64
	for _, s := range o.Ranked() {
		configs = append(configs, s.Config)
	}
	if !slices.Equal(configs, []float64{2, 1, 3}) {
		t.Errorf("ranked %v; ties keep their order", configs)
	}
}

func TestRandomWithoutRand(t *testing.T) {
	s := Space{Hidden: [][]int{{2}, {4}, {8}}, LearningRate: []float64{0.1, 0.01, 0.001}}
	if got := s.Random(4, nil); len(got) != 4 {
		t.Errorf("%d candidates, want 4", len(got))
	}
	got := sample(10, 3, nil, func(i int) int { return i })
	if len(got) != 3 || got[0] == got[1] || got[1] == got[2] || got[0] == got[2] {
		t.Errorf("sample %v", got)
	}
	if m, s := meanStd([]float64{2}); m != 2 || s != 0 {
		t.Errorf("one value: %v %v", m, s)
	}
}

func TestSearchModelsErrors(t *testing.T) {
	ctx := context.Background()
	data := sparse(60, 1)
	if _, err := SearchLinear(ctx, data, []float64{1}, Config{Folds: 1}); err == nil {
		t.Error("one fold: no error")
	}
	if _, err := SearchLinear(ctx, data, []float64{-1}, Config{}); err == nil {
		t.Error("a negative L2 penalty: no error")
	}
	if _, err := SearchLinear(ctx, xor(60, 1), []float64{math.NaN()}, Config{}); err == nil {
		t.Error("an L2 penalty of NaN for a classification: no error")
	}
	if _, err := SearchTrees(ctx, data, []gbdt.Config{{Trees: 10, MaxDepth: -1}}, Config{}); err == nil {
		t.Error("an invalid tree config: no error")
	}
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := SearchLinear(cancelled, data, []float64{1}, Config{}); !errors.Is(err, context.Canceled) {
		t.Errorf("want context.Canceled, got %v", err)
	}
}

func TestSearchIncompleteData(t *testing.T) {
	gaps := rings(40, 1)
	gaps.Missing = true
	ok := []Candidate{{Hidden: []int{4}, LearningRate: 0.01, BatchSize: 8}}
	if _, err := Search(context.Background(), gaps, ok, Config{}); !errors.Is(err, learn.ErrMissing) {
		t.Errorf("Search with missing values: %v", err)
	}
	if _, _, err := Fit(context.Background(), gaps, ok[0], Config{}); !errors.Is(err, learn.ErrMissing) {
		t.Errorf("Fit with missing values: %v", err)
	}
	empty := learn.NewSet(nn.Regression)
	if _, err := SearchTrees(context.Background(), empty, []gbdt.Config{{}}, Config{}); err == nil {
		t.Error("no data: no error")
	}
	if _, err := SearchTrees(context.Background(), sparse(20, 1), nil, Config{}); err == nil {
		t.Error("no configurations: no error")
	}
}
