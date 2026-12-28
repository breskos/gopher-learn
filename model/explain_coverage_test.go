package model

import (
	"context"
	"errors"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/gbdt"
	"github.com/breskos/gopher-learn/nn"
)

// TestShapleyErrors: an error of the game stops the computation, wherever
// it comes.
func TestShapleyErrors(t *testing.T) {
	broken := errors.New("broken")
	for _, n := range []int{3, exactColumns + 2} {
		for fail := range 4 {
			calls := 0
			_, err := shapley(n, &Explanation{}, func([]bool) (float64, error) {
				calls++
				if calls > fail {
					return 0, broken
				}
				return 1, nil
			})
			if !errors.Is(err, broken) {
				t.Fatalf("%d columns, failing after %d calls: err %v", n, fail, err)
			}
		}
	}
	var e Explanation
	phi, err := shapley(0, &e, func([]bool) (float64, error) { return 2, nil })
	if err != nil || len(phi) != 0 || !e.Exact || e.Base != 2 || e.Value != 2 {
		t.Fatalf("no columns: %v %v %+v", phi, err, e)
	}
}

func TestExplainBrokenModels(t *testing.T) {
	ctx := context.Background()
	records := mixedRecords(120, rand.New(rand.NewPCG(1, 1)))
	trees, _, err := Train(ctx, records, Config{Target: "y", Task: nn.Regression, Learner: Trees, Ignore: []string{"class"}, Trees: gbdt.Config{Trees: 5, MaxDepth: 2}, Rand: rand.New(rand.NewPCG(2, 2))})
	if err != nil {
		t.Fatal(err)
	}
	noCover := copied(t, trees)
	for i := range noCover.Trees.Trees {
		noCover.Trees.Trees[i].Cover = nil
	}
	noCover.Means = nil
	if _, err := noCover.Explain(records[0]); err == nil || !strings.Contains(err.Error(), "SetBackground") {
		t.Fatalf("trees without cover: err %v", err)
	}

	for _, learner := range []Learner{Linear, Network} {
		m, _, err := Train(ctx, records, Config{Target: "y", Task: nn.Regression, Learner: learner, Ignore: []string{"class"}, Fit: nn.FitConfig{Epochs: 2}, Rand: rand.New(rand.NewPCG(3, 3))})
		if err != nil {
			t.Fatal(err)
		}
		short := copied(t, m)
		short.Means = short.Means[1:]
		if _, err := short.Explain(records[0]); !errors.Is(err, nn.ErrDimension) {
			t.Fatalf("%v with short means: err %v", learner, err)
		}
	}

	cfgs := []Config{
		{Target: "y", Task: nn.Regression, Learner: Linear, Ignore: []string{"class"}},
		{Target: "y", Task: nn.Regression, Learner: Trees, Ignore: []string{"class"}, Trees: gbdt.Config{Trees: 5, MaxDepth: 2}, Rand: rand.New(rand.NewPCG(2, 2))},
	}
	ens, err := TrainEnsemble(ctx, records, EnsembleConfig{Members: cfgs})
	if err != nil {
		t.Fatal(err)
	}
	if err := ens.SetBackground(records); err != nil {
		t.Fatal(err)
	}
	if err := ens.SetBackground([]Record{{"a": "x", "b": "1"}}); err == nil || !strings.Contains(err.Error(), "member 0") {
		t.Fatalf("background of an invalid record: err %v", err)
	}
	ens.Ensemble.Members[1].Means = nil
	if _, err := ens.Explain(records[0]); !errors.Is(err, ErrNoMeans) {
		t.Fatalf("member without means: err %v", err)
	}
}
