package model

import (
	"context"
	"errors"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-learn/gbdt"
	"github.com/breskos/gopher-learn/nn"
)

func ensembleMembers(t *testing.T, task nn.Task) ([]*Model, []Record) {
	t.Helper()
	records := mixedRecords(120, rand.New(rand.NewPCG(1, 1)))
	target, ignore := "class", "y"
	if task == nn.Regression {
		target, ignore = "y", "class"
	}
	var members []*Model
	for _, c := range []Config{
		{Target: target, Task: task, Learner: Linear, Ignore: []string{ignore}},
		{Target: target, Task: task, Learner: Trees, Ignore: []string{ignore}, Trees: gbdt.Config{Trees: 5, MaxDepth: 2}, Rand: rand.New(rand.NewPCG(2, 2))},
	} {
		m, _, err := Train(context.Background(), records, c)
		if err != nil {
			t.Fatal(err)
		}
		members = append(members, m)
	}
	return members, records
}

func TestCombineErrors(t *testing.T) {
	members, records := ensembleMembers(t, nn.Classification)
	vote, err := Vote(members, nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := vote.Ensemble.Combine(nil); err == nil {
		t.Fatal("combined no predictions")
	}
	if _, err := vote.Ensemble.predict(Record{"a": "x", "b": "1"}); !errors.Is(err, ErrInvalid) {
		t.Fatalf("invalid record: err %v", err)
	}
	oof := make([][]Prediction, len(members))
	for k, m := range members {
		for _, r := range records {
			p, err := m.Predict(r)
			if err != nil {
				t.Fatal(err)
			}
			oof[k] = append(oof[k], p)
		}
	}
	stack, err := Stack(members, oof, records, StackConfig{})
	if err != nil {
		t.Fatal(err)
	}
	stack.Ensemble.Logistic.Weights[0] = stack.Ensemble.Logistic.Weights[0][:1]
	if _, err := stack.Ensemble.Combine(oof[0][:0:0]); err == nil {
		t.Fatal("combined no predictions")
	}
	if _, err := stack.Ensemble.Combine([]Prediction{oof[0][0], oof[1][0]}); err == nil {
		t.Fatal("a broken meta model combined")
	}

	unknown := append([]Record{}, records...)
	unknown[3] = Record{"a": "1", "b": "1", "class": "maybe"}
	if _, err := Stack(members, oof, unknown, StackConfig{}); !errors.Is(err, ErrInvalid) {
		t.Fatalf("unknown class: err %v", err)
	}
	nan := [][]Prediction{append([]Prediction{}, oof[0]...), oof[1]}
	nan[0][5] = Prediction{Label: "yes", Scores: map[string]float64{"yes": math.NaN(), "no": 0}}
	if _, err := Stack(members, nan, records, StackConfig{}); err == nil {
		t.Fatal("stacked a NaN prediction")
	}
}

func TestStackRegressionNaN(t *testing.T) {
	members, records := ensembleMembers(t, nn.Regression)
	oof := make([][]Prediction, len(members))
	for k := range members {
		oof[k] = make([]Prediction, len(records))
	}
	oof[1][7].Value = math.NaN()
	if _, err := Stack(members, oof, records, StackConfig{}); err == nil {
		t.Fatal("stacked a NaN prediction")
	}
}
