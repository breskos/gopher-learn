package model

import (
	"context"
	"encoding/json"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-learn/explain"
	"github.com/breskos/gopher-learn/gbdt"
	"github.com/breskos/gopher-learn/nn"
)

func TestTrainTrees(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	records := shop(rng, 3000)
	train, test := records[:2400], records[2400:]
	m, h, err := Train(context.Background(), train, Config{Target: "buys", Ignore: []string{"id"}, Learner: Trees, Rand: rng})
	if err != nil {
		t.Fatal(err)
	}
	if h != nil || m.Network != nil || m.Trees == nil || m.Scaler != nil || m.Learner() != Trees {
		t.Fatalf("history %v, network %v, scaler %v", h, m.Network, m.Scaler)
	}
	e, err := m.Evaluate(test, 0)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("accuracy %.3f with %d rounds", e.CorrectRatio(), m.Trees.Rounds)
	if e.CorrectRatio() < 0.93 || m.Trees.Rounds >= 200 && m.Trees.BestLoss == 0 {
		t.Fatalf("accuracy %.3f", e.CorrectRatio())
	}
	p, err := m.Predict(test[0])
	if err != nil || p.Label == "" || len(p.Scores) != 2 {
		t.Fatalf("prediction %+v, %v", p, err)
	}
	if l := m.Labels(); len(l) != 2 || l[0] != "no" {
		t.Fatalf("labels %v", l)
	}
	imp, err := m.Importance(test, explain.Config{Rand: rand.New(rand.NewPCG(1, 1))})
	if err != nil || len(imp) != 3 || imp[2].Mean < 0.1 {
		t.Fatalf("importance %v, %v", imp, err)
	}
	b, _ := json.Marshal(m)
	var back Model
	if err := json.Unmarshal(b, &back); err != nil || back.Validate() != nil {
		t.Fatalf("round trip: %v / %v", err, back.Validate())
	}
	q, _ := back.Predict(test[0])
	if q.Scores["yes"] != p.Scores["yes"] {
		t.Fatal("decoded model predicts differently")
	}

	// regression on unscaled values
	houses := houses(rng, 2000)
	r, _, err := Train(context.Background(), houses[:1600], Config{Target: "price", Task: nn.Regression, Learner: Trees, Trees: gbdt.Config{Trees: 300}, Rand: rng})
	if err != nil {
		t.Fatal(err)
	}
	er, _ := r.Evaluate(houses[1600:], 10000)
	t.Logf("houses: R² %.4f, MAE %.0f", er.R2(), er.MAE())
	if er.R2() < 0.97 || r.TargetScaler != nil {
		t.Fatalf("R² %.4f", er.R2())
	}

	// a model needs exactly one learner
	both := *m
	both.Network, _ = nn.New(nn.Config{Inputs: m.Trees.Inputs, Labels: []string{"no", "yes"}})
	if both.Validate() == nil {
		t.Fatal("network and trees accepted")
	}
	none := *m
	none.Trees = nil
	if none.Validate() == nil {
		t.Fatal("no learner accepted")
	}
	wrong := *m
	wrong.Task = nn.Regression
	if wrong.Validate() == nil {
		t.Fatal("task mismatch accepted")
	}
	if _, _, err := Train(context.Background(), train, Config{Target: "buys", Learner: Learner(5)}); err == nil {
		t.Fatal("invalid learner")
	}
	if l, err := ParseLearner("trees"); err != nil || l != Trees || l.String() != "trees" || Learner(9).String() != "Learner(9)" {
		t.Fatal("ParseLearner")
	}
	if _, err := ParseLearner("jungle"); err == nil {
		t.Fatal("unknown learner")
	}
}
