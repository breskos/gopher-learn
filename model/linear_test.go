package model

import (
	"context"
	"encoding/json"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-learn/explain"
	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/linear"
	"github.com/breskos/gopher-learn/nn"
)

func TestTrainLinear(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 6))

	// classification: the class of shop is linear in x, income and color
	records := shop(rng, 3000)
	train, test := records[:2400], records[2400:]
	m, h, err := Train(context.Background(), train, Config{Target: "buys", Ignore: []string{"id"}, Learner: Linear, Rand: rng})
	if err != nil {
		t.Fatal(err)
	}
	if h != nil || m.Network != nil || m.Trees != nil || m.Linear != nil || m.Logistic == nil || m.Scaler != nil || m.TargetScaler != nil {
		t.Fatalf("history %v, model %+v", h, m)
	}
	if m.Learner() != Linear || len(m.Logistic.Weights[0]) != m.inputs() {
		t.Fatalf("learner %v", m.Learner())
	}
	e, err := m.Evaluate(test, 0)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("accuracy %.3f after %d iterations", e.CorrectRatio(), m.Logistic.Iterations)
	if e.CorrectRatio() < 0.97 {
		t.Fatalf("accuracy %.3f", e.CorrectRatio())
	}
	p, err := m.Predict(test[0])
	if err != nil || p.Label == "" || len(p.Scores) != 2 || math.Abs(p.Scores["no"]+p.Scores["yes"]-1) > 1e-9 {
		t.Fatalf("prediction %+v, %v", p, err)
	}
	if l := m.Labels(); len(l) != 2 || l[0] != "no" {
		t.Fatalf("labels %v", l)
	}
	imp, err := m.Importance(test, explain.Config{Rand: rand.New(rand.NewPCG(1, 1))})
	if err != nil || len(imp) != 3 || imp[2].Mean < 0.05 {
		t.Fatalf("importance %v, %v", imp, err)
	}
	b, _ := json.Marshal(m)
	var back Model
	if err := json.Unmarshal(b, &back); err != nil || back.Validate() != nil {
		t.Fatalf("round trip: %v / %v", err, back.Validate())
	}
	if q, _ := back.Predict(test[0]); q.Scores["yes"] != p.Scores["yes"] {
		t.Fatal("decoded model predicts differently")
	}

	// the validation ratio is ignored: all records train, so the same
	// records give the same model whatever the ratio and the random source
	m2, _, err := Train(context.Background(), train, Config{Target: "buys", Ignore: []string{"id"}, Learner: Linear, ValidationRatio: 0.5, Rand: rand.New(rand.NewPCG(9, 9))})
	if err != nil {
		t.Fatal(err)
	}
	if q, _ := m2.Predict(test[0]); q.Scores["yes"] != p.Scores["yes"] {
		t.Fatalf("model depends on the validation ratio: %v vs %v", q.Scores["yes"], p.Scores["yes"])
	}

	// regression: the price of houses is linear in rooms, area and city, so
	// the coefficients come out in raw units and the fit is close to exact
	houses := houses(rng, 2000)
	r, h, err := Train(context.Background(), houses[:1600], Config{Target: "price", Task: nn.Regression, Learner: Linear, Rand: rng})
	if err != nil {
		t.Fatal(err)
	}
	if h != nil || r.Linear == nil || r.Logistic != nil || r.Scaler != nil || r.TargetScaler != nil || r.Labels() != nil {
		t.Fatalf("history %v, model %+v", h, r)
	}
	er, _ := r.Evaluate(houses[1600:], 10000)
	t.Logf("houses: R² %.4f, MAE %.0f", er.R2(), er.MAE())
	if er.R2() < 0.99 || er.MAE() > 5000 {
		t.Fatalf("R² %.4f, MAE %.0f", er.R2(), er.MAE())
	}
	// numeric columns come first in column order: area, rooms
	if w := r.Linear.Weights; math.Abs(w[0]-2500) > 50 || math.Abs(w[1]-10000) > 500 {
		t.Fatalf("weights %v, want area 2500 and rooms 10000", w[:2])
	}

	// the configuration reaches the linear models
	ridge, _, err := Train(context.Background(), houses[:1600], Config{Target: "price", Task: nn.Regression, Learner: Linear, Linear: linear.RegressionConfig{L2: 100}})
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(ridge.Linear.Weights[0]) >= math.Abs(r.Linear.Weights[0]) {
		t.Fatal("ridge penalty not applied")
	}
	if _, _, err := Train(context.Background(), train, Config{Target: "buys", Ignore: []string{"id"}, Learner: Linear, Logistic: linear.LogisticConfig{L2: math.NaN()}}); err == nil {
		t.Fatal("invalid logistic configuration accepted")
	}

	// a model needs exactly one learner of the right task
	for name, broken := range map[string]func(*Model){
		"logistic and network": func(c *Model) { c.Network, _ = nn.New(nn.Config{Inputs: m.inputs(), Labels: []string{"no", "yes"}}) },
		"logistic and linear":  func(c *Model) { c.Linear = &linear.Regression{Weights: make([]float64, m.inputs())} },
		"logistic regression":  func(c *Model) { c.Task = nn.Regression },
		"target scaler":        func(c *Model) { c.TargetScaler = &learn.Scaler{} },
		"bad logistic":         func(c *Model) { c.Logistic = &linear.Logistic{Labels: []string{"no"}} },
		"logistic inputs": func(c *Model) {
			c.Logistic = &linear.Logistic{Labels: []string{"no", "yes"}, Weights: [][]float64{{1}, {2}}, Biases: []float64{0, 0}}
		},
	} {
		c := *m
		broken(&c)
		if c.Validate() == nil {
			t.Errorf("%s accepted", name)
		}
	}
	for name, broken := range map[string]func(*Model){
		"linear classification": func(c *Model) { c.Task = nn.Classification },
		"bad linear":            func(c *Model) { c.Linear = &linear.Regression{} },
		"linear inputs":         func(c *Model) { c.Linear = &linear.Regression{Weights: []float64{1}} },
	} {
		c := *r
		broken(&c)
		if c.Validate() == nil {
			t.Errorf("%s accepted", name)
		}
	}

	if (&Model{Network: &nn.Network{}}).Learner() != Network {
		t.Fatal("learner of a network model")
	}
	if l, err := ParseLearner("linear"); err != nil || l != Linear || l.String() != "linear" {
		t.Fatal("ParseLearner")
	}
}
