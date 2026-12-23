package model

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-learn/hoeffding"
	"github.com/breskos/gopher-learn/nn"
)

func TestForestLearner(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 6))
	records := shop(rng, 12000)
	m, h, err := Train(context.Background(), records[:4000], Config{Target: "buys", Ignore: []string{"id"}, Learner: Forest,
		Forest: hoeffding.ForestConfig{Seed: 1}})
	if err != nil {
		t.Fatal(err)
	}
	if h != nil || m.Forest == nil || m.Scaler != nil || m.Learner() != Forest || m.Learner().String() != "forest" {
		t.Fatalf("history %v, learner %v, scaler %v", h, m.Learner(), m.Scaler)
	}
	if err := m.Validate(); err != nil {
		t.Fatal(err)
	}
	before, err := m.Evaluate(records[10000:], 0)
	if err != nil {
		t.Fatal(err)
	}
	// the stream goes on: test then train on raw records
	correct := 0
	for _, r := range records[4000:10000] {
		p, err := m.Learn(r)
		if err != nil {
			t.Fatal(err)
		}
		if p.Label == r["buys"] {
			correct++
		}
	}
	after, _ := m.Evaluate(records[10000:], 0)
	t.Logf("accuracy %.4f after Train, prequential %.4f, %.4f after the stream", before.CorrectRatio(), float64(correct)/6000, after.CorrectRatio())
	if before.CorrectRatio() < 0.85 || after.CorrectRatio() < 0.93 || after.CorrectRatio() < before.CorrectRatio() {
		t.Errorf("accuracy %.4f, then %.4f", before.CorrectRatio(), after.CorrectRatio())
	}
	// saved and read back, it predicts and learns alike
	var buf bytes.Buffer
	if err := json.NewEncoder(&buf).Encode(m); err != nil {
		t.Fatal(err)
	}
	var back Model
	if err := json.NewDecoder(&buf).Decode(&back); err != nil {
		t.Fatal(err)
	}
	if err := back.Validate(); err != nil {
		t.Fatal(err)
	}
	for _, r := range records[10000:10500] {
		p, _ := m.Learn(r)
		q, err := back.Learn(r)
		if err != nil || p.Label != q.Label || p.Scores["yes"] != q.Scores["yes"] {
			t.Fatalf("%+v, read back %+v, %v", p, q, err)
		}
	}
	// explanations work through the feature means
	e, err := m.Explain(records[0])
	if err != nil {
		t.Fatal(err)
	}
	sum := e.Base
	for _, c := range e.Contributions {
		sum += c.Value
	}
	if math.Abs(sum-e.Value) > 1e-9 {
		t.Errorf("base + contributions %v, value %v", sum, e.Value)
	}
	// errors
	if _, err := m.Learn(Record{"x": "1", "income": "40000", "color": "red"}); !errors.Is(err, ErrMissing) {
		t.Errorf("no target: %v", err)
	}
	if _, err := m.Learn(Record{"x": "1", "income": "40000", "color": "red", "buys": "maybe"}); !errors.Is(err, ErrInvalid) {
		t.Errorf("new class: %v", err)
	}
	net, _, _ := Train(context.Background(), records[:500], Config{Target: "buys", Ignore: []string{"id"}, Fit: nn.FitConfig{Epochs: 1}})
	if _, err := net.Learn(records[0]); !errors.Is(err, ErrNoStream) {
		t.Errorf("network: %v", err)
	}
	if l, err := ParseLearner("forest"); err != nil || l != Forest {
		t.Errorf("ParseLearner: %v %v", l, err)
	}
}

func TestForestRegressionModel(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 8))
	records := houses(rng, 20000)
	m, _, err := Train(context.Background(), records[:18000], Config{Target: "price", Task: nn.Regression, Learner: Forest, Forest: hoeffding.ForestConfig{Seed: 2}})
	if err != nil {
		t.Fatal(err)
	}
	e, err := m.Evaluate(records[18000:], 0)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("R² %.4f", e.R2())
	if e.R2() < 0.97 {
		t.Errorf("R² %.4f", e.R2())
	}
	if _, err := m.Learn(Record{"rooms": "2", "area": "50", "city": "berlin", "price": "abc"}); !errors.Is(err, ErrInvalid) {
		t.Errorf("target not a number: %v", err)
	}
	bad := *m
	bad.Intervals = []float64{0.1, 0.9}
	if err := bad.Validate(); err == nil {
		t.Error("a forest with intervals is valid")
	}
}
