package model

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/nn"
)

// credit returns loan records whose approval rises with income and rating
// and falls with debt, with wiggles that a free model follows.
func credit(rng *rand.Rand, n int) []Record {
	ratings := []string{"low", "medium", "high"}
	out := make([]Record, n)
	for i := range out {
		income := 20000 + rng.Float64()*80000
		debt := rng.Float64() * 30000
		r := rng.IntN(3)
		z := (income-60000)/15000 + 0.6*math.Sin(income/4000) - (debt-15000)/6000 + 0.8*float64(r-1) + 0.5*rng.NormFloat64()
		label := "no"
		if z > 0 {
			label = "yes"
		}
		rec := Record{"income": fmt.Sprintf("%.0f €", income), "debt": fmt.Sprintf("%.2f", debt), "rating": ratings[r],
			"region": []string{"north", "south", "east"}[rng.IntN(3)], "approved": label}
		if rng.IntN(20) == 0 {
			rec["debt"] = "" // a gap: the indicator stays free
		}
		out[i] = rec
	}
	return out
}

// checkCredit varies income, debt and rating of real records and fails on
// any step against the constraints.
func checkCredit(t *testing.T, m *Model, records []Record) {
	t.Helper()
	ratings := []string{"low", "medium", "high"}
	for _, base := range records[:150] {
		for _, c := range []struct {
			column string
			sign   float64
			values func(k int) string
			steps  int
		}{
			{"income", 1, func(k int) string { return fmt.Sprintf("%d €", 15000+k*500) }, 180},
			{"debt", -1, func(k int) string { return fmt.Sprint(k * 200) }, 160},
			{"rating", 1, func(k int) string { return ratings[k] }, 3},
		} {
			r := Record{}
			for k, v := range base {
				r[k] = v
			}
			prev := math.Inf(-int(c.sign))
			for k := range c.steps {
				r[c.column] = c.values(k)
				p, err := m.Predict(r)
				if err != nil {
					t.Fatal(err)
				}
				if c.sign*(p.Scores["yes"]-prev) < -1e-12 {
					t.Fatalf("%s %s: P(yes) goes from %v to %v", c.column, r[c.column], prev, p.Scores["yes"])
				}
				prev = p.Scores["yes"]
			}
		}
	}
}

func TestMonotoneModel(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 1))
	records := credit(rng, 5000)
	cfg := Config{Target: "approved", Learner: Trees, Impute: true, Rand: rand.New(rand.NewPCG(2, 2)),
		Monotone: map[string]int{"income": 1, "debt": -1, "rating": 1}}
	m, _, err := Train(context.Background(), records[:4000], cfg)
	if err != nil {
		t.Fatal(err)
	}
	if m.Columns[0].Kind == Categorical {
		t.Fatalf("columns %+v", m.Columns)
	}
	checkCredit(t, m, records[4000:])
	e, _ := m.Evaluate(records[4000:], 0)
	cfg.Monotone, cfg.Rand = nil, rand.New(rand.NewPCG(2, 2))
	free, _, _ := Train(context.Background(), records[:4000], cfg)
	ef, _ := free.Evaluate(records[4000:], 0)
	t.Logf("accuracy %.4f with constraints, %.4f without", e.CorrectRatio(), ef.CorrectRatio())
	if e.CorrectRatio() < ef.CorrectRatio()-0.03 {
		t.Errorf("accuracy %.4f with constraints, %.4f without", e.CorrectRatio(), ef.CorrectRatio())
	}
	// the constraints are saved with the trees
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
	checkCredit(t, &back, records[4000:])
	if back.Trees.Monotone == nil {
		t.Fatal("the constraints were not saved")
	}

	for name, c := range map[string]struct {
		mono    map[string]int
		learner Learner
		want    string
	}{
		"network":     {map[string]int{"income": 1}, Network, "learner trees"},
		"unknown":     {map[string]int{"salary": 1}, Trees, "not an input column"},
		"categorical": {map[string]int{"region": 1}, Trees, "region"},
		"sign":        {map[string]int{"income": 2}, Trees, "+1 or -1"},
		"target":      {map[string]int{"approved": 1}, Trees, "not an input column"},
	} {
		_, _, err := Train(context.Background(), records[:500], Config{Target: "approved", Learner: c.learner, Monotone: c.mono, Impute: true})
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %v", name, err)
		}
	}
	// regression with intervals: the bounds are constrained too
	for i, r := range records {
		r["limit"] = fmt.Sprint(1000 + i%7*300 + len(r["region"])*100)
	}
	reg, _, err := Train(context.Background(), records[:2000], Config{Target: "limit", Task: nn.Regression, Learner: Trees, Intervals: []float64{0.1, 0.9},
		Ignore: []string{"approved"}, Monotone: map[string]int{"income": -1}, Impute: true})
	if err != nil {
		t.Fatal(err)
	}
	for _, b := range reg.Bounds {
		if b.Monotone == nil {
			t.Fatal("the interval trees have no constraints")
		}
	}
}
