package auto

import (
	"context"
	"fmt"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/evaluation"
	"github.com/breskos/gopher-learn/model"
)

// rareRecords returns n records of which about 4 % are "fraud": a high
// amount at night makes fraud likely, but most such records are fine.
func rareRecords(n int, seed uint64) []model.Record {
	rng := rand.New(rand.NewPCG(seed, 4))
	out := make([]model.Record, n)
	for i := range out {
		amount, hour := rng.ExpFloat64()*80, rng.IntN(24)
		risk := 0.01
		if amount > 150 {
			risk += 0.15
		}
		if hour < 5 {
			risk += 0.15
		}
		label := "ok"
		if rng.Float64() < risk {
			label = "fraud"
		}
		out[i] = model.Record{"amount": fmt.Sprintf("%.2f", amount), "hour": fmt.Sprint(hour), "noise": fmt.Sprint(rng.Float64()), "label": label}
	}
	return out
}

func TestBalancedCandidates(t *testing.T) {
	ctx := context.Background()
	records := rareRecords(1500, 1)
	cfg, err := Config{Target: "label", Learners: []model.Learner{model.Linear, model.Trees}, Folds: 3, Trials: -1}.withDefaults()
	if err != nil {
		t.Fatal(err)
	}
	p, groups, err := profile(records, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if !p.Imbalanced() {
		t.Fatalf("balance %.2f", p.Balance)
	}
	metric := defaultMetric(p)
	if metric.Name != evaluation.BalancedAccuracy.Name {
		t.Fatalf("metric %s", metric.Name)
	}
	s := newSearch(records, groups, cfg, p, metric)
	weights := model.BalancedWeights(records, "label")
	s.balance(weights)
	rep := &Report{}
	if err := s.run(ctx, ctx, rep); err != nil {
		t.Fatal(err)
	}
	// every candidate is followed by its weighted twin, scored on the same
	// folds; the scores of the linear twin by hand
	sp, _ := s.splits(p.Rows)
	for i := 0; i+1 < len(s.cands); i += 2 {
		a, b := s.cands[i], s.cands[i+1]
		if b.name != a.name+"+w" || b.rank != a.rank || b.learner != a.learner {
			t.Fatalf("candidate %d: %s (%d) after %s (%d)", i+1, b.name, b.rank, a.name, a.rank)
		}
		ra, rb := s.results[i], s.results[i+1]
		t.Logf("%-10s %.4f ± %.4f   %-12s %.4f ± %.4f  %s", a.name, ra.Mean, ra.Std, b.name, rb.Mean, rb.Std, rb.Status)
	}
	lin := 1 // linear+w
	for f, x := range sp {
		train, test := make([]model.Record, len(x.train)), make([]model.Record, len(x.test))
		for j, i := range x.train {
			train[j] = records[i]
		}
		for j, i := range x.test {
			test[j] = records[i]
		}
		mc := s.config(s.cands[lin], s.seed(len(rep.Rungs)-1, lin, f), 1)
		if mc.ClassWeights["fraud"] != weights["fraud"] {
			t.Fatalf("class weights %v", mc.ClassWeights)
		}
		m, _, err := model.Train(ctx, train, mc)
		if err != nil {
			t.Fatal(err)
		}
		e, _ := m.Evaluate(test, 0)
		if got := s.results[lin].Scores[f]; got != metric.Value(e) {
			t.Fatalf("linear+w fold %d: %v, by hand %v", f, got, metric.Value(e))
		}
	}
	// weights help where the rare class is otherwise ignored
	if !(s.results[1].Mean > s.results[0].Mean+s.results[0].Std) {
		t.Errorf("balanced weights do not clearly help the linear model: %.4f against %.4f", s.results[1].Mean, s.results[0].Mean)
	}

	// Fit chooses among both and the report says which
	_, full, err := Fit(ctx, records, Config{Target: "label", Learners: []model.Learner{model.Linear, model.Trees}, Folds: 3, Trials: -1})
	if err != nil {
		t.Fatal(err)
	}
	w := full.Results[full.Winner]
	if !strings.HasSuffix(w.Name, "+w") || !strings.Contains(full.String(), "balanced class weights") {
		t.Errorf("winner %s:\n%s", w.Name, full)
	}
	// balanced classes get no twins
	_, plain, err := Fit(ctx, linearData(300, 5), Config{Target: "class", Ignore: []string{"id", "y"}, Learners: []model.Learner{model.Linear}, Trials: -1})
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range plain.Results {
		if strings.HasSuffix(r.Name, "+w") {
			t.Errorf("twin %s on balanced classes", r.Name)
		}
	}
}

func TestWeightColumnInAuto(t *testing.T) {
	records := rareRecords(600, 2)
	for i, r := range records {
		r["w"] = fmt.Sprint(1 + i%3)
	}
	m, rep, err := Fit(context.Background(), records, Config{Target: "label", Weight: "w", Learners: []model.Learner{model.Linear}, Trials: -1})
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range rep.Profile.Columns {
		if c.Name == "w" {
			t.Error("the weight column is an input")
		}
	}
	for _, c := range m.Columns {
		if c.Name == "w" {
			t.Error("the model reads the weight column")
		}
	}
	if _, _, err := Fit(context.Background(), records, Config{Target: "label", Weight: "label"}); err == nil {
		t.Error("weight column = target accepted")
	}
}
