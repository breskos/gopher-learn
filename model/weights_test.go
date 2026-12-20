package model

import (
	"context"
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/linear"
	"github.com/breskos/gopher-learn/nn"
)

// weightedRecords returns records with a weight column w of 0 to 3, and the
// same records repeated as often as their weight says, without the column.
func weightedRecords(task nn.Task, n int, seed uint64) ([]Record, []Record) {
	rng := rand.New(rand.NewPCG(seed, 2))
	var w, dup []Record
	for range n {
		a, b := rng.NormFloat64(), rng.NormFloat64()
		y := fmt.Sprintf("%.4f", 3*a-b+rng.NormFloat64())
		if task == nn.Classification {
			y = "no"
			if a+b+rng.NormFloat64() > 0.8 {
				y = "yes"
			}
		}
		k := rng.IntN(4)
		r := Record{"a": fmt.Sprint(a), "b": fmt.Sprint(b), "y": y}
		for range k {
			dup = append(dup, r)
		}
		wr := Record{"w": fmt.Sprint(k)}
		for c, v := range r {
			wr[c] = v
		}
		w = append(w, wr)
	}
	return w, dup
}

func TestWeightColumn(t *testing.T) {
	ctx := context.Background()
	w, dup := weightedRecords(nn.Regression, 200, 1)
	a, _, err := Train(ctx, w, Config{Target: "y", Task: nn.Regression, Learner: Linear, Weight: "w"})
	if err != nil {
		t.Fatal(err)
	}
	b, _, err := Train(ctx, dup, Config{Target: "y", Task: nn.Regression, Learner: Linear})
	if err != nil {
		t.Fatal(err)
	}
	if len(a.Columns) != 2 {
		t.Fatalf("the weight column is an input: %v", a.Columns)
	}
	for j := range a.Linear.Weights {
		if math.Abs(a.Linear.Weights[j]-b.Linear.Weights[j]) > 1e-9 {
			t.Errorf("weight %d: %v, duplicated %v", j, a.Linear.Weights[j], b.Linear.Weights[j])
		}
	}
	// a model predicts without the weight column
	if _, err := a.Predict(Record{"a": "1", "b": "2"}); err != nil {
		t.Fatal(err)
	}
	// trees and networks learn from the weights too: weights of 0 for one
	// half of the records make them learn the other half only
	half := make([]Record, len(w))
	for i, r := range w {
		c := Record{}
		for k, v := range r {
			c[k] = v
		}
		c["w"] = "1"
		if i%2 == 0 {
			c["w"] = "0"
			c["y"] = "1000" // would pull every prediction up if it counted
		}
		half[i] = c
	}
	for _, l := range []Learner{Trees, Network, Linear} {
		m, _, err := Train(ctx, half, Config{Target: "y", Task: nn.Regression, Learner: l, Weight: "w", Rand: rand.New(rand.NewPCG(3, 3))})
		if err != nil {
			t.Fatal(err)
		}
		p, err := m.Predict(Record{"a": "0", "b": "0"})
		if err != nil || math.Abs(p.Value) > 3 {
			t.Errorf("%v: prediction %v at 0 (%v); records of weight 0 counted", l, p.Value, err)
		}
	}
}

func TestClassWeights(t *testing.T) {
	ctx := context.Background()
	_, records := weightedRecords(nn.Classification, 600, 2)
	bw := BalancedWeights(records, "y")
	counts := map[string]int{}
	for _, r := range records {
		counts[r["y"]]++
	}
	n := len(records)
	for l, c := range counts {
		if want := float64(n) / float64(2*c); math.Abs(bw[l]-want) > 1e-12 {
			t.Errorf("balanced weight of %s: %v, want %v", l, bw[l], want)
		}
	}
	if got := BalancedWeights([]Record{{"y": "a"}, {"y": "a"}, {"y": "a"}, {"y": "b"}}, "y"); got["a"] != 4.0/6 || got["b"] != 2 {
		t.Errorf("balanced weights %v", got)
	}
	// class weights are the same as repeating the records of a class
	rep := append([]Record{}, records...)
	for _, r := range records {
		if r["y"] == "yes" {
			rep = append(rep, r, r)
		}
	}
	a, _, err := Train(ctx, records, Config{Target: "y", Learner: Linear, ClassWeights: map[string]float64{"yes": 3}, Logistic: logistic()})
	if err != nil {
		t.Fatal(err)
	}
	b, _, err := Train(ctx, rep, Config{Target: "y", Learner: Linear, Logistic: logistic()})
	if err != nil {
		t.Fatal(err)
	}
	for c := range a.Logistic.Weights {
		for j := range a.Logistic.Weights[c] {
			if math.Abs(a.Logistic.Weights[c][j]-b.Logistic.Weights[c][j]) > 1e-5 {
				t.Errorf("class %d weight %d: %v, repeated %v", c, j, a.Logistic.Weights[c][j], b.Logistic.Weights[c][j])
			}
		}
	}
	// balanced weights find more of the rare class
	plain, _, _ := Train(ctx, records, Config{Target: "y", Learner: Linear})
	bal, _, _ := Train(ctx, records, Config{Target: "y", Learner: Linear, ClassWeights: bw})
	ep, _ := plain.Evaluate(records, 0)
	eb, _ := bal.Evaluate(records, 0)
	t.Logf("%d of %d are yes; recall of yes %.3f without, %.3f with balanced weights; balanced accuracy %.3f, %.3f", counts["yes"], n, ep.Recall("yes"), eb.Recall("yes"), ep.OverallBalancedAccuracy(), eb.OverallBalancedAccuracy())
	if eb.Recall("yes") <= ep.Recall("yes") {
		t.Errorf("balanced weights do not raise the recall of the rare class")
	}

	for name, c := range map[string]Config{
		"unknown class":    {Target: "y", ClassWeights: map[string]float64{"maybe": 2}},
		"negative":         {Target: "y", ClassWeights: map[string]float64{"yes": -1}},
		"regression":       {Target: "a", Task: nn.Regression, ClassWeights: map[string]float64{"yes": 2}},
		"no weight column": {Target: "y", Weight: "nope"},
		"all zero":         {Target: "y", ClassWeights: map[string]float64{"yes": 0, "no": 0}},
	} {
		if _, _, err := Train(ctx, records, c); err == nil {
			t.Errorf("%s accepted", name)
		}
	}
	bad := append([]Record{}, records...)
	bad[3] = Record{"a": "1", "b": "1", "y": "no", "w": "-2"}
	for i := range bad {
		if bad[i]["w"] == "" {
			c := Record{"w": "1"}
			for k, v := range bad[i] {
				c[k] = v
			}
			bad[i] = c
		}
	}
	if _, _, err := Train(ctx, bad, Config{Target: "y", Weight: "w"}); err == nil || !strings.Contains(err.Error(), "record 3") {
		t.Errorf("negative weight: %v", err)
	}
}

// logistic is logistic regression without a penalty, so that weights and
// repeated records have the same optimum.
func logistic() linear.LogisticConfig {
	return linear.LogisticConfig{L2: -1, Tolerance: 1e-10, MaxIter: 1000}
}

// TestZeroWeightParts checks the parts of the records the weights leave
// empty: a validation part of weight 0 counts every record once, a training
// part of weight 0 is an error.
func TestZeroWeightParts(t *testing.T) {
	m := &Model{Task: nn.Classification, Columns: []Column{{Name: "a", Kind: Numeric}}}
	records := []Record{{"a": "1"}, {"a": "2"}, {"a": "3"}}
	classes, weights := []string{"no", "yes", "no"}, []float64{0, 0, 2}
	s, err := m.set(records, []int{0, 1}, []string{"no", "yes"}, classes, nil, weights)
	if err != nil {
		t.Fatal(err)
	}
	for i, sm := range s.Samples {
		if sm.W() != 1 {
			t.Errorf("sample %d of a part of weight 0: weight %v", i, sm.W())
		}
	}
	if s, _ = m.set(records, []int{0, 2}, []string{"no", "yes"}, classes, nil, weights); s.Samples[0].W() >= 1e-300 || s.Samples[1].W() != 2 {
		t.Errorf("weights %v %v", s.Samples[0].W(), s.Samples[1].W())
	}
	// one record of weight 1 among 40: sometimes it is held out for validation
	var rs []Record
	for i := range 40 {
		rs = append(rs, Record{"a": fmt.Sprint(i), "w": "0", "y": []string{"no", "yes"}[i%2]})
	}
	rs[7]["w"] = "1"
	failed := 0
	for seed := range uint64(30) {
		_, _, err := Train(context.Background(), rs, Config{Target: "y", Learner: Trees, Weight: "w", Rand: rand.New(rand.NewPCG(seed, 1))})
		if err != nil {
			if !strings.Contains(err.Error(), "left for training has the weight 0") {
				t.Fatal(err)
			}
			failed++
		}
	}
	if failed == 0 || failed == 30 {
		t.Errorf("%d of 30 splits without weight for training", failed)
	}
}
