package model

import (
	"context"
	"math"
	"testing"
)

// thresholdCase returns seven records and predictions; the scores of "yes"
// and the actual classes, from the highest score down:
// 0.9 yes, 0.8 no, 0.7 yes, 0.6 yes, 0.4 no, 0.2 no, 0.1 yes.
func thresholdCase() ([]Record, []Prediction) {
	scores := []float64{0.4, 0.9, 0.1, 0.7, 0.8, 0.2, 0.6}
	actual := []string{"no", "yes", "yes", "yes", "no", "no", "yes"}
	records := make([]Record, len(scores))
	preds := make([]Prediction, len(scores))
	for i, s := range scores {
		records[i] = Record{"y": actual[i]}
		preds[i] = Prediction{Scores: map[string]float64{"yes": s, "no": 1 - s}}
	}
	return records, preds
}

func TestChooseThresholdByHand(t *testing.T) {
	records, preds := thresholdCase()
	labels := []string{"no", "yes"}
	// at 0.6: 3 of 4 yes found, 1 of 3 no called yes:
	// precision 3/4, recall 3/4, F1 6/8, balanced accuracy (3/4 + 2/3)/2
	for _, c := range []struct {
		goal ThresholdGoal
		want float64
	}{
		{ThresholdGoal{}, 0.6},
		{ThresholdGoal{Objective: MaxBalancedAccuracy}, 0.6},
		{ThresholdGoal{Objective: MinPrecision, Value: 0.9}, 0.9},          // only 0.9 is that precise
		{ThresholdGoal{Objective: MinPrecision, Value: 0.7}, 0.6},          // 0.6 has 0.75 and the most recall
		{ThresholdGoal{Objective: MaxFalsePositiveRate, Value: 0}, 0.9},    // no false alarm
		{ThresholdGoal{Objective: MaxFalsePositiveRate, Value: 0.34}, 0.6}, // one of three
		{ThresholdGoal{Objective: MinCost, CostFalsePositive: 1, CostFalseNegative: 5}, 0.1},
		{ThresholdGoal{Objective: MinCost, CostFalsePositive: 5, CostFalseNegative: 1}, 0.9},
	} {
		c.goal.Positive = "yes" // the default would be the rarer no
		th, err := ChooseThreshold(records, preds, "y", labels, c.goal)
		if err != nil {
			t.Fatalf("%+v: %v", c.goal, err)
		}
		if th.Value != c.want || th.Positive != "yes" {
			t.Errorf("%v %v: threshold %v, want %v", c.goal.Objective, c.goal.Value, th.Value, c.want)
		}
	}
	th, _ := ChooseThreshold(records, preds, "y", labels, ThresholdGoal{Positive: "yes"})
	want := Threshold{Positive: "yes", Value: 0.6, Precision: 0.75, Recall: 0.75, FalsePositiveRate: 1.0 / 3, F1: 0.75, BalancedAccuracy: (0.75 + 2.0/3) / 2}
	if math.Abs(th.BalancedAccuracy-want.BalancedAccuracy) > 1e-12 || th.Precision != want.Precision || th.Recall != want.Recall || th.F1 != want.F1 || math.Abs(th.FalsePositiveRate-want.FalsePositiveRate) > 1e-12 {
		t.Errorf("stats %+v, want %+v", *th, want)
	}
	// "no" as the positive class: scores of no are 1 - scores of yes, from
	// the top 0.9 yes, 0.8 no, 0.6 no, 0.4 yes, …; at 0.6 two of three
	// called no are no, and two of three no are found
	th, err := ChooseThreshold(records, preds, "y", labels, ThresholdGoal{Positive: "no", Objective: MinPrecision, Value: 0.66})
	if err != nil || th.Positive != "no" || math.Abs(th.Value-0.6) > 1e-12 || th.Recall != 2.0/3 {
		t.Errorf("positive no: %+v %v", th, err)
	}
	// no threshold is that precise when the highest score is wrong
	preds[4].Scores["yes"], preds[4].Scores["no"] = 0.95, 0.05
	if _, err := ChooseThreshold(records, preds, "y", labels, ThresholdGoal{Objective: MinPrecision, Value: 1}); err == nil {
		t.Error("unreachable precision accepted")
	}
	for name, g := range map[string]ThresholdGoal{
		"precision 2": {Objective: MinPrecision, Value: 2},
		"no costs":    {Objective: MinCost},
		"objective":   {Objective: 9},
		"class":       {Positive: "maybe"},
	} {
		if _, err := ChooseThreshold(records, preds, "y", labels, g); err == nil {
			t.Errorf("%s accepted", name)
		}
	}
	if _, err := ChooseThreshold(records, preds, "y", []string{"a", "b", "c"}, ThresholdGoal{}); err == nil {
		t.Error("three classes accepted")
	}
}

func TestThresholdPredict(t *testing.T) {
	records := noisyRecords(400, 4, 2)
	m, _, err := Train(context.Background(), records, Config{Target: "y", Learner: Linear})
	if err != nil {
		t.Fatal(err)
	}
	r := Record{"x": "0.1", "z": "0"}
	p, _ := m.Predict(r)
	yes := p.Scores["yes"]
	for _, c := range []struct {
		value float64
		label string
	}{{yes, "yes"}, {math.Nextafter(yes, 2), "no"}, {0, "yes"}, {1.1, "no"}} {
		m.Threshold = &Threshold{Positive: "yes", Value: c.value}
		q, err := m.Predict(r)
		if err != nil || q.Label != c.label || q.Scores["yes"] != yes {
			t.Errorf("threshold %v: %s (%v), want %s", c.value, q.Label, err, c.label)
		}
	}
	m.Threshold = &Threshold{Positive: "maybe", Value: 0.5}
	if m.Validate() == nil {
		t.Error("threshold for an unknown class is valid")
	}
}

func TestChooseThresholdErrors(t *testing.T) {
	labels := []string{"no", "yes"}
	rec := func(ys ...string) []Record {
		var rs []Record
		for _, y := range ys {
			rs = append(rs, Record{"y": y})
		}
		return rs
	}
	pred := func(ss ...float64) []Prediction {
		var ps []Prediction
		for _, s := range ss {
			ps = append(ps, Prediction{Scores: map[string]float64{"no": 1 - s, "yes": s}})
		}
		return ps
	}
	two := rec("no", "yes")
	for name, c := range map[string]struct {
		records []Record
		preds   []Prediction
		labels  []string
		goal    ThresholdGoal
	}{
		"lengths":         {two, pred(0.5), labels, ThresholdGoal{}},
		"three classes":   {two, pred(0.1, 0.9), []string{"a", "b", "c"}, ThresholdGoal{}},
		"unknown class":   {two, pred(0.1, 0.9), labels, ThresholdGoal{Positive: "maybe"}},
		"precision":       {two, pred(0.1, 0.9), labels, ThresholdGoal{Objective: MinPrecision, Value: 1.5}},
		"rate NaN":        {two, pred(0.1, 0.9), labels, ThresholdGoal{Objective: MaxFalsePositiveRate, Value: math.NaN()}},
		"no costs":        {two, pred(0.1, 0.9), labels, ThresholdGoal{Objective: MinCost}},
		"negative cost":   {two, pred(0.1, 0.9), labels, ThresholdGoal{Objective: MinCost, CostFalsePositive: -1, CostFalseNegative: 2}},
		"objective":       {two, pred(0.1, 0.9), labels, ThresholdGoal{Objective: 9}},
		"no score":        {two, []Prediction{{Scores: map[string]float64{"no": 1}}, {Scores: map[string]float64{"no": 0}}}, labels, ThresholdGoal{}},
		"NaN score":       {two, pred(0.1, math.NaN()), labels, ThresholdGoal{}},
		"only one class":  {rec("yes", "yes"), pred(0.1, 0.9), labels, ThresholdGoal{}},
		"only negatives":  {rec("no", "no"), pred(0.1, 0.9), labels, ThresholdGoal{}},
		"labels of three": {rec("no", "yes", "maybe"), pred(0.1, 0.9, 0.5), []string{"maybe", "no", "yes"}, ThresholdGoal{}},
	} {
		if _, err := ChooseThreshold(c.records, c.preds, "y", c.labels, c.goal); err == nil {
			t.Errorf("%s accepted", name)
		}
	}
	// tied scores move together: 0.6 twice, one of each class
	th, err := ChooseThreshold(rec("no", "yes", "yes", "no"), pred(0.2, 0.6, 0.6, 0.6), "y", labels, ThresholdGoal{})
	if err != nil {
		t.Fatal(err)
	}
	// at 0.6: three positive, two right: precision 2/3, recall 1, F1 0.8
	if th.Value != 0.6 || math.Abs(th.Precision-2.0/3) > 1e-12 || th.Recall != 1 || math.Abs(th.F1-0.8) > 1e-12 {
		t.Errorf("tied: %+v", th)
	}
}

// TestThresholdDefaultPositive checks that without Positive the threshold is
// for the rarer class, and for the second label if both are as frequent.
func TestThresholdDefaultPositive(t *testing.T) {
	labels := []string{"fraud", "ok"}
	var rs []Record
	var ps []Prediction
	for i, y := range []string{"ok", "ok", "fraud", "ok", "fraud", "ok"} {
		rs = append(rs, Record{"y": y})
		s := float64(i) / 10
		ps = append(ps, Prediction{Scores: map[string]float64{"fraud": s, "ok": 1 - s}})
	}
	th, err := ChooseThreshold(rs, ps, "y", labels, ThresholdGoal{})
	if err != nil || th.Positive != "fraud" {
		t.Fatalf("rare fraud: %+v %v", th, err)
	}
	rs[0]["y"] = "fraud"
	if th, err = ChooseThreshold(rs, ps, "y", labels, ThresholdGoal{}); err != nil || th.Positive != "ok" {
		t.Fatalf("as frequent: %+v %v", th, err)
	}
}
