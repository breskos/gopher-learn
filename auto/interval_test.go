package auto

import (
	"context"
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
	"testing"
	"time"

	"github.com/breskos/gopher-learn/model"
)

// unevenData returns records whose noise grows from 0.1 to 1.6 with x1,
// with a time column t in record order.
func unevenData(n int, seed uint64) []model.Record {
	rng := rand.New(rand.NewPCG(seed, seed))
	out := make([]model.Record, n)
	start := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	for i := range out {
		x1, x2 := rng.Float64()*3, rng.NormFloat64()
		y := 3*math.Sin(x1) + x1 + 0.5*x2 + (0.1+0.5*x1)*rng.NormFloat64()
		out[i] = model.Record{"x1": fmt.Sprint(x1), "x2": fmt.Sprint(x2), "y": fmt.Sprint(y), "t": start.Add(time.Duration(i) * time.Hour).Format(time.RFC3339)}
	}
	return out
}

// TestFitInterval checks that the winner of a regression gets an 80 %
// interval that holds the target on 75 to 85 % of the fold records, with
// random folds and folds in time order, for trees and networks, and that
// the final model predicts it on new records.
func TestFitInterval(t *testing.T) {
	if testing.Short() {
		t.Skip("searches")
	}
	records, test := unevenData(2500, 1), unevenData(3000, 2)
	for _, c := range []struct {
		name string
		cfg  Config
	}{
		{"trees", Config{Target: "y", Ignore: []string{"t"}, Learners: []model.Learner{model.Trees}, Trials: -1}},
		{"trees in time order", Config{Target: "y", TimeColumn: "t", Learners: []model.Learner{model.Trees}, Trials: -1}},
		{"network", Config{Target: "y", Ignore: []string{"t"}, Learners: []model.Learner{model.Network}, Trials: -1}},
	} {
		m, rep, err := Fit(context.Background(), records, c.cfg)
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		iv := rep.Interval
		if iv == nil {
			t.Fatalf("%s: no interval report", c.name)
		}
		t.Logf("%s: %s", c.name, strings.TrimSpace(rep.String()[strings.Index(rep.String(), "interval:"):]))
		if iv.Coverage < 0.75 || iv.Coverage > 0.85 || len(iv.Scores) != rep.Folds {
			t.Errorf("%s: coverage %.3f on the folds %v", c.name, iv.Coverage, iv.Scores)
		}
		if !iv.Adopted {
			if c.name != "network" {
				t.Errorf("%s: not adopted: %s", c.name, iv.Status)
			}
			continue
		}
		inside := 0
		for _, r := range test {
			p, err := m.Predict(r)
			if err != nil || p.Interval == nil {
				t.Fatalf("%s: %v %+v", c.name, err, p)
			}
			var y float64
			_, _ = fmt.Sscan(r["y"], &y)
			if p.Interval.Low <= y && y <= p.Interval.High {
				inside++
			}
		}
		if cov := float64(inside) / float64(len(test)); cov < 0.75 || cov > 0.85 {
			t.Errorf("%s: the final model covers %.3f of new records", c.name, cov)
		}
		if w := rep.Results[rep.Winner]; math.Abs(iv.Mean-w.Mean) > 2*w.Std+0.01 {
			t.Errorf("%s: the point predictions with the interval score %v, without %v ± %v", c.name, iv.Mean, w.Mean, w.Std)
		}
	}
}

// TestFitIntervalNone checks the cases without an interval.
func TestFitIntervalNone(t *testing.T) {
	records := unevenData(400, 3)
	_, rep, err := Fit(context.Background(), records, Config{Target: "y", Ignore: []string{"t"}, Learners: []model.Learner{model.Linear}, Trials: -1})
	if err != nil {
		t.Fatal(err)
	}
	if iv := rep.Interval; iv == nil || iv.Adopted || !strings.HasPrefix(iv.Status, "none") || !strings.Contains(rep.String(), "interval: none: linear models have no interval.") {
		t.Errorf("linear: %+v", rep.Interval)
	}
	_, rep, err = Fit(context.Background(), records, Config{Target: "y", Ignore: []string{"t"}, Learners: []model.Learner{model.Trees}, Trials: -1, MaxSize: 40_000})
	if err != nil {
		t.Fatal(err)
	}
	if iv := rep.Interval; iv == nil || iv.Adopted || !strings.Contains(iv.Status, "MaxSize") {
		t.Errorf("MaxSize: %+v (winner %d bytes)", rep.Interval, rep.Results[rep.Winner].Size)
	}
	class := make([]model.Record, len(records))
	for i, r := range records {
		class[i] = model.Record{"x1": r["x1"], "y": map[bool]string{true: "a", false: "b"}[r["x1"] < "1.5"]}
	}
	_, rep, err = Fit(context.Background(), class, Config{Target: "y", Task: Classification, Learners: []model.Learner{model.Trees}, Trials: -1})
	if err != nil {
		t.Fatal(err)
	}
	if rep.Interval != nil {
		t.Errorf("classification: %+v", rep.Interval)
	}
}

// TestFitIntervalTrend checks that an interval that misses on folds in
// time order is reported and left out: the level grows, and trees cannot
// follow it into the future.
func TestFitIntervalTrend(t *testing.T) {
	records := unevenData(1500, 4)
	for i, r := range records {
		var y float64
		_, _ = fmt.Sscan(r["y"], &y)
		r["y"] = fmt.Sprint(y + float64(i)/50)
	}
	m, rep, err := Fit(context.Background(), records, Config{Target: "y", TimeColumn: "t", Learners: []model.Learner{model.Trees}, Trials: -1})
	if err != nil {
		t.Fatal(err)
	}
	iv := rep.Interval
	t.Logf("%+v", iv)
	if iv == nil || iv.Adopted || iv.Coverage > 0.7 || !strings.Contains(iv.Status, "would mislead") || m.Intervals != nil {
		t.Errorf("trend: %+v", iv)
	}
}
