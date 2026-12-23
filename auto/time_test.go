package auto

import (
	"context"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/breskos/gopher-learn/model"
)

// walkRecords returns n records, one per hour from 2026-01-01, in a
// shuffled order, whose target is a random walk over time: the date makes
// the neighbors of a record easy to look up, the future hard to know.
func walkRecords(n int, seed uint64) []model.Record {
	rng := rand.New(rand.NewPCG(seed, 9))
	start := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	level := 0.0
	out := make([]model.Record, n)
	for i := range out {
		level += rng.NormFloat64()
		out[i] = model.Record{
			"at":    start.Add(time.Duration(i) * time.Hour).Format("2006-01-02 15:04"),
			"noise": fmt.Sprint(rng.Float64()),
			"y":     fmt.Sprintf("%.4f", level+0.1*rng.NormFloat64()),
		}
	}
	rng.Shuffle(n, func(i, j int) { out[i], out[j] = out[j], out[i] })
	return out
}

func TestTimeOrder(t *testing.T) {
	records := walkRecords(900, 1)
	cfg := Config{Target: "y", Learners: []model.Learner{model.Linear, model.Trees, model.Combined}, Trials: -1, Folds: 4}
	_, rep, err := Fit(context.Background(), records, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if rep.Profile.Time != "at" || !strings.Contains(rep.String(), "4 folds in time order by at") {
		t.Fatalf("time %q:\n%s", rep.Profile.Time, rep)
	}
	cfg.TimeColumn = "-"
	_, random, err := Fit(context.Background(), records, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if random.Profile.Time != "" {
		t.Fatalf("time order not turned off: %q", random.Profile.Time)
	}
	// without lags no model can know where the walk goes: random folds,
	// which see the neighbors in time, are far too optimistic
	best := func(r *Report, lags bool) Result {
		var out Result
		out.Mean = math.Inf(1)
		for _, x := range r.Results {
			if (x.Status == "" || x.Status == "chosen") && strings.HasSuffix(x.Name, "-lags") == lags && x.Mean < out.Mean {
				out = x
			}
		}
		return out
	}
	ordered, shuffled := best(rep, false), random.Results[random.Best]
	t.Logf("best RMSE on random folds %.3f (%s), in time order without lags %.3f (%s)", shuffled.Mean, shuffled.Name, ordered.Mean, ordered.Name)
	if ordered.Mean < 2*shuffled.Mean {
		t.Errorf("random folds %.3f are not clearly too optimistic against %.3f", shuffled.Mean, ordered.Mean)
	}
	// the lag of an hour knows where the walk is: the error of one step, 1
	lags := best(rep, true)
	t.Logf("in time order with lags %.3f (%s), winner %s", lags.Mean, lags.Name, rep.Results[rep.Best].Name)
	if lags.Mean > 1.6 || !strings.HasSuffix(rep.Results[rep.Best].Name, "-lags") {
		t.Errorf("with lags %.3f (%s), winner %s", lags.Mean, lags.Name, rep.Results[rep.Best].Name)
	}
	if !strings.Contains(lags.Description, "lags 1, 24, 168") {
		t.Errorf("hourly data: %q", lags.Description)
	}
	for _, r := range random.Results {
		if strings.HasSuffix(r.Name, "-lags") {
			t.Errorf("candidate %s without time order", r.Name)
		}
	}
	for _, r := range rep.Results {
		if r.Name == "stacking" && r.Status != "not with folds in time order" {
			t.Errorf("stacking: %q", r.Status)
		}
	}
}

// TestTimeSplits checks the folds in time order record by record.
func TestTimeSplits(t *testing.T) {
	records := walkRecords(120, 2)
	for _, gap := range []time.Duration{0, 5 * time.Hour} {
		cfg, err := Config{Target: "y", Folds: 3, Gap: gap}.withDefaults()
		if err != nil {
			t.Fatal(err)
		}
		p, groups, err := profile(records, cfg)
		if err != nil {
			t.Fatal(err)
		}
		times, err := timeOrder(records, &p, cfg)
		if err != nil || p.Time != "at" {
			t.Fatalf("time %q: %v", p.Time, err)
		}
		s := newSearch(records, groups, cfg, p, defaultMetric(p))
		s.setTimes(times)
		hour := func(i int) int { return int(times[i]-times[s.order[0]]) / 3600 }
		// the most recent 80 records: hours 40 to 119 in blocks of 20
		sp, rows := s.splits(80)
		if rows != 80 || len(sp) != 3 {
			t.Fatalf("%d rows, %d folds", rows, len(sp))
		}
		g := int(gap.Hours())
		for f, x := range sp {
			lo := 40 + 20*(f+1)
			var test, train []int
			for _, i := range x.test {
				test = append(test, hour(i))
			}
			for _, i := range x.train {
				train = append(train, hour(i))
			}
			if !slices.IsSorted(test) || test[0] != lo || test[len(test)-1] != lo+19 {
				t.Errorf("gap %v fold %d tests on hours %d to %d, want %d to %d", gap, f, test[0], test[len(test)-1], lo, lo+19)
			}
			// earlier than the start of the test block by more than the gap
			if len(train) != lo-40-g || train[0] != 40 || train[len(train)-1] != lo-1-g {
				t.Errorf("gap %v fold %d trains on %d hours from %d to %d, want %d to %d", gap, f, len(train), train[0], train[len(train)-1], 40, lo-1-g)
			}
		}
	}
}

func TestTimeColumnChoice(t *testing.T) {
	base := walkRecords(200, 3)
	with := func(f func(i int, r model.Record)) []model.Record {
		out := make([]model.Record, len(base))
		for i, r := range base {
			c := model.Record{}
			for k, v := range r {
				c[k] = v
			}
			f(i, c)
			out[i] = c
		}
		return out
	}
	fit := func(records []model.Record, cfg Config) (*Report, error) {
		cfg.Target, cfg.Learners, cfg.Trials, cfg.Folds = "y", []model.Learner{model.Linear}, -1, 3
		_, rep, err := Fit(context.Background(), records, cfg)
		return rep, err
	}
	two := with(func(i int, r model.Record) { r["shipped"] = r["at"][:10] })
	gaps := with(func(i int, r model.Record) {
		if i%7 == 0 {
			r["at"] = "NA"
		}
	})
	clock := with(func(i int, r model.Record) { r["at"] = r["at"][11:] })
	garbled := with(func(i int, r model.Record) {
		if i == 5 {
			r["at"] = "soon"
		}
	})
	for _, c := range []struct {
		name    string
		records []model.Record
		cfg     Config
		time    string
		warning string
		err     string
	}{
		{"two dates", two, Config{}, "", "the date columns at, shipped", ""},
		{"two dates, one chosen", two, Config{TimeColumn: "shipped"}, "shipped", "", ""},
		{"gaps", gaps, Config{}, "", "the date column at has gaps", ""},
		{"gaps, chosen", gaps, Config{TimeColumn: "at"}, "", "", "has no time"},
		{"time of day", clock, Config{}, "", "", ""},
		{"time of day, chosen", clock, Config{TimeColumn: "at"}, "", "", "is a time of day, not a date"},
		{"not found", base, Config{TimeColumn: "when"}, "", "", "not found"},
		{"no dates", base, Config{TimeColumn: "noise"}, "", "", "is numeric, not a date"},
		{"ignored but ordering", base, Config{TimeColumn: "at", Ignore: []string{"at"}}, "at", "", ""},
		{"target", base, Config{TimeColumn: "y"}, "", "", "is the target"},
		{"negative gap", base, Config{Gap: -time.Hour}, "", "", "negative gap"},
		{"not a time, chosen", garbled, Config{TimeColumn: "at"}, "", "", "every value must be a date"},
	} {
		rep, err := fit(c.records, c.cfg)
		switch {
		case c.err != "":
			if err == nil || !strings.Contains(err.Error(), c.err) {
				t.Errorf("%s: error %v, want %q", c.name, err, c.err)
			}
			continue
		case err != nil:
			t.Errorf("%s: %v", c.name, err)
			continue
		}
		if rep.Profile.Time != c.time {
			t.Errorf("%s: time %q, want %q", c.name, rep.Profile.Time, c.time)
		}
		warned := strings.Join(rep.Profile.Warnings, "; ")
		if c.warning == "" && warned != "" || !strings.Contains(warned, c.warning) {
			t.Errorf("%s: warnings %q, want %q", c.name, warned, c.warning)
		}
		if c.warning != "" && !strings.Contains(rep.String(), "warning: "+warned) {
			t.Errorf("%s: the report does not show the warning", c.name)
		}
		if c.name == "ignored but ordering" && slices.ContainsFunc(rep.Profile.Columns, func(cp ColumnProfile) bool { return cp.Name == "at" }) {
			t.Errorf("%s: at is an input", c.name)
		}
	}
}

// TestTimeCalibrationAndThreshold calibrates and chooses a threshold with
// folds in time order: each fold is calibrated on the earlier ones only,
// and the first fold, which has none, is left out of both.
func TestTimeCalibrationAndThreshold(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 3))
	start := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	var records []model.Record
	for i := range 1200 {
		x := rng.NormFloat64()
		label := "no"
		// the classes drift: later records need a lower x
		if x+0.001*float64(i)+0.7*rng.NormFloat64() > 2.2 {
			label = "yes"
		}
		records = append(records, model.Record{"at": start.Add(time.Duration(i) * time.Hour).Format("2006-01-02 15:04"), "x": fmt.Sprint(x), "y": label})
	}
	cfg, err := Config{Target: "y", Learners: []model.Learner{model.Trees}, Trials: -1, Folds: 4, Threshold: &model.ThresholdGoal{Objective: model.MaxBalancedAccuracy}}.withDefaults()
	if err != nil {
		t.Fatal(err)
	}
	p, groups, err := profile(records, cfg)
	if err != nil {
		t.Fatal(err)
	}
	times, err := timeOrder(records, &p, cfg)
	if err != nil || times == nil {
		t.Fatalf("time order: %v", err)
	}
	s := newSearch(records, groups, cfg, p, defaultMetric(p))
	if !p.Imbalanced() {
		t.Fatal("balanced")
	}
	s.balance(model.BalancedWeights(records, cfg.Target))
	s.setTimes(times)
	rep := &Report{Profile: p}
	ctx := context.Background()
	if err := s.run(ctx, ctx, rep); err != nil {
		t.Fatal(err)
	}
	s.choose(rep)
	cal, calibrated := s.calibrate(rep)
	c := rep.Calibration
	t.Logf("winner %s; calibration: before %.4f, Platt %.4f, isotonic %.4f: %s", s.cands[rep.Winner].name, c.Before, c.Platt, c.Isotonic, c.Status)
	if cal == nil {
		t.Fatal("not calibrated")
	}
	if math.IsNaN(c.Before) || c.Before <= 0 || c.Platt <= 0 || c.Isotonic <= 0 {
		t.Fatalf("calibration %+v", c)
	}
	if cal != nil && (calibrated[0] != nil || calibrated[1] == nil) {
		t.Errorf("fold 0 calibrated: %v, fold 1: %v", calibrated[0] != nil, calibrated[1] != nil)
	}
	th := s.threshold(rep, calibrated)
	if th == nil || rep.Threshold.Status != "" {
		t.Fatalf("threshold %+v", rep.Threshold)
	}
	t.Logf("threshold %.4f: balanced accuracy %.3f", th.Value, th.BalancedAccuracy)
	// the threshold is chosen on the folds after the first only
	n := 0
	for f, idx := range s.oofFolds[rep.Winner] {
		if calibrated == nil || calibrated[f] != nil {
			n += len(idx)
		}
	}
	if cal != nil && n == len(records) {
		t.Error("the first fold is not left out")
	}
}
