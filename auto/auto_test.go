package auto

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/breskos/gopher-learn/evaluation"
	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/nn"
)

// linearData returns records with y = 3a - 2b + 1 plus noise and a class
// that is "high" when y is large.
func linearData(n int, seed uint64) []model.Record {
	rng := rand.New(rand.NewPCG(seed, seed))
	out := make([]model.Record, n)
	for i := range out {
		a, b := rng.NormFloat64(), rng.Float64()*4
		y := 3*a - 2*b + 1 + 0.2*rng.NormFloat64()
		class := "low"
		if y > -3 {
			class = "high"
		}
		out[i] = model.Record{"id": fmt.Sprint(i), "a": fmt.Sprint(a), "b": fmt.Sprint(b), "color": []string{"red", "blue"}[i%2], "y": fmt.Sprint(y), "class": class}
	}
	return out
}

var quick = []model.Learner{model.Linear, model.Trees}

func TestGoalAndTask(t *testing.T) {
	for _, g := range []Goal{Balanced, Accuracy, Speed, Size} {
		if p, err := ParseGoal(g.String()); err != nil || p != g {
			t.Fatalf("goal %v: %v %v", g, p, err)
		}
	}
	if _, err := ParseGoal("fast"); err == nil || Goal(7).String() != "Goal(7)" {
		t.Fatal("unknown goal")
	}
	records := linearData(200, 1)
	for target, want := range map[string]nn.Task{"y": nn.Regression, "class": nn.Classification, "color": nn.Classification} {
		cfg, _ := Config{Target: target, Ignore: []string{"id"}}.withDefaults()
		p, _, err := profile(records, cfg)
		if err != nil || p.Task != want {
			t.Fatalf("%s: task %v, %v", target, p.Task, err)
		}
	}
	cfg, _ := Config{Target: "y", Task: Classification, Ignore: []string{"id", "class"}}.withDefaults()
	if p, _, err := profile(records, cfg); err == nil || p.Task != nn.Classification {
		// 200 distinct values: every class has a single record
		t.Fatalf("classification of unique values: %v", err)
	}
	cfg, _ = Config{Target: "color", Task: Regression}.withDefaults()
	if _, _, err := profile(records, cfg); err == nil {
		t.Fatal("regression on text")
	}
	cfg, _ = Config{Target: "y", Ignore: []string{"id"}, Kinds: map[string]model.Kind{"a": model.Categorical}}.withDefaults()
	// b is numeric; a (by Kinds) and color are categorical, class (low and
	// high) is ordinal
	if p, _, _ := profile(records, cfg); p.Numeric != 1 || p.Categorical != 2 || p.Ordinals != 1 || p.Rows != 200 {
		t.Fatalf("profile %+v", p)
	}
}

func TestConfigErrors(t *testing.T) {
	records := linearData(100, 2)
	ctx := context.Background()
	for name, cfg := range map[string]Config{
		"target":    {},
		"task":      {Target: "y", Task: 5},
		"goal":      {Target: "y", Goal: 9},
		"tolerance": {Target: "y", Tolerance: 1},
		"nan":       {Target: "y", Tolerance: math.NaN()},
		"limit":     {Target: "y", MaxSize: -1},
		"folds":     {Target: "y", Folds: 1},
		"learner":   {Target: "y", Learners: []model.Learner{7}},
		"forest":    {Target: "y", Learners: []model.Learner{model.Forest}},
		"missing":   {Target: "nothing"},
		"inputs":    {Target: "y", Ignore: []string{"id", "a", "b", "color", "class"}},
	} {
		if _, _, err := Fit(ctx, records, cfg); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	if _, _, err := Fit(ctx, records[:9], Config{Target: "y"}); err == nil {
		t.Error("too few records")
	}
	one := linearData(20, 3)
	for i := range one {
		one[i]["class"] = "a"
	}
	one[0]["class"] = "b"
	if _, _, err := Fit(ctx, one, Config{Target: "class"}); err == nil || !strings.Contains(err.Error(), "only one record") {
		t.Errorf("single record class: %v", err)
	}
	for i := range one {
		one[i]["class"] = "a"
	}
	if _, _, err := Fit(ctx, one, Config{Target: "class"}); err == nil {
		t.Error("one class accepted")
	}
}

func TestFit(t *testing.T) {
	records := linearData(600, 4)
	var calls int
	m, rep, err := Fit(context.Background(), records, Config{
		Target: "y", Ignore: []string{"id", "class"}, Learners: quick, Folds: 3,
		OnResult: func(Result) { calls++ },
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("\n%s", rep)
	w, ok := rep.Chosen()
	if !ok || w.Name != "linear" || m.Linear == nil || w.Status != "chosen" || !w.Pareto {
		t.Fatalf("winner %+v", w)
	}
	if rep.Metric != "rmse" || rep.Higher || rep.Profile.Task != nn.Regression || rep.Profile.Numeric != 2 || rep.Profile.Categorical != 1 {
		t.Fatalf("report %+v", rep)
	}
	if len(rep.Rungs) != 1 || rep.Rungs[0].Rows != 600 || calls != 4 {
		t.Fatalf("rungs %+v, %d results", rep.Rungs, calls)
	}
	for _, r := range rep.Results {
		switch r.Learner {
		case "network", "ensemble":
			if r.Status != "not among the learners" {
				t.Fatalf("%s: %q", r.Name, r.Status)
			}
		default:
			if r.Rows != 600 || len(r.Scores) != 3 || r.Size == 0 || r.Latency <= 0 || r.TrainTime <= 0 {
				t.Fatalf("%s: %+v", r.Name, r)
			}
		}
	}
	p, err := m.Predict(model.Record{"a": "1", "b": "1", "color": "red"})
	if err != nil || math.Abs(p.Value-2) > 0.3 {
		t.Fatalf("prediction %v, %v", p.Value, err)
	}
	s := rep.String()
	for _, want := range []string{"600 rows", "linear regression", "* ", "chosen", "Chose linear"} {
		if !strings.Contains(s, want) {
			t.Fatalf("report lacks %q:\n%s", want, s)
		}
	}
}

func TestDeterministic(t *testing.T) {
	records := linearData(1600, 5)
	run := func(workers int) *Report {
		_, rep, err := Fit(context.Background(), records, Config{Target: "class", Ignore: []string{"id", "y"}, Learners: quick, Workers: workers, Folds: 3, Goal: Accuracy})
		if err != nil {
			t.Fatal(err)
		}
		return rep
	}
	a, b := run(1), run(4)
	t.Logf("\n%s", a)
	if len(a.Rungs) != 2 || a.Rungs[0].Rows >= a.Rungs[1].Rows {
		t.Fatalf("rungs %+v", a.Rungs)
	}
	for i := range a.Results {
		x, y := a.Results[i], b.Results[i]
		if !slices.Equal(x.Scores, y.Scores) || x.Size != y.Size || x.Status != y.Status {
			t.Fatalf("%s differs: %v / %v, %q / %q", x.Name, x.Scores, y.Scores, x.Status, y.Status)
		}
	}
	if a.Winner != b.Winner || a.Metric != "accuracy" {
		t.Fatal("winner depends on the number of workers")
	}
}

func TestLimitsBudgetAndCancel(t *testing.T) {
	records := linearData(300, 6)
	ctx := context.Background()
	cfg := Config{Target: "y", Ignore: []string{"id", "class"}, Learners: quick, Folds: 3}

	tiny := cfg
	tiny.MaxSize = 10
	m, rep, err := Fit(ctx, records, tiny)
	if !errors.Is(err, ErrNoModel) || m != nil || rep == nil || rep.Winner != -1 {
		t.Fatalf("MaxSize: %v", err)
	}
	if _, ok := rep.Chosen(); ok || !strings.Contains(rep.Results[0].Status, "larger than MaxSize 10 B") || !strings.Contains(rep.String(), "No model meets") {
		t.Fatalf("report:\n%s", rep)
	}
	for _, limit := range []func(*Config){
		func(c *Config) { c.MaxLatency = time.Nanosecond },
		func(c *Config) { c.MaxTrainTime = time.Nanosecond },
	} {
		c := cfg
		limit(&c)
		if _, _, err := Fit(ctx, records, c); !errors.Is(err, ErrNoModel) {
			t.Fatalf("limit: %v", err)
		}
	}

	budget := cfg
	budget.Budget = time.Nanosecond
	_, rep, err = Fit(ctx, records, budget)
	if !errors.Is(err, ErrNoModel) || !rep.Stopped || !strings.Contains(rep.String(), "stopped by the budget") {
		t.Fatalf("budget: %v\n%v", err, rep)
	}

	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	if _, _, err := Fit(cancelled, records, cfg); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled: %v", err)
	}

	// missing numbers are filled in, also when predicting
	missing := linearData(300, 7)
	for i := range missing {
		if i%10 == 0 {
			missing[i]["a"] = []string{"", "NA", "?"}[i%3]
		}
	}
	m, rep, err = Fit(ctx, missing, cfg)
	if err != nil || rep.Profile.Missing != 30 || !strings.Contains(rep.String(), "median") {
		t.Fatalf("missing values: %v\n%v", err, rep)
	}
	if _, err := m.Predict(model.Record{"b": "1", "color": "red"}); err != nil {
		t.Fatalf("predict without a: %v", err)
	}

	// every candidate fails on text in a column declared numeric
	broken := linearData(300, 7)
	for i := range broken {
		if i%10 == 0 {
			broken[i]["a"] = "text"
		}
	}
	bcfg := cfg
	bcfg.Kinds = map[string]model.Kind{"a": model.Numeric}
	_, rep, err = Fit(ctx, broken, bcfg)
	if !errors.Is(err, ErrNoModel) || !strings.HasPrefix(rep.Results[0].Status, "failed: ") {
		t.Fatalf("invalid values: %v\n%v", err, rep)
	}
}

func TestDropped(t *testing.T) {
	cfg, _ := Config{Target: "y"}.withDefaults()
	s := newSearch(nil, nil, cfg, Profile{Rows: 200, Task: nn.Regression}, evaluation.RMSE)
	var dropped []string
	for _, r := range s.results {
		if strings.HasPrefix(r.Status, "dropped") {
			dropped = append(dropped, r.Name)
		}
	}
	if !slices.Equal(dropped, []string{"network-l", "trees-l"}) {
		t.Fatalf("dropped %v", dropped)
	}
	if got := rungSizes(9000, 6); !slices.Equal(got, []int{1000, 3000, 9000}) {
		t.Fatalf("rungs %v", got)
	}
	if got := rungSizes(9000, 1); !slices.Equal(got, []int{9000}) {
		t.Fatalf("rungs %v", got)
	}
	if got := rungSizes(1e6, 6); len(got) != maxRungs {
		t.Fatalf("rungs %v", got)
	}
}

func TestFolds(t *testing.T) {
	records := linearData(1000, 8)
	for i := range records {
		if i%10 == 0 {
			records[i]["class"] = "rare"
		}
	}
	cfg, _ := Config{Target: "class", Folds: 4}.withDefaults()
	p, groups, err := profile(records, cfg)
	if err != nil || !p.Imbalanced() || defaultMetric(p).Name != "balanced-accuracy" {
		t.Fatalf("profile %+v, %v", p, err)
	}
	s := newSearch(records, groups, cfg, p, evaluation.BalancedAccuracy)
	sub := s.subset(100)
	fs := folds(sub, 4)
	seen := map[int]bool{}
	for _, f := range fs {
		rare := 0
		for _, i := range f {
			if seen[i] {
				t.Fatalf("record %d in two folds", i)
			}
			seen[i] = true
			if records[i]["class"] == "rare" {
				rare++
			}
		}
		if rare < 2 || rare > 3 {
			t.Fatalf("fold with %d rare records", rare)
		}
	}
	if len(seen) < 95 || len(seen) > 105 {
		t.Fatalf("subset of %d records", len(seen))
	}
}

func TestChoose(t *testing.T) {
	// hand-made results: a is the best, b is 0.5 % worse and much smaller,
	// c is 5 % worse and smallest, d is as good as b but faster
	mk := func(goal Goal) (*search, *Report) {
		cfg, _ := Config{Target: "y", Goal: goal}.withDefaults()
		s := &search{cfg: cfg, metric: evaluation.Accuracy}
		s.results = []Result{
			{Name: "c", Rank: 0, Mean: 0.90, Std: 0.01, Size: 100, Latency: 100},
			{Name: "b", Rank: 1, Mean: 0.945, Std: 0.01, Size: 1000, Latency: 1000},
			{Name: "d", Rank: 2, Mean: 0.945, Std: 0.01, Size: 2000, Latency: 200},
			{Name: "a", Rank: 3, Mean: 0.95, Std: 0.002, Size: 50000, Latency: 2000},
			{Name: "nan", Rank: 4, Mean: math.NaN(), Size: 1, Latency: 1},
		}
		s.models = make([]*model.Model, len(s.results))
		for i := range s.results {
			s.results[i].Rows = 100
			s.models[i] = &model.Model{}
		}
		rep := &Report{Winner: -1}
		s.choose(rep)
		return s, rep
	}
	for goal, want := range map[Goal]string{Accuracy: "a", Size: "b", Speed: "d", Balanced: "a"} {
		s, rep := mk(goal)
		if got := s.results[rep.Winner].Name; got != want {
			t.Errorf("goal %v: chose %s, want %s (%s)", goal, got, want, rep.Reason)
		}
		if s.results[rep.Best].Name != "a" || rep.Reason == "" {
			t.Errorf("goal %v: best %d, reason %q", goal, rep.Best, rep.Reason)
		}
		t.Logf("%v: %s", goal, rep.Reason)
	}
	s, _ := mk(Accuracy)
	var front []string
	for _, r := range s.results {
		if r.Pareto {
			front = append(front, r.Name)
		}
	}
	// nan is smallest and fastest; the others trade score against size or speed
	if !slices.Equal(front, []string{"c", "b", "d", "a", "nan"}) || s.results[4].Status != "no valid score" {
		t.Fatalf("pareto front %v", front)
	}
	// a lower-is-better metric
	s = &search{cfg: Config{Tolerance: 0.01}, metric: evaluation.RMSE}
	if s.gap(1.005, 1) > 0.01 || s.gap(1.02, 1) < 0.01 || s.gap(0.9, 1) != 0 || !s.better(0.9, 1) || s.better(math.NaN(), 1) {
		t.Fatal("gap or better for RMSE")
	}
}

func TestFormat(t *testing.T) {
	for in, want := range map[int]string{10: "10 B", 2048: "2.0 KB", 3 << 20: "3.0 MB"} {
		if got := formatBytes(in); got != want {
			t.Errorf("%d: %s", in, got)
		}
	}
	for in, want := range map[time.Duration]string{1500 * time.Millisecond: "1.5s", 1234567: "1.23ms", 2345: "2.35µs", 12: "12ns"} {
		if got := formatDuration(in); got != want {
			t.Errorf("%v: %s", in, got)
		}
	}
	if formatPercent(0.0001) != "0.01 %" || formatPercent(0.25) != "25 %" || formatScore(math.NaN()) != "NaN" || ratio(400, 10) != "40×" {
		t.Error("format")
	}
}
