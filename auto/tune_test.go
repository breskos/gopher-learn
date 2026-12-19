package auto

import (
	"context"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/linear"
	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/nn"
)

// wideCols is the number of columns of wideData.
const wideCols = 60

// wideData returns few records with y = x0 - x1 plus noise and 58 columns
// of noise: plain least squares fits the noise, an L2 penalty does not.
func wideData(n int, seed uint64) []model.Record {
	rng := rand.New(rand.NewPCG(seed, seed))
	out := make([]model.Record, n)
	for i := range out {
		r := model.Record{}
		var x [wideCols]float64
		for j := range x {
			x[j] = rng.NormFloat64()
			r[fmt.Sprintf("x%02d", j)] = fmt.Sprintf("%.5f", x[j])
		}
		r["y"] = fmt.Sprintf("%.5f", x[0]-x[1]+0.5*rng.NormFloat64())
		out[i] = r
	}
	return out
}

// TestTuneAccepts tunes plain least squares on wide data: the penalty that
// wins must be more than one standard deviation better, the final model
// must be the one linear.FitRegression gives with that penalty, and the
// scores of the last round must be those of the winner's folds.
func TestTuneAccepts(t *testing.T) {
	ctx := context.Background()
	records := wideData(80, 41)
	m, rep, err := Fit(ctx, records, Config{Target: "y", Learners: []model.Learner{model.Linear}, Folds: 5})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("\n%s", rep)
	tu := rep.Tuning
	if tu == nil || !tu.Accepted || tu.Status != "accepted" || tu.Candidate != "linear" || len(tu.Trials) != 5 {
		t.Fatalf("tuning %+v", tu)
	}
	if gain := tu.Before.Mean - tu.After.Mean; gain <= tu.After.Std {
		t.Fatalf("accepted a gain of %.4f with std %.4f", gain, tu.After.Std)
	}
	w, _ := rep.Chosen()
	if !slices.Equal(tu.Before.Scores, w.Scores) {
		t.Fatalf("before %v, winner %v", tu.Before.Scores, w.Scores)
	}
	var l2 float64
	if _, err := fmt.Sscanf(tu.After.Params, "l2=%g", &l2); err != nil {
		t.Fatal(err)
	}
	// by hand: the folds of the winner, the penalty of the best trial
	cfg, _ := Config{Target: "y", Learners: []model.Learner{model.Linear}, Folds: 5}.withDefaults()
	p, groups, err := profile(records, cfg)
	if err != nil {
		t.Fatal(err)
	}
	s := newSearch(records, groups, cfg, p, defaultMetric(p))
	fs := folds(s.subset(p.Rows), cfg.Folds)
	target := func(r model.Record) float64 {
		var y float64
		_, _ = fmt.Sscan(r["y"], &y)
		return y
	}
	set := func(idx []int) *learn.Set {
		ls := learn.NewSet(nn.Regression)
		for _, i := range idx {
			x := make([]float64, wideCols)
			for j := range x {
				_, _ = fmt.Sscan(records[i][fmt.Sprintf("x%02d", j)], &x[j])
			}
			if err := ls.Add(learn.NewRegressionSample(x, target(records[i]))); err != nil {
				t.Fatal(err)
			}
		}
		return ls
	}
	for _, c := range []struct {
		l2     float64
		scores []float64
	}{{0, tu.Before.Scores}, {l2, tu.After.Scores}} {
		for f := range fs {
			var train []int
			for g, idx := range fs {
				if g != f {
					train = append(train, idx...)
				}
			}
			lm, err := linear.FitRegression(set(train), linear.RegressionConfig{L2: c.l2})
			if err != nil {
				t.Fatal(err)
			}
			sum := 0.0
			for _, i := range fs[f] {
				x := make([]float64, wideCols)
				for j := range x {
					_, _ = fmt.Sscan(records[i][fmt.Sprintf("x%02d", j)], &x[j])
				}
				v, _ := lm.Predict(x)
				sum += (v - target(records[i])) * (v - target(records[i]))
			}
			if want := math.Sqrt(sum / float64(len(fs[f]))); math.Abs(c.scores[f]-want) > 1e-9 {
				t.Fatalf("l2 %v fold %d: %.6f, by hand %.6f", c.l2, f, c.scores[f], want)
			}
		}
	}
	// the final model is trained on all records with the adopted penalty
	all := make([]int, len(records))
	for i := range all {
		all[i] = i
	}
	want, err := linear.FitRegression(set(all), linear.RegressionConfig{L2: l2})
	if err != nil {
		t.Fatal(err)
	}
	for j, w := range want.Weights {
		if math.Abs(m.Linear.Weights[j]-w) > 1e-9 {
			t.Fatalf("weight %d: %v, by hand %v", j, m.Linear.Weights[j], w)
		}
	}
	if s := rep.String(); !strings.Contains(s, "tune:   linear, 5 configurations") || !strings.Contains(s, "accepted.") {
		t.Fatalf("report:\n%s", s)
	}
}

func TestTuneKeeps(t *testing.T) {
	// many records and two real columns: no penalty is clearly better
	_, rep, err := Fit(context.Background(), linearData(600, 42), Config{Target: "y", Ignore: []string{"id", "class"}, Learners: []model.Learner{model.Linear}, Folds: 3})
	if err != nil {
		t.Fatal(err)
	}
	tu := rep.Tuning
	if tu == nil || tu.Accepted || !strings.HasPrefix(tu.Status, "kept") {
		t.Fatalf("tuning %+v", tu)
	}
	t.Logf("before %.4f ± %.4f, after %.4f ± %.4f (%s): %s", tu.Before.Mean, tu.Before.Std, tu.After.Mean, tu.After.Std, tu.After.Params, tu.Status)
}

func TestTuneTrees(t *testing.T) {
	records := stepData(1600, 43)
	run := func(workers int) (*model.Model, *Report) {
		m, rep, err := Fit(context.Background(), records, Config{Target: "y", Learners: []model.Learner{model.Trees}, Folds: 3, Workers: workers})
		if err != nil {
			t.Fatal(err)
		}
		return m, rep
	}
	m, rep := run(4)
	t.Logf("\n%s", rep)
	tu := rep.Tuning
	if tu == nil || len(tu.Trials) != defaultTrials {
		t.Fatalf("tuning %+v", tu)
	}
	// successive halving: every trial on a third of the rows, the best
	// third of them on all rows, on the folds of the winner
	full, pruned := 0, 0
	for _, x := range tu.Trials {
		switch {
		case strings.HasPrefix(x.Status, "pruned after"):
			pruned++
		case x.Rows == 1600:
			full++
			if x.Size == 0 || x.Latency <= 0 || len(x.Scores) != 3 {
				t.Errorf("trial %+v", x)
			}
		default:
			t.Errorf("trial %+v", x)
		}
	}
	if full != 4 || pruned != 8 {
		t.Fatalf("%d on all rows, %d pruned", full, pruned)
	}
	for _, x := range tu.Trials {
		if !strings.Contains(x.Params, "depth=") || !strings.Contains(x.Params, "lr=") {
			t.Fatalf("params %q", x.Params)
		}
	}
	if tu.Accepted {
		if !(tu.Before.Mean-tu.After.Mean > tu.After.Std) || m.Trees == nil {
			t.Fatalf("accepted %+v", tu)
		}
	}
	// the same with one worker
	_, again := run(1)
	if a, b := again.Tuning, tu; a.Status != b.Status || a.After.Params != b.After.Params || !slices.Equal(a.After.Scores, b.After.Scores) {
		t.Fatalf("workers change the tuning: %+v vs %+v", a.After, b.After)
	}
}

func TestTuneOffAndBudget(t *testing.T) {
	records := linearData(300, 44)
	_, rep, err := Fit(context.Background(), records, Config{Target: "y", Ignore: []string{"id", "class"}, Learners: quick, Folds: 3, Trials: -1})
	if err != nil || rep.Tuning != nil {
		t.Fatalf("tuning %+v %v", rep.Tuning, err)
	}
	// an ensemble winner is not tuned
	m, rep, err := Fit(context.Background(), addData(900, 30, 4), Config{Target: "y", Learners: withEnsembles, Folds: 3})
	if err != nil {
		t.Fatal(err)
	}
	if m.Ensemble != nil && (rep.Tuning == nil || rep.Tuning.Status != "not done for ensembles") {
		t.Fatalf("ensemble tuning %+v", rep.Tuning)
	}
	// a budget that has run out when the tuning starts keeps the winner
	cfg, _ := Config{Target: "y", Learners: []model.Learner{model.Trees}, Folds: 3}.withDefaults()
	records = stepData(600, 45)
	p, groups, err := profile(records, cfg)
	if err != nil {
		t.Fatal(err)
	}
	s := newSearch(records, groups, cfg, p, defaultMetric(p))
	rep = &Report{Winner: -1, Best: -1}
	if err := s.run(context.Background(), context.Background(), rep); err != nil {
		t.Fatal(err)
	}
	s.ensembles()
	s.measure()
	s.choose(rep)
	done, cancel := context.WithCancel(context.Background())
	cancel()
	s.tune(done, rep)
	if tu := rep.Tuning; tu == nil || tu.Accepted || tu.Status != "stopped by the budget" || s.cands[rep.Winner].tuned != nil {
		t.Fatalf("tuning %+v", rep.Tuning)
	}
}

// TestTuneGoals checks on several data sets that an adopted configuration
// keeps the goal: not larger for Size, not clearly slower for Speed.
func TestTuneGoals(t *testing.T) {
	for _, goal := range []Goal{Size, Speed} {
		_, rep, err := Fit(context.Background(), stepData(900, 46), Config{Target: "y", Learners: []model.Learner{model.Trees, model.Linear}, Folds: 3, Goal: goal})
		if err != nil {
			t.Fatal(err)
		}
		tu := rep.Tuning
		if tu == nil {
			t.Fatal("no tuning")
		}
		t.Logf("goal %v: %s, before %.4f (%s, %v), after %.4f (%s, %v): %s", goal, tu.Candidate, tu.Before.Mean, formatBytes(tu.Before.Size), tu.Before.Latency, tu.After.Mean, formatBytes(tu.After.Size), tu.After.Latency, tu.Status)
		if tu.Accepted && (goal == Size && tu.After.Size > tu.Before.Size || goal == Speed && float64(tu.After.Latency) > fastEnough*float64(tu.Before.Latency)) {
			t.Errorf("goal %v: adopted %+v over %+v", goal, tu.After, tu.Before)
		}
	}
}

// TestTuneSettings checks the configurations around every kind of winner.
func TestTuneSettings(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	for _, c := range candidates(nn.Regression) {
		sets := settings(c, nn.Regression, defaultTrials, rng)
		if len(sets) == 0 {
			t.Fatalf("%s: no settings", c.name)
		}
		base := model.Config{}
		c.apply(&base)
		for _, st := range sets {
			mc := base
			mc.Trees.Workers, mc.Trees.Seed = 3, 99
			st.apply(&mc)
			switch c.learner {
			case model.Trees:
				d := or(base.Trees.MaxDepth, 6)
				if mc.Trees.MaxDepth < d-1 || mc.Trees.MaxDepth > d+1 || mc.Trees.LearningRate < 0.03 || mc.Trees.LearningRate > 0.2 ||
					mc.Trees.Trees < or(base.Trees.Trees, 200) || mc.Trees.Workers != 3 || mc.Trees.Seed != 99 {
					t.Fatalf("%s %s: %+v", c.name, st.params, mc.Trees)
				}
			case model.Network:
				h := base.Hidden[0]
				if mc.Hidden[0] != h && mc.Hidden[0] != h/2 && mc.Hidden[0] != 2*h || len(mc.Hidden) != len(base.Hidden) ||
					mc.Fit.LearningRate < 0.003 || mc.Fit.Epochs != base.Fit.Epochs || mc.HiddenActivation != base.HiddenActivation {
					t.Fatalf("%s %s: %+v %+v", c.name, st.params, mc.Hidden, mc.Fit)
				}
				if !strings.HasPrefix(st.params, "hidden=[") {
					t.Fatalf("params %q", st.params)
				}
			case model.Linear:
				if mc.Linear.L2 <= 0 {
					t.Fatalf("%s %s: %+v", c.name, st.params, mc.Linear)
				}
			}
		}
		t.Logf("%s: %d settings, e.g. %s", c.name, len(sets), sets[0].params)
	}
	// logistic regression gets its penalty for classification
	lin := candidates(nn.Classification)[0]
	mc := model.Config{}
	settings(lin, nn.Classification, 3, rng)[2].apply(&mc)
	if mc.Logistic.L2 != 0.1 || mc.Linear.L2 != 0 {
		t.Fatalf("logistic %+v", mc)
	}
}

func TestTuneNetwork(t *testing.T) {
	records := linearData(300, 47)
	m, rep, err := Fit(context.Background(), records, Config{Target: "class", Ignore: []string{"id", "y"}, Learners: []model.Learner{model.Network}, Folds: 3, Trials: 4})
	if err != nil {
		t.Fatal(err)
	}
	tu := rep.Tuning
	if tu == nil || len(tu.Trials) != 4 || tu.Candidate != "network-s" {
		t.Fatalf("tuning %+v", tu)
	}
	for _, x := range tu.Trials {
		if x.Rows != 300 || len(x.Scores) != 3 || !strings.HasPrefix(x.Params, "hidden=[") {
			t.Fatalf("trial %+v", x)
		}
	}
	t.Logf("before %.4f ± %.4f, after %.4f ± %.4f (%s): %s", tu.Before.Mean, tu.Before.Std, tu.After.Mean, tu.After.Std, tu.After.Params, tu.Status)
	// an adopted layer size is the one of the final network
	if tu.Accepted {
		var h int
		if _, err := fmt.Sscanf(tu.After.Params, "hidden=[%d]", &h); err != nil {
			t.Fatal(err)
		}
		if m.Network.Layers[0].Outputs != h {
			t.Fatalf("final network has %d hidden neurons, tuned %d", m.Network.Layers[0].Outputs, h)
		}
	}
}
