package auto

import (
	"bytes"
	"context"
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-learn/persist"
)

// stepData returns records with y = 2a plus a step of 6 where b > 5, and
// noise: a linear model gets the slope, trees the step.
func stepData(n int, seed uint64) []model.Record {
	rng := rand.New(rand.NewPCG(seed, seed))
	out := make([]model.Record, n)
	for i := range out {
		a, b := rng.Float64()*10, rng.Float64()*10
		y := 2*a + 0.5*rng.NormFloat64()
		if b > 5 {
			y += 6
		}
		out[i] = model.Record{"a": fmt.Sprintf("%.4f", a), "b": fmt.Sprintf("%.4f", b), "y": fmt.Sprintf("%.4f", y)}
	}
	return out
}

var withEnsembles = []model.Learner{model.Linear, model.Trees, model.Combined}

// TestEnsembleScores computes the cross-validation scores of voting and
// stacking again by hand: every member trained again on all folds but one,
// its predictions of the left-out fold combined, and the RMSE written out.
func TestEnsembleScores(t *testing.T) {
	ctx := context.Background()
	records := stepData(600, 21)
	cfg, err := Config{Target: "y", Learners: withEnsembles, Folds: 3, Workers: 2}.withDefaults()
	if err != nil {
		t.Fatal(err)
	}
	p, groups, err := profile(records, cfg)
	if err != nil {
		t.Fatal(err)
	}
	s := newSearch(records, groups, cfg, p, defaultMetric(p))
	rep := &Report{}
	if err := s.run(ctx, ctx, rep); err != nil {
		t.Fatal(err)
	}
	if len(rep.Rungs) != 1 {
		t.Fatalf("rungs %+v", rep.Rungs)
	}
	s.ensembles()
	fs := folds(s.subset(p.Rows), cfg.Folds)
	for i, c := range s.cands {
		if c.learner != model.Combined {
			continue
		}
		r := s.results[i]
		if r.Status != "" || len(c.members) != 2 || len(r.Scores) != 3 {
			t.Fatalf("%s: %+v, members %v", c.name, r, c.members)
		}
		// the best linear and the best trees, best first
		if s.cands[c.members[0]].learner == s.cands[c.members[1]].learner || s.better(s.results[c.members[1]].Mean, s.results[c.members[0]].Mean) {
			t.Fatalf("%s: members %v", c.name, c.members)
		}
		// predictions of every fold by members trained without it
		oof := make([][][]model.Prediction, len(c.members))
		for k, m := range c.members {
			oof[k] = make([][]model.Prediction, len(fs))
			for f := range fs {
				var train []model.Record
				for g, idx := range fs {
					if g != f {
						for _, j := range idx {
							train = append(train, records[j])
						}
					}
				}
				fm, _, err := model.Train(ctx, train, s.config(s.cands[m], s.seed(0, m, f), 0))
				if err != nil {
					t.Fatal(err)
				}
				for _, j := range fs[f] {
					pr, _ := fm.Predict(records[j])
					oof[k][f] = append(oof[k][f], pr)
				}
			}
		}
		target := func(j int) float64 {
			var y float64
			_, _ = fmt.Sscan(records[j]["y"], &y)
			return y
		}
		for f := range fs {
			var combine func(j int, x []float64) float64
			switch c.method {
			case model.Voting:
				// weights: the inverse RMSE of the members, normalized
				w0, w1 := 1/s.results[c.members[0]].Mean, 1/s.results[c.members[1]].Mean
				combine = func(_ int, x []float64) float64 { return (w0*x[0] + w1*x[1]) / (w0 + w1) }
			case model.Stacking:
				var recs []model.Record
				preds := make([][]model.Prediction, 2)
				for g := range fs {
					if g == f {
						continue
					}
					for _, j := range fs[g] {
						recs = append(recs, records[j])
					}
					for k := range preds {
						preds[k] = append(preds[k], oof[k][g]...)
					}
				}
				st, err := model.Stack([]*model.Model{s.models[c.members[0]], s.models[c.members[1]]}, preds, recs, model.StackConfig{})
				if err != nil {
					t.Fatal(err)
				}
				lin := st.Ensemble.Linear
				combine = func(_ int, x []float64) float64 { return lin.Weights[0]*x[0] + lin.Weights[1]*x[1] + lin.Bias }
			}
			sum := 0.0
			for n, j := range fs[f] {
				v := combine(j, []float64{oof[0][f][n].Value, oof[1][f][n].Value})
				sum += (v - target(j)) * (v - target(j))
			}
			want := math.Sqrt(sum / float64(len(fs[f])))
			if math.Abs(r.Scores[f]-want) > 1e-9 {
				t.Errorf("%s fold %d: rmse %.6f, by hand %.6f", c.name, f, r.Scores[f], want)
			}
		}
		t.Logf("%s (%s): rmse %.4f ± %.4f, by hand on every fold", c.name, c.desc, r.Mean, r.Std)
	}
}

// addData returns records with y as the sum of k numbers plus a step of 8
// where b > 5, and noise: trees need many splits for the sum, a linear model
// misses the step, so their errors complement each other.
func addData(n int, seed uint64, k int) []model.Record {
	rng := rand.New(rand.NewPCG(seed, seed))
	out := make([]model.Record, n)
	for i := range out {
		r := model.Record{}
		y := 0.0
		for j := range k {
			a := rng.Float64() * 10
			y += a
			r[fmt.Sprintf("a%d", j)] = fmt.Sprintf("%.4f", a)
		}
		b := rng.Float64() * 10
		if b > 5 {
			y += 8
		}
		y += rng.NormFloat64()
		r["b"], r["y"] = fmt.Sprintf("%.4f", b), fmt.Sprintf("%.4f", y)
		out[i] = r
	}
	return out
}

func TestFitEnsemble(t *testing.T) {
	for _, c := range []struct {
		name    string
		records []model.Record
		test    []model.Record
		// helps says the errors complement each other, so stacking must
		// beat every single model by more than its standard deviation
		helps bool
	}{
		{"sum and step", addData(900, 30, 4), addData(300, 31, 4), true},
		{"slope and step", stepData(900, 22), stepData(300, 23), false},
	} {
		for _, goal := range []Goal{Accuracy, Balanced} {
			m, rep, err := Fit(context.Background(), c.records, Config{Target: "y", Learners: withEnsembles, Folds: 3, Goal: goal})
			if err != nil {
				t.Fatal(err)
			}
			res := map[string]Result{}
			bestSingle := Result{Mean: math.Inf(1)}
			for _, r := range rep.Results {
				res[r.Name] = r
				if r.Learner != "ensemble" && r.Status != "not among the learners" && r.Mean < bestSingle.Mean {
					bestSingle = r
				}
			}
			v, st := res["voting"], res["stacking"]
			if v.Size == 0 || st.Size == 0 || v.Latency <= 0 || v.TrainTime <= 0 {
				t.Fatalf("%s: ensembles %+v %+v", c.name, v, st)
			}
			// an ensemble is as large as its members together
			members := 0
			for _, name := range strings.Split(strings.TrimPrefix(v.Description, "vote of "), ", ") {
				members += res[name].Size
			}
			if v.Size < members || v.Size > members+2000 {
				t.Errorf("%s: voting size %d, members %d", c.name, v.Size, members)
			}
			w, _ := rep.Chosen()
			t.Logf("%s, goal %v: best single %s %.4f ± %.4f, voting %.4f ± %.4f, stacking %.4f ± %.4f, chosen %s",
				c.name, goal, bestSingle.Name, bestSingle.Mean, bestSingle.Std, v.Mean, v.Std, st.Mean, st.Std, w.Name)
			if c.helps && bestSingle.Mean-st.Mean <= st.Std {
				t.Errorf("%s: stacking %.4f ± %.4f does not beat %s %.4f", c.name, st.Mean, st.Std, bestSingle.Name, bestSingle.Mean)
			}
			best := rep.Results[rep.Best]
			switch goal {
			case Accuracy:
				if (best.Learner == "ensemble") != (m.Ensemble != nil) || w.Name != best.Name {
					t.Fatalf("%s: winner %s, best %s, model %v", c.name, w.Name, best.Name, m.Learner())
				}
			case Balanced:
				// an ensemble wins only if no single model is within one
				// standard deviation of it
				switch {
				case w.Learner == "ensemble" && bestSingle.Mean-w.Mean <= w.Std:
					t.Errorf("%s: ensemble %.4f ± %.4f chosen over %s %.4f", c.name, w.Mean, w.Std, bestSingle.Name, bestSingle.Mean)
				case w.Learner != "ensemble" && best.Learner == "ensemble" && bestSingle.Mean-best.Mean > best.Std:
					t.Errorf("%s: %s chosen, but %s %.4f ± %.4f is clearly better", c.name, w.Name, best.Name, best.Mean, best.Std)
				case c.helps && w.Learner != "ensemble":
					t.Errorf("%s: chose %s", c.name, w.Name)
				case !c.helps && w.Learner == "ensemble":
					t.Errorf("%s: chose %s", c.name, w.Name)
				}
			}
			if m.Ensemble == nil {
				continue
			}
			// the final ensemble: saved, read back and scored on new data
			var buf bytes.Buffer
			if err := persist.WriteModel(&buf, m); err != nil {
				t.Fatal(err)
			}
			back, err := persist.ReadModel(&buf)
			if err != nil {
				t.Fatal(err)
			}
			e, err := back.Evaluate(c.test, 0)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("%s: %s on 300 new records: rmse %.4f", c.name, w.Name, e.RMSE())
			if e.RMSE() > w.Mean+3*w.Std+0.1 {
				t.Errorf("%s: rmse on new data %.4f, cross-validated %.4f ± %.4f", c.name, e.RMSE(), w.Mean, w.Std)
			}
		}
	}
}

func TestEnsembleClassification(t *testing.T) {
	records := stepData(600, 24)
	for _, r := range records {
		var y float64
		_, _ = fmt.Sscan(r["y"], &y)
		r["y"] = []string{"low", "mid", "high"}[min(int(y/9), 2)]
	}
	m, rep, err := Fit(context.Background(), records, Config{Target: "y", Learners: withEnsembles, Folds: 3, Goal: Accuracy})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("\n%s", rep)
	if rep.Profile.Task != nn.Classification {
		t.Fatal(rep.Profile.Task)
	}
	for _, r := range rep.Results {
		if r.Learner == "ensemble" && (r.Status != "" && r.Status != "chosen" || r.Mean < 0.8) {
			t.Errorf("%s: %+v", r.Name, r)
		}
	}
	p, err := m.Predict(records[0])
	if err != nil || len(p.Scores) != 3 {
		t.Fatalf("%+v %v", p, err)
	}
	sum := 0.0
	for _, v := range p.Scores {
		sum += v
	}
	if math.Abs(sum-1) > 1e-9 {
		t.Errorf("scores sum to %v", sum)
	}
}

func TestEnsembleNeedsTwoLearners(t *testing.T) {
	_, rep, err := Fit(context.Background(), stepData(300, 25), Config{Target: "y", Learners: []model.Learner{model.Trees, model.Combined}, Folds: 3})
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range rep.Results {
		if r.Learner == "ensemble" && r.Status != "needs finished candidates of two kinds of learners" {
			t.Errorf("%s: %q", r.Name, r.Status)
		}
	}
}
