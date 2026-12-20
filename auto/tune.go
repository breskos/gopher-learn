package auto

import (
	"context"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"time"

	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-learn/tune"
)

// defaultTrials is the number of configurations tried around the winner.
const defaultTrials = 12

// Tuning describes the second phase of Fit: configurations around the
// winner, cross-validated with successive halving on the folds the winner
// was scored on, within what is left of the budget.
type Tuning struct {
	// Candidate is the name of the winner that was tuned.
	Candidate string `json:"candidate"`
	// Before is the winner as the search scored it; After is the best
	// trial on the same folds, or Before if none finished.
	Before TuneTrial `json:"before"`
	After  TuneTrial `json:"after"`
	// Trials lists every configuration tried, in order.
	Trials []TuneTrial `json:"trials"`
	// Accepted reports that the final model uses the configuration of
	// After: it is more than one standard deviation better than Before
	// and meets the limits and the goal.
	Accepted bool `json:"accepted"`
	// Status says why the configuration was kept or what stopped the
	// tuning.
	Status string `json:"status"`
}

// TuneTrial is one configuration of the tuning.
type TuneTrial struct {
	// Params describes the configuration, e.g. "trees=200 depth=4 lr=0.05".
	Params string `json:"params"`
	// Rows is the number of records of the last cross-validation it
	// finished; Scores, Mean and Std are its scores there.
	Rows   int       `json:"rows,omitempty"`
	Scores []float64 `json:"scores,omitempty"`
	Mean   float64   `json:"mean"`
	Std    float64   `json:"std"`
	// Size, Latency and TrainTime are measured like those of Result, for
	// the trials that finished on all rows.
	Size      int           `json:"size,omitempty"`
	Latency   time.Duration `json:"latency,omitempty"`
	TrainTime time.Duration `json:"train_time,omitempty"`
	// Status is "best" for After, empty for a trial that finished and
	// otherwise says why it did not.
	Status string `json:"status,omitempty"`
}

// setting is one configuration of the tuning.
type setting struct {
	params string
	apply  func(*model.Config)
}

// settings returns up to n configurations around a candidate, drawn from
// the tune spaces of its learner.
func settings(c candidate, task nn.Task, n int, rng *rand.Rand) []setting {
	base := model.Config{}
	c.apply(&base)
	var out []setting
	switch c.learner {
	case model.Trees:
		t := base.Trees
		depth, rounds := or(t.MaxDepth, 6), or(t.Trees, 200)
		space := tune.TreesSpace{
			MaxDepth:     slices.DeleteFunc([]int{depth - 1, depth, depth + 1}, func(d int) bool { return d < 1 }),
			LearningRate: []float64{0.03, 0.06, 0.1, 0.2},
			MinLeaf:      []int{5, 10, 20, 40},
			L2:           []float64{0.1, 1, 10},
			Subsample:    []float64{0.7, 0.85, 1},
		}
		for _, g := range space.Random(n, rng) {
			// smaller steps need more rounds; early stopping ends them
			g.Trees = min(max(rounds, int(math.Round(float64(rounds)*0.1/g.LearningRate))), 4*rounds, 2000)
			out = append(out, setting{tune.TreesString(g), func(mc *model.Config) {
				// a copy: the folds apply the setting in parallel
				tc := g
				tc.Workers, tc.Seed = mc.Trees.Workers, mc.Trees.Seed
				mc.Trees = tc
			}})
		}
	case model.Network:
		h := base.Hidden
		scale := func(f float64) []int {
			out := make([]int, len(h))
			for i, x := range h {
				out[i] = max(2, int(math.Round(float64(x)*f)))
			}
			return out
		}
		space := tune.Space{
			Hidden:           [][]int{scale(0.5), slices.Clone(h), scale(2)},
			HiddenActivation: []nn.Activation{base.HiddenActivation},
			LearningRate:     []float64{0.003, 0.01, 0.03},
			Dropout:          []float64{0, 0.1, 0.2},
			WeightDecay:      []float64{0, 1e-4, 1e-3},
		}
		for _, k := range space.Random(n, rng) {
			out = append(out, setting{networkParams(k), func(mc *model.Config) {
				mc.Hidden, mc.Dropout = slices.Clone(k.Hidden), k.Dropout
				mc.Fit.LearningRate, mc.Fit.WeightDecay = k.LearningRate, k.WeightDecay
			}})
		}
	case model.Linear:
		for _, l2 := range (tune.LinearSpace{L2: []float64{1e-3, 0.01, 0.1, 1, 10}}).Grid()[:min(n, 5)] {
			out = append(out, setting{fmt.Sprintf("l2=%g", l2), func(mc *model.Config) {
				if task == nn.Regression {
					mc.Linear.L2 = l2
				} else {
					mc.Logistic.L2 = l2
				}
			}})
		}
	}
	return out
}

func or(v, def int) int {
	if v == 0 {
		return def
	}
	return v
}

// networkParams describes a network configuration of the tuning.
func networkParams(k tune.Candidate) string {
	s := fmt.Sprintf("hidden=%v lr=%g", k.Hidden, k.LearningRate)
	if k.Dropout > 0 {
		s += fmt.Sprintf(" dropout=%g", k.Dropout)
	}
	if k.WeightDecay > 0 {
		s += fmt.Sprintf(" decay=%g", k.WeightDecay)
	}
	return s
}

// tune cross-validates configurations around the winner with successive
// halving, the last round on the folds the winner was scored on, and
// adopts the best one for the final training if it is more than one
// standard deviation better and meets the limits and the goal.
func (s *search) tune(ctx context.Context, rep *Report) {
	if s.cfg.Trials < 0 || rep.Winner < 0 {
		return
	}
	w := rep.Winner
	c, r := s.cands[w], s.results[w]
	t := &Tuning{Candidate: c.name, Before: TuneTrial{Params: "as searched", Rows: r.Rows, Scores: r.Scores, Mean: r.Mean, Std: r.Std, Size: r.Size, Latency: r.Latency, TrainTime: r.TrainTime}}
	t.After = t.Before
	rep.Tuning = t
	if c.learner == model.Combined {
		t.Status = "not done for ensembles"
		return
	}
	sets := settings(c, s.profile.Task, s.cfg.Trials, rand.New(rand.NewPCG(s.cfg.Seed, uint64(w)+1)))
	t.Trials = make([]TuneTrial, len(sets))
	for i, st := range sets {
		t.Trials[i].Params, t.Trials[i].Mean = st.params, math.NaN()
	}
	if ctx.Err() != nil {
		t.Status = "stopped by the budget"
		return
	}
	// the last round has the rows of the winner, so it runs on its folds
	sizes := rungSizes(r.Rows, len(sets))
	alive := make([]int, len(sets))
	for i := range alive {
		alive[i] = i
	}
	var models []*model.Model
	// the outcomes and folds of the last rung, for the out-of-fold
	// predictions of an adopted configuration
	var lastOut [][]outcome
	var lastFolds []split
	for rung, size := range sizes {
		fs, rows := s.splits(size)
		type job struct{ trial, fold int }
		var jobs []job
		for _, i := range alive {
			for f := range fs {
				jobs = append(jobs, job{i, f})
			}
		}
		out := make([][]outcome, len(sets))
		for _, i := range alive {
			out[i] = make([]outcome, len(fs))
		}
		s.parallel(ctx, len(jobs), func(n, workers int) {
			j := jobs[n]
			mc := s.config(c, s.seed(16+rung, w*64+j.trial, j.fold), workers)
			sets[j.trial].apply(&mc)
			out[j.trial][j.fold] = s.trainConfig(ctx, mc, fs[j.fold], j.fold == 0)
		})
		lastOut, lastFolds = out, fs
		var finished []int
		models = make([]*model.Model, len(sets))
		for _, i := range alive {
			tr := &t.Trials[i]
			o := out[i]
			if err := firstError(o); err != nil {
				tr.Status = "failed: " + err.Error()
				continue
			}
			if !complete(o) {
				tr.Status = "stopped by the budget"
				continue
			}
			tr.Status, tr.Rows, tr.Scores = "", rows, make([]float64, len(o))
			var took time.Duration
			for f, x := range o {
				tr.Scores[f] = x.score
				took += x.took
			}
			tr.Mean, tr.Std = meanStd(tr.Scores)
			tr.TrainTime = trainTime(took, len(o), fs, s.profile.Rows)
			models[i] = o[0].model
			finished = append(finished, i)
		}
		if ctx.Err() != nil {
			t.Status = "stopped by the budget"
			return
		}
		if rung == len(sizes)-1 {
			alive = finished
			break
		}
		keep := s.pruneTrials(t.Trials, finished)
		for _, i := range finished {
			if !slices.Contains(keep, i) {
				t.Trials[i].Status = fmt.Sprintf("pruned after %d rows", rows)
			}
		}
		alive = keep
	}
	best := -1
	for _, i := range alive {
		if best < 0 || s.better(t.Trials[i].Mean, t.Trials[best].Mean) {
			best = i
		}
	}
	if best < 0 {
		t.Status = "no trial finished"
		return
	}
	sample := s.latencySample()
	for _, i := range alive {
		var cnt counter
		if err := writeModel(&cnt, models[i]); err == nil {
			t.Trials[i].Size = int(cnt)
		}
		t.Trials[i].Latency = latency(models[i], sample)
	}
	b := &t.Trials[best]
	t.After = *b
	b.Status = "best"
	t.After.Status = ""
	switch {
	case !s.better(b.Mean, r.Mean) || math.Abs(b.Mean-r.Mean) <= b.Std:
		t.Status = "kept: not more than one standard deviation better"
	case s.cfg.MaxSize > 0 && b.Size > s.cfg.MaxSize:
		t.Status = "kept: larger than MaxSize " + formatBytes(s.cfg.MaxSize)
	case s.cfg.MaxLatency > 0 && b.Latency > s.cfg.MaxLatency:
		t.Status = "kept: slower than MaxLatency " + formatDuration(s.cfg.MaxLatency)
	case s.cfg.MaxTrainTime > 0 && b.TrainTime > s.cfg.MaxTrainTime:
		t.Status = "kept: trains longer than MaxTrainTime " + formatDuration(s.cfg.MaxTrainTime)
	case s.cfg.Goal == Size && b.Size > r.Size:
		t.Status = "kept: larger, and the goal is size"
	case s.cfg.Goal == Speed && float64(b.Latency) > fastEnough*float64(r.Latency):
		t.Status = "kept: slower, and the goal is speed"
	default:
		t.Accepted, t.Status = true, "accepted"
		s.cands[w].tuned = sets[best].apply
		s.oof[w], s.oofFolds[w] = make([][]model.Prediction, len(lastFolds)), tests(lastFolds)
		for f, x := range lastOut[best] {
			s.oof[w][f] = x.preds
		}
	}
}

// pruneTrials keeps the best third of the finished trials.
func (s *search) pruneTrials(trials []TuneTrial, finished []int) []int {
	order := slices.Clone(finished)
	slices.SortStableFunc(order, func(a, b int) int {
		switch {
		case s.better(trials[a].Mean, trials[b].Mean):
			return -1
		case s.better(trials[b].Mean, trials[a].Mean):
			return 1
		}
		return 0
	})
	keep := order[:min(len(order), max(1, (len(order)+eta-1)/eta))]
	slices.Sort(keep)
	return keep
}
