package auto

import (
	"context"
	"fmt"
	"math"
	"slices"
	"strings"
	"time"

	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/nn"
)

// maxMembers is the largest number of members of an ensemble.
const maxMembers = 3

// Ensembles rank after every single model: Balanced takes one only if no
// single model is within one standard deviation of its score.
const ensembleRank = 100

// ensembles adds the candidates "voting" and "stacking": the best finished
// candidate of every kind of learner, up to three, combined. They are scored
// on the out-of-fold predictions the members made in the last rung, so they
// need no training of their own: voting exactly, and stacking with a meta
// model fitted on the other folds' out-of-fold predictions for every fold.
func (s *search) ensembles() {
	allowed := s.cfg.Learners == nil || slices.Contains(s.cfg.Learners, model.Combined)
	rows := 0
	for i := range s.cands {
		if s.models[i] != nil && s.results[i].Status == "" {
			rows = max(rows, s.results[i].Rows)
		}
	}
	best := map[model.Learner]int{}
	for i, c := range s.cands {
		r := s.results[i]
		if s.models[i] == nil || r.Status != "" || r.Rows != rows || math.IsNaN(r.Mean) || s.oof[i] == nil || c.series {
			continue
		}
		if j, ok := best[c.learner]; !ok || s.better(r.Mean, s.results[j].Mean) {
			best[c.learner] = i
		}
	}
	var members []int
	for _, i := range best {
		members = append(members, i)
	}
	slices.SortFunc(members, func(a, b int) int {
		switch {
		case s.better(s.results[a].Mean, s.results[b].Mean):
			return -1
		case s.better(s.results[b].Mean, s.results[a].Mean):
			return 1
		}
		return a - b
	})
	members = members[:min(len(members), maxMembers)]
	names := make([]string, len(members))
	for k, i := range members {
		names[k] = s.cands[i].name
	}
	of := strings.Join(names, ", ")
	meta := "logistic regression"
	if s.profile.Task == nn.Regression {
		meta = "linear regression"
	}
	for _, method := range []model.Method{model.Voting, model.Stacking} {
		c := candidate{name: method.String(), learner: model.Combined, rank: ensembleRank + int(method), method: method, members: members}
		c.desc = "vote of " + of
		if method == model.Stacking {
			c.desc = meta + " on " + of
		}
		r := Result{Name: c.name, Learner: model.Combined.String(), Rank: c.rank}
		var m *model.Model
		switch {
		case !allowed:
			r.Status, c.desc = "not among the learners", "ensemble of the best of every learner"
		case len(members) < 2:
			r.Status, c.desc = "needs finished candidates of two kinds of learners", "ensemble of the best of every learner"
		case method == model.Stacking && s.times != nil:
			// the meta model of a fold would have to learn from the folds
			// after it
			r.Status = "not with folds in time order"
		default:
			var err error
			if m, err = s.scoreEnsemble(&c, &r, rows); err != nil {
				r.Status, m = "failed: "+err.Error(), nil
			} else if s.cfg.OnResult != nil {
				s.cfg.OnResult(r)
			}
		}
		r.Description = c.desc
		s.cands = append(s.cands, c)
		s.results = append(s.results, r)
		s.models = append(s.models, m)
		s.oof = append(s.oof, c.oof)
		s.oofFolds = append(s.oofFolds, c.oofFolds)
		c.oof, c.oofFolds = nil, nil
	}
}

// votingWeights weighs members by their score: the score itself if higher
// is better, its inverse otherwise; equal weights if a score is not
// positive.
func (s *search) votingWeights(members []int) []float64 {
	w := make([]float64, len(members))
	for k, i := range members {
		m := s.results[i].Mean
		if !(m > 0) {
			return nil
		}
		w[k] = m
		if !s.metric.Higher {
			w[k] = 1 / m
		}
	}
	return w
}

// scoreEnsemble cross-validates an ensemble on the out-of-fold predictions
// of its members and returns it built from their models of the first fold,
// on which size and latency are measured.
func (s *search) scoreEnsemble(c *candidate, r *Result, rows int) (*model.Model, error) {
	fs := s.oofFolds[c.members[0]]
	models := make([]*model.Model, len(c.members))
	for k, i := range c.members {
		if !slices.EqualFunc(s.oofFolds[i], fs, slices.Equal) {
			return nil, fmt.Errorf("%s was scored on other folds", s.cands[i].name)
		}
		models[k] = s.models[i]
		r.TrainTime += s.results[i].TrainTime
	}
	// recs and preds return the records of the folds and the members'
	// predictions of them
	recs := func(folds ...int) []model.Record {
		var out []model.Record
		for _, f := range folds {
			for _, i := range fs[f] {
				out = append(out, s.records[i])
			}
		}
		return out
	}
	preds := func(folds ...int) [][]model.Prediction {
		out := make([][]model.Prediction, len(c.members))
		for k, i := range c.members {
			for _, f := range folds {
				out[k] = append(out[k], s.oof[i][f]...)
			}
		}
		return out
	}
	all := make([]int, len(fs))
	for f := range all {
		all[f] = f
	}
	var final *model.Model
	var err error
	if c.method == model.Voting {
		c.weights = s.votingWeights(c.members)
		if final, err = model.Vote(models, c.weights); err != nil {
			return nil, err
		}
	} else if final, err = model.Stack(models, preds(all...), recs(all...), model.StackConfig{}); err != nil {
		return nil, err
	}
	start := time.Now()
	r.Scores = make([]float64, len(fs))
	oof := make([][]model.Prediction, len(fs))
	for f := range fs {
		e := final.Ensemble
		if c.method == model.Stacking {
			// the meta model must not see the fold it is scored on
			others := slices.DeleteFunc(slices.Clone(all), func(g int) bool { return g == f })
			st, err := model.Stack(models, preds(others...), recs(others...), model.StackConfig{})
			if err != nil {
				return nil, err
			}
			e = st.Ensemble
		}
		test, member := recs(f), preds(f)
		out := make([]model.Prediction, len(test))
		oof[f] = out
		for j := range test {
			p := make([]model.Prediction, len(c.members))
			for k := range c.members {
				p[k] = member[k][j]
			}
			if out[j], err = e.Combine(p); err != nil {
				return nil, err
			}
		}
		ev, err := final.EvaluatePredictions(test, out, 0)
		if err != nil {
			return nil, err
		}
		r.Scores[f] = s.metric.Value(ev)
	}
	r.TrainTime += time.Since(start) / time.Duration(len(fs))
	r.Rows = rows
	r.Mean, r.Std = meanStd(r.Scores)
	c.oof, c.oofFolds = oof, fs
	return final, nil
}

// trainEnsemble trains the members of an ensemble on all records and
// combines them; the meta model of stacking learns from the out-of-fold
// predictions of the search.
func (s *search) trainEnsemble(ctx context.Context, c candidate) (*model.Model, error) {
	members := make([]*model.Model, len(c.members))
	for k, i := range c.members {
		m, _, err := model.Train(ctx, s.records, s.config(s.cands[i], s.seed(-1, i, 0), 0))
		if err != nil {
			return nil, fmt.Errorf("member %s: %w", s.cands[i].name, err)
		}
		members[k] = m
	}
	if c.method == model.Voting {
		return model.Vote(members, c.weights)
	}
	fs := s.oofFolds[c.members[0]]
	var recs []model.Record
	preds := make([][]model.Prediction, len(c.members))
	for f, idx := range fs {
		for _, i := range idx {
			recs = append(recs, s.records[i])
		}
		for k, i := range c.members {
			preds[k] = append(preds[k], s.oof[i][f]...)
		}
	}
	return model.Stack(members, preds, recs, model.StackConfig{})
}
