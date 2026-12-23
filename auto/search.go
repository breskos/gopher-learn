package auto

import (
	"context"
	"fmt"
	"io"
	"maps"
	"math"
	"math/rand/v2"
	"slices"
	"sync"
	"time"

	"github.com/breskos/gopher-learn/encoders"
	"github.com/breskos/gopher-learn/evaluation"
	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-learn/persist"
)

const (
	// eta is the factor of successive halving: every rung has eta times
	// the data of the one before and keeps about 1/eta of the candidates.
	eta = 3
	// minRungRows is the smallest part of the data a rung trains on.
	minRungRows = 500
	maxRungs    = 4
	// latencySample is the number of records a prediction is timed on.
	latencySample = 200
)

// search cross-validates the candidates with successive halving.
type search struct {
	// series, featured: the series of the candidates with lags (all share
	// one) and the records with its features, computed once by
	// seriesTrain
	seriesOnce sync.Once
	series     *model.Series
	featured   []model.Record
	seriesErr  error

	records []model.Record
	groups  [][]int
	cfg     Config
	profile Profile
	metric  evaluation.Metric
	cands   []candidate
	results []Result
	// models holds a model per candidate from the last rung it finished,
	// trained on the first fold, to measure size and latency.
	models []*model.Model
	// kinds and encodings hold the kinds and encoders of the columns: set in
	// the Config or chosen by encode.
	kinds     map[string]model.Kind
	encodings map[string]encoders.Type
	// oof holds, per candidate, its out-of-fold predictions from the last
	// rung it finished, fold by fold in the order of oofFolds, the folds of
	// that rung; ensembles combine them.
	oof      [][][]model.Prediction
	oofFolds [][][]int
	// times holds the time of every record in seconds, in time order by
	// Config.TimeColumn; nil for random folds.
	times []float64
	order []int // record indices sorted by time
}

// split is one fold of a cross-validation: the records to train on and
// the records to score on.
type split struct{ train, test []int }

// tests returns the test records of the folds, in fold order.
func tests(sp []split) [][]int {
	out := make([][]int, len(sp))
	for f, x := range sp {
		out[f] = x.test
	}
	return out
}

// trainTime estimates the training time on all n records from the mean
// time took of the folds.
func trainTime(took time.Duration, folds int, sp []split, n int) time.Duration {
	train := 0
	for _, x := range sp {
		train += len(x.train)
	}
	mean := float64(train) / float64(len(sp))
	return time.Duration(float64(took) / float64(folds) * float64(n) / max(mean, 1))
}

// splits returns the folds on about size records and the number of
// records they use. Random folds take the same share of every class and
// deal the records of every class in turn to the folds. Folds in time
// order take the most recent size records, cut them into Folds+1 blocks
// and train fold f on the records of blocks 0 to f that are earlier than
// the start of block f+1 by more than Config.Gap, and score it on block
// f+1.
func (s *search) splits(size int) ([]split, int) {
	k := s.cfg.Folds
	if s.times == nil {
		groups := s.subset(size)
		rows := 0
		for _, g := range groups {
			rows += len(g)
		}
		fs := folds(groups, k)
		sp := make([]split, k)
		for f := range fs {
			for g, idx := range fs {
				if g != f {
					sp[f].train = append(sp[f].train, idx...)
				}
			}
			sp[f].test = fs[f]
		}
		return sp, rows
	}
	idx := s.order[len(s.order)-min(size, len(s.order)):]
	n := len(idx)
	block := func(b int) int { return b * n / (k + 1) }
	gap := s.cfg.Gap.Seconds()
	sp := make([]split, k)
	for f := range k {
		lo, hi := block(f+1), block(f+2)
		start := s.times[idx[lo]]
		for _, i := range idx[:lo] {
			if s.times[i] < start-gap {
				sp[f].train = append(sp[f].train, i)
			}
		}
		sp[f].test = idx[lo:hi]
	}
	return sp, n
}

func newSearch(records []model.Record, groups [][]int, cfg Config, p Profile, metric evaluation.Metric) *search {
	s := &search{records: records, groups: groups, cfg: cfg, profile: p, metric: metric, cands: candidates(p.Task),
		kinds: maps.Clone(cfg.Kinds), encodings: maps.Clone(cfg.Encodings)}
	if p.MissingNumbers > 0 {
		s.cands = append(s.cands, gapsCandidate())
	}
	if slices.ContainsFunc(p.Columns, func(c ColumnProfile) bool { return c.Kind == model.Categorical && c.Distinct > manyCategories }) {
		s.cands = append(s.cands, categoriesCandidate())
	}
	if s.kinds == nil {
		s.kinds = map[string]model.Kind{}
	}
	if s.encodings == nil {
		s.encodings = map[string]encoders.Type{}
	}
	for n := range s.encodings {
		s.kinds[n] = model.Categorical
	}
	s.results = make([]Result, len(s.cands))
	s.models = make([]*model.Model, len(s.cands))
	s.oof = make([][][]model.Prediction, len(s.cands))
	s.oofFolds = make([][][]int, len(s.cands))
	for i, c := range s.cands {
		s.results[i] = s.result(c)
	}
	return s
}

// result returns the empty result of a candidate, with the reason it does
// not compete if there is one.
func (s *search) result(c candidate) Result {
	r := Result{Name: c.name, Description: c.desc, Learner: c.learner.String(), Rank: c.rank}
	switch {
	case s.cfg.Learners != nil && !slices.Contains(s.cfg.Learners, c.learner):
		r.Status = "not among the learners"
	case s.profile.Rows < c.minRows:
		r.Status = fmt.Sprintf("dropped: needs at least %d rows", c.minRows)
	}
	return r
}

// add adds a candidate after the others.
func (s *search) add(c candidate) {
	s.cands = append(s.cands, c)
	s.results = append(s.results, s.result(c))
	s.models = append(s.models, nil)
	s.oof = append(s.oof, nil)
	s.oofFolds = append(s.oofFolds, nil)
}

// config returns the model configuration of a candidate.
func (s *search) config(c candidate, seed uint64, workers int) model.Config {
	mc := model.Config{Target: s.cfg.Target, Task: s.profile.Task, Ignore: s.cfg.Ignore, Weight: s.cfg.Weight, Learner: c.learner,
		Kinds: maps.Clone(s.kinds), Encodings: maps.Clone(s.encodings), Levels: s.cfg.Levels, Impute: true}
	c.apply(&mc)
	if mc.Categories == model.TreeCategories {
		// the trees take the categories: only the encodings the user set
		mc.Encodings = maps.Clone(s.cfg.Encodings)
	}
	if c.tuned != nil {
		c.tuned(&mc)
	}
	mc.Rand = rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	mc.Fit.Workers, mc.Trees.Workers = workers, workers
	return mc
}

// seed returns the seed of one training: rung -1 is the final fit.
func (s *search) seed(rung, cand, fold int) uint64 {
	return s.cfg.Seed ^ uint64(rung+2)<<48 ^ uint64(cand+1)<<32 ^ uint64(fold+1)*0x2545f4914f6cdd1d
}

// rungSizes returns the number of records of every rung, the last one all.
func rungSizes(n, candidates int) []int {
	sizes := []int{n}
	if candidates <= 1 {
		return sizes
	}
	for m := n / eta; m >= minRungRows && len(sizes) < maxRungs; m /= eta {
		sizes = append([]int{m}, sizes...)
	}
	return sizes
}

// subset returns about size records, the same share of every class (at
// least Folds of each, if it has that many), grouped by class.
func (s *search) subset(size int) [][]int {
	n := s.profile.Rows
	out := make([][]int, len(s.groups))
	for c, g := range s.groups {
		k := len(g)
		if size < n {
			k = int(math.Round(float64(len(g)) * float64(size) / float64(n)))
			k = min(max(k, s.cfg.Folds), len(g))
		}
		out[c] = g[:k]
	}
	return out
}

// folds deals the records of every group in turn to the folds, so every
// fold gets the same share of every class.
func folds(groups [][]int, k int) [][]int {
	out := make([][]int, k)
	f := 0
	for _, g := range groups {
		for _, i := range g {
			out[f] = append(out[f], i)
			f = (f + 1) % k
		}
	}
	return out
}

// outcome is the result of training one candidate on one fold.
type outcome struct {
	score float64
	took  time.Duration
	model *model.Model
	// preds holds the predictions of the records of the fold, in order.
	preds []model.Prediction
	err   error
	done  bool
}

// run cross-validates the candidates rung by rung and fills the results.
// searchCtx is ctx bounded by the budget.
func (s *search) run(ctx, searchCtx context.Context, rep *Report) error {
	var alive []int
	for i, r := range s.results {
		if r.Status == "" {
			alive = append(alive, i)
		}
	}
	if len(alive) == 0 {
		return nil
	}
	sizes := rungSizes(s.profile.Rows, len(alive))
	for rung, size := range sizes {
		sp, rows := s.splits(size)
		out := s.rung(searchCtx, rung, sp, alive)
		if err := ctx.Err(); err != nil {
			return err
		}
		stopped := searchCtx.Err() != nil
		var finished []int
		for _, i := range alive {
			r := &s.results[i]
			o := out[i]
			if err := firstError(o); err != nil {
				r.Status = "failed: " + err.Error()
				s.models[i] = nil
				continue
			}
			if !complete(o) {
				r.Status = "stopped by the budget"
				continue
			}
			r.Status, r.Rows, r.Scores = "", rows, make([]float64, len(o))
			var took time.Duration
			s.oof[i], s.oofFolds[i] = make([][]model.Prediction, len(o)), tests(sp)
			for f, x := range o {
				r.Scores[f] = x.score
				took += x.took
				s.oof[i][f] = x.preds
			}
			r.Mean, r.Std = meanStd(r.Scores)
			// training time on all records, from the mean time per fold
			r.TrainTime = trainTime(took, len(o), sp, s.profile.Rows)
			s.models[i] = o[0].model
			finished = append(finished, i)
			if s.cfg.OnResult != nil {
				s.cfg.OnResult(*r)
			}
		}
		rep.Rungs = append(rep.Rungs, Rung{Rows: rows, Candidates: len(alive), Finished: len(finished)})
		if stopped {
			rep.Stopped = true
			break
		}
		if rung == len(sizes)-1 {
			break
		}
		keep := s.prune(finished)
		for _, i := range finished {
			if !slices.Contains(keep, i) {
				s.results[i].Status = fmt.Sprintf("pruned after %d rows", rows)
				s.models[i] = nil
			}
		}
		alive = keep
		if len(alive) == 0 {
			break
		}
	}
	return nil
}

// rung trains every alive candidate on every fold, a candidate's folds one
// after another, cheap candidates first.
func (s *search) rung(ctx context.Context, rung int, sp []split, alive []int) map[int][]outcome {
	type job struct{ cand, fold int }
	var jobs []job
	out := make(map[int][]outcome, len(alive))
	for _, c := range alive {
		out[c] = make([]outcome, len(sp))
		for f := range sp {
			jobs = append(jobs, job{c, f})
		}
	}
	var mu sync.Mutex
	s.parallel(ctx, len(jobs), func(i, workers int) {
		j := jobs[i]
		o := s.train(ctx, rung, j.cand, j.fold, sp, workers)
		mu.Lock()
		out[j.cand][j.fold] = o
		mu.Unlock()
	})
	return out
}

// parallel runs fn for the jobs 0 to n-1 on up to Workers goroutines, in
// order, until ctx is done. fn gets the number of workers a single training
// may use: all cores if it runs alone, otherwise one.
func (s *search) parallel(ctx context.Context, n int, fn func(job, workers int)) {
	workers := min(s.cfg.Workers, n)
	fitWorkers := 0
	if workers > 1 {
		fitWorkers = 1
	}
	var (
		mu   sync.Mutex
		next int
		wg   sync.WaitGroup
	)
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				mu.Lock()
				i := next
				next++
				mu.Unlock()
				if i >= n || ctx.Err() != nil {
					return
				}
				fn(i, fitWorkers)
			}
		}()
	}
	wg.Wait()
}

// train trains a candidate on all folds but one and scores it on that one.
func (s *search) train(ctx context.Context, rung, cand, fold int, sp []split, workers int) outcome {
	return s.trainConfig(ctx, s.config(s.cands[cand], s.seed(rung, cand, fold), workers), sp[fold], fold == 0)
}

// trainConfig trains a model configuration on all folds but one and scores
// it on that one; with keep, the outcome holds the model.
func (s *search) trainConfig(ctx context.Context, mc model.Config, sp split, keep bool) outcome {
	train, test := make([]model.Record, len(sp.train)), make([]model.Record, len(sp.test))
	for j, i := range sp.train {
		train[j] = s.records[i]
	}
	for j, i := range sp.test {
		test[j] = s.records[i]
	}
	start := time.Now()
	var m *model.Model
	var err error
	if mc.Series != nil {
		m, test, err = s.seriesTrain(ctx, mc, sp)
	} else {
		m, _, err = model.Train(ctx, train, mc)
	}
	took := time.Since(start)
	if ctx.Err() != nil {
		return outcome{} // stopped, not failed
	}
	if err != nil {
		return outcome{err: err, done: true}
	}
	preds := make([]model.Prediction, len(test))
	for i, r := range test {
		if preds[i], err = m.Predict(r); err != nil {
			return outcome{err: fmt.Errorf("record %d: %w", sp.test[i], err), done: true}
		}
	}
	e, err := m.EvaluatePredictions(test, preds, 0)
	if err != nil {
		return outcome{err: err, done: true}
	}
	o := outcome{score: s.metric.Value(e), took: took, preds: preds, done: true}
	if keep {
		o.model = m
	}
	return o
}

func firstError(o []outcome) error {
	for _, x := range o {
		if x.err != nil {
			return x.err
		}
	}
	return nil
}

func complete(o []outcome) bool {
	for _, x := range o {
		if !x.done {
			return false
		}
	}
	return len(o) > 0
}

// meanStd returns the mean and the sample standard deviation; NaN scores
// make the mean NaN.
func meanStd(xs []float64) (mean, std float64) {
	for _, x := range xs {
		mean += x
	}
	mean /= float64(len(xs))
	if len(xs) < 2 {
		return mean, 0
	}
	for _, x := range xs {
		std += (x - mean) * (x - mean)
	}
	return mean, math.Sqrt(std / float64(len(xs)-1))
}

// better reports whether score a beats b; NaN loses.
func (s *search) better(a, b float64) bool {
	switch {
	case math.IsNaN(a):
		return false
	case math.IsNaN(b):
		return true
	}
	return s.metric.Better(a, b)
}

// gap returns how much worse score a is than the best score, relative to
// the best (0 when a is as good or better).
func (s *search) gap(a, best float64) float64 {
	if math.IsNaN(a) {
		return math.Inf(1)
	}
	d := best - a
	if !s.metric.Higher {
		d = a - best
	}
	if d <= 0 {
		return 0
	}
	return d / max(math.Abs(best), 1e-12)
}

// prune keeps the best third of the candidates and every candidate that is
// close to the best, so a cheap model that is about as good survives for
// the goals that prefer it.
func (s *search) prune(finished []int) []int {
	if len(finished) <= 1 {
		return finished
	}
	order := slices.Clone(finished)
	slices.SortStableFunc(order, func(a, b int) int {
		switch {
		case s.better(s.results[a].Mean, s.results[b].Mean):
			return -1
		case s.better(s.results[b].Mean, s.results[a].Mean):
			return 1
		}
		return 0
	})
	best := s.results[order[0]]
	top := (len(order) + eta - 1) / eta
	var keep []int
	for k, i := range order {
		r := s.results[i]
		band := 2*s.cfg.Tolerance + (best.Std+r.Std)/max(math.Abs(best.Mean), 1e-12)
		if k < top || s.gap(r.Mean, best.Mean) <= band {
			keep = append(keep, i)
		}
	}
	slices.Sort(keep)
	return keep
}

// counter counts the bytes written to it.
type counter int

func (c *counter) Write(p []byte) (int, error) {
	*c += counter(len(p))
	return len(p), nil
}

// measure records size and latency of every candidate that has a model.
func (s *search) measure() {
	sample := s.latencySample()
	for i, m := range s.models {
		if m == nil {
			continue
		}
		var c counter
		if err := writeModel(&c, m); err == nil {
			s.results[i].Size = int(c)
		}
		if m.Series != nil {
			s.results[i].Latency = historyLatency(m, sample)
		} else {
			s.results[i].Latency = latency(m, sample)
		}
	}
}

// latencySample returns the records the latency is measured on.
func (s *search) latencySample() []model.Record {
	sample := make([]model.Record, 0, latencySample)
	for _, g := range s.subset(latencySample) {
		for _, i := range g {
			sample = append(sample, s.records[i])
		}
	}
	return sample
}

// writeModel writes a model as it is saved.
func writeModel(w io.Writer, m *model.Model) error { return persist.WriteModel(w, m) }

// latency returns the time per prediction of a raw record: the fastest of
// three runs of at least 5 ms each.
func latency(m *model.Model, sample []model.Record) time.Duration {
	best := time.Duration(math.MaxInt64)
	for range 3 {
		n := 0
		start := time.Now()
		for n == 0 || time.Since(start) < 5*time.Millisecond {
			for _, r := range sample {
				_, _ = m.Predict(r)
			}
			n += len(sample)
		}
		best = min(best, time.Since(start)/time.Duration(n))
	}
	return best
}

// robust adds, after every network, the same network trained with the
// Huber loss (delta in the units of the standardized target), for a
// regression target with outliers. Both compete on the same folds; at the
// same rank the network with squared error comes first and wins ties.
func (s *search) robust(delta float64) {
	var cands []candidate
	var results []Result
	for i, c := range s.cands {
		cands, results = append(cands, c), append(results, s.results[i])
		if c.learner != model.Network {
			continue
		}
		h := c
		h.name, h.desc = c.name+"+huber", c.desc+", Huber loss against outliers"
		h.apply = func(mc *model.Config) {
			c.apply(mc)
			mc.Fit.Loss = nn.Huber{Delta: delta}
		}
		r := s.results[i]
		r.Name, r.Description = h.name, h.desc
		cands, results = append(cands, h), append(results, r)
	}
	s.cands, s.results = cands, results
	s.models = make([]*model.Model, len(cands))
	s.oof = make([][][]model.Prediction, len(cands))
	s.oofFolds = make([][][]int, len(cands))
}

// balance adds, after every candidate, the same model trained with class
// weights that make every class count as much as the others, so that a
// rare class is not ignored. Both compete on the same folds; at the same
// rank the unweighted model comes first and wins ties.
func (s *search) balance(weights map[string]float64) {
	var cands []candidate
	var results []Result
	for i, c := range s.cands {
		cands, results = append(cands, c), append(results, s.results[i])
		w := c
		w.name, w.desc = c.name+"+w", c.desc+", balanced class weights"
		w.apply = func(mc *model.Config) {
			c.apply(mc)
			mc.ClassWeights = weights
		}
		r := s.results[i]
		r.Name, r.Description = w.name, w.desc
		cands, results = append(cands, w), append(results, r)
	}
	s.cands, s.results = cands, results
	s.models = make([]*model.Model, len(cands))
	s.oof = make([][][]model.Prediction, len(cands))
	s.oofFolds = make([][][]int, len(cands))
}
