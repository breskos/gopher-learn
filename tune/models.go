package tune

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"runtime"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/breskos/gopher-learn/evaluation"
	"github.com/breskos/gopher-learn/gbdt"
	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/linear"
	"github.com/breskos/gopher-learn/nn"
)

// TreesSpace lists the values to try for gradient-boosted trees (see
// gbdt.Config). An empty field uses the default of gbdt.
type TreesSpace struct {
	// Trees lists the maximum numbers of boosting rounds; training stops
	// early on a held-out part of the training data (Config.Patience).
	Trees []int
	// MaxDepth lists the tree depths.
	MaxDepth []int
	// LearningRate lists the shrinkages, e.g. 0.03 to 0.2.
	LearningRate []float64
	// MinLeaf lists the minimum numbers of samples per leaf.
	MinLeaf []int
	// L2 lists the regularizations of the leaf values.
	L2 []float64
	// Subsample lists the shares of samples drawn for every tree.
	Subsample []float64
}

func (s TreesSpace) filled() TreesSpace {
	return TreesSpace{
		Trees: or(s.Trees, 0), MaxDepth: or(s.MaxDepth, 0), LearningRate: or(s.LearningRate, 0),
		MinLeaf: or(s.MinLeaf, 0), L2: or(s.L2, 0), Subsample: or(s.Subsample, 0),
	}
}

// Size returns the number of combinations in the space.
func (s TreesSpace) Size() int {
	f := s.filled()
	return len(f.Trees) * len(f.MaxDepth) * len(f.LearningRate) * len(f.MinLeaf) * len(f.L2) * len(f.Subsample)
}

func (s TreesSpace) config(i int) gbdt.Config {
	pick := func(n int) int {
		v := i % n
		i /= n
		return v
	}
	return gbdt.Config{
		Trees:        s.Trees[pick(len(s.Trees))],
		MaxDepth:     s.MaxDepth[pick(len(s.MaxDepth))],
		LearningRate: s.LearningRate[pick(len(s.LearningRate))],
		MinLeaf:      s.MinLeaf[pick(len(s.MinLeaf))],
		L2:           s.L2[pick(len(s.L2))],
		Subsample:    s.Subsample[pick(len(s.Subsample))],
	}
}

// Grid returns every combination of the space.
func (s TreesSpace) Grid() []gbdt.Config {
	f := s.filled()
	out := make([]gbdt.Config, f.Size())
	for i := range out {
		out[i] = f.config(i)
	}
	return out
}

// Random returns n different combinations drawn uniformly from the space,
// or all of them if the space has at most n.
func (s TreesSpace) Random(n int, rng *rand.Rand) []gbdt.Config {
	f := s.filled()
	return sample(f.Size(), n, rng, f.config)
}

// sample returns n different items of size drawn uniformly, or all of them.
func sample[C any](size, n int, rng *rand.Rand, item func(int) C) []C {
	if n >= size {
		out := make([]C, size)
		for i := range out {
			out[i] = item(i)
		}
		return out
	}
	if rng == nil {
		rng = rand.New(rand.NewPCG(rand.Uint64(), rand.Uint64()))
	}
	chosen := map[int]bool{}
	out := make([]C, 0, n)
	for len(out) < n {
		i := rng.IntN(size)
		if !chosen[i] {
			chosen[i] = true
			out = append(out, item(i))
		}
	}
	return out
}

// TreesString describes a configuration of trees in one line, leaving out
// the defaults.
func TreesString(c gbdt.Config) string {
	var parts []string
	add := func(name string, v any, set bool) {
		if set {
			parts = append(parts, fmt.Sprintf("%s=%v", name, v))
		}
	}
	add("trees", c.Trees, c.Trees != 0)
	add("depth", c.MaxDepth, c.MaxDepth != 0)
	add("lr", c.LearningRate, c.LearningRate != 0)
	add("min-leaf", c.MinLeaf, c.MinLeaf != 0)
	add("l2", c.L2, c.L2 != 0)
	add("subsample", c.Subsample, c.Subsample != 0)
	if len(parts) == 0 {
		return "defaults"
	}
	return strings.Join(parts, " ")
}

// LinearSpace lists the L2 penalties to try for linear regression (task
// Regression, see linear.RegressionConfig) and logistic regression
// (Classification, see linear.LogisticConfig).
type LinearSpace struct {
	L2 []float64
}

// Grid returns the penalties; an empty space tries the default (0).
func (s LinearSpace) Grid() []float64 { return slices.Clone(or(s.L2, 0)) }

// Scored is the cross-validated result of one configuration of trees or of
// a linear model.
type Scored[C any] struct {
	// Config is the evaluated configuration.
	Config C `json:"config"`
	// Scores holds the metric per fold; Mean and Std summarize them (Std is
	// the sample standard deviation).
	Scores []float64 `json:"scores"`
	Mean   float64   `json:"mean"`
	Std    float64   `json:"std"`
	// Duration is the time of all folds together.
	Duration time.Duration `json:"duration"`
}

// Outcome is the result of SearchTrees and SearchLinear.
type Outcome[C any] struct {
	// Metric names the score the trials were compared by; Higher reports
	// whether larger scores are better.
	Metric string `json:"metric"`
	Higher bool   `json:"higher"`
	// Trials are in the order of the configurations.
	Trials []Scored[C] `json:"trials"`
	// BestIndex is the index of the best trial.
	BestIndex int `json:"best_index"`
}

// Best returns the trial with the best mean score.
func (o *Outcome[C]) Best() Scored[C] { return o.Trials[o.BestIndex] }

// Ranked returns the trials from best to worst.
func (o *Outcome[C]) Ranked() []Scored[C] {
	out := slices.Clone(o.Trials)
	slices.SortStableFunc(out, func(a, b Scored[C]) int {
		switch {
		case better(o.Higher, a.Mean, b.Mean):
			return -1
		case better(o.Higher, b.Mean, a.Mean):
			return 1
		}
		return 0
	})
	return out
}

// evaluator is a trained model that scores a test set.
type evaluator func(test *learn.Set) (*evaluation.Evaluation, error)

// fitFunc trains a configuration on train (val is the held-out part for
// early stopping, nil without) with the given seed and workers.
type fitFunc[C any] func(train, val *learn.Set, c C, seed uint64, workers int) (evaluator, error)

// SearchTrees evaluates configurations of gradient-boosted trees with k-fold
// cross-validation on the set, on the same folds as Search with the same
// Seed. Every training stops early on a held-out part of its training data
// (Config.ValidationRatio; Patience < 0 turns it off). The features are not
// scaled, which trees do not need. Config.Epochs, Optimizer and
// OutputActivation are not used.
func SearchTrees(ctx context.Context, set *learn.Set, configs []gbdt.Config, cfg Config) (*Outcome[gbdt.Config], error) {
	fit := func(train, val *learn.Set, c gbdt.Config, seed uint64, workers int) (evaluator, error) {
		c.Validation, c.Seed, c.Workers = val, seed, workers
		m, err := gbdt.Fit(train, c)
		if err != nil {
			return nil, err
		}
		return func(test *learn.Set) (*evaluation.Evaluation, error) {
			return m.Evaluate(test, cfg.RegressionThreshold)
		}, nil
	}
	return searchModels(ctx, set, configs, cfg, true, fit)
}

// SearchLinear evaluates L2 penalties of linear regression (task
// Regression) or logistic regression (Classification) with k-fold
// cross-validation on the set, on the same folds as Search with the same
// Seed. The models standardize internally and train on the whole training
// part of every fold.
func SearchLinear(ctx context.Context, set *learn.Set, l2 []float64, cfg Config) (*Outcome[float64], error) {
	fit := func(train, _ *learn.Set, penalty float64, _ uint64, _ int) (evaluator, error) {
		if train.Task == nn.Regression {
			m, err := linear.FitRegression(train, linear.RegressionConfig{L2: penalty})
			if err != nil {
				return nil, err
			}
			return func(test *learn.Set) (*evaluation.Evaluation, error) {
				return m.Evaluate(test, cfg.RegressionThreshold)
			}, nil
		}
		m, err := linear.FitLogistic(train, linear.LogisticConfig{L2: penalty})
		if err != nil {
			return nil, err
		}
		return m.Evaluate, nil
	}
	return searchModels(ctx, set, l2, cfg, false, fit)
}

// searchModels cross-validates configurations with fit on the folds of
// Search, holding out a validation part of every training part if val.
func searchModels[C any](ctx context.Context, set *learn.Set, configs []C, cfg Config, val bool, fit fitFunc[C]) (*Outcome[C], error) {
	if set == nil || set.Len() == 0 {
		return nil, errors.New("tune: no data")
	}
	if len(configs) == 0 {
		return nil, errors.New("tune: no configurations")
	}
	cfg = cfg.withDefaults(set.Task)
	if cfg.Folds < 2 {
		return nil, fmt.Errorf("tune: need at least 2 folds, got %d", cfg.Folds)
	}
	rng := rand.New(rand.NewPCG(cfg.Seed, cfg.Seed+1))
	splits, err := set.KFold(cfg.Folds, rng)
	if err != nil {
		return nil, fmt.Errorf("tune: %w", err)
	}
	type part struct{ train, val, test *learn.Set }
	parts := make([]part, len(splits))
	for i, s := range splits {
		parts[i] = part{train: s.Train, test: s.Test}
		if val && cfg.Patience > 0 && s.Train.Len() >= 4 {
			if parts[i].train, parts[i].val, err = s.Train.StratifiedSplit(1-cfg.ValidationRatio, rng); err != nil {
				return nil, fmt.Errorf("tune: fold %d: %w", i, err)
			}
		}
	}
	workers := cfg.Workers
	if workers <= 0 {
		workers = runtime.GOMAXPROCS(0)
	}
	workers = min(workers, len(configs))
	fitWorkers := 0
	if workers > 1 {
		fitWorkers = 1
	}
	out := &Outcome[C]{Metric: cfg.Metric.Name, Higher: cfg.Metric.Higher, Trials: make([]Scored[C], len(configs))}
	var (
		mu       sync.Mutex
		firstErr error
		next     int
		wg       sync.WaitGroup
	)
	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				mu.Lock()
				i := next
				next++
				stop := firstErr != nil
				mu.Unlock()
				if stop || i >= len(configs) || ctx.Err() != nil {
					return
				}
				start := time.Now()
				t := Scored[C]{Config: configs[i], Scores: make([]float64, len(parts))}
				var err error
				for k, p := range parts {
					var ev evaluator
					if ev, err = fit(p.train, p.val, configs[i], cfg.Seed^uint64(i)<<20^uint64(k+1)*0x9e3779b97f4a7c15, fitWorkers); err != nil {
						break
					}
					var e *evaluation.Evaluation
					if e, err = ev(p.test); err != nil {
						break
					}
					t.Scores[k] = cfg.Metric.Value(e)
				}
				t.Mean, t.Std = meanStd(t.Scores)
				t.Duration = time.Since(start)
				mu.Lock()
				if err != nil && firstErr == nil {
					firstErr = fmt.Errorf("tune: configuration %d: %w", i, err)
				}
				out.Trials[i] = t
				mu.Unlock()
			}
		}()
	}
	wg.Wait()
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if firstErr != nil {
		return nil, firstErr
	}
	for i, t := range out.Trials {
		if better(out.Higher, t.Mean, out.Trials[out.BestIndex].Mean) {
			out.BestIndex = i
		}
	}
	return out, nil
}

// meanStd returns the mean and the sample standard deviation.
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
