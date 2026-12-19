// Package auto chooses the model for a data set. It trains linear models,
// gradient-boosted trees and networks of several sizes on raw records,
// compares them fairly with cross-validation and returns the one that fits
// a goal best: the most accurate, the smallest or fastest that is about as
// good, or the simplest that is about as good. A report explains the
// choice.
//
//	m, report, err := auto.Fit(ctx, records, auto.Config{Target: "price", Goal: auto.Size})
//	if err != nil {
//		return err
//	}
//	fmt.Print(report) // ranking, measurements and why the winner was chosen
//	err = persist.SaveModel("model.json", m)
//
// Fit works in six steps:
//
//  1. Profile the data (rows, columns, task, class balance), recognize
//     dates, times, durations, yes/no and formatted numbers (1.234,56,
//     12 %, € 9,99, 5 kg) in text, leave out IDs and columns with a single
//     value, pick the metric and drop candidates that cannot win, such as
//     large networks on a few hundred rows.
//  2. Choose the encoding of every column: for text, the encoder of the
//     encoders package that separates the data best (dictionary, words,
//     TF-IDF, hashing or character n-grams), for whole numbers with few
//     values whether they are numbers or category codes. Missing numbers are
//     filled with the median of the column, and an indicator feature tells
//     the model that a value was missing.
//  3. Cross-validate every candidate on the same stratified folds with
//     model.Train, so encoders and scalers are fitted on the training part
//     of every fold only. With successive halving, all candidates start on a
//     small part of the data and only the best move on to more data.
//  4. Measure every remaining candidate: the score (mean and standard
//     deviation over the folds), the size of the saved model, the time per
//     prediction and the training time.
//  5. Filter by the hard limits and choose by the goal.
//  6. Train the winner on all records and return it as a model.Model.
package auto

import (
	"context"
	"errors"
	"fmt"
	"runtime"
	"slices"
	"time"

	"github.com/breskos/gopher-learn/encoders"
	"github.com/breskos/gopher-learn/evaluation"
	"github.com/breskos/gopher-learn/model"
)

// Goal says what makes a model the best fit.
type Goal int

const (
	// Balanced chooses the simplest model (linear before small trees
	// before networks before large trees, then the smaller one) whose
	// score is within one standard deviation of the best. The default.
	Balanced Goal = iota
	// Accuracy chooses the model with the best score.
	Accuracy
	// Speed chooses the fastest model whose score is within the
	// tolerance of the best.
	Speed
	// Size chooses the smallest saved model whose score is within the
	// tolerance of the best.
	Size
)

var goalNames = [...]string{"balanced", "accuracy", "speed", "size"}

// String returns the name of the goal.
func (g Goal) String() string {
	if g < 0 || int(g) >= len(goalNames) {
		return fmt.Sprintf("Goal(%d)", int(g))
	}
	return goalNames[g]
}

// ParseGoal returns the goal with the given name ("balanced", "accuracy",
// "speed" or "size").
func ParseGoal(name string) (Goal, error) {
	i := slices.Index(goalNames[:], name)
	if i < 0 {
		return 0, fmt.Errorf("auto: unknown goal %q", name)
	}
	return Goal(i), nil
}

// Task selects the task. The zero value detects it from the target.
type Task int

const (
	// Detect treats a target whose values are all numbers with more than
	// 20 distinct values as regression and anything else as
	// classification.
	Detect Task = iota
	// Classification predicts classes.
	Classification
	// Regression predicts numbers.
	Regression
)

// Config configures Fit. Only Target is required.
type Config struct {
	// Target is the column to predict.
	Target string
	// Task is detected from the target unless it is set.
	Task Task
	// Ignore lists columns that are not inputs. IDs (text without spaces
	// whose values are almost all different, or running numbers) and
	// columns with a single value are left out without an entry, unless
	// they are in Kinds or Encodings; Report.Profile.Ignored says which.
	Ignore []string
	// Kinds overrides the detected kind of columns; see model.Config. A
	// column set here keeps its kind: a numeric or ordinal column is not
	// tried as categories.
	Kinds map[string]model.Kind
	// Encodings fixes the encoder of text columns; see model.Config. A
	// column without an entry gets the encoder that separates the data best
	// (see Report.Encodings); an entry encoders.Automatic uses the
	// heuristic of the encoders package instead.
	Encodings map[string]encoders.Type
	// Levels sets the order of ordinal columns, lowest first, for orders
	// that are not recognized (see model.Config.Levels).
	Levels map[string][]string

	// Goal says what makes a model the best fit. Default Balanced.
	Goal Goal
	// Tolerance is how much worse than the best score a model may be,
	// relative to the best score, to count as about as good for the goals
	// Speed and Size. Default 0.01 (1 %). Balanced uses the standard
	// deviation of the best score over the folds instead.
	Tolerance float64
	// MaxSize, MaxLatency and MaxTrainTime are hard limits: a model that
	// exceeds one of them is not chosen. MaxSize is the size of the saved
	// model in bytes, MaxLatency the time per prediction of a raw record
	// and MaxTrainTime the estimated time to train on all records. Zero
	// means no limit. Latency and training time are measured on this
	// machine, so results near a limit can differ between runs.
	MaxSize      int
	MaxLatency   time.Duration
	MaxTrainTime time.Duration
	// Budget bounds the search. When it runs out, the search stops and
	// chooses among the candidates evaluated on the most data so far.
	// The final training of the winner comes on top. Zero means no limit.
	Budget time.Duration
	// Metric compares the models. Default: balanced accuracy for
	// imbalanced classes, accuracy for other classification and RMSE for
	// regression.
	Metric evaluation.Metric
	// Learners restricts the kinds of models that compete. Nil allows all.
	Learners []model.Learner

	// Folds is the number of cross-validation folds. Default 5.
	Folds int
	// Workers is the number of trainings run at the same time. Zero uses
	// GOMAXPROCS. The scores do not depend on it.
	Workers int
	// Seed makes folds and trainings reproducible. Zero uses 1.
	Seed uint64
	// OnResult, if set, is called whenever a candidate has been
	// cross-validated on a part of the data, from one goroutine at a time.
	OnResult func(Result)
	// OnEncoding, if set, is called whenever an encoding of a column has
	// been cross-validated, from one goroutine at a time.
	OnEncoding func(column string, t EncodingTrial)
}

// ErrNoModel is returned when no candidate meets the limits or every
// candidate failed. The report shows why.
var ErrNoModel = errors.New("auto: no model meets the requirements")

const defaultTolerance = 0.01

func (c Config) withDefaults() (Config, error) {
	switch {
	case c.Target == "":
		return c, errors.New("auto: no target column")
	case c.Task < Detect || c.Task > Regression:
		return c, fmt.Errorf("auto: invalid task %d", int(c.Task))
	case c.Goal < Balanced || c.Goal > Size:
		return c, fmt.Errorf("auto: invalid goal %v", c.Goal)
	case !(c.Tolerance >= 0) || c.Tolerance >= 1:
		return c, fmt.Errorf("auto: Tolerance must be in [0, 1), got %v", c.Tolerance)
	case c.MaxSize < 0 || c.MaxLatency < 0 || c.MaxTrainTime < 0 || c.Budget < 0:
		return c, errors.New("auto: limits must not be negative")
	case c.Folds == 1 || c.Folds < 0:
		return c, fmt.Errorf("auto: need at least 2 folds, got %d", c.Folds)
	}
	for n, t := range c.Encodings {
		if _, err := encoders.NewModel(t); err != nil && t != encoders.Automatic {
			return c, fmt.Errorf("auto: column %q: %w", n, err)
		}
		if k, ok := c.Kinds[n]; ok && k != model.Categorical {
			return c, fmt.Errorf("auto: encoding set for numeric column %q", n)
		}
	}
	for _, l := range c.Learners {
		if _, err := model.ParseLearner(l.String()); err != nil {
			return c, fmt.Errorf("auto: invalid learner %v", l)
		}
	}
	if c.Tolerance == 0 {
		c.Tolerance = defaultTolerance
	}
	if c.Folds == 0 {
		c.Folds = 5
	}
	if c.Workers <= 0 {
		c.Workers = runtime.GOMAXPROCS(0)
	}
	if c.Seed == 0 {
		c.Seed = 1
	}
	return c, nil
}

// Fit chooses a model for the records and trains it on all of them. It
// returns the model and a report of the comparison. If no candidate meets
// the limits, it returns ErrNoModel together with the report. If ctx is
// cancelled, it returns the context's error.
func Fit(ctx context.Context, records []model.Record, cfg Config) (*model.Model, *Report, error) {
	start := time.Now()
	cfg, err := cfg.withDefaults()
	if err != nil {
		return nil, nil, err
	}
	p, groups, err := profile(records, cfg)
	if err != nil {
		return nil, nil, err
	}
	cfg.Ignore = slices.Clone(cfg.Ignore)
	for _, c := range p.Ignored {
		cfg.Ignore = append(cfg.Ignore, c.Name)
	}
	metric := cfg.Metric
	if metric.Value == nil {
		metric = defaultMetric(p)
	}
	s := newSearch(records, groups, cfg, p, metric)
	rep := &Report{Profile: p, Metric: metric.Name, Higher: metric.Higher, Goal: cfg.Goal, Folds: cfg.Folds, Winner: -1, Best: -1}
	searchCtx := ctx
	if cfg.Budget > 0 {
		var cancel context.CancelFunc
		searchCtx, cancel = context.WithTimeout(ctx, cfg.Budget)
		defer cancel()
	}
	s.encode(searchCtx, rep)
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	if err := s.run(ctx, searchCtx, rep); err != nil {
		return nil, nil, err
	}
	s.measure(rep)
	s.choose(rep)
	rep.Results = s.results
	if rep.Winner < 0 {
		rep.Duration = time.Since(start)
		return nil, rep, ErrNoModel
	}
	w := s.cands[rep.Winner]
	mc := s.config(w, s.seed(-1, rep.Winner, 0), 0)
	m, _, err := model.Train(ctx, records, mc)
	rep.Duration = time.Since(start)
	if err != nil {
		return nil, rep, fmt.Errorf("auto: training %s on all records: %w", w.name, err)
	}
	return m, rep, nil
}
