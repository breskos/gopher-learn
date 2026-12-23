package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"strconv"
	"strings"

	"github.com/breskos/gopher-learn/auto"
	"github.com/breskos/gopher-learn/evaluation"
	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/persist"
)

// parseSize reads a size in bytes with an optional unit: 500, 64KB, 2MB.
func parseSize(s string) (int, error) {
	s = strings.ToUpper(strings.TrimSpace(s))
	factor := 1
	for _, u := range []struct {
		suffix string
		factor int
	}{{"KB", 1 << 10}, {"MB", 1 << 20}, {"B", 1}} {
		if strings.HasSuffix(s, u.suffix) {
			s, factor = strings.TrimSpace(strings.TrimSuffix(s, u.suffix)), u.factor
			break
		}
	}
	n, err := strconv.ParseFloat(s, 64)
	if err != nil || n < 0 {
		return 0, fmt.Errorf("invalid size %q", s)
	}
	return int(n * float64(factor)), nil
}

func autoCmd(args []string, stdout, stderr io.Writer) error {
	fs := flags("auto", "<data.csv>", stderr)
	target := fs.String("target", "", "column to predict (required)")
	goal := fs.String("goal", "balanced", "balanced (simplest model within one standard deviation of the best), accuracy, speed or size")
	task := fs.String("task", "auto", "classification, regression or auto (numbers with more than 20 distinct values are regression)")
	ignore := fs.String("ignore", "", "comma-separated columns that are not inputs, e.g. IDs")
	out := fs.String("out", "model.json", "file to write the chosen model to")
	budget := fs.Duration("budget", 0, "time limit of the search, e.g. 1m; 0 means none")
	maxSize := fs.String("max-size", "", "largest saved model, e.g. 64KB")
	maxLatency := fs.Duration("max-latency", 0, "longest time per prediction, e.g. 5us")
	maxTrain := fs.Duration("max-train", 0, "longest training time on all rows, e.g. 30s")
	tolerance := fs.Float64("tolerance", 0.01, "goals speed and size: how much worse than the best score counts as about as good (0.01 = 1 %)")
	metric := fs.String("metric", "", "accuracy, macro-f1, balanced-accuracy, macro-auc, log-loss, brier, rmse, mae or r2; default chosen from the data")
	learners := fs.String("learners", "", "comma-separated learners that compete: linear, trees, network, ensemble (voting and stacking of the best of the others); default all")
	trials := fs.Int("trials", 12, "configurations tried around the winner after the choice; -1 turns the tuning off")
	folds := fs.Int("folds", 5, "number of cross-validation folds")
	timeCol := fs.String("time", "", "date column that puts the rows in time order, so every fold is scored on rows after the ones it trained on; default the only date column, - for random folds")
	entity := fs.String("entity", "", "with folds in time order: the column that tells several series apart, e.g. a store; the candidates linear-lags and trees-lags take their lags from the rows of the same series")
	gap := fs.Duration("gap", 0, "with folds in time order: period before every test part left out of its training, e.g. 720h for a target known 30 days later")
	seed := fs.Uint64("seed", 1, "random seed; the same seed gives the same choice")
	weight := fs.String("weight", "", "column with the weight of every row (not an input); rows of weight 2 count twice")
	calibration := fs.String("calibration", "best", "calibration of a classifier's scores: best (Platt scaling or isotonic regression, whichever lowers the log loss more), platt, isotonic or none")
	threshold := fs.String("threshold", "", "decision threshold of a binary classifier: max-f1, max-balanced-accuracy, min-precision=0.9, max-false-positive-rate=0.01 or min-cost=1:5 (cost of a false alarm : of a missed positive)")
	positive := fs.String("positive", "", "with -threshold: the class to find, e.g. fraud; default the rarer class")
	sep := fs.String("comma", ",", "field delimiter of the CSV file")
	lv := levelsFlag(fs)
	pos, err := parse(fs, args, 1)
	if err != nil {
		return err
	}
	if *target == "" {
		fs.Usage()
		return errors.New("-target is required")
	}
	var goalTh *model.ThresholdGoal
	if *threshold != "" {
		g, err := parseThreshold(*threshold)
		if err != nil {
			return err
		}
		g.Positive = *positive
		goalTh = &g
	} else if *positive != "" {
		return errors.New("-positive needs -threshold")
	}
	cfg := auto.Config{
		Target: *target, Ignore: list(*ignore), Budget: *budget, MaxLatency: *maxLatency, MaxTrainTime: *maxTrain,
		Tolerance: *tolerance, Folds: *folds, Seed: *seed, Levels: lv, Trials: *trials, TimeColumn: *timeCol, Entity: *entity, Gap: *gap,
		Weight: *weight, Threshold: goalTh,
		OnResult: func(r auto.Result) {
			_, _ = fmt.Fprintf(stderr, "  %-12s %6d rows  %.4g\n", r.Name, r.Rows, r.Mean)
		},
		OnEncoding: func(column string, t auto.EncodingTrial) {
			_, _ = fmt.Fprintf(stderr, "  %s: %v\n", column, t)
		},
	}
	if cfg.Goal, err = auto.ParseGoal(*goal); err != nil {
		return err
	}
	if cfg.Calibration, err = auto.ParseCalibrate(*calibration); err != nil {
		return err
	}
	switch *task {
	case "auto":
	case "classification":
		cfg.Task = auto.Classification
	case "regression":
		cfg.Task = auto.Regression
	default:
		return fmt.Errorf("unknown task %q", *task)
	}
	if *maxSize != "" {
		if cfg.MaxSize, err = parseSize(*maxSize); err != nil {
			return err
		}
	}
	if *metric != "" {
		if cfg.Metric, err = evaluation.MetricByName(*metric); err != nil {
			return err
		}
	}
	for _, name := range list(*learners) {
		l, err := model.ParseLearner(name)
		if err != nil {
			return err
		}
		cfg.Learners = append(cfg.Learners, l)
	}
	records, err := load(pos[0], *sep)
	if err != nil {
		return err
	}
	_, _ = fmt.Fprintf(stderr, "comparing models on %d rows\n", len(records))
	m, rep, err := auto.Fit(context.Background(), records, cfg)
	if rep != nil {
		_, _ = fmt.Fprintf(stdout, "\n%s", rep)
	}
	if err != nil {
		return err
	}
	if err := persist.SaveModel(*out, m); err != nil {
		return err
	}
	_, err = fmt.Fprintf(stdout, "\nsaved %s (%v)\n", *out, m.Learner())
	return err
}

// parseThreshold reads the -threshold flag: an objective, with a value
// after "=" for min-precision and max-false-positive-rate, and two costs
// "a:b" for min-cost.
func parseThreshold(s string) (model.ThresholdGoal, error) {
	name, value, hasValue := strings.Cut(s, "=")
	o, err := model.ParseObjective(name)
	if err != nil {
		return model.ThresholdGoal{}, err
	}
	g := model.ThresholdGoal{Objective: o}
	switch o {
	case model.MinPrecision, model.MaxFalsePositiveRate:
		if !hasValue {
			return g, fmt.Errorf("-threshold %s needs a value, e.g. %s=0.9", name, name)
		}
		if g.Value, err = strconv.ParseFloat(value, 64); err != nil {
			return g, fmt.Errorf("-threshold %s: %w", name, err)
		}
	case model.MinCost:
		fp, fn, ok := strings.Cut(value, ":")
		if !ok {
			return g, errors.New("-threshold min-cost needs two costs, e.g. min-cost=1:5")
		}
		if g.CostFalsePositive, err = strconv.ParseFloat(fp, 64); err == nil {
			g.CostFalseNegative, err = strconv.ParseFloat(fn, 64)
		}
		if err != nil {
			return g, fmt.Errorf("-threshold min-cost: %w", err)
		}
	default:
		if hasValue {
			return g, fmt.Errorf("-threshold %s takes no value", name)
		}
	}
	return g, nil
}
