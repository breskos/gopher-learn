package main

import (
	"context"
	"encoding/csv"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/breskos/gopher-learn/evaluation"
	"github.com/breskos/gopher-learn/gbdt"
	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-learn/onnx"
	"github.com/breskos/gopher-learn/persist"
	htmlreport "github.com/breskos/gopher-learn/report"
)

// comma parses the -comma flag.
func comma(s string) ([]model.ReadOption, error) {
	if s == "" || s == "," {
		return nil, nil
	}
	if s == `\t` || s == "tab" {
		s = "\t"
	}
	r, size := utf8.DecodeRuneInString(s)
	if size != len(s) {
		return nil, fmt.Errorf("-comma must be one character, got %q", s)
	}
	return []model.ReadOption{model.WithComma(r)}, nil
}

func load(path, sep string) ([]model.Record, error) {
	opts, err := comma(sep)
	if err != nil {
		return nil, err
	}
	records, err := model.LoadRecords(path, opts...)
	if err != nil {
		return nil, err
	}
	if len(records) == 0 {
		return nil, fmt.Errorf("%s has no rows", path)
	}
	return records, nil
}

// detectTask guesses the task from the target values: numbers with many
// distinct values are a regression target, everything else classes.
func detectTask(records []model.Record, target string) (nn.Task, error) {
	distinct := map[string]bool{}
	numeric := true
	for i, r := range records {
		v, ok := r[target]
		if !ok {
			return 0, fmt.Errorf("row %d has no column %q", i+1, target)
		}
		v = strings.TrimSpace(v)
		distinct[v] = true
		if _, err := strconv.ParseFloat(v, 64); err != nil {
			numeric = false
		}
	}
	if numeric && len(distinct) > 20 {
		return nn.Regression, nil
	}
	return nn.Classification, nil
}

func train(args []string, stdout, stderr io.Writer) error {
	fs := flags("train", "<data.csv>", stderr)
	target := fs.String("target", "", "column to predict (required)")
	task := fs.String("task", "auto", "classification, regression or auto (numbers with more than 20 distinct values are regression)")
	learner := fs.String("learner", "network", "network, trees (gradient-boosted trees), linear (linear or logistic regression) or forest (Hoeffding trees that keep learning with serve -learn)")
	ignore := fs.String("ignore", "", "comma-separated columns that are not inputs, e.g. IDs")
	impute := fs.Bool("impute", false, "fill missing values of columns that are not text (empty, NA, ?) with the median of the column and add an indicator")
	out := fs.String("out", "model.json", "file to write the model to")
	test := fs.Float64("test", 0.2, "share of rows held out to report the quality; 0 trains on all rows")
	reportPath := fs.String("report", "", "write an HTML report to this file: the quality on the test rows, the loss curves, the network and the training doctor")
	seed := fs.Uint64("seed", 1, "random seed; the same seed gives the same model")
	hidden := fs.String("hidden", "32", "network: comma-separated sizes of the hidden layers")
	epochs := fs.Int("epochs", 100, "network: maximum number of epochs (training stops early)")
	trees := fs.Int("trees", 500, "trees: maximum number of boosting rounds (training stops early)")
	depth := fs.Int("depth", 6, "trees: maximum depth")
	rate := fs.Float64("rate", 0, "learning rate; 0 uses 0.01 for networks and 0.05 for trees")
	lossName := fs.String("loss", "squared", "network regression: squared (the mean), absolute (the median) or huber=<delta> (squared up to delta standard deviations of the target, then linear; against outliers)")
	interval := fs.Float64("interval", 0, "regression with a network or trees: probability of a prediction interval, e.g. 0.8 for the 10 % and 90 % quantiles; predict then writes the columns low and high; 0 means none")
	sep := fs.String("comma", ",", "field delimiter of the CSV file")
	lv := levelsFlag(fs)
	gapsName := fs.String("gaps", "median", "trees: missing numbers as the median plus an indicator (median) or handed to the trees, which learn per split where they go (trees); trees implies -impute")
	catsName := fs.String("categories", "encoders", "trees: text columns encoded into features (encoders) or as one code per column that the trees split by sets of categories (trees)")
	mono := monotone{}
	fs.Var(mono, "monotone", "trees: the prediction only rises (+1) or only falls (-1) with a column, e.g. income=+1,debt=-1; for regression and two classes")
	timeCol := fs.String("time", "", "time series: the column that orders the rows, a date or a number; needed by -lags, -windows and -diffs, and the test part is then the latest rows")
	entity := fs.String("entity", "", "time series: the column that tells the series apart, e.g. a store or a sensor")
	lags, diffs, wins := steps{}, steps{}, windows{}
	fs.Var(lags, "lags", "time series: earlier values of a column as inputs, in rows back, e.g. demand=1,24,168; repeat for more columns")
	fs.Var(wins, "windows", "time series: statistics (mean, min, max, std) of the earlier values of a column over the last n rows, a period of a date or of a numeric time, e.g. demand=mean:24,max:7d,std:48t; repeat for more columns")
	fs.Var(diffs, "diffs", "time series: changes of a column, the previous value minus the one n rows before it, e.g. temperature=1; repeat for more columns")
	pos, err := parse(fs, args, 1)
	if err != nil {
		return err
	}
	if *target == "" {
		fs.Usage()
		return errors.New("-target is required")
	}
	if !(*test >= 0 && *test < 1) {
		return errors.New("-test must be in [0, 1)")
	}
	records, err := load(pos[0], *sep)
	if err != nil {
		return err
	}
	cfg := model.Config{Target: *target, Ignore: list(*ignore), Impute: *impute, Levels: lv, Rand: rand.New(rand.NewPCG(*seed, *seed^0x5eed))}
	switch *task {
	case "auto":
		if cfg.Task, err = detectTask(records, *target); err != nil {
			return err
		}
	case "classification":
		cfg.Task = nn.Classification
	case "regression":
		cfg.Task = nn.Regression
	default:
		return fmt.Errorf("unknown task %q", *task)
	}
	if len(mono) > 0 && *learner != "trees" {
		return errors.New("-monotone needs -learner trees")
	}
	switch {
	case len(lags)+len(wins)+len(diffs) > 0 && *timeCol == "":
		return errors.New("-lags, -windows and -diffs need -time")
	case *timeCol != "" && len(lags)+len(wins)+len(diffs) == 0:
		return errors.New("-time needs -lags, -windows or -diffs")
	case *entity != "" && *timeCol == "":
		return errors.New("-entity needs -time")
	case *timeCol != "":
		cfg.Series = &model.Series{Time: *timeCol, Entity: *entity, Lags: lags, Windows: wins, Differences: diffs}
	}
	switch *catsName {
	case "encoders":
	case "trees":
		if *learner != "trees" {
			return errors.New("-categories trees needs -learner trees")
		}
		cfg.Categories = model.TreeCategories
	default:
		return fmt.Errorf("unknown -categories %q, want encoders or trees", *catsName)
	}
	switch *gapsName {
	case "median":
	case "trees":
		if *learner != "trees" {
			return errors.New("-gaps trees needs -learner trees")
		}
		cfg.Gaps = model.TreeGaps
	default:
		return fmt.Errorf("unknown -gaps %q, want median or trees", *gapsName)
	}
	if cfg.Learner, err = model.ParseLearner(*learner); err != nil {
		return err
	}
	switch cfg.Learner {
	case model.Linear:
	case model.Trees:
		cfg.Monotone = mono
		cfg.Trees = gbdt.Config{Trees: *trees, MaxDepth: *depth, LearningRate: *rate, Seed: *seed}
		if *rate == 0 {
			cfg.Trees.LearningRate = 0.05
		}
	default:
		cfg.HiddenActivation = nn.Tanh
		for _, h := range list(*hidden) {
			n, err := strconv.Atoi(h)
			if err != nil || n < 1 {
				return fmt.Errorf("invalid -hidden %q", *hidden)
			}
			cfg.Hidden = append(cfg.Hidden, n)
		}
		cfg.Fit = nn.FitConfig{Epochs: *epochs, LearningRate: *rate}
	}
	if cfg.Fit.Loss, err = parseLoss(*lossName); err != nil {
		return err
	}
	if *interval != 0 {
		if !(*interval > 0 && *interval < 1) {
			return errors.New("-interval must be in (0, 1)")
		}
		cfg.Intervals = []float64{(1 - *interval) / 2, (1 + *interval) / 2}
	}

	// hold out a test part: the latest rows of a series
	rng := rand.New(rand.NewPCG(*seed, *seed))
	order := rng.Perm(len(records))
	if cfg.Series != nil {
		if order, err = cfg.Series.Order(records); err != nil {
			return err
		}
	}
	cut := len(records) - int(*test*float64(len(records)))
	var trainSet, testSet []model.Record
	for i, j := range order {
		if i < cut {
			trainSet = append(trainSet, records[j])
		} else {
			testSet = append(testSet, records[j])
		}
	}
	_, _ = fmt.Fprintf(stderr, "training %v (%v) on %d rows, testing on %d\n", cfg.Task, cfg.Learner, len(trainSet), len(testSet))
	start := time.Now()
	m, hist, err := model.Train(context.Background(), trainSet, cfg)
	if err != nil {
		if errors.Is(err, model.ErrMissing) && !cfg.Impute && cfg.Series == nil {
			return fmt.Errorf("%w; -impute fills missing values with the median and adds an indicator, -gaps trees hands them to the trees", err)
		}
		return err
	}
	took := time.Since(start).Round(time.Millisecond)
	if err := persist.SaveModel(*out, m); err != nil {
		return err
	}
	cols := make([]string, len(m.Columns))
	for i, c := range m.Columns {
		if f := c.Format(); f != "" {
			cols[i] = fmt.Sprintf("%s (%v, %s)", c.Name, c.Kind, f)
		} else {
			cols[i] = fmt.Sprintf("%s (%v)", c.Name, c.Kind)
		}
	}
	_, _ = fmt.Fprintf(stdout, "trained in %v, saved %s\ninputs: %s\n", took, *out, strings.Join(cols, ", "))
	switch {
	case m.Trees != nil:
		_, _ = fmt.Fprintf(stdout, "trees: %d rounds\n", m.Trees.Rounds)
	case m.Logistic != nil && !m.Logistic.Converged:
		_, _ = fmt.Fprintf(stdout, "logistic regression: not converged after %d iterations\n", m.Logistic.Iterations)
	}
	var findings []nn.Finding
	if m.Network != nil {
		if findings, err = doctor(stdout, m, trainSet, hist); err != nil {
			return err
		}
	}
	page := htmlreport.Report{Title: filepath.Base(pos[0]), History: hist, Network: m.Network, Findings: findings, Diagnosed: m.Network != nil,
		Facts: []htmlreport.Fact{{Name: "model", Value: fmt.Sprintf("%v (%v), target %s", cfg.Learner, cfg.Task, m.Target)},
			{Name: "rows", Value: fmt.Sprintf("%d for training, %d for testing", len(trainSet), len(testSet))},
			{Name: "inputs", Value: strings.Join(cols, ", ")}, {Name: "trained in", Value: took.String()}}}
	if len(testSet) == 0 {
		return writeReport(*reportPath, page, m, nil, nil, stdout)
	}
	if m.Series != nil {
		// the test rows with the features of their past, the training rows
		// included
		all, err := m.Series.Features(append(slices.Clone(trainSet), testSet...))
		if err != nil {
			return err
		}
		testSet = all[len(trainSet):]
		_, _ = fmt.Fprintf(stdout, "series features: %s\n", strings.Join(m.Series.Names(), ", "))
	}
	e, err := m.Evaluate(testSet, 0)
	if err != nil {
		return err
	}
	_, _ = fmt.Fprintf(stdout, "\nquality on the %d test rows:\n", len(testSet))
	if err := report(stdout, e); err != nil {
		return err
	}
	return writeReport(*reportPath, page, m, e, testSet, stdout)
}

// writeReport writes the HTML report if path is set, with the evaluation
// and, for a regression, the predictions of the records.
func writeReport(path string, page htmlreport.Report, m *model.Model, e *evaluation.Evaluation, records []model.Record, stdout io.Writer) error {
	if path == "" {
		return nil
	}
	page.Evaluation = e
	if m.Task == nn.Regression {
		for _, r := range records[:min(len(records), 2000)] {
			actual, err := strconv.ParseFloat(strings.TrimSpace(r[m.Target]), 64)
			if err != nil {
				continue
			}
			if p, err := m.Predict(r); err == nil {
				page.Points = append(page.Points, htmlreport.Point{Actual: actual, Predicted: p.Value})
			}
		}
	}
	if err := writeAtomic(path, page.WriteHTML); err != nil {
		return err
	}
	_, err := fmt.Fprintf(stdout, "\nwrote the report %s\n", path)
	return err
}

// doctor prints the network and what the training doctor found.
func doctor(w io.Writer, m *model.Model, records []model.Record, h *nn.History) ([]nn.Finding, error) {
	_, _ = fmt.Fprintf(w, "\nnetwork:\n%s", m.Network.Summary())
	if h != nil && len(h.Epochs) > 0 {
		_, _ = fmt.Fprintf(w, "%d epochs, the best was epoch %d: %s\n", len(h.Epochs), h.BestEpoch+1, h.Stop)
	}
	findings, err := m.Diagnose(records, h)
	if err != nil {
		return nil, err
	}
	for _, f := range findings {
		_, _ = fmt.Fprintf(w, "doctor: %s\n", f)
	}
	return findings, nil
}

// parseLoss reads -loss: squared (nil, the default), absolute or
// huber=<delta>.
func parseLoss(s string) (nn.Loss, error) {
	name, arg, hasArg := strings.Cut(strings.TrimSpace(s), "=")
	switch {
	case name == "squared" && !hasArg:
		return nil, nil
	case name == "absolute" && !hasArg:
		return nn.AbsoluteError{}, nil
	case name == "huber":
		if !hasArg {
			return nn.Huber{Delta: 1}, nil
		}
		d, err := strconv.ParseFloat(arg, 64)
		if err != nil || !(d > 0) || math.IsInf(d, 0) {
			return nil, fmt.Errorf("invalid -loss %q: the delta must be a positive number", s)
		}
		return nn.Huber{Delta: d}, nil
	}
	return nil, fmt.Errorf("unknown -loss %q: squared, absolute or huber=<delta>", s)
}

// report prints the main metrics of an evaluation.
func report(w io.Writer, e *evaluation.Evaluation) error {
	if e.Task == nn.Regression {
		_, err := fmt.Fprintf(w, "  R² %.4f\n  RMSE %.4g\n  MAE %.4g\n", e.R2(), e.RMSE(), e.MAE())
		return err
	}
	if _, err := fmt.Fprintf(w, "  accuracy %.4f\n  balanced accuracy %.4f\n  macro F1 %.4f\n  macro AUC %.4f\n  log loss %.4f\n\n",
		e.CorrectRatio(), e.OverallBalancedAccuracy(), e.OverallFMeasure(), e.MacroAUC(), e.LogLoss()); err != nil {
		return err
	}
	return e.WriteConfusionMatrix(w)
}

func evaluate(args []string, stdout, stderr io.Writer) error {
	fs := flags("evaluate", "<model.json> <data.csv>", stderr)
	sep := fs.String("comma", ",", "field delimiter of the CSV file")
	history := historyFlag(fs)
	reportPath := fs.String("report", "", "write an HTML report of the quality to this file")
	pos, err := parse(fs, args, 2)
	if err != nil {
		return err
	}
	m, err := persist.LoadModel(pos[0])
	if err != nil {
		return err
	}
	records, err := load(pos[1], *sep)
	if err != nil {
		return err
	}
	if records, err = withPast(m, records, *history, *sep); err != nil {
		return err
	}
	e, err := m.Evaluate(records, 0)
	if err != nil {
		return pastHint(m, *history, err)
	}
	_, _ = fmt.Fprintf(stdout, "%d rows, target %q:\n", len(records), m.Target)
	if err := report(stdout, e); err != nil {
		return err
	}
	page := htmlreport.Report{Title: filepath.Base(pos[1]), Network: m.Network,
		Facts: []htmlreport.Fact{{Name: "model", Value: fmt.Sprintf("%s: %v (%v), target %s", filepath.Base(pos[0]), m.Learner(), m.Task, m.Target)}}}
	return writeReport(*reportPath, page, m, e, records, stdout)
}

func predict(args []string, stdout, stderr io.Writer) error {
	fs := flags("predict", "<model.json> <data.csv>", stderr)
	sep := fs.String("comma", ",", "field delimiter of the CSV file")
	history := historyFlag(fs)
	out := fs.String("out", "", "file to write to; empty writes to standard output")
	keep := fs.Bool("keep", true, "repeat the input columns in the output")
	pos, err := parse(fs, args, 2)
	if err != nil {
		return err
	}
	m, err := persist.LoadModel(pos[0])
	if err != nil {
		return err
	}
	records, err := load(pos[1], *sep)
	if err != nil {
		return err
	}
	if records, err = withPast(m, records, *history, *sep); err != nil {
		return err
	}
	w := stdout
	if *out != "" {
		f, err := os.Create(*out)
		if err != nil {
			return err
		}
		defer func() { _ = f.Close() }()
		w = f
	}
	cw := csv.NewWriter(w)
	var header []string
	if *keep {
		for _, c := range m.Columns {
			header = append(header, c.Name)
		}
	}
	labels := m.Labels()
	header = append(header, "prediction")
	if m.Intervals != nil {
		header = append(header, "low", "high")
	}
	for _, l := range labels {
		header = append(header, "p_"+l)
	}
	if err := cw.Write(header); err != nil {
		return err
	}
	row := make([]string, 0, len(header))
	for i, r := range records {
		p, err := m.Predict(r)
		if err != nil {
			return pastHint(m, *history, fmt.Errorf("row %d: %w", i+1, err))
		}
		row = row[:0]
		if *keep {
			for _, c := range m.Columns {
				row = append(row, r[c.Name])
			}
		}
		if m.Task == nn.Regression {
			row = append(row, strconv.FormatFloat(p.Value, 'g', 8, 64))
			if iv := p.Interval; iv != nil {
				row = append(row, strconv.FormatFloat(iv.Low, 'g', 8, 64), strconv.FormatFloat(iv.High, 'g', 8, 64))
			}
		} else {
			row = append(row, p.Label)
			for _, l := range labels {
				row = append(row, strconv.FormatFloat(p.Scores[l], 'g', 6, 64))
			}
		}
		if err := cw.Write(row); err != nil {
			return err
		}
	}
	cw.Flush()
	return cw.Error()
}

func export(args []string, stdout, stderr io.Writer) error {
	fs := flags("export", "<model.json>", stderr)
	out := fs.String("out", "model.onnx", "ONNX file to write")
	pos, err := parse(fs, args, 1)
	if err != nil {
		return err
	}
	m, err := persist.LoadModel(pos[0])
	if err != nil {
		return err
	}
	if err := onnx.SaveModel(*out, m); err != nil {
		return err
	}
	names := make([]string, len(m.Columns))
	for i, c := range m.Columns {
		names[i] = c.Name
	}
	outputs := "value [N, 1]"
	if m.Task == nn.Classification {
		outputs = fmt.Sprintf("probabilities [N, %d] for %v, label [N] (index)", len(m.Labels()), m.Labels())
	}
	_, err = fmt.Fprintf(stdout, "wrote %s\ninput: float32 [N, %d] with the columns %s\noutputs: %s\n", *out, len(names), strings.Join(names, ", "), outputs)
	return err
}

func importCmd(args []string, stdout, stderr io.Writer) error {
	fs := flags("import", "<model.onnx>", stderr)
	out := fs.String("out", "model.json", "model file to write")
	background := fs.String("background", "", "CSV file of records like the training data, which explain compares with (feature means, tree covers)")
	sep := fs.String("comma", ",", "field delimiter of the background file")
	pos, err := parse(fs, args, 1)
	if err != nil {
		return err
	}
	m, err := onnx.LoadModel(pos[0])
	if err != nil {
		return err
	}
	if *background != "" {
		records, err := load(*background, *sep)
		if err != nil {
			return err
		}
		if err := m.SetBackground(records); err != nil {
			return err
		}
	}
	if err := persist.SaveModel(*out, m); err != nil {
		return err
	}
	names := make([]string, len(m.Columns))
	for i, c := range m.Columns {
		names[i] = c.Name
	}
	kind := "regression of " + m.Target
	if m.Task == nn.Classification {
		kind = fmt.Sprintf("classification of %s into %s", m.Target, strings.Join(m.Labels(), ", "))
	}
	var extras []string
	if m.Scaler != nil {
		extras = append(extras, "input scaling")
	}
	if m.TargetScaler != nil {
		extras = append(extras, "target scaling")
	}
	if m.Calibration != nil {
		extras = append(extras, m.Calibration.Method.String()+" calibration")
	}
	if m.Threshold != nil {
		extras = append(extras, fmt.Sprintf("threshold %.4g for %s", m.Threshold.Value, m.Threshold.Positive))
	}
	learner := m.Learner().String()
	switch {
	case m.Network != nil:
		sizes := []string{strconv.Itoa(m.Network.InputSize())}
		for _, l := range m.Network.Layers {
			sizes = append(sizes, strconv.Itoa(l.Outputs))
		}
		learner += " " + strings.Join(sizes, "-")
	case m.Trees != nil:
		learner = fmt.Sprintf("%d trees", len(m.Trees.Trees))
	case m.Forest != nil:
		learner = fmt.Sprintf("forest of %d trees, %d leaves", len(m.Forest.Members), m.Forest.Leaves())
	}
	if len(extras) > 0 {
		learner += " with " + strings.Join(extras, ", ")
	}
	_, err = fmt.Fprintf(stdout, "read %s: %s (%s)\ncolumns: %s\n", pos[0], kind, learner, strings.Join(names, ", "))
	if err != nil {
		return err
	}
	if *background != "" {
		_, err = fmt.Fprintf(stdout, "explanations compare with the records of %s\n", *background)
	} else {
		_, err = fmt.Fprintln(stdout, "explain needs -background: the file holds no feature means or tree covers")
	}
	if err != nil {
		return err
	}
	_, err = fmt.Fprintf(stdout, "saved %s\n", *out)
	return err
}

// historyFlag adds the -history flag of commands that predict.
func historyFlag(fs *flag.FlagSet) *string {
	return fs.String("history", "", "time series model: CSV file with earlier rows whose values the lags and windows of the first rows use; without it the rows of the data are each other's past")
}

// withPast adds the features of their past to the records of a series
// model: from the records before them in time, and from the rows of the
// history file. Other models get the records as they are.
func withPast(m *model.Model, records []model.Record, history, sep string) ([]model.Record, error) {
	if m.Series == nil {
		if history != "" {
			return nil, errors.New("-history needs a time series model")
		}
		return records, nil
	}
	var past []model.Record
	if history != "" {
		var err error
		if past, err = load(history, sep); err != nil {
			return nil, err
		}
	}
	all, err := m.Series.Features(append(past, records...))
	if err != nil {
		return nil, err
	}
	return all[len(past):], nil
}

// pastHint explains a missing value of a series model without -history.
func pastHint(m *model.Model, history string, err error) error {
	if m.Series != nil && history == "" && errors.Is(err, model.ErrMissing) {
		return fmt.Errorf("%w; the first rows have too short a past for the series features: give earlier rows with -history", err)
	}
	return err
}
