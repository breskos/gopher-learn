package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"text/tabwriter"
	"time"

	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/nn"
	htmlreport "github.com/breskos/gopher-learn/report"
)

// strategy is one way to keep a model up to date on a stream.
type strategy struct {
	name string
	// predict returns the prediction for row i before it is learned.
	predict func(i int, r model.Record) (model.Prediction, error)
	hits    []float64 // per row after the warm-up: 1/0 or the absolute error
}

// streamCmd replays a stream in order and compares how models that learn
// differently keep up with it (test then train).
func streamCmd(args []string, stdout, stderr io.Writer) error {
	fs := flags("stream", "<data.csv>", stderr)
	target := fs.String("target", "", "column to predict (required)")
	task := fs.String("task", "auto", "classification, regression or auto")
	ignore := fs.String("ignore", "", "comma-separated columns that are not inputs, e.g. a time")
	concept := fs.String("concept", "concept", "column that names the concept that generated a row: its changes are marked as the true drifts and it is no input; - for none")
	warmup := fs.Int("warmup", 1000, "first rows every model trains on before the replay")
	window := fs.Int("window", 1000, "rows per point of the curve")
	retrain := fs.Int("retrain", 1000, "strategy retrain: train anew every this many rows on the last this many rows")
	reportPath := fs.String("report", "", "write an HTML report with the curves to this file")
	sep := fs.String("comma", ",", "field delimiter of the CSV file")
	seed := fs.Uint64("seed", 1, "random seed")
	pos, err := parse(fs, args, 1)
	if err != nil {
		return err
	}
	if *target == "" {
		return errors.New("-target is required")
	}
	if *warmup < 10 || *window < 10 || *retrain < 10 {
		return errors.New("-warmup, -window and -retrain need at least 10 rows")
	}
	records, err := load(pos[0], *sep)
	if err != nil {
		return err
	}
	if len(records) < *warmup+*window {
		return fmt.Errorf("%d rows: the stream needs at least -warmup + -window = %d", len(records), *warmup+*window)
	}
	cfg := model.Config{Target: *target, Ignore: list(*ignore), Impute: true, Learner: model.Trees}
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
	var drifts []int
	if _, ok := records[0][*concept]; ok && *concept != "-" {
		cfg.Ignore = append(cfg.Ignore, *concept)
		for i := 1; i < len(records); i++ {
			if records[i][*concept] != records[i-1][*concept] {
				drifts = append(drifts, i)
			}
		}
	}
	train := func(rs []model.Record, learner model.Learner) (*model.Model, error) {
		c := cfg
		c.Learner = learner
		c.Rand = rand.New(rand.NewPCG(*seed, *seed^0x5eed))
		m, _, err := model.Train(context.Background(), rs, c)
		return m, err
	}
	start := time.Now()
	static, err := train(records[:*warmup], model.Trees)
	if err != nil {
		return err
	}
	current := static
	forest, err := train(records[:*warmup], model.Forest)
	if err != nil {
		return err
	}
	var replaced []int
	strategies := []*strategy{
		{name: "static", predict: func(_ int, r model.Record) (model.Prediction, error) { return static.Predict(r) }},
		{name: "retrain", predict: func(i int, r model.Record) (model.Prediction, error) {
			if i > *warmup && (i-*warmup)%*retrain == 0 {
				m, err := train(records[i-*retrain:i], model.Trees)
				if err != nil {
					return model.Prediction{}, fmt.Errorf("retrain at row %d: %w", i, err)
				}
				current = m
			}
			return current.Predict(r)
		}},
		{name: "forest", predict: func(i int, r model.Record) (model.Prediction, error) {
			p, err := forest.Learn(r)
			if p.Replaced > 0 {
				replaced = append(replaced, i)
			}
			return p, err
		}},
	}
	regression := cfg.Task == nn.Regression
	for i := *warmup; i < len(records); i++ {
		r := records[i]
		actual := strings.TrimSpace(r[*target])
		for _, s := range strategies {
			p, err := s.predict(i, r)
			if err != nil {
				// a class the warm-up did not see, a broken value: count as wrong
				if errors.Is(err, model.ErrInvalid) || errors.Is(err, model.ErrMissing) {
					s.hits = append(s.hits, miss(regression))
					continue
				}
				return fmt.Errorf("row %d, %s: %w", i+1, s.name, err)
			}
			s.hits = append(s.hits, hit(p, actual, regression))
		}
	}
	took := time.Since(start).Round(time.Millisecond)

	metric := "accuracy"
	if regression {
		metric = "MAE"
	}
	n := len(records) - *warmup
	_, _ = fmt.Fprintf(stdout, "%s: %d rows, %v of %s; every model trains on the first %d rows, then predicts every row before it learns it\n",
		filepath.Base(pos[0]), len(records), cfg.Task, *target, *warmup)
	_, _ = fmt.Fprintf(stdout, "  static   never learns again\n  retrain  trains trees anew every %d rows on the last %d\n  forest   an adaptive random forest that learns every row and replaces trees on drift\n", *retrain, *retrain)
	// a gradual drift switches back and forth between the concepts: changes
	// closer than a window are one transition, marked at its start
	shifts := transitions(drifts, *window)
	if len(shifts) > 0 {
		at := describeShifts(shifts)
		word := "rows"
		if len(shifts) == 1 && !strings.Contains(at, " to ") {
			word = "row"
		}
		_, _ = fmt.Fprintf(stdout, "the concept changes at %s %s\n", word, at)
	}
	// the curve: one point per window of rows
	var xs []float64
	curves := make([][]float64, len(strategies))
	for lo := 0; lo+*window <= n; lo += *window {
		xs = append(xs, float64(*warmup+lo+*window))
		for k, s := range strategies {
			curves[k] = append(curves[k], mean(s.hits[lo:lo+*window]))
		}
	}
	step := max(1, len(xs)/20)
	_, _ = fmt.Fprintf(stdout, "\n%s per %d rows:\n", metric, *window)
	tw := tabwriter.NewWriter(stdout, 0, 4, 2, ' ', tabwriter.AlignRight)
	_, _ = fmt.Fprint(tw, "up to row\t")
	for _, s := range strategies {
		_, _ = fmt.Fprintf(tw, "%s\t", s.name)
	}
	_, _ = fmt.Fprintln(tw)
	for j := 0; j < len(xs); j += step {
		_, _ = fmt.Fprintf(tw, "%d\t", int(xs[j]))
		for k := range strategies {
			_, _ = fmt.Fprintf(tw, "%.4g\t", curves[k][j])
		}
		if d := between(starts(shifts), int(xs[j])-*window*step, int(xs[j])); d >= 0 {
			_, _ = fmt.Fprintf(tw, "  ← the concept changes at row %d", d+1)
		}
		_, _ = fmt.Fprintln(tw)
	}
	if err := tw.Flush(); err != nil {
		return err
	}
	_, _ = fmt.Fprintf(stdout, "\n%s over the %d rows after the warm-up:", metric, n)
	for _, s := range strategies {
		_, _ = fmt.Fprintf(stdout, " %s %.4f", s.name, mean(s.hits))
	}
	_, _ = fmt.Fprintf(stdout, " (%v)\n", took)
	_, _ = fmt.Fprintf(stdout, "forest: trees replaced at %d rows\n", len(replaced))
	for _, line := range delays(starts(shifts), replaced, *warmup, len(records)) {
		_, _ = fmt.Fprintln(stdout, "  "+line)
	}
	if *reportPath == "" {
		return nil
	}
	chart := htmlreport.Chart{Title: capital(metric) + " over the stream", XLabel: "row", X: xs, MarkLabel: "concept changes",
		Text: fmt.Sprintf("Every point is the %s of the %d rows before it, each predicted before the model learned it.", metric, *window)}
	for _, d := range starts(shifts) {
		chart.Marks = append(chart.Marks, float64(d))
	}
	for k, s := range strategies {
		chart.Series = append(chart.Series, htmlreport.Series{Name: s.name, Values: curves[k]})
	}
	facts := []htmlreport.Fact{{Name: "stream", Value: fmt.Sprintf("%d rows, %v of %s", len(records), cfg.Task, *target)},
		{Name: "warm-up", Value: fmt.Sprintf("the first %d rows", *warmup)}}
	for _, s := range strategies {
		facts = append(facts, htmlreport.Fact{Name: s.name, Value: fmt.Sprintf("%s %.4f", metric, mean(s.hits))})
	}
	page := htmlreport.Report{Title: filepath.Base(pos[0]), Facts: facts, Charts: []htmlreport.Chart{chart}}
	if err := writeAtomic(*reportPath, page.WriteHTML); err != nil {
		return err
	}
	_, err = fmt.Fprintf(stdout, "wrote the report %s\n", *reportPath)
	return err
}

// transitions groups the rows where the concept changes: changes less
// than gap rows apart are one transition from its first to its last row.
func transitions(drifts []int, gap int) [][2]int {
	var out [][2]int
	for _, d := range drifts {
		if k := len(out) - 1; k >= 0 && d-out[k][1] < gap {
			out[k][1] = d
			continue
		}
		out = append(out, [2]int{d, d})
	}
	return out
}

// starts returns the first rows of transitions.
func starts(shifts [][2]int) []int {
	out := make([]int, len(shifts))
	for i, s := range shifts {
		out[i] = s[0]
	}
	return out
}

// describeShifts lists transitions by row number (counted from 1), a
// gradual one as a range, at most 8.
func describeShifts(shifts [][2]int) string {
	var s []string
	for _, sh := range shifts[:min(len(shifts), 8)] {
		if sh[1] > sh[0] {
			s = append(s, fmt.Sprintf("%d to %d", sh[0]+1, sh[1]+1))
		} else {
			s = append(s, strconv.Itoa(sh[0]+1))
		}
	}
	if len(shifts) > 8 {
		s = append(s, fmt.Sprintf("and %d more", len(shifts)-8))
	}
	return strings.Join(s, ", ")
}

// delays describes for every change after the warm-up when the forest
// first replaced a tree: a replacement after the next change belongs to
// that one. drifts and replaced are sorted row indices of n rows.
func delays(drifts, replaced []int, warmup, n int) []string {
	var out []string
	for j, d := range drifts {
		if d < warmup {
			continue
		}
		next, until := n, "the end of the stream"
		if j+1 < len(drifts) {
			next, until = drifts[j+1], "the next change"
		}
		if k, _ := slices.BinarySearch(replaced, d); k < len(replaced) && replaced[k] < next {
			out = append(out, fmt.Sprintf("the change at row %d: first replaced at row %d, %d rows later", d+1, replaced[k]+1, replaced[k]-d))
		} else {
			out = append(out, fmt.Sprintf("the change at row %d: no tree replaced before %s", d+1, until))
		}
	}
	return out
}

func capital(s string) string { return strings.ToUpper(s[:1]) + s[1:] }

func hit(p model.Prediction, actual string, regression bool) float64 {
	if !regression {
		if p.Label == actual {
			return 1
		}
		return 0
	}
	v, err := strconv.ParseFloat(actual, 64)
	if err != nil {
		return math.NaN()
	}
	return math.Abs(v - p.Value)
}

func miss(regression bool) float64 {
	if regression {
		return math.NaN()
	}
	return 0
}

// mean averages the values that are not NaN.
func mean(v []float64) float64 {
	sum, n := 0.0, 0
	for _, x := range v {
		if !math.IsNaN(x) {
			sum += x
			n++
		}
	}
	if n == 0 {
		return math.NaN()
	}
	return sum / float64(n)
}

// between returns the first drift in [lo, hi), or -1.
func between(drifts []int, lo, hi int) int {
	for _, d := range drifts {
		if d >= lo && d < hi {
			return d
		}
	}
	return -1
}
