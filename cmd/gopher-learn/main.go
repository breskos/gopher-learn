package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"runtime/debug"
	"strconv"
	"strings"
	"time"

	"github.com/breskos/gopher-learn/model"
)

const usage = `gopher-learn trains, evaluates, exports, imports and serves models from CSV files.

Usage:
  gopher-learn train <data.csv> -target <column> [flags]   train a model and save it as JSON
  gopher-learn auto <data.csv> -target <column> [flags]    choose the best model for a goal and save it
  gopher-learn evaluate <model.json> <data.csv>           measure a model on labeled data
  gopher-learn predict <model.json> <data.csv>            write predictions as CSV
  gopher-learn explain <model.json> <record.json>         show what every column contributed to a prediction
  gopher-learn export <model.json> -out <model.onnx>      export a model to ONNX
  gopher-learn import <model.onnx> -out <model.json>      read an ONNX model from PyTorch, scikit-learn, ...
  gopher-learn serve <model.json> [-addr :8080] [-learn]  serve a model over HTTP
  gopher-learn stream <data.csv> -target <column> [flags]  replay a stream and compare how models keep up with drift
  gopher-learn datasets [folder]                          list the synthetic data sets
  gopher-learn try <data set> [flags]                     generate a data set and let auto choose a model
  gopher-learn version                                    print the version

Run "gopher-learn <command> -h" for the flags of a command.
`

func main() {
	if err := run(os.Args[1:], os.Stdout, os.Stderr); err != nil {
		if !errors.Is(err, flag.ErrHelp) {
			fmt.Fprintln(os.Stderr, "gopher-learn:", err)
		}
		os.Exit(2)
	}
}

// run executes a command; it is separate from main for the tests.
func run(args []string, stdout, stderr io.Writer) error {
	if len(args) == 0 {
		_, _ = fmt.Fprint(stderr, usage)
		return flag.ErrHelp
	}
	cmd, rest := args[0], args[1:]
	switch cmd {
	case "train":
		return train(rest, stdout, stderr)
	case "auto":
		return autoCmd(rest, stdout, stderr)
	case "evaluate":
		return evaluate(rest, stdout, stderr)
	case "predict":
		return predict(rest, stdout, stderr)
	case "export":
		return export(rest, stdout, stderr)
	case "import":
		return importCmd(rest, stdout, stderr)
	case "explain":
		return explainCmd(rest, stdout, stderr)
	case "serve":
		return serve(rest, stdout, stderr)
	case "stream":
		return streamCmd(rest, stdout, stderr)
	case "datasets":
		return datasetsCmd(rest, stdout, stderr)
	case "try":
		return tryCmd(rest, stdout, stderr)
	case "version":
		_, err := fmt.Fprintln(stdout, "gopher-learn", version())
		return err
	case "help", "-h", "--help":
		_, _ = fmt.Fprint(stdout, usage)
		return nil
	}
	_, _ = fmt.Fprint(stderr, usage)
	return fmt.Errorf("unknown command %q", cmd)
}

func version() string {
	if info, ok := debug.ReadBuildInfo(); ok && info.Main.Version != "" {
		return info.Main.Version
	}
	return "(devel)"
}

// flags returns a flag set for a command that prints its usage to stderr.
func flags(name, args string, stderr io.Writer) *flag.FlagSet {
	fs := flag.NewFlagSet(name, flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.Usage = func() {
		_, _ = fmt.Fprintf(stderr, "Usage: gopher-learn %s %s [flags]\n\nFlags:\n", name, args)
		fs.PrintDefaults()
	}
	return fs
}

// parse parses flags that may come before or after the positional
// arguments and returns the positional ones.
func parse(fs *flag.FlagSet, args []string, positional int) ([]string, error) {
	var pos []string
	for {
		if err := fs.Parse(args); err != nil {
			return nil, err
		}
		args = fs.Args()
		if len(args) == 0 {
			break
		}
		pos = append(pos, args[0])
		args = args[1:]
	}
	if len(pos) != positional {
		fs.Usage()
		return nil, fmt.Errorf("%s needs %d arguments, got %d", fs.Name(), positional, len(pos))
	}
	return pos, nil
}

// list splits a comma-separated flag value.
func list(s string) []string {
	var out []string
	for _, p := range strings.Split(s, ",") {
		if p = strings.TrimSpace(p); p != "" {
			out = append(out, p)
		}
	}
	return out
}

// levels collects -levels flags of the form column=low,medium,high, one per
// column, into the order of the levels of every column.
type levels map[string][]string

func (l levels) String() string { return "" }

func (l levels) Set(s string) error {
	name, vals, ok := strings.Cut(s, "=")
	name = strings.TrimSpace(name)
	if !ok || name == "" || len(list(vals)) < 2 {
		return fmt.Errorf("want column=level1,level2,… with at least two levels, got %q", s)
	}
	if _, dup := l[name]; dup {
		return fmt.Errorf("levels of %q given twice", name)
	}
	l[name] = list(vals)
	return nil
}

// monotone collects -monotone flags of the form income=+1,debt=-1: the
// direction of every constrained column.
type monotone map[string]int

func (m monotone) String() string { return "" }

func (m monotone) Set(s string) error {
	for _, part := range list(s) {
		name, dir, ok := strings.Cut(part, "=")
		name = strings.TrimSpace(name)
		var d int
		switch strings.TrimSpace(dir) {
		case "+1", "1", "+", "up":
			d = 1
		case "-1", "-", "down":
			d = -1
		}
		if !ok || name == "" || d == 0 {
			return fmt.Errorf("want column=+1 or column=-1, got %q", part)
		}
		if _, dup := m[name]; dup {
			return fmt.Errorf("the direction of %q given twice", name)
		}
		m[name] = d
	}
	return nil
}

// steps collects -lags and -diffs flags of the form demand=1,24,168, one
// per column.
type steps map[string][]int

func (st steps) String() string { return "" }

func (st steps) Set(s string) error {
	name, vals, ok := strings.Cut(s, "=")
	name = strings.TrimSpace(name)
	if !ok || name == "" || len(list(vals)) == 0 {
		return fmt.Errorf("want column=1,24,…, got %q", s)
	}
	if _, dup := st[name]; dup {
		return fmt.Errorf("the steps of %q given twice", name)
	}
	for _, v := range list(vals) {
		k, err := strconv.Atoi(v)
		if err != nil || k < 1 {
			return fmt.Errorf("want whole steps of at least 1, got %q in %q", v, s)
		}
		st[name] = append(st[name], k)
	}
	return nil
}

// windows collects -windows flags of the form demand=mean:24,max:7d,std:48t:
// a statistic (mean, min, max, std) over the last n values, a period of a
// date (7d, 24h, 30m) or a period of a numeric time (48t), one flag per
// column.
type windows map[string][]model.Window

func (w windows) String() string { return "" }

func (w windows) Set(s string) error {
	name, vals, ok := strings.Cut(s, "=")
	name = strings.TrimSpace(name)
	if !ok || name == "" || len(list(vals)) == 0 {
		return fmt.Errorf("want column=mean:24,max:7d,…, got %q", s)
	}
	if _, dup := w[name]; dup {
		return fmt.Errorf("the windows of %q given twice", name)
	}
	for _, v := range list(vals) {
		win, err := parseWindow(v)
		if err != nil {
			return err
		}
		w[name] = append(w[name], win)
	}
	return nil
}

// parseWindow reads stat:size, stat:span or stat:distance (see windows).
func parseWindow(v string) (model.Window, error) {
	stat, length, ok := strings.Cut(v, ":")
	var st model.Stat
	if !ok || st.UnmarshalText([]byte(strings.TrimSpace(stat))) != nil {
		return model.Window{}, fmt.Errorf("want statistic:length with mean, min, max or std, e.g. mean:24, got %q", v)
	}
	w := model.Window{Stats: []model.Stat{st}}
	length = strings.TrimSpace(length)
	if n, err := strconv.Atoi(length); err == nil && n >= 1 {
		w.Size = n
		return w, nil
	}
	if d, ok := strings.CutSuffix(length, "t"); ok {
		if x, err := strconv.ParseFloat(d, 64); err == nil && x > 0 && !math.IsInf(x, 0) {
			w.Distance = x
			return w, nil
		}
	}
	if d, ok := strings.CutSuffix(length, "d"); ok {
		if n, err := strconv.Atoi(d); err == nil && n >= 1 {
			w.Span = time.Duration(n) * 24 * time.Hour
			return w, nil
		}
	}
	if d, err := time.ParseDuration(length); err == nil && d > 0 {
		w.Span = d
		return w, nil
	}
	return model.Window{}, fmt.Errorf("want a length of values (24), of a date (7d, 24h) or of a numeric time (48t), got %q", v)
}

// levelsFlag adds the -levels flag to fs.
func levelsFlag(fs *flag.FlagSet) levels {
	l := levels{}
	fs.Var(l, "levels", "order of the levels of a column, lowest first, e.g. tier=bronze,silver,gold; repeat for more columns")
	return l
}
