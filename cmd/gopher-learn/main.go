package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"runtime/debug"
	"strings"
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

// levelsFlag adds the -levels flag to fs.
func levelsFlag(fs *flag.FlagSet) levels {
	l := levels{}
	fs.Var(l, "levels", "order of the levels of a column, lowest first, e.g. tier=bronze,silver,gold; repeat for more columns")
	return l
}
