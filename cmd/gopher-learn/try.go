package main

import (
	"bufio"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"text/tabwriter"

	"github.com/breskos/gopher-learn/internal/synth"
	"github.com/breskos/gopher-learn/nn"
)

// tryRows is the most rows try generates by default, so a first try takes
// seconds.
const tryRows = 5000

// datasetsCmd lists the synthetic data sets that try generates.
func datasetsCmd(args []string, stdout, stderr io.Writer) error {
	fs := flags("datasets", "[folder]", stderr)
	var pos []string
	for len(args) > 0 {
		if err := fs.Parse(args); err != nil {
			return err
		}
		if args = fs.Args(); len(args) > 0 {
			pos, args = append(pos, args[0]), args[1:]
		}
	}
	if len(pos) > 1 {
		fs.Usage()
		return fmt.Errorf("datasets takes at most one folder, got %d arguments", len(pos))
	}
	folder := ""
	if len(pos) == 1 {
		folder = strings.Trim(pos[0], "/")
	}
	tw := tabwriter.NewWriter(stdout, 0, 4, 2, ' ', 0)
	n, last := 0, ""
	for _, d := range synth.All() {
		if !tryable(d) || folder != "" && d.Folder() != folder {
			continue
		}
		if d.Folder() != last {
			if last != "" {
				_, _ = fmt.Fprintln(tw)
			}
			last = d.Folder()
			_, _ = fmt.Fprintf(tw, "%s\ttask\trows\ttarget\treference\n", last+"/")
		}
		n++
		_, _ = fmt.Fprintf(tw, "  %s\t%s\t%d\t%s\t%s\t%s\n", strings.TrimSuffix(strings.TrimPrefix(d.Path, last+"/"), ".csv"), task(d.Task), d.Rows, d.Target, reference(d), sentence(d.Description))
	}
	if err := tw.Flush(); err != nil {
		return err
	}
	if n == 0 {
		return fmt.Errorf("no data sets in folder %q", folder)
	}
	_, err := fmt.Fprintln(stdout, "\nThe reference is what gopher-learn try reports with its defaults: the model auto chooses\nand its cross-validated score. Try one with: gopher-learn try <name>, e.g. gopher-learn try orders")
	return err
}

// reference describes the reference result of a data set.
func reference(d synth.Dataset) string {
	r, ok := d.Reference()
	if !ok {
		return ""
	}
	return fmt.Sprintf("%s %.4g (%s)", r.Metric, r.Score, r.Model)
}

// tryCmd generates a synthetic data set and runs auto on it.
func tryCmd(args []string, stdout, stderr io.Writer) error {
	// try has three flags of its own; all others go to auto.
	rows, seed, save := 0, uint64(1), ""
	var rest, pos []string
	for i := 0; i < len(args); i++ {
		a := args[i]
		name, value, has := strings.Cut(strings.TrimLeft(a, "-"), "=")
		if !strings.HasPrefix(a, "-") {
			pos = append(pos, a)
			continue
		}
		if name == "h" || name == "help" {
			_, _ = fmt.Fprint(stderr, tryUsage)
			return flag.ErrHelp
		}
		if name != "rows" && name != "seed" && name != "save" {
			rest = append(rest, a)
			if !has && i+1 < len(args) { // every flag of auto takes a value
				i++
				rest = append(rest, args[i])
			}
			continue
		}
		if !has {
			if i+1 == len(args) {
				return fmt.Errorf("flag -%s needs a value", name)
			}
			i++
			value = args[i]
		}
		var err error
		switch name {
		case "rows":
			rows, err = strconv.Atoi(value)
			if err == nil && rows <= 0 {
				err = errors.New("must be positive")
			}
		case "seed":
			seed, err = strconv.ParseUint(value, 10, 64)
		case "save":
			save = value
		}
		if err != nil {
			return fmt.Errorf("flag -%s: %v", name, err)
		}
	}
	if len(pos) != 1 {
		_, _ = fmt.Fprint(stderr, tryUsage)
		return fmt.Errorf("try needs 1 data set, got %d arguments", len(pos))
	}
	d, err := findDataset(pos[0])
	if err != nil {
		return err
	}
	if rows == 0 {
		rows = min(d.Rows, tryRows)
	}
	path := save
	if path == "" {
		dir, err := os.MkdirTemp("", "gopher-learn-try")
		if err != nil {
			return err
		}
		defer func() { _ = os.RemoveAll(dir) }()
		path = filepath.Join(dir, filepath.Base(d.Path))
	}
	if err := writeDataset(d, path, rows, seed); err != nil {
		return err
	}
	_, _ = fmt.Fprintf(stdout, "%s: %d rows, seed %d", d.Path, rows, seed)
	if save != "" {
		_, _ = fmt.Fprintf(stdout, ", saved as %s", save)
	}
	_, _ = fmt.Fprintf(stdout, "\n%s\n\n", wrap(d.Description, 80))
	autoArgs := []string{path, "-target", d.Target}
	if len(d.Ignore) > 0 && !hasFlag(rest, "ignore") {
		autoArgs = append(autoArgs, "-ignore", strings.Join(d.Ignore, ","))
	}
	if d.Comma != 0 && !hasFlag(rest, "comma") {
		autoArgs = append(autoArgs, "-comma", string(d.Comma))
	}
	if !hasFlag(rest, "out") {
		autoArgs = append(autoArgs, "-out", "model.json")
	}
	if !hasFlag(rest, "task") {
		autoArgs = append(autoArgs, "-task", task(d.Task))
	}
	if err := autoCmd(append(autoArgs, rest...), stdout, stderr); err != nil {
		return err
	}
	if ref := reference(d); ref != "" {
		_, _ = fmt.Fprintf(stdout, "\nreference with the defaults (%d rows, seed 1, goal balanced): %s\n", min(d.Rows, tryRows), ref)
	}
	return nil
}

const tryUsage = `Usage: gopher-learn try <data set> [flags]

Generates a synthetic data set (see gopher-learn datasets) and lets auto
choose a model for it. Every flag of auto works too, e.g. -goal accuracy.

Flags:
  -rows int
    	rows to generate (default the rows of the data set, at most 5000)
  -save string
    	keep the generated data in this CSV file
  -seed uint
    	random seed; the same seed generates the same rows (default 1)
`

// findDataset finds a data set by path, name or a unique part of its path.
func findDataset(name string) (synth.Dataset, error) {
	var found []synth.Dataset
	key := strings.TrimSuffix(strings.Trim(name, "/"), ".csv")
	for _, d := range synth.All() {
		if !tryable(d) {
			continue
		}
		p := strings.TrimSuffix(d.Path, ".csv")
		if p == key || strings.TrimPrefix(p, d.Folder()+"/") == key {
			return d, nil
		}
		if strings.Contains(p, key) {
			found = append(found, d)
		}
	}
	switch len(found) {
	case 0:
		return synth.Dataset{}, fmt.Errorf("no data set %q; gopher-learn datasets lists them", name)
	case 1:
		return found[0], nil
	}
	paths := make([]string, len(found))
	for i, d := range found {
		paths[i] = strings.TrimSuffix(d.Path, ".csv")
	}
	return synth.Dataset{}, fmt.Errorf("%q matches %s; name one", name, strings.Join(paths, ", "))
}

// tryable reports whether try can run auto on a data set: a CSV file with
// a target.
func tryable(d synth.Dataset) bool { return d.Format == synth.CSV && d.Target != "" }

func writeDataset(d synth.Dataset, path string, rows int, seed uint64) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	w := bufio.NewWriter(f)
	err = d.Write(w, rows, seed)
	if err == nil {
		err = w.Flush()
	}
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	return err
}

func task(t nn.Task) string {
	if t == nn.Regression {
		return "regression"
	}
	return "classification"
}

// sentence returns the first sentence of a description, at most 64
// characters long.
func sentence(s string) string {
	const most = 64
	for i := 0; i+2 < len(s); i++ {
		if s[i] == '.' && s[i+1] == ' ' && 'A' <= s[i+2] && s[i+2] <= 'Z' && !strings.HasSuffix(s[:i], "e.g") && !strings.HasSuffix(s[:i], "i.e") {
			s = s[:i+1]
			break
		}
	}
	if r := []rune(s); len(r) > most {
		cut := strings.LastIndex(string(r[:most-1]), " ")
		s = strings.TrimRight(string(r[:most-1])[:max(cut, 0)], ",;:(") + " …"
	}
	return s
}

// wrap breaks s into lines of at most width bytes at spaces.
func wrap(s string, width int) string {
	var b strings.Builder
	n := 0
	for _, w := range strings.Fields(s) {
		if n > 0 && n+1+len(w) > width {
			b.WriteByte('\n')
			n = 0
		} else if n > 0 {
			b.WriteByte(' ')
			n++
		}
		b.WriteString(w)
		n += len(w)
	}
	return b.String()
}

// hasFlag reports whether args set the flag name.
func hasFlag(args []string, name string) bool {
	for _, a := range args {
		n, _, _ := strings.Cut(strings.TrimLeft(a, "-"), "=")
		if strings.HasPrefix(a, "-") && n == name {
			return true
		}
	}
	return false
}
