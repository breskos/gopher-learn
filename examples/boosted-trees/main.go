// Command boosted-trees trains gradient-boosted trees on the synthetic data
// sets of gopher-learn-data and compares them with the linear baselines.
//
//	go run .                                    # data generated in memory
//	go run . -data path/to/gopher-learn-data/synthetic
package main

import (
	"bytes"
	"flag"
	"fmt"
	"log"
	"math/rand/v2"
	"os"
	"path/filepath"
	"time"

	"github.com/breskos/gopher-learn/evaluation"
	"github.com/breskos/gopher-learn/gbdt"
	"github.com/breskos/gopher-learn/internal/synth"
	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/linear"
	"github.com/breskos/gopher-learn/nn"
)

func main() {
	dir := flag.String("data", "", "folder of the synthetic data (gopher-learn-data/synthetic); empty generates it in memory")
	flag.Parse()
	for _, c := range []struct {
		path string
		rows int
		cfg  gbdt.Config
	}{
		{"classification/spirals.csv", 4000, gbdt.Config{Trees: 300}},
		{"classification/imbalanced.csv", 6000, gbdt.Config{}},
		{"regression/friedman1.csv", 6000, gbdt.Config{Trees: 1000, MaxDepth: 4, LearningRate: 0.05}},
		{"regression/unscaled.csv", 6000, gbdt.Config{}},
	} {
		set, err := load(*dir, c.path, c.rows)
		if err != nil {
			log.Fatal(err)
		}
		if err := run(c.path, set, c.cfg); err != nil {
			log.Fatal(err)
		}
	}
}

// load reads a data set from the data folder or generates it.
func load(dir, path string, rows int) (*learn.Set, error) {
	d, err := synth.ByPath(path)
	if err != nil {
		return nil, err
	}
	set := learn.NewSet(d.Task)
	opts := []learn.CSVOption{learn.WithTarget(d.Target), learn.WithIgnore(d.Ignore...)}
	if dir != "" {
		return set, set.LoadCSV(filepath.Join(dir, path), opts...)
	}
	var buf bytes.Buffer
	if err := d.Write(&buf, rows, 1); err != nil {
		return nil, err
	}
	return set, set.ReadCSV(&buf, opts...)
}

func run(name string, set *learn.Set, cfg gbdt.Config) error {
	rng := rand.New(rand.NewPCG(1, 1))
	train, test, err := set.StratifiedSplit(0.7, rng)
	if err != nil {
		return err
	}
	// a part of the training data stops the boosting early
	fit, val, err := train.StratifiedSplit(0.85, rng)
	if err != nil {
		return err
	}
	cfg.Validation, cfg.Seed = val, 1
	start := time.Now()
	m, err := gbdt.Fit(fit, cfg)
	if err != nil {
		return err
	}
	took := time.Since(start)
	e, err := m.Evaluate(test, 0.05)
	if err != nil {
		return err
	}

	metric := evaluation.Accuracy
	var base *evaluation.Evaluation
	if set.Task == nn.Regression {
		metric = evaluation.R2
		r, err := linear.FitRegression(train, linear.RegressionConfig{})
		if err != nil {
			return err
		}
		base, err = r.Evaluate(test, 0.05)
		if err != nil {
			return err
		}
	} else {
		if len(set.Labels) == 2 {
			metric = evaluation.MacroAUC
		}
		l, err := linear.FitLogistic(train, linear.LogisticConfig{})
		if err != nil {
			return err
		}
		if base, err = l.Evaluate(test); err != nil {
			return err
		}
	}
	fmt.Fprintf(os.Stdout, "%-31s %-9s trees %.3f  linear %.3f  (%d rounds, %v)\n", name, metric.Name,
		metric.Value(e), metric.Value(base), m.Rounds, took.Round(time.Millisecond))
	fmt.Print("  most important:")
	for _, f := range m.Importance()[:min(3, m.Inputs)] {
		fmt.Printf(" %s %.0f %%", f.Name, 100*f.Share)
	}
	fmt.Println()
	return nil
}
