// Command online-trees compares learners on the drifting streams of
// gopher-learn-data with the test-then-train protocol: a Hoeffding tree, an
// adaptive random forest and the online network. Every record is predicted
// before the learner sees it.
//
//	go run . -data path/to/gopher-learn-data/synthetic/online
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"text/tabwriter"
	"time"

	"github.com/breskos/gopher-learn/hoeffding"
	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-learn/online"
)

// stream is a data set of gopher-learn-data/synthetic/online.
type stream struct {
	file, target string
	ignore       []string
	task         nn.Task
}

var streams = []stream{
	{"abrupt-drift.csv", "label", []string{"t", "concept"}, nn.Classification},
	{"gradual-drift.csv", "label", []string{"t", "concept"}, nn.Classification},
	{"recurring-concepts.csv", "label", []string{"t", "concept"}, nn.Classification},
	{"sensor-health.csv", "state", []string{"t"}, nn.Classification},
	{"room-occupancy.csv", "occupied", []string{"timestamp", "people"}, nn.Classification},
	{"incremental-drift.csv", "y", []string{"t"}, nn.Regression},
	{"air-quality-aging.csv", "pm25_reference", []string{"timestamp"}, nn.Regression},
}

// learner is what the comparison drives.
type learner interface {
	learn(s *learn.Sample) (out []float64, err error)
}

type tree struct{ t *hoeffding.Tree }

func (l tree) learn(s *learn.Sample) ([]float64, error) {
	out, err := l.t.Predict(s.Vector)
	if err != nil {
		return nil, err
	}
	return out, l.t.Learn(s)
}

type forest struct{ f *hoeffding.Forest }

func (l forest) learn(s *learn.Sample) ([]float64, error) {
	r, err := l.f.LearnResult(s)
	return r.Output, err
}

// network is the online network on inputs standardized with the first
// records (and clipped to 5 standard deviations), retrained every 1,000
// records.
type network struct {
	o          *online.Online
	mean, std  []float64
	n          int
	labels     []string
	regression bool
}

func (l *network) learn(s *learn.Sample) ([]float64, error) {
	x := make([]float64, len(s.Vector))
	for j, v := range s.Vector {
		x[j] = math.Max(-5, math.Min(5, (v-l.mean[j])/l.std[j]))
	}
	c := learn.NewClassificationSample(x, s.Label)
	if l.regression {
		c = learn.NewRegressionSample(x, s.Value)
	}
	r, err := l.o.Learn(c)
	if err != nil {
		return nil, err
	}
	l.n++
	if l.n%1000 == 0 {
		if _, err := l.o.Iterate(context.Background()); err != nil && !errors.Is(err, online.ErrNotEnoughData) {
			return nil, err
		}
	}
	return r.Output, nil
}

func main() {
	dir := flag.String("data", "gopher-learn-data/synthetic/online", "folder of the online data sets of gopher-learn-data")
	limit := flag.Int("n", 0, "records per stream, 0 for all")
	flag.Parse()
	w := tabwriter.NewWriter(os.Stdout, 2, 4, 2, ' ', tabwriter.AlignRight)
	_, _ = fmt.Fprintln(w, "stream\trecords\tmetric\ttree\tforest\tnetwork\tforest µs/record\t")
	for _, s := range streams {
		if err := compare(w, *dir, s, *limit); err != nil {
			log.Fatalf("%s: %v", s.file, err)
		}
	}
	if err := w.Flush(); err != nil {
		log.Fatal(err)
	}
}

func compare(w *tabwriter.Writer, dir string, st stream, limit int) error {
	records, err := model.LoadRecords(filepath.Join(dir, st.file))
	if err != nil {
		return err
	}
	if limit > 0 && len(records) > limit {
		records = records[:limit]
	}
	var columns []string
	for c := range records[0] {
		if c != st.target && !slices.Contains(st.ignore, c) {
			columns = append(columns, c)
		}
	}
	slices.Sort(columns)
	var labels []string
	samples := make([]*learn.Sample, len(records))
	for i, r := range records {
		x := make([]float64, len(columns))
		for j, c := range columns {
			if x[j], err = strconv.ParseFloat(r[c], 64); err != nil {
				return fmt.Errorf("column %s: %w", c, err)
			}
		}
		if st.task == nn.Classification {
			if !slices.Contains(labels, r[st.target]) {
				labels = append(labels, r[st.target])
			}
			samples[i] = learn.NewClassificationSample(x, r[st.target])
		} else {
			y, err := strconv.ParseFloat(r[st.target], 64)
			if err != nil {
				return err
			}
			samples[i] = learn.NewRegressionSample(x, y)
		}
	}
	slices.Sort(labels)

	t, err := hoeffding.New(hoeffding.DefaultConfig(st.task, len(columns), labels))
	if err != nil {
		return err
	}
	fc := hoeffding.DefaultForestConfig(st.task, len(columns), labels)
	fc.Seed = 1
	f, err := hoeffding.NewForest(fc)
	if err != nil {
		return err
	}
	net, err := newNetwork(st.task, labels, samples)
	if err != nil {
		return err
	}
	metric := "accuracy"
	if st.task == nn.Regression {
		metric = "MAE"
	}
	row := []string{st.file, strconv.Itoa(len(samples)), metric}
	var forestTime time.Duration
	for _, l := range []learner{tree{t}, forest{f}, net} {
		score := 0.0
		start := time.Now()
		for _, s := range samples {
			out, err := l.learn(s)
			if err != nil {
				return err
			}
			if st.task == nn.Classification {
				if labels[argmax(out)] == s.Label {
					score++
				}
			} else {
				score += math.Abs(out[0] - s.Value)
			}
		}
		if _, ok := l.(forest); ok {
			forestTime = time.Since(start)
		}
		if v := score / float64(len(samples)); math.IsNaN(v) || v > 1e6 {
			row = append(row, "diverges")
		} else {
			row = append(row, fmt.Sprintf("%.4f", v))
		}
	}
	row = append(row, fmt.Sprintf("%.0f", float64(forestTime.Microseconds())/float64(len(samples))))
	for _, c := range row {
		_, _ = fmt.Fprint(w, c, "\t")
	}
	_, _ = fmt.Fprintln(w)
	return nil
}

// newNetwork returns the online network of online.DefaultConfig with one
// hidden layer of 16, on inputs standardized with the first 1,000 records.
func newNetwork(task nn.Task, labels []string, samples []*learn.Sample) (*network, error) {
	set := learn.NewSet(task)
	for _, l := range labels {
		if err := set.AddClass(l); err != nil {
			return nil, err
		}
	}
	cfg := online.DefaultConfig()
	cfg.Seed = 1
	if task == nn.Regression {
		cfg.OutputActivation = nn.Linear
	}
	inputs := len(samples[0].Vector)
	o, err := online.New(set, inputs, []int{16}, cfg)
	if err != nil {
		return nil, err
	}
	n := &network{o: o, mean: make([]float64, inputs), std: make([]float64, inputs), labels: labels, regression: task == nn.Regression}
	head := samples[:min(1000, len(samples))]
	for j := range inputs {
		for _, s := range head {
			n.mean[j] += s.Vector[j] / float64(len(head))
		}
		for _, s := range head {
			n.std[j] += (s.Vector[j] - n.mean[j]) * (s.Vector[j] - n.mean[j]) / float64(len(head))
		}
		n.std[j] = math.Max(math.Sqrt(n.std[j]), 1e-9)
	}
	return n, nil
}

func argmax(p []float64) int {
	best := 0
	for i, v := range p {
		if v > p[best] {
			best = i
		}
	}
	return best
}
