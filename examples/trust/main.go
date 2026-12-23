// Command trust answers the three questions to ask before acting on a
// prediction: how sure is it (an interval), why does it say that (the
// contribution of every column) and does the record look like the data at
// all (an anomaly score).
//
//	go run .                                    # data generated in memory
//	go run . -data path/to/gopher-learn-data/synthetic
package main

import (
	"bytes"
	"context"
	"flag"
	"fmt"
	"log"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strconv"

	"github.com/breskos/gopher-learn/anomaly"
	"github.com/breskos/gopher-learn/gbdt"
	"github.com/breskos/gopher-learn/internal/synth"
	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/nn"
)

func main() {
	dir := flag.String("data", "", "folder of the synthetic data (gopher-learn-data/synthetic); empty generates it in memory")
	flag.Parse()
	if err := intervals(*dir); err != nil {
		log.Fatal(err)
	}
	if err := stream(*dir); err != nil {
		log.Fatal(err)
	}
}

// source returns the CSV of a data set from the data folder or generated.
func source(dir, path string) ([]byte, synth.Dataset, error) {
	d, err := synth.ByPath(path)
	if err != nil {
		return nil, d, err
	}
	if dir != "" {
		data, err := os.ReadFile(filepath.Join(dir, path))
		return data, d, err
	}
	var buf bytes.Buffer
	err = d.Write(&buf, d.Rows, 1)
	return buf.Bytes(), d, err
}

// intervals trains trees with an 80 % interval on noise that grows with x1
// and explains two predictions.
func intervals(dir string) error {
	data, _, err := source(dir, "regression/uneven-noise.csv")
	if err != nil {
		return err
	}
	records, err := model.ReadRecords(bytes.NewReader(data))
	if err != nil {
		return err
	}
	train, test := records[:7000], records[7000:]
	m, _, err := model.Train(context.Background(), train, model.Config{
		Target: "y", Task: nn.Regression, Learner: model.Trees, Ignore: []string{"noise_sd"},
		Intervals: []float64{0.1, 0.9}, Trees: gbdt.Config{MaxDepth: 3}, Rand: rand.New(rand.NewPCG(1, 1)),
	})
	if err != nil {
		return err
	}
	inside := 0
	for _, r := range test {
		p, err := m.Predict(r)
		if err != nil {
			return err
		}
		y, _ := strconv.ParseFloat(r["y"], 64)
		if p.Interval.Low <= y && y <= p.Interval.High {
			inside++
		}
	}
	fmt.Printf("regression/uneven-noise.csv: the 80 %% interval holds %.1f %% of %d new records\n\n", 100*float64(inside)/float64(len(test)), len(test))
	for _, r := range []model.Record{{"x1": "0.3", "x2": "1", "x3": "0"}, {"x1": "2.7", "x2": "1", "x3": "0"}} {
		p, err := m.Predict(r)
		if err != nil {
			return err
		}
		x1, _ := strconv.ParseFloat(r["x1"], 64)
		fmt.Printf("x1 = %s, x2 = 1: predicted %.2f, 80 %% between %.2f and %.2f (true spread ± %.2f)\n", r["x1"], p.Value, p.Interval.Low, p.Interval.High, 1.2816*(0.1+0.5*x1))
		e, err := m.Explain(r)
		if err != nil {
			return err
		}
		fmt.Printf("  %.2f = base %.2f", e.Value, e.Base)
		for _, c := range e.Contributions {
			fmt.Printf(" %+.2f (%s)", c.Value, c.Column)
		}
		fmt.Println()
	}
	return nil
}

// stream runs an anomaly detector over the readings of a pump, scoring
// every reading before it learns it, and reports how well it ranks the
// anomalies before and after the pump changes.
func stream(dir string) error {
	data, d, err := source(dir, "online/anomaly-stream.csv")
	if err != nil {
		return err
	}
	set := learn.NewSet(d.Task)
	if err := set.ReadCSV(bytes.NewReader(data), learn.WithTarget(d.Target), learn.WithIgnore(d.Ignore...)); err != nil {
		return err
	}
	det, err := anomaly.New(len(set.Samples[0].Vector), anomaly.Config{})
	if err != nil {
		return err
	}
	n := set.Len()
	type counts struct{ flagged, caught, anomalies, records int }
	var before, after counts
	fmt.Printf("\nonline/anomaly-stream.csv: %d readings of a pump, the pump changes at reading %d\n", n, n/2)
	for i, s := range set.Samples {
		score, err := det.Score(s.Vector)
		if err == nil && i >= 2*det.Config().Window && (i < n/2 || i >= n/2+2*det.Config().Window) {
			c := &before
			if i >= n/2 {
				c = &after
			}
			c.records++
			flagged := score > det.Threshold()
			if flagged {
				c.flagged++
			}
			if s.Label == "1" {
				c.anomalies++
				if flagged {
					c.caught++
				}
			}
		}
		if err := det.Learn(s.Vector); err != nil {
			return err
		}
	}
	for _, c := range []struct {
		name string
		c    counts
	}{{"before the change", before}, {"after it (from two windows on)", after}} {
		fmt.Printf("  %s: %d of %d readings flagged (%.1f %%), %d of them anomalies (%.0f %%, where one reading in a hundred is one); %d of the %d anomalies caught\n",
			c.name, c.c.flagged, c.c.records, 100*float64(c.c.flagged)/float64(c.c.records), c.c.caught,
			100*float64(c.c.caught)/float64(c.c.flagged), c.c.caught, c.c.anomalies)
	}
	return nil
}
