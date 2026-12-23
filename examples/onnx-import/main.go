// Command onnx-import reads an ONNX model into gopher-learn and uses it like
// a model trained in Go: it predicts, explains, saves as JSON.
//
//	go run .                       # a model exported here stands in for Python
//	go run . -model churn.onnx     # your own file, from PyTorch or scikit-learn
//
// Without -model it trains gradient-boosted trees on the predictive
// maintenance data of gopher-learn-data, writes them to ONNX as a Python
// tool would, reads the file back and checks that the imported model
// predicts what the original predicts.
package main

import (
	"cmp"
	"context"
	"errors"
	"flag"
	"fmt"
	"log"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"

	"github.com/breskos/gopher-learn/internal/synth"
	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/onnx"
	"github.com/breskos/gopher-learn/persist"
)

func main() {
	file := flag.String("model", "", "ONNX file to read; empty exports a model trained here")
	flag.Parse()
	records := data()
	var original *model.Model
	path := *file
	if path == "" {
		original, path = export(records[:2000])
	}

	// 1. Read the file. A graph outside the profile of the reader fails
	// with ErrUnsupported and names the node.
	m, err := onnx.LoadModel(path)
	if errors.Is(err, onnx.ErrUnsupported) {
		log.Fatalf("gopher-learn cannot read this model: %v", err)
	}
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("read %s: %s of %q, %d columns, classes %v\n", filepath.Base(path), m.Learner(), m.Target, len(m.Columns), m.Labels())
	if *file != "" {
		return // a foreign file has other columns than the data here
	}

	// 2. Predict on new records, as the original does.
	test := records[2000:]
	worst, same := 0.0, 0
	for _, r := range test {
		p, err := m.Predict(r)
		if err != nil {
			log.Fatal(err)
		}
		q, _ := original.Predict(r)
		if p.Label == q.Label {
			same++
		}
		for l, s := range p.Scores {
			worst = max(worst, math.Abs(s-q.Scores[l]))
		}
	}
	fmt.Printf("%d new records: the same class for %d, largest difference of a probability %.1g\n", len(test), same, worst)
	ev, err := m.Evaluate(test, 0)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("accuracy of the imported model %.4f\n", ev.CorrectRatio())

	// 3. Explain: the file holds no training statistics, a background of
	// records like the training data gives them.
	r := test[0]
	if _, err := m.Explain(r); err != nil {
		fmt.Println("explain without a background:", err)
	}
	if err := m.SetBackground(records[:2000]); err != nil {
		log.Fatal(err)
	}
	e, err := m.Explain(r)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("explained %s: %s %.3f = base %.3f + contributions\n", e.Label, e.Scale, e.Value, e.Base)
	top := slices.Clone(e.Contributions)
	slices.SortFunc(top, func(a, b model.Contribution) int { return cmp.Compare(math.Abs(b.Value), math.Abs(a.Value)) })
	for _, c := range top[:3] {
		fmt.Printf("  %-14s %+.3f\n", c.Column, c.Value)
	}

	// 4. Save it as an ordinary gopher-learn model, for gopher-learn serve.
	out := filepath.Join(os.TempDir(), "imported.json")
	defer func() { _ = os.Remove(out) }()
	if err := persist.SaveModel(out, m); err != nil {
		log.Fatal(err)
	}
	fmt.Println("saved as JSON: gopher-learn serve", filepath.Base(out))
}

// data returns the records of the predictive maintenance data set.
func data() []model.Record {
	d, err := synth.ByPath("classification/predictive-maintenance.csv")
	if err != nil {
		log.Fatal(err)
	}
	records, err := d.Records(3000, 1)
	if err != nil {
		log.Fatal(err)
	}
	for _, r := range records {
		delete(r, "machine")
	}
	return records
}

// export trains trees and writes them to ONNX, as skl2onnx or onnxmltools
// would for a model of Python.
func export(records []model.Record) (*model.Model, string) {
	m, _, err := model.Train(context.Background(), records, model.Config{Target: "state", Learner: model.Trees, Rand: rand.New(rand.NewPCG(1, 1))})
	if err != nil {
		log.Fatal(err)
	}
	path := filepath.Join(os.TempDir(), "maintenance.onnx")
	if err := onnx.SaveModel(path, m); err != nil {
		log.Fatal(err)
	}
	return m, path
}
