package onnx

import (
	"bytes"
	"context"
	"fmt"
	"math/rand/v2"
	"path/filepath"
	"testing"

	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/nn"
)

// readers are all readers of the package.
var readers = []func(b []byte) error{
	func(b []byte) error { _, err := ReadModel(bytes.NewReader(b)); return err },
	func(b []byte) error { _, err := ReadNetwork(bytes.NewReader(b)); return err },
	func(b []byte) error { _, err := ReadGBDT(bytes.NewReader(b)); return err },
	func(b []byte) error { _, err := ReadRegression(bytes.NewReader(b)); return err },
	func(b []byte) error { _, err := ReadLogistic(bytes.NewReader(b)); return err },
}

// TestCorruptFiles reads every foreign graph cut short and with changed
// bytes. A reader may accept a changed file that is still a valid graph,
// or a file cut after a field it does not need, but it must never panic.
func TestCorruptFiles(t *testing.T) {
	if testing.Short() {
		t.Skip("reads thousands of broken files")
	}
	rng := rand.New(rand.NewPCG(5, 5))
	var files [][]byte
	for _, c := range foreignCases(t) {
		files = append(files, c.file)
	}
	for _, c := range cases(t) {
		files = append(files, c.onnx)
	}
	for _, file := range files {
		// cut at every position for short files, at 200 for long ones
		step := max(1, len(file)/200)
		for n := 0; n < len(file); n += step {
			for _, read := range readers {
				_ = read(file[:n])
			}
		}
		for range 1000 {
			b := bytes.Clone(file)
			for range 1 + rng.IntN(3) {
				i := rng.IntN(len(b))
				switch rng.IntN(3) {
				case 0:
					b[i] = byte(rng.IntN(256))
				case 1:
					b[i] ^= 0x80
				default:
					b[i] = 0xff
				}
			}
			for _, read := range readers {
				_ = read(b)
			}
		}
	}
}

func TestSaveModel(t *testing.T) {
	var rs []model.Record
	for i := range 40 {
		rs = append(rs, model.Record{"x": fmt.Sprint(i), "y": fmt.Sprint(2 * i)})
	}
	m, _, err := model.Train(context.Background(), rs, model.Config{Target: "y", Task: nn.Regression, Learner: model.Linear})
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "m.onnx")
	if err := SaveModel(path, m); err != nil {
		t.Fatal(err)
	}
	back, err := LoadModel(path)
	if err != nil {
		t.Fatal(err)
	}
	if back.Target != m.Target {
		t.Errorf("target %q, want %q", back.Target, m.Target)
	}
	if err := SaveModel(filepath.Join(t.TempDir(), "missing", "m.onnx"), m); err == nil {
		t.Error("a missing folder: no error")
	}
}

func TestExportRefusals(t *testing.T) {
	var rs []model.Record
	for i := range 80 {
		rs = append(rs, model.Record{"x": fmt.Sprint(i % 17), "y": fmt.Sprint(i % 2)})
	}
	ctx := context.Background()
	forest, _, err := model.Train(ctx, rs, model.Config{Target: "y", Learner: model.Forest})
	if err != nil {
		t.Fatal(err)
	}
	intervals, _, err := model.Train(ctx, rs, model.Config{Target: "y", Task: nn.Regression, Learner: model.Trees, Intervals: []float64{0.1, 0.9}})
	if err != nil {
		t.Fatal(err)
	}
	for name, m := range map[string]*model.Model{"forest": forest, "intervals": intervals} {
		if err := Model(&bytes.Buffer{}, m); err == nil {
			t.Errorf("%s: exported", name)
		}
	}
	if err := Model(&bytes.Buffer{}, nil); err == nil {
		t.Error("nil model: exported")
	}
}

// TestLinearReaders reads networks of one layer with the reader of the
// other linear model.
func TestLinearReaders(t *testing.T) {
	g := newFGraph()
	g.input("input", typeFloat, 2)
	z := g.op("Gemm", []string{"input", g.init("w", []int64{1, 2}, []float64{1, 2})}, ai("transB", 1))
	g.nodes = append(g.nodes, node{op: "Sigmoid", inputs: []string{z}, outputs: []string{"value"}})
	g.output("value", typeFloat, 1)
	if _, err := ReadRegression(bytes.NewReader(g.bytes())); err == nil {
		t.Error("a sigmoid read as a linear regression")
	}
	h := newFGraph()
	h.input("input", typeFloat, 2)
	z = h.op("Gemm", []string{"input", h.init("w", []int64{3, 2}, []float64{1, 2, 3, 4, 5, 6})}, ai("transB", 1))
	h.nodes = append(h.nodes, node{op: "Relu", inputs: []string{z}, outputs: []string{"value"}})
	h.output("value", typeFloat, 3)
	if _, err := ReadLogistic(bytes.NewReader(h.bytes())); err == nil {
		t.Error("a relu layer read as a logistic regression")
	}
}
