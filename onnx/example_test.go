package onnx_test

import (
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"

	"github.com/breskos/gopher-learn/gbdt"
	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/linear"
	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-learn/onnx"
)

func Example() {
	// Train boosted trees in Go …
	rng := rand.New(rand.NewPCG(1, 1))
	set := learn.NewSet(nn.Classification)
	_ = set.AddClass("ok")
	_ = set.AddClass("fail")
	set.Features = []string{"temperature", "vibration"}
	for range 1000 {
		x := []float64{60 + 40*rng.Float64(), 5 * rng.Float64()}
		label := "ok"
		if x[0] > 85 && x[1] > 2 {
			label = "fail"
		}
		_ = set.Add(learn.NewClassificationSample(x, label))
	}
	m, err := gbdt.Fit(set, gbdt.Config{Trees: 50, Seed: 1})
	if err != nil {
		panic(err)
	}

	// … and run them anywhere ONNX runs: Python, C#, Java, the browser.
	path := filepath.Join(os.TempDir(), "machines.onnx")
	defer func() { _ = os.Remove(path) }()
	if err := onnx.SaveGBDT(path, m); err != nil {
		panic(err)
	}
	// In Python:
	//   import onnxruntime as ort, numpy as np
	//   s = ort.InferenceSession("machines.onnx")
	//   probabilities, label = s.run(None, {"input": np.array([[95, 3.5]], np.float32)})
	info, err := os.Stat(path)
	fmt.Println("written:", err == nil && info.Size() > 0)
	fmt.Println("input: float32 [batch, 2]")
	fmt.Println("outputs: probabilities, label")
	// Output:
	// written: true
	// input: float32 [batch, 2]
	// outputs: probabilities, label
}

func ExampleLoadModel() {
	// A model from another tool; here a linear regression written to ONNX,
	// with the column names in the metadata entry "features".
	path := filepath.Join(os.TempDir(), "prices.onnx")
	defer func() { _ = os.Remove(path) }()
	_ = onnx.SaveRegression(path, &linear.Regression{Weights: []float64{2500, 10000}, Bias: 50000, Features: []string{"area", "rooms"}})

	m, err := onnx.LoadModel(path)
	if err != nil {
		panic(err) // errors.Is(err, onnx.ErrUnsupported): the message names the node
	}
	p, _ := m.Predict(model.Record{"area": "84", "rooms": "3"})
	fmt.Println(m.Learner(), m.Columns[0].Name, m.Columns[1].Name)
	fmt.Printf("%.0f\n", p.Value)
	// Output:
	// linear area rooms
	// 290000
}
