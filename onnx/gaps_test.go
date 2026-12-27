package onnx

import (
	"bytes"
	"context"
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/nn"
)

// TestGapsModel exports a model whose trees take gaps: the graph takes NaN
// for a missing value and gives the prediction of the model.
func TestGapsModel(t *testing.T) {
	rng := rand.New(rand.NewPCG(2, 2))
	records := make([]model.Record, 3000)
	for i := range records {
		a, b := rng.Float64()*10, rng.Float64()*10
		r := model.Record{"a": fmt.Sprintf("%.3f", a), "b": fmt.Sprintf("%.3f", b), "y": fmt.Sprintf("%.3f", a*a+3*b)}
		if a > 7 && rng.Float64() < 0.7 {
			r["a"] = ""
		}
		records[i] = r
	}
	m, _, err := model.Train(context.Background(), records, model.Config{Target: "y", Task: nn.Regression, Learner: model.Trees, Gaps: model.TreeGaps})
	if err != nil {
		t.Fatal(err)
	}
	var b bytes.Buffer
	if err := Model(&b, m); err != nil {
		t.Fatal(err)
	}
	got, err := ReadModel(&b)
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range records[:300] {
		p, err := m.Predict(r)
		if err != nil {
			t.Fatal(err)
		}
		// the read model takes the plain numbers; a gap is NaN
		x := make([]float64, 2)
		for j, c := range []string{"a", "b"} {
			x[j] = math.NaN()
			if r[c] != "" {
				if _, err := fmt.Sscan(r[c], &x[j]); err != nil {
					t.Fatal(err)
				}
			}
		}
		q, err := got.Trees.Predict(x)
		if err != nil {
			t.Fatal(err)
		}
		// the read model takes the record with its gaps too
		pr, err := got.Predict(model.Record{"a": r["a"], "b": r["b"]})
		if err != nil || pr.Value != q {
			t.Fatalf("%v: %v from the record, %v from the numbers (%v)", r, pr.Value, q, err)
		}
		if math.Abs(p.Value-q) > 1e-3*(1+math.Abs(q)) {
			t.Fatalf("%v: %v in gopher-learn, %v from the ONNX graph", r, p.Value, q)
		}
	}
}
