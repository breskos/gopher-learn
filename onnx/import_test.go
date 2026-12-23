package onnx

import (
	"bytes"
	"errors"
	"math"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/nn"
)

// f32s rounds a row to float32, as an ONNX runtime sees it.
func f32s(x []float64) []float64 {
	out := make([]float64, len(x))
	for i, v := range x {
		out[i] = f32(v)
	}
	return out
}

// record builds a record for a model with numeric columns.
func record(m *model.Model, x []float64) model.Record {
	r := model.Record{}
	for i, c := range m.Columns {
		r[c.Name] = strconv.FormatFloat(x[i], 'g', -1, 64)
	}
	return r
}

// predictModel returns the outputs of a model in the order of the ONNX
// outputs: the value, or the scores in the order of the labels, and the
// index of the label.
func predictModel(t testing.TB, m *model.Model, x []float64) ([]float64, int) {
	t.Helper()
	p, err := m.Predict(record(m, x))
	if err != nil {
		t.Fatal(err)
	}
	if m.Task == nn.Regression {
		return []float64{p.Value}, -1
	}
	labels := m.Labels()
	ps := make([]float64, len(labels))
	for i, l := range labels {
		ps[i] = p.Scores[l]
	}
	return ps, slices.Index(labels, p.Label)
}

// relDiff returns the largest relative difference of two vectors.
func relDiff(t testing.TB, got, want []float64) float64 {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%d values, want %d", len(got), len(want))
	}
	var worst float64
	for i := range want {
		worst = max(worst, math.Abs(got[i]-want[i])/max(1, math.Abs(want[i])))
	}
	return worst
}

// TestReadExports reads every model the exporters write and checks that it
// predicts what the original model predicts.
func TestReadExports(t *testing.T) {
	for _, c := range cases(t) {
		t.Run(c.name, func(t *testing.T) {
			var worst float64
			check := func(predict func(x []float64) ([]float64, int)) {
				for _, x := range c.inputs {
					x = f32s(x)
					want, wl := c.want(x)
					got, gl := predict(x)
					worst = max(worst, relDiff(t, got, want))
					if wl >= 0 && gl != wl && math.Abs(want[gl]-want[wl]) > 1e-5 {
						t.Fatalf("label %d, want %d (%v)", gl, wl, want)
					}
				}
			}
			kind := ""
			switch {
			case strings.HasPrefix(c.name, "network"):
				kind = "network"
			case strings.HasPrefix(c.name, "gbdt"):
				kind = "gbdt"
			case c.name == "linear-regression":
				kind = "regression"
			case c.name == "logistic-regression":
				kind = "logistic"
			}
			switch kind {
			case "network":
				net, err := ReadNetwork(bytes.NewReader(c.onnx))
				if err != nil {
					t.Fatal(err)
				}
				check(func(x []float64) ([]float64, int) {
					o, err := net.Predict(x)
					if err != nil {
						t.Fatal(err)
					}
					if net.Labels == nil {
						return o, -1
					}
					return o, nn.ArgMax(o)
				})
			case "gbdt":
				m, err := ReadGBDT(bytes.NewReader(c.onnx))
				if err != nil {
					t.Fatal(err)
				}
				check(func(x []float64) ([]float64, int) {
					if m.Task == nn.Regression {
						v, _ := m.Predict(x)
						return []float64{v}, -1
					}
					p, _ := m.Probabilities(x)
					return p, nn.ArgMax(p)
				})
			case "regression":
				m, err := ReadRegression(bytes.NewReader(c.onnx))
				if err != nil {
					t.Fatal(err)
				}
				check(func(x []float64) ([]float64, int) { v, _ := m.Predict(x); return []float64{v}, -1 })
			case "logistic":
				m, err := ReadLogistic(bytes.NewReader(c.onnx))
				if err != nil {
					t.Fatal(err)
				}
				check(func(x []float64) ([]float64, int) { p, _ := m.Probabilities(x); return p, nn.ArgMax(p) })
			}
			// Every model except a network with several outputs and no
			// labels reads as a model.Model.
			m, err := ReadModel(bytes.NewReader(c.onnx))
			if c.name == "network-relu-norm" {
				if !errors.Is(err, ErrUnsupported) {
					t.Fatalf("network with two outputs read as a model: %v", err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			check(func(x []float64) ([]float64, int) { return predictModel(t, m, x) })
			t.Logf("%s: %v, largest relative difference %.2g", c.name, m.Learner(), worst)
			if worst > 1e-5 {
				t.Fatalf("difference %.3g", worst)
			}
		})
	}
}
