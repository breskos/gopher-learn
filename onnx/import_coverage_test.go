package onnx

import (
	"bytes"
	"errors"
	"strings"
	"testing"
)

func TestReadLinearOperatorEdges(t *testing.T) {
	coef, icpt := []float64{1, 2, 3, 4, 5, 6, 7, 8, 9}, []float64{0, 1, 2}
	reg := newFGraph()
	reg.input("x", typeFloat, 3)
	reg.mlop("LinearRegressor", []string{"x"}, []string{"value"}, afs("coefficients", coef[:3]), afs("intercepts", icpt[:1]), as("post_transform", "SOFTMAX"))
	reg.output("value", typeFloat, 1)

	label := newFGraph()
	label.input("x", typeFloat, 3)
	label.mlop("LinearClassifier", []string{"x"}, []string{"label", "scores"}, afs("coefficients", coef), afs("intercepts", icpt),
		ass("classlabels_strings", []string{"a", "b", "c"}), as("post_transform", "SOFTMAX"))
	label.output("label", typeFloat, 1)

	ovr := newFGraph()
	ovr.input("x", typeFloat, 3)
	ovr.mlop("LinearClassifier", []string{"x"}, []string{"label", "scores"}, afs("coefficients", coef), afs("intercepts", icpt),
		ass("classlabels_strings", []string{"a", "b", "c"}), as("post_transform", "LOGISTIC"))
	ovr.mlop("Normalizer", []string{"scores"}, []string{"probabilities"}, as("norm", "L1"))
	ovr.output("label", typeString, 0)
	ovr.output("probabilities", typeFloat, 3)

	for _, c := range []struct {
		name, want string
		file       []byte
	}{
		{"regressor with a transform", "post_transform SOFTMAX", reg.bytes()},
		{"classifier read at its label", "not the label", label.bytes()},
		{"one-vs-rest", "one-vs-rest", ovr.bytes()},
	} {
		_, _, err := readAs("model", c.file)
		if !errors.Is(err, ErrUnsupported) || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: got %v, want %q", c.name, err, c.want)
		}
	}
}

// TestReadNetworkScaledSigmoid: a network cannot fold the scaling of a
// sigmoid output into its weights.
func TestReadNetworkScaledSigmoid(t *testing.T) {
	g := newFGraph()
	g.input("input", typeFloat, 3)
	z := g.op("Sigmoid", []string{g.op("Gemm", []string{"input", g.init("w", []int64{1, 3}, []float64{1, 2, 3})}, ai("transB", 1))})
	g.nodes = append(g.nodes, node{op: "Mul", inputs: []string{z, g.init("k", nil, []float64{2})}, outputs: []string{"value"}})
	g.output("value", typeFloat, 1)
	if _, err := ReadNetwork(bytes.NewReader(g.bytes())); !errors.Is(err, ErrUnsupported) || !strings.Contains(err.Error(), "scaled afterwards") {
		t.Fatalf("err %v", err)
	}
}

// TestReadModelTargetName: a feature called target leaves the target a
// name of its own.
func TestReadModelTargetName(t *testing.T) {
	g := newFGraph()
	g.input("input", typeFloat, 2)
	g.nodes = append(g.nodes, node{op: "Gemm", inputs: []string{"input", g.init("w", []int64{1, 2}, []float64{1, 2})}, outputs: []string{"value"}, attrs: []attr{ai("transB", 1)}})
	g.output("value", typeFloat, 1)
	g.meta = [][2]string{{"features", `["target","b"]`}}
	m, err := ReadModel(bytes.NewReader(g.bytes()))
	if err != nil {
		t.Fatal(err)
	}
	if m.Target != "target_" {
		t.Fatalf("target %q", m.Target)
	}
}
