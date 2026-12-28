package onnx

import (
	"errors"
	"strings"
	"testing"
)

// bn adds BatchNormalization of x with n values of 1 per tensor.
func bn(g *fgraph, x string, n int) string {
	v := make([]float64, n)
	for i := range v {
		v[i] = 1
	}
	c := func(p string) string { return g.init(p, []int64{int64(n)}, v) }
	return g.op("BatchNormalization", []string{x, c("s"), c("b"), c("m"), c("v")})
}

// scaler adds the Scaler of ai.onnx.ml.
func scaler(g *fgraph, x string, offset, scale []float64) string {
	out := g.name("scaled")
	g.mlop("Scaler", []string{x}, []string{out}, afs("offset", offset), afs("scale", scale))
	return out
}

// layered writes input [N, 3] → Gemm(4) → body → output; body returns the
// output tensor.
func layered(outputs int64, body func(g *fgraph, z string) string) []byte {
	g := newFGraph()
	g.input("input", typeFloat, 3)
	z := g.op("Gemm", []string{"input", g.init("w", []int64{4, 3}, make([]float64, 12)), g.init("b", []int64{4}, make([]float64, 4))}, ai("transB", 1))
	out := body(g, z)
	g.nodes = append(g.nodes, node{op: "Identity", inputs: []string{out}, outputs: []string{"value"}})
	g.output("value", typeFloat, outputs)
	return g.bytes()
}

func TestReadPipelineEdges(t *testing.T) {
	for _, c := range []struct {
		name, want string // want "" reads the file
		file       []byte
	}{
		{"input wider than the model", "expects 3 features, the input has 4", scaledWidth(4, func(_ *fgraph, x string) string { return x })},
		{"scaler outside its domain", "is not supported here", scaledBy(func(g *fgraph, x string) string { return g.op("Scaler", []string{x}) })},
		{"trees outside their domain", "is not supported here", scaledBy(func(g *fgraph, x string) string { return g.op("TreeEnsembleRegressor", []string{x}) })},
		{"tree ensemble outside its domain", "is not supported here", scaledBy(func(g *fgraph, x string) string { return g.op("TreeEnsemble", []string{x}) })},
		{"scaler of two offsets", "Scaler", scaledBy(func(g *fgraph, x string) string { return scaler(g, x, []float64{1, 2}, []float64{1, 2, 3}) })},
		{"scaler of two scales", "Scaler", scaledBy(func(g *fgraph, x string) string { return scaler(g, x, []float64{1, 2, 3}, []float64{1, 2}) })},
		{"one offset of an unknown width", "", scaledWidth(0, func(g *fgraph, x string) string { return scaler(g, x, []float64{1}, []float64{1, 2, 3}) })},
		{"one scale of an unknown width", "", scaledWidth(0, func(g *fgraph, x string) string { return scaler(g, x, []float64{1, 2, 3}, []float64{2}) })},
		{"scalar scaler then batch norm", "", scaledWidth(0, func(g *fgraph, x string) string { return bn(g, scaler(g, x, []float64{1}, []float64{2}), 3) })},
		{"batch norm then scalar scaler", "", scaledWidth(0, func(g *fgraph, x string) string { return scaler(g, bn(g, x, 3), []float64{1}, []float64{2}) })},
		{"batch norm of nothing", "has no inputs", scaledWidth(0, func(g *fgraph, x string) string { return bn(g, x, 0) })},
		{"batch norm of another width", "expects 2 features", scaledWidth(0, func(g *fgraph, x string) string { return bn(g, bn(g, x, 3), 2) })},
		{"scaling of another width", "expects 3 features, the input has 2", scaledWidth(0, func(g *fgraph, x string) string { return scaler(g, x, []float64{1, 2}, []float64{1, 2}) })},
		{"batch norm of a constant", "normalizes a constant", scaledBy(func(g *fgraph, x string) string {
			c := func(p string) string { return g.init(p, []int64{3}, []float64{1, 1, 1}) }
			return g.op("BatchNormalization", []string{c("x"), x, c("b"), c("m"), c("v")})
		})},
		{"divide a layer by zero", "divides by the input or by zero", layered(4, func(g *fgraph, z string) string {
			return g.op("Sigmoid", []string{g.op("Div", []string{z, g.init("k", nil, []float64{0})})})
		})},
		{"layer norm gain of another width", "constant of shape [3] for 4 values", layered(4, func(g *fgraph, z string) string {
			return g.op("Sigmoid", []string{g.op("LayerNormalization", []string{z, g.init("g", []int64{3}, []float64{1, 1, 1})})})
		})},
		{"layer norm shift of another width", "constant of shape [3] for 4 values", layered(4, func(g *fgraph, z string) string {
			return g.op("Sigmoid", []string{g.op("LayerNormalization", []string{z, g.init("g", []int64{4}, []float64{1, 1, 1, 1}), g.init("s", []int64{3}, []float64{1, 1, 1})})})
		})},
		{"normalizer of probabilities", "", layered(4, func(g *fgraph, z string) string {
			out := g.name("norm")
			g.mlop("Normalizer", []string{g.op("Softmax", []string{z}, ai("axis", 1))}, []string{out}, as("norm", "L1"))
			return out
		})},
		{"result minus a constant", "", func() []byte {
			g := newFGraph()
			g.input("input", typeFloat, 3)
			z := g.op("Gemm", []string{"input", g.init("w", []int64{1, 3}, []float64{1, 2, 3})}, ai("transB", 1))
			g.nodes = append(g.nodes, node{op: "Sub", inputs: []string{z, g.init("c", nil, []float64{2})}, outputs: []string{"value"}})
			g.output("value", typeFloat, 1)
			return g.bytes()
		}()},
	} {
		t.Run(c.name, func(t *testing.T) {
			_, _, err := readAs("model", c.file)
			switch {
			case c.want == "" && err != nil:
				t.Fatalf("not read: %v", err)
			case c.want != "" && (!errors.Is(err, ErrUnsupported) || !strings.Contains(err.Error(), c.want)):
				t.Fatalf("got %v, want %q", err, c.want)
			}
		})
	}
}
