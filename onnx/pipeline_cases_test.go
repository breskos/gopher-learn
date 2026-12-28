package onnx

import (
	"errors"
	"math"
	"math/rand/v2"
	"strings"
	"testing"
)

// scaledBy writes input [N, 3] → the steps → Gemm with the weights 1, 2, 3.
func scaledBy(steps func(g *fgraph, x string) string) []byte { return scaledWidth(3, steps) }

// scaledWidth is scaledBy with an input of the given width; 0 leaves it
// unknown.
func scaledWidth(width int64, steps func(g *fgraph, x string) string) []byte {
	g := newFGraph()
	if width > 0 {
		g.input("input", typeFloat, width)
	} else { // shape [N, F]
		var shape buf
		for _, name := range []string{"N", "F"} {
			var dim buf
			dim.string(2, name)
			shape.message(1, dim)
		}
		var tt, tp, vi buf
		tt.int(1, typeFloat)
		tt.message(2, shape)
		tp.message(1, tt)
		vi.string(1, "input")
		vi.message(2, tp)
		g.inputs = append(g.inputs, vi)
	}
	x := steps(g, "input")
	g.nodes = append(g.nodes, node{op: "Gemm", inputs: []string{x, g.init("w", []int64{1, 3}, []float64{1, 2, 3})}, outputs: []string{"value"}, attrs: []attr{ai("transB", 1)}})
	g.output("value", typeFloat, 1)
	return g.bytes()
}

// TestReadScalings reads scalings before a linear model against what they
// compute.
func TestReadScalings(t *testing.T) {
	dot := func(x []float64) float64 { return x[0] + 2*x[1] + 3*x[2] }
	for _, c := range []struct {
		name  string
		file  []byte
		scale func(x []float64) []float64
	}{
		{"constant minus input", scaledBy(func(g *fgraph, x string) string {
			return g.op("Sub", []string{g.init("c", []int64{3}, []float64{1, 2, 3}), x})
		}), func(x []float64) []float64 { return []float64{1 - x[0], 2 - x[1], 3 - x[2]} }},
		{"scalar then per feature", scaledBy(func(g *fgraph, x string) string {
			x = g.op("Mul", []string{x, g.init("k", nil, []float64{2})})
			return g.op("Add", []string{x, g.init("c", []int64{3}, []float64{1, -1, 0.5})})
		}), func(x []float64) []float64 { return []float64{2*x[0] + 1, 2*x[1] - 1, 2*x[2] + 0.5} }},
		{"per feature then scalar", scaledBy(func(g *fgraph, x string) string {
			x = g.op("Mul", []string{x, g.init("k", []int64{3}, []float64{1, 2, 3})})
			return g.op("Sub", []string{x, g.init("c", nil, []float64{4})})
		}), func(x []float64) []float64 { return []float64{x[0] - 4, 2*x[1] - 4, 3*x[2] - 4} }},
		{"scalar only", scaledBy(func(g *fgraph, x string) string {
			return g.op("Div", []string{x, g.init("k", nil, []float64{4})})
		}), func(x []float64) []float64 { return []float64{x[0] / 4, x[1] / 4, x[2] / 4} }},
		// a converter may compute a scaling from constants, which the
		// reader folds
		{"folded constants", scaledBy(func(g *fgraph, x string) string {
			two := g.op("Add", []string{g.init("a", []int64{3}, []float64{1, 1, 1}), g.init("b", nil, []float64{1})})
			x = g.op("Mul", []string{x, two})
			shift := g.op("Sub", []string{g.init("c", []int64{3}, []float64{3, 2, 1}), g.init("d", []int64{3}, []float64{1, 1, 1})})
			x = g.op("Sub", []string{x, shift})
			half := g.op("Div", []string{g.init("e", nil, []float64{1}), g.init("f", []int64{3}, []float64{2, 2, 2})})
			return g.op("Mul", []string{x, half})
		}), func(x []float64) []float64 { return []float64{(2*x[0] - 2) / 2, (2*x[1] - 1) / 2, 2 * x[2] / 2} }},
		{"constant node of an int", scaledBy(func(g *fgraph, x string) string {
			k := g.name("const")
			g.nodes = append(g.nodes, node{op: "Constant", outputs: []string{k}, attrs: []attr{ai("value_int", 3)}})
			return g.op("Mul", []string{x, k})
		}), func(x []float64) []float64 { return []float64{3 * x[0], 3 * x[1], 3 * x[2]} }},
		{"scaler with one offset", scaledBy(func(g *fgraph, x string) string {
			out := g.name("scaled")
			g.mlop("Scaler", []string{x}, []string{out}, afs("offset", []float64{1}), afs("scale", []float64{1, 2, 3}))
			return out
		}), func(x []float64) []float64 { return []float64{x[0] - 1, 2 * (x[1] - 1), 3 * (x[2] - 1)} }},
		{"scaler with one scale", scaledBy(func(g *fgraph, x string) string {
			out := g.name("scaled")
			g.mlop("Scaler", []string{x}, []string{out}, afs("offset", []float64{1, 2, 3}), afs("scale", []float64{2}))
			return out
		}), func(x []float64) []float64 { return []float64{2 * (x[0] - 1), 2 * (x[1] - 2), 2 * (x[2] - 3)} }},
		// without a known width the scalar waits for the width of the learner
		{"scalar of an unknown width", scaledWidth(0, func(g *fgraph, x string) string {
			return g.op("Mul", []string{x, g.init("k", nil, []float64{2})})
		}), func(x []float64) []float64 { return []float64{2 * x[0], 2 * x[1], 2 * x[2]} }},
	} {
		t.Run(c.name, func(t *testing.T) {
			for _, kind := range []string{"model", "regression"} {
				predict, _, err := readAs(kind, c.file)
				if err != nil {
					t.Fatalf("%s: %v", kind, err)
				}
				for _, x := range [][]float64{{0, 0, 0}, {1, 2, 3}, {-1.5, 0.25, 4}} {
					want := dot(c.scale(x))
					if got := predict(t, x)[0]; math.Abs(got-want) > 1e-5*(1+math.Abs(want)) {
						t.Fatalf("%s: input %v: got %v, want %v", kind, x, got, want)
					}
				}
			}
		})
	}
}

// TestReadPipelineRefusals reads graphs that gopher-learn cannot express.
func TestReadPipelineRefusals(t *testing.T) {
	four := []float64{1, 1, 1, 1}
	gemm := func(g *fgraph, x string, out int64) string {
		return g.op("Gemm", []string{x, g.init("w", []int64{out, 3}, make([]float64, 3*out)), g.init("b", []int64{out}, make([]float64, out))}, ai("transB", 1))
	}
	// network writes input [N, 3] → body → Gemm(1)
	network := func(body func(g *fgraph, x string) string) []byte {
		g := newFGraph()
		g.input("input", typeFloat, 3)
		h := body(g, "input")
		g.nodes = append(g.nodes, node{op: "Gemm", inputs: []string{h, g.init("w2", []int64{1, 4}, four)}, outputs: []string{"value"}, attrs: []attr{ai("transB", 1)}})
		g.output("value", typeFloat, 1)
		return g.bytes()
	}
	for _, c := range []struct {
		name, want string
		file       []byte
	}{
		{"divide by the input", "divides by the input", scaledBy(func(g *fgraph, x string) string {
			return g.op("Div", []string{g.init("c", []int64{3}, []float64{1, 2, 3}), x})
		})},
		{"text encoder", "encoders of text", scaledBy(func(g *fgraph, x string) string {
			out := g.name("enc")
			g.mlop("OneHotEncoder", []string{x}, []string{out})
			return out
		})},
		{"unknown operator", "is not supported here", scaledBy(func(g *fgraph, x string) string { return g.op("Celu", []string{x}) })},
		{"no learner", "has no learner", func() []byte {
			g := newFGraph()
			g.input("input", typeFloat, 3)
			g.nodes = append(g.nodes, node{op: "Add", inputs: []string{"input", g.init("c", []int64{3}, []float64{1, 2, 3})}, outputs: []string{"value"}})
			g.output("value", typeFloat, 3)
			return g.bytes()
		}()},
		{"constant first", "the input must be the first operand", func() []byte {
			g := newFGraph()
			g.input("input", typeFloat, 3)
			g.nodes = append(g.nodes, node{op: "MatMul", inputs: []string{g.init("w", []int64{1, 3}, []float64{1, 2, 3}), "input"}, outputs: []string{"value"}})
			g.output("value", typeFloat, 1)
			return g.bytes()
		}()},
		{"weight shape", "has a weight matrix of shape", func() []byte {
			g := newFGraph()
			g.input("input", typeFloat, 3)
			g.nodes = append(g.nodes, node{op: "Gemm", inputs: []string{"input", g.init("w", []int64{0, 3}, nil)}, outputs: []string{"value"}, attrs: []attr{ai("transB", 1)}})
			g.output("value", typeFloat, 1)
			return g.bytes()
		}()},
		{"transposed input", "transposes the input", func() []byte {
			g := newFGraph()
			g.input("input", typeFloat, 3)
			g.nodes = append(g.nodes, node{op: "Gemm", inputs: []string{"input", g.init("w", []int64{1, 3}, []float64{1, 2, 3})}, outputs: []string{"value"}, attrs: []attr{ai("transB", 1), ai("transA", 1)}})
			g.output("value", typeFloat, 1)
			return g.bytes()
		}()},
		{"batch norm after the last activation", "batch normalization after the activation of the last layer", func() []byte {
			g := newFGraph()
			g.input("input", typeFloat, 3)
			h := g.op("Relu", []string{gemm(g, "input", 4)})
			g.nodes = append(g.nodes, node{op: "BatchNormalization", inputs: []string{h, g.init("s", []int64{4}, four), g.init("b", []int64{4}, four), g.init("m", []int64{4}, four), g.init("v", []int64{4}, four)}, outputs: []string{"value"}})
			g.output("value", typeFloat, 4)
			return g.bytes()
		}()},
		{"batch norm width", "normalizes 3 values, the layer has 4 outputs", network(func(g *fgraph, x string) string {
			three := four[:3]
			return g.op("BatchNormalization", []string{gemm(g, x, 4), g.init("s", []int64{3}, three), g.init("b", []int64{3}, three), g.init("m", []int64{3}, three), g.init("v", []int64{3}, three)})
		})},
		{"layer norm after an activation", "gopher-learn layers are Gemm, LayerNormalization, activation", network(func(g *fgraph, x string) string {
			h := g.op("Relu", []string{gemm(g, x, 4)})
			return g.op("LayerNormalization", []string{h, g.init("g", []int64{4}, four)})
		})},
		{"layer norm without scale", "needs a scale", network(func(g *fgraph, x string) string {
			return g.op("LayerNormalization", []string{gemm(g, x, 4)})
		})},
		{"layer norm axis", "along axis 0", network(func(g *fgraph, x string) string {
			return g.op("LayerNormalization", []string{gemm(g, x, 4), g.init("g", []int64{4}, four)}, ai("axis", 0))
		})},
		{"zero scaling", "multiplies feature 1 by zero", scaledBy(func(g *fgraph, x string) string {
			return g.op("Mul", []string{x, g.init("k", []int64{3}, []float64{1, 0, 1})})
		})},
		{"result times zero", "multiplied by zero", withTail("Mul", []float64{0})},
		{"flatten axis", "flattens along axis 2", scaledBy(func(g *fgraph, x string) string { return g.op("Flatten", []string{x}, ai("axis", 2)) })},
		{"add of one operand", "has 1 inputs, want 2", scaledBy(func(g *fgraph, x string) string { return g.op("Add", []string{x}) })},
		{"too wide", "too wide", func() []byte {
			g := newFGraph()
			g.input("input", typeFloat, 1<<40)
			g.nodes = append(g.nodes, node{op: "Gemm", inputs: []string{"input", g.init("w", []int64{1, 3}, []float64{1, 2, 3})}, outputs: []string{"value"}, attrs: []attr{ai("transB", 1)}})
			g.output("value", typeFloat, 1)
			return g.bytes()
		}()},
		{"repeated feature names", "repeated name", func() []byte {
			g := newFGraph()
			g.input("input", typeFloat, 3)
			g.nodes = append(g.nodes, node{op: "Gemm", inputs: []string{"input", g.init("w", []int64{1, 3}, []float64{1, 2, 3})}, outputs: []string{"value"}, attrs: []attr{ai("transB", 1)}})
			g.output("value", typeFloat, 1)
			g.meta = [][2]string{{"features", `["a","a","b"]`}}
			return g.bytes()
		}()},
		{"layer norm on the output", "only have in hidden layers", func() []byte {
			g := newFGraph()
			g.input("input", typeFloat, 3)
			z := gemm(g, "input", 4)
			g.nodes = append(g.nodes, node{op: "LayerNormalization", inputs: []string{z, g.init("g", []int64{4}, four)}, outputs: []string{"value"}})
			g.output("value", typeFloat, 4)
			return g.bytes()
		}()},
		{"batch norm width after an activation", "normalizes 3 values, the layer has 4 outputs", network(func(g *fgraph, x string) string {
			h := g.op("Relu", []string{gemm(g, x, 4)})
			three := four[:3]
			return g.op("BatchNormalization", []string{h, g.init("s", []int64{3}, three), g.init("b", []int64{3}, three), g.init("m", []int64{3}, three), g.init("v", []int64{3}, three)})
		})},
		{"hidden softmax", "softmax is only allowed on the output layer", network(func(g *fgraph, x string) string {
			return g.op("Softmax", []string{gemm(g, x, 4)}, ai("axis", 1))
		})},
	} {
		t.Run(c.name, func(t *testing.T) {
			reader := "model"
			if c.name == "layer norm on the output" {
				reader = "network"
			}
			_, _, err := readAs(reader, c.file)
			if !errors.Is(err, ErrUnsupported) || !strings.Contains(err.Error(), c.want) {
				t.Fatalf("got %v, want %q", err, c.want)
			}
		})
	}
}

// TestReadNamedOutput reads the output named value among several float
// outputs.
func TestReadNamedOutput(t *testing.T) {
	g := newFGraph()
	g.input("input", typeFloat, 2)
	g.nodes = append(g.nodes,
		node{op: "Gemm", inputs: []string{"input", g.init("w", []int64{1, 2}, []float64{1, 2})}, outputs: []string{"value"}, attrs: []attr{ai("transB", 1)}},
		node{op: "Gemm", inputs: []string{"input", g.init("v", []int64{1, 2}, []float64{5, 5})}, outputs: []string{"debug"}, attrs: []attr{ai("transB", 1)}})
	g.output("debug", typeFloat, 1)
	g.output("value", typeFloat, 1)
	predict, _, err := readAs("regression", g.bytes())
	if err != nil {
		t.Fatal(err)
	}
	if got := predict(t, []float64{1, 1})[0]; math.Abs(got-3) > 1e-6 {
		t.Fatalf("got %v, want 3 from the output value", got)
	}
}

// TestReadAfterTrees reads nodes after a TreeEnsembleRegressor that
// gopher-learn cannot express.
func TestReadAfterTrees(t *testing.T) {
	// trees writes trees of targets scores → op
	trees := func(targets int, op, domain string, attrs ...attr) []byte {
		e := randomTrees(rand.New(rand.NewPCG(3, 4)), 3, 2, 3, targets, []string{"BRANCH_LEQ"}, func(t int) []int64 { return []int64{int64(t % targets)} })
		g := newFGraph()
		g.input("input", typeFloat, 3)
		g.mlop("TreeEnsembleRegressor", []string{"input"}, []string{"raw"}, append(e.attrs("target_"), ai("n_targets", int64(targets)))...)
		g.nodes = append(g.nodes, node{op: op, domain: domain, inputs: []string{"raw"}, outputs: []string{"value"}, attrs: attrs})
		g.output("value", typeFloat, int64(targets))
		return g.bytes()
	}
	for _, c := range []struct {
		name, want string
		file       []byte
	}{
		{"sigmoid of several scores", "sigmoid needs one raw score", trees(3, "Sigmoid", "")},
		{"softmax of one score", "softmax needs the raw scores", trees(1, "Softmax", "")},
		{"softmax along axis 0", "along axis 0", trees(3, "Softmax", "", ai("axis", 0))},
		{"zipmap of values", "needs probabilities", trees(1, "ZipMap", mlDomain)},
		{"normalizer of values", "only an L1 Normalizer of probabilities", trees(3, "Normalizer", mlDomain, as("norm", "L1"))},
	} {
		t.Run(c.name, func(t *testing.T) {
			_, _, err := readAs("model", c.file)
			if !errors.Is(err, ErrUnsupported) || !strings.Contains(err.Error(), c.want) {
				t.Fatalf("got %v, want %q", err, c.want)
			}
		})
	}
}

// TestReadBatchNormBetweenLayers reads two BatchNormalization nodes after an
// activation, which both fold into the next layer, and checks the result
// against the computation by hand.
func TestReadBatchNormBetweenLayers(t *testing.T) {
	g := newFGraph()
	g.input("input", typeFloat, 2)
	z := g.op("Gemm", []string{"input", g.init("w", []int64{2, 2}, []float64{1, -1, 0.5, 2}), g.init("b", []int64{2}, []float64{0.1, -0.2})}, ai("transB", 1))
	h := g.op("Tanh", []string{z})
	bn := func(x string, s, b, m, v []float64) string {
		return g.op("BatchNormalization", []string{x, g.init("s", []int64{2}, s), g.init("b", []int64{2}, b), g.init("m", []int64{2}, m), g.init("v", []int64{2}, v)})
	}
	h = bn(h, []float64{2, 0.5}, []float64{0.25, -1}, []float64{0.1, -0.3}, []float64{0.5, 2})
	h = bn(h, []float64{1.5, 1}, []float64{0, 0.5}, []float64{0.2, 0}, []float64{1, 0.25})
	g.nodes = append(g.nodes, node{op: "Gemm", inputs: []string{h, g.init("w2", []int64{1, 2}, []float64{0.75, -0.5}), g.init("b2", []int64{1}, []float64{0.3})}, outputs: []string{"value"}, attrs: []attr{ai("transB", 1)}})
	g.output("value", typeFloat, 1)
	predict, _, err := readAs("network", g.bytes())
	if err != nil {
		t.Fatal(err)
	}
	norm := func(x, s, b, m, v float64) float64 { return s*(x-m)/math.Sqrt(v+1e-5) + b }
	x := []float64{0.4, -0.7}
	h0 := math.Tanh(x[0] - x[1] + 0.1)
	h1 := math.Tanh(0.5*x[0] + 2*x[1] - 0.2)
	h0 = norm(norm(h0, 2, 0.25, 0.1, 0.5), 1.5, 0, 0.2, 1)
	h1 = norm(norm(h1, 0.5, -1, -0.3, 2), 1, 0.5, 0, 0.25)
	want := 0.75*h0 - 0.5*h1 + 0.3
	if got := predict(t, x); math.Abs(got[0]-want) > 1e-5 {
		t.Fatalf("got %v, want %v", got[0], want)
	}
}
