package onnx

import (
	"bytes"
	"errors"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/nn"
)

// foreign is a graph as another tool writes it, with a reference of what
// it computes.
type foreign struct {
	name    string
	file    []byte
	readers []string // the readers that read it; the others must refuse
	inputs  [][]float64
	ref     func(x []float64) []float64 // the value, or the probabilities
	check   func(t *testing.T, m *model.Model)
}

var allReaders = []string{"model", "network", "gbdt", "regression", "logistic"}

func foreignCases(t testing.TB) []foreign {
	var out []foreign
	rng := rand.New(rand.NewPCG(42, 42))

	{ // PyTorch: Linear → ReLU → Linear → Softmax, raw data, IR 7, opset 13
		g := newFGraph()
		g.ir, g.opsets = 7, map[string]int64{"": 13}
		w1, b1, w2, b2 := randoms(rng, 8*5, 0.5), randoms(rng, 8, 0.1), randoms(rng, 3*8, 0.5), randoms(rng, 3, 0.1)
		g.input("x", typeFloat, 5)
		h := g.op("Gemm", []string{"x", g.init("fc1.weight", []int64{8, 5}, w1), g.init("fc1.bias", []int64{8}, b1)}, af("alpha", 1), af("beta", 1), ai("transB", 1))
		h = g.op("Relu", []string{h})
		z := g.op("Gemm", []string{h, g.init("fc2.weight", []int64{3, 8}, w2), g.init("fc2.bias", []int64{3}, b2)}, ai("transB", 1))
		g.nodes = append(g.nodes, node{op: "Softmax", inputs: []string{z}, outputs: []string{"probs"}, attrs: []attr{ai("axis", 1)}})
		g.output("probs", typeFloat, 3)
		g.meta = [][2]string{{"labels", `["setosa","versicolor","virginica"]`}}
		out = append(out, foreign{name: "pytorch-mlp-softmax", file: g.bytes(), readers: []string{"model", "network"}, inputs: netRows(rng, 5),
			ref: func(x []float64) []float64 {
				return softmax(matmul(apply(matmul(x, w1, b1, 5, 8, true), relu), w2, b2, 8, 3, true))
			},
			check: func(t *testing.T, m *model.Model) {
				if !slices.Equal(m.Labels(), []string{"setosa", "versicolor", "virginica"}) || m.Columns[0].Name != "x0" || m.Learner() != model.Network {
					t.Fatalf("labels %v, columns %v, learner %v", m.Labels(), m.Columns, m.Learner())
				}
			}})
	}

	{ // MatMul + Add with weights from a transposed Constant node, Tanh,
		// Dropout, one sigmoid output and two labels in the metadata
		g := newFGraph()
		wt, b1, w2, b2 := randoms(rng, 6*4, 0.6), randoms(rng, 6, 0.1), randoms(rng, 6, 0.6), randoms(rng, 1, 0.1)
		g.input("features", typeFloat, 4)
		w1 := g.op("Transpose", []string{g.constNode([]int64{6, 4}, wt)}, ais("perm", []int64{1, 0}))
		h := g.op("MatMul", []string{"features", w1})
		h = g.op("Add", []string{h, g.init("b1", []int64{6}, b1)})
		h = g.op("Tanh", []string{h})
		h = g.op("Dropout", []string{h})
		z := g.op("MatMul", []string{h, g.init("w2", []int64{6, 1}, w2)})
		z = g.op("Add", []string{g.init("b2", []int64{1}, b2), z}) // the constant first
		p := g.op("Sigmoid", []string{z})
		g.nodes = append(g.nodes, node{op: "Identity", inputs: []string{p}, outputs: []string{"prob"}})
		g.output("prob", typeFloat, 1)
		g.meta = [][2]string{{"labels", `["no","yes"]`}, {"features", `["age","income","debt","years"]`}}
		out = append(out, foreign{name: "matmul-tanh-sigmoid-binary", file: g.bytes(), readers: []string{"model", "network"}, inputs: netRows(rng, 4),
			ref: func(x []float64) []float64 {
				h := apply(matmul(x, transpose(wt, 6, 4), b1, 4, 6, false), math.Tanh)
				p := sigmoid(matmul(h, w2, b2, 6, 1, false)[0])
				return []float64{1 - p, p}
			},
			check: func(t *testing.T, m *model.Model) {
				if m.Columns[1].Name != "income" || !slices.Equal(m.Labels(), []string{"no", "yes"}) {
					t.Fatalf("columns %v, labels %v", m.Columns, m.Labels())
				}
			}})
	}

	{ // scikit-learn MLPClassifier for two classes after a StandardScaler
		// written as Sub and Div: Sigmoid, then (1 - p, p) with Concat, and a
		// label output from ArgMax that the reader leaves out
		g := newFGraph()
		mean, std := randoms(rng, 3, 2), apply(randoms(rng, 3, 1), func(v float64) float64 { return f32(1 + math.Abs(v)) })
		w1, b1, w2, b2 := randoms(rng, 3*5, 0.7), randoms(rng, 5, 0.1), randoms(rng, 5, 0.7), randoms(rng, 1, 0.1)
		g.input("float_input", typeFloat, 3)
		x := g.op("Sub", []string{"float_input", g.init("mean", []int64{3}, mean)})
		x = g.op("Div", []string{x, g.init("scale", []int64{1, 3}, std)})
		h := g.op("Relu", []string{g.op("Add", []string{g.op("MatMul", []string{x, g.init("coef0", []int64{3, 5}, w1)}), g.init("icpt0", []int64{5}, b1)})})
		p := g.op("Sigmoid", []string{g.op("Add", []string{g.op("MatMul", []string{h, g.init("coef1", []int64{5, 1}, w2)}), g.init("icpt1", []int64{1}, b2)})})
		q := g.op("Sub", []string{g.init("one", []int64{1}, []float64{1}), p})
		g.nodes = append(g.nodes, node{op: "Concat", inputs: []string{q, p}, outputs: []string{"probabilities"}, attrs: []attr{ai("axis", 1)}})
		g.nodes = append(g.nodes, node{op: "ArgMax", inputs: []string{"probabilities"}, outputs: []string{"label"}, attrs: []attr{ai("axis", 1), ai("keepdims", 0)}})
		g.output("label", typeInt64, 0)
		g.output("probabilities", typeFloat, 2)
		out = append(out, foreign{name: "sklearn-mlp-binary", file: g.bytes(), readers: []string{"model", "network"}, inputs: netRows(rng, 3),
			ref: func(x []float64) []float64 {
				s := make([]float64, 3)
				for i := range s {
					s[i] = (x[i] - mean[i]) / std[i]
				}
				p := sigmoid(matmul(apply(matmul(s, w1, b1, 3, 5, false), relu), w2, b2, 5, 1, false)[0])
				return []float64{1 - p, p}
			},
			check: func(t *testing.T, m *model.Model) {
				if m.Scaler == nil || !slices.Equal(m.Labels(), []string{"0", "1"}) {
					t.Fatalf("scaler %v, labels %v", m.Scaler, m.Labels())
				}
			}})
	}

	{ // BatchNormalization on the input and after a layer, and the scaling
		// of a regression result
		g := newFGraph()
		bn := func(n int) (scale, bias, mean, variance []float64) {
			return randoms(rng, n, 1), randoms(rng, n, 0.2), randoms(rng, n, 0.5), apply(randoms(rng, n, 1), func(v float64) float64 { return f32(0.5 + v*v) })
		}
		s0, c0, m0, v0 := bn(4)
		w1, b1 := randoms(rng, 6*4, 0.5), randoms(rng, 6, 0.1)
		s1, c1, m1, v1 := bn(6)
		w2, b2 := randoms(rng, 6, 0.5), randoms(rng, 1, 0.1)
		g.input("input", typeFloat, 4)
		bnNode := func(x string, s, c, m, v []float64) string {
			n := int64(len(s))
			return g.op("BatchNormalization", []string{x, g.init("s", []int64{n}, s), g.init("c", []int64{n}, c), g.init("m", []int64{n}, m), g.init("v", []int64{n}, v)}, af("epsilon", 1e-3))
		}
		x := bnNode("input", s0, c0, m0, v0)
		h := g.op("Gemm", []string{x, g.init("w1", []int64{6, 4}, w1), g.init("b1", []int64{6}, b1)}, ai("transB", 1))
		h = g.op("Relu", []string{bnNode(h, s1, c1, m1, v1)})
		y := g.op("Gemm", []string{h, g.init("w2", []int64{1, 6}, w2), g.init("b2", []int64{1}, b2)}, ai("transB", 1))
		y = g.op("Mul", []string{y, g.init("k", nil, []float64{250})})
		y = g.op("Add", []string{y, g.init("d", nil, []float64{1000})})
		g.nodes = append(g.nodes, node{op: "Identity", inputs: []string{y}, outputs: []string{"price"}})
		g.output("price", typeFloat, 1)
		g.meta = [][2]string{{"target", "price"}}
		norm := func(x, s, c, m, v []float64) []float64 {
			out := make([]float64, len(x))
			for i := range x {
				out[i] = (x[i]-m[i])/math.Sqrt(v[i]+1e-3)*s[i] + c[i]
			}
			return out
		}
		out = append(out, foreign{name: "batchnorm-target-scaling", file: g.bytes(), readers: []string{"model", "network"}, inputs: netRows(rng, 4),
			ref: func(x []float64) []float64 {
				h := apply(norm(matmul(norm(x, s0, c0, m0, v0), w1, b1, 4, 6, true), s1, c1, m1, v1), relu)
				return []float64{250*matmul(h, w2, b2, 6, 1, true)[0] + 1000}
			},
			check: func(t *testing.T, m *model.Model) {
				if m.TargetScaler == nil || m.Target != "price" || m.Task != nn.Regression {
					t.Fatalf("target scaler %v, target %q", m.TargetScaler, m.Target)
				}
			}})
	}

	{ // a double input and double weights, Gemm with alpha, beta and no
		// transposition, layer normalization, half-precision weights
		g := newFGraph()
		w1, b1 := randoms(rng, 4*6, 0.5), randoms(rng, 6, 0.1) // w1 is [4, 6]
		gain, shift := randoms(rng, 6, 1), randoms(rng, 6, 0.2)
		w2 := make([]float64, 6*3)
		for i := range w2 {
			w2[i] = half(toHalf(rng.NormFloat64() * 0.5))
		}
		b2 := randoms(rng, 3, 0.1)
		g.input("x", typeDouble, 4)
		g.inits = append(g.inits, doubleTensor("w1", []int64{4, 6}, w1), doubleTensor("b1", []int64{1, 6}, b1))
		h := g.op("Gemm", []string{"x", "w1", "b1"}, af("alpha", 0.5), af("beta", 2))
		h = g.op("LayerNormalization", []string{h, g.init("gain", []int64{6}, gain), g.init("shift", []int64{6}, shift)}, ai("axis", -1), af("epsilon", 1e-5))
		h = g.op("Sigmoid", []string{h})
		g.inits = append(g.inits, rawTensor("w2", []int64{3, 6}, typeFloat16, w2))
		z := g.op("Gemm", []string{h, "w2", g.init("b2", []int64{3}, b2)}, ai("transB", 1))
		g.nodes = append(g.nodes, node{op: "Softmax", inputs: []string{z}, outputs: []string{"output"}, attrs: []attr{ai("axis", -1)}})
		g.output("output", typeDouble, 3)
		out = append(out, foreign{name: "double-layernorm-half", file: g.bytes(), readers: []string{"model", "network"}, inputs: netRows(rng, 4),
			ref: func(x []float64) []float64 {
				h := matmul(x, apply(w1, func(v float64) float64 { return 0.5 * v }), apply(b1, func(v float64) float64 { return 2 * v }), 4, 6, false)
				h = apply(layerNorm(h, gain, shift), sigmoid)
				return softmax(matmul(h, w2, b2, 6, 3, true))
			}})
	}

	{ // ai.onnx.ml Scaler and LinearRegressor (scikit-learn)
		g := newFGraph()
		offset, scale := randoms(rng, 3, 3), apply(randoms(rng, 3, 1), func(v float64) float64 { return f32(0.5 + math.Abs(v)) })
		coef, icpt := randoms(rng, 3, 2), randoms(rng, 1, 1)
		g.input("float_input", typeFloat, 3)
		g.mlop("Scaler", []string{"float_input"}, []string{"scaled"}, afs("offset", offset), afs("scale", scale))
		g.mlop("LinearRegressor", []string{"scaled"}, []string{"variable"}, afs("coefficients", coef), afs("intercepts", icpt))
		g.output("variable", typeFloat, 1)
		out = append(out, foreign{name: "sklearn-scaler-linear-regression", file: g.bytes(), readers: []string{"model", "network", "regression"}, inputs: netRows(rng, 3),
			ref: func(x []float64) []float64 {
				s := icpt[0]
				for i := range x {
					s += coef[i] * (x[i] - offset[i]) * scale[i]
				}
				return []float64{s}
			},
			check: func(t *testing.T, m *model.Model) {
				if m.Learner() != model.Linear || m.Scaler == nil {
					t.Fatalf("learner %v, scaler %v", m.Learner(), m.Scaler)
				}
			}})
	}

	{ // LinearClassifier with softmax for three classes with names, and
		// ZipMap
		g := newFGraph()
		coef, icpt := randoms(rng, 3*4, 1), randoms(rng, 3, 0.5)
		g.input("x", typeFloat, 4)
		g.mlop("LinearClassifier", []string{"x"}, []string{"label", "scores"}, afs("coefficients", coef), afs("intercepts", icpt),
			ass("classlabels_strings", []string{"red", "green", "blue"}), as("post_transform", "SOFTMAX"), ai("multi_class", 1))
		g.mlop("ZipMap", []string{"scores"}, []string{"output_probability"}, ass("classlabels_strings", []string{"red", "green", "blue"}))
		g.output("label", typeString, 0)
		g.sequenceOutput("output_probability")
		out = append(out, foreign{name: "sklearn-logistic-3-classes-zipmap", file: g.bytes(), readers: []string{"model", "network", "logistic"}, inputs: netRows(rng, 4),
			ref: func(x []float64) []float64 { return softmax(matmul(x, coef, icpt, 4, 3, true)) },
			check: func(t *testing.T, m *model.Model) {
				if !slices.Equal(m.Labels(), []string{"red", "green", "blue"}) || m.Learner() != model.Linear {
					t.Fatalf("labels %v", m.Labels())
				}
			}})
	}

	{ // binary LinearClassifier as scikit-learn writes it: rows -w and w,
		// LOGISTIC, then an L1 Normalizer
		g := newFGraph()
		w, b := randoms(rng, 3, 1), randoms(rng, 1, 0.5)
		coef := append(apply(w, func(v float64) float64 { return -v }), w...)
		g.input("x", typeFloat, 3)
		g.mlop("LinearClassifier", []string{"x"}, []string{"label", "raw"}, afs("coefficients", coef), afs("intercepts", []float64{-b[0], b[0]}),
			ais("classlabels_ints", []int64{0, 1}), as("post_transform", "LOGISTIC"))
		g.mlop("Normalizer", []string{"raw"}, []string{"probabilities"}, as("norm", "L1"))
		g.output("label", typeInt64, 0)
		g.output("probabilities", typeFloat, 2)
		out = append(out, foreign{name: "sklearn-logistic-binary", file: g.bytes(), readers: []string{"model", "network", "logistic"}, inputs: netRows(rng, 3),
			ref: func(x []float64) []float64 {
				p := sigmoid(matmul(x, w, b, 3, 1, true)[0])
				return []float64{1 - p, p}
			}})
	}

	{ // binary LinearClassifier with one row and integer labels
		g := newFGraph()
		w, b := randoms(rng, 2, 1), randoms(rng, 1, 0.5)
		g.input("x", typeFloat, 2)
		g.mlop("LinearClassifier", []string{"x"}, []string{"label", "probabilities"}, afs("coefficients", w), afs("intercepts", b),
			ais("classlabels_ints", []int64{3, 7}), as("post_transform", "LOGISTIC"))
		g.output("label", typeInt64, 0)
		g.output("probabilities", typeFloat, 2)
		out = append(out, foreign{name: "linear-classifier-one-row", file: g.bytes(), readers: []string{"model", "network", "logistic"}, inputs: netRows(rng, 2),
			ref: func(x []float64) []float64 {
				p := sigmoid(matmul(x, w, b, 2, 1, true)[0])
				return []float64{1 - p, p}
			},
			check: func(t *testing.T, m *model.Model) {
				if !slices.Equal(m.Labels(), []string{"3", "7"}) {
					t.Fatalf("labels %v", m.Labels())
				}
			}})
	}

	{ // one Gemm, read as a linear model because the metadata says so
		g := newFGraph()
		w, b := randoms(rng, 3, 2), randoms(rng, 1, 1)
		g.input("input", typeFloat, 3)
		g.nodes = append(g.nodes, node{op: "Gemm", inputs: []string{"input", g.init("w", []int64{1, 3}, w), g.init("b", []int64{1}, b)}, outputs: []string{"value"}, attrs: []attr{ai("transB", 1)}})
		g.output("value", typeFloat, 1)
		g.meta = [][2]string{{"learner", "linear"}, {"features", `["a","b","c"]`}, {"target", "y"}}
		out = append(out, foreign{name: "gemm-linear-metadata", file: g.bytes(), readers: []string{"model", "network", "regression"}, inputs: netRows(rng, 3),
			ref: func(x []float64) []float64 { return matmul(x, w, b, 3, 1, true) },
			check: func(t *testing.T, m *model.Model) {
				if m.Learner() != model.Linear || m.Target != "y" || m.Linear.Features[2] != "c" {
					t.Fatalf("learner %v, target %q", m.Learner(), m.Target)
				}
			}})
	}

	// tree ensembles
	treeCase := func(name string, e *onnxTrees, build func(g *fgraph, e *onnxTrees), ref func(s []float64) []float64, d int, check func(t *testing.T, m *model.Model)) {
		g := newFGraph()
		g.input("input", typeFloat, int64(d))
		build(g, e)
		out = append(out, foreign{name: name, file: g.bytes(), readers: []string{"model", "gbdt"}, inputs: gridRows(rng, 200, d),
			ref: func(x []float64) []float64 { return ref(e.scores(x)) }, check: check})
	}
	identity := func(s []float64) []float64 { return s }

	{ // a random forest regressor: AVERAGE
		e := randomTrees(rng, 7, 3, 4, 1, []string{"BRANCH_LEQ"}, func(int) []int64 { return []int64{0} })
		e.average = true
		treeCase("random-forest-regressor", e, func(g *fgraph, e *onnxTrees) {
			g.mlop("TreeEnsembleRegressor", []string{"input"}, []string{"variable"}, append(e.attrs("target_"), ai("n_targets", 1), as("aggregate_function", "AVERAGE"))...)
			g.output("variable", typeFloat, 1)
		}, identity, 4, func(t *testing.T, m *model.Model) {
			if m.Learner() != model.Trees || len(m.Trees.Trees) != 7 {
				t.Fatalf("learner %v", m.Learner())
			}
		})
	}
	{ // every comparison, scaling before the trees and after them
		e := randomTrees(rng, 12, 4, 3, 1, []string{"BRANCH_LEQ", "BRANCH_LT", "BRANCH_GTE", "BRANCH_GT"}, func(int) []int64 { return []int64{0} })
		e.base = []float64{0.5}
		// the trees see x' = (x - 1) · 2: thresholds on a grid of quarters
		// for x' are on a grid of eighths for x
		g := newFGraph()
		g.input("input", typeFloat, 3)
		x := g.op("Sub", []string{"input", g.init("o", nil, []float64{1})})
		x = g.op("Mul", []string{x, g.init("f", []int64{3}, []float64{2, 2, 2})})
		g.mlop("TreeEnsembleRegressor", []string{x}, []string{"raw"}, e.attrs("target_")...)
		y := g.op("Mul", []string{"raw", g.init("k", nil, []float64{-3})})
		g.nodes = append(g.nodes, node{op: "Add", inputs: []string{y, g.init("d", nil, []float64{7})}, outputs: []string{"value"}})
		g.output("value", typeFloat, 1)
		rows := gridRows(rng, 300, 3)
		for _, r := range rows {
			for j := range r {
				r[j] = r[j]/2 + 1 // on the grid of x
			}
		}
		out = append(out, foreign{name: "trees-every-mode-scaled", file: g.bytes(), readers: []string{"model", "gbdt"}, inputs: rows,
			ref: func(x []float64) []float64 {
				s := make([]float64, 3)
				for i := range s {
					s[i] = (f32(x[i]) - 1) * 2
				}
				return []float64{-3*e.scores(s)[0] + 7}
			},
			check: func(t *testing.T, m *model.Model) {
				if m.Scaler == nil || m.Scaler.Factor[0] != 2 || m.Scaler.Offset[0] != 1 {
					t.Fatalf("scaler %+v", m.Scaler)
				}
			}})
	}
	{ // a binary gradient-boosted classifier (scikit-learn, XGBoost): one
		// score with LOGISTIC, integer labels, ZipMap
		e := randomTrees(rng, 10, 3, 5, 1, []string{"BRANCH_LEQ"}, func(int) []int64 { return []int64{0} })
		e.base = []float64{-0.3}
		treeCase("gb-classifier-binary", e, func(g *fgraph, e *onnxTrees) {
			g.mlop("TreeEnsembleClassifier", []string{"input"}, []string{"output_label", "probability_tensor"},
				append(e.attrs("class_"), ais("classlabels_int64s", []int64{0, 1}), as("post_transform", "LOGISTIC"))...)
			g.mlop("ZipMap", []string{"probability_tensor"}, []string{"output_probability"}, ais("classlabels_int64s", []int64{0, 1}))
			g.output("output_label", typeInt64, 0)
			g.sequenceOutput("output_probability")
		}, func(s []float64) []float64 { p := sigmoid(s[0]); return []float64{1 - p, p} }, 5, nil)
	}
	{ // three classes with softmax: trees for one class each, and trees
		// with weights for all classes
		e := randomTrees(rng, 9, 3, 4, 3, []string{"BRANCH_LEQ", "BRANCH_LT"}, func(t int) []int64 {
			if t%4 == 3 {
				return []int64{0, 1, 2}
			}
			return []int64{int64(t % 3)}
		})
		e.base = []float64{0.1, -0.2, 0.3}
		treeCase("gb-classifier-3-classes", e, func(g *fgraph, e *onnxTrees) {
			g.mlop("TreeEnsembleClassifier", []string{"input"}, []string{"label", "probabilities"},
				append(e.attrs("class_"), ass("classlabels_strings", []string{"low", "mid", "high"}), as("post_transform", "SOFTMAX"))...)
			g.output("label", typeString, 0)
			g.output("probabilities", typeFloat, 3)
		}, softmax, 4, func(t *testing.T, m *model.Model) {
			if !slices.Equal(m.Labels(), []string{"low", "mid", "high"}) || m.Trees.Outputs != 3 {
				t.Fatalf("labels %v", m.Labels())
			}
		})
	}
	{ // two classes with softmax and weights for both
		e := randomTrees(rng, 6, 2, 3, 2, []string{"BRANCH_LEQ"}, func(int) []int64 { return []int64{0, 1} })
		e.base = []float64{0.2, -0.1}
		treeCase("classifier-softmax-two-classes", e, func(g *fgraph, e *onnxTrees) {
			g.mlop("TreeEnsembleClassifier", []string{"input"}, []string{"label", "probabilities"},
				append(e.attrs("class_"), ass("classlabels_strings", []string{"a", "b"}), as("post_transform", "SOFTMAX"))...)
			g.output("label", typeString, 0)
			g.output("probabilities", typeFloat, 2)
		}, softmax, 3, nil)
	}
	{ // a regressor with a sigmoid and (1 - p, p), labels in the metadata
		e := randomTrees(rng, 5, 3, 3, 1, []string{"BRANCH_GT"}, func(int) []int64 { return []int64{0} })
		treeCase("regressor-sigmoid-binary", e, func(g *fgraph, e *onnxTrees) {
			g.mlop("TreeEnsembleRegressor", []string{"input"}, []string{"raw"}, e.attrs("target_")...)
			p := g.op("Sigmoid", []string{"raw"})
			q := g.op("Sub", []string{g.init("one", []int64{1}, []float64{1}), p})
			g.nodes = append(g.nodes, node{op: "Concat", inputs: []string{q, p}, outputs: []string{"probabilities"}, attrs: []attr{ai("axis", -1)}})
			g.output("probabilities", typeFloat, 2)
			g.meta = [][2]string{{"labels", `["stay","churn"]`}}
		}, func(s []float64) []float64 { p := sigmoid(s[0]); return []float64{1 - p, p} }, 3, func(t *testing.T, m *model.Model) {
			if !slices.Equal(m.Labels(), []string{"stay", "churn"}) {
				t.Fatalf("labels %v", m.Labels())
			}
		})
	}
	{ // thresholds and weights as double tensors (ai.onnx.ml opset 3)
		e := randomTrees(rng, 4, 3, 2, 1, []string{"BRANCH_LT", "BRANCH_LEQ"}, func(int) []int64 { return []int64{0} })
		for i := range e.values {
			if e.modes[i] != "LEAF" {
				e.values[i] += 1e-9 // not a float32
			}
		}
		g := newFGraph()
		g.input("input", typeDouble, 2)
		attrs := e.attrs("target_")
		var kept []attr
		for _, a := range attrs {
			if a.name != "nodes_values" && a.name != "target_weights" {
				kept = append(kept, a)
			}
		}
		g.mlop("TreeEnsembleRegressor", []string{"input"}, []string{"value"}, kept...)
		g.output("value", typeDouble, 1)
		f := g.bytes()
		// add the _as_tensor attributes by hand
		f = withTensorAttrs(t, f, map[string][]float64{"nodes_values_as_tensor": e.values, "target_weights_as_tensor": e.weights})
		rows := gridRows(rng, 200, 2)
		for i, r := range rows {
			if i%3 == 0 {
				r[0] = e.values[slices.IndexFunc(e.modes, func(m string) bool { return m != "LEAF" })] // exactly on a threshold
			}
		}
		out = append(out, foreign{name: "trees-double-thresholds", file: f, readers: []string{"model", "gbdt"}, inputs: rows,
			ref: func(x []float64) []float64 { return doubleScores(e, x) }})
	}
	{ // IR version 3: the initializers are listed as inputs, too
		g := newFGraph()
		g.ir, g.opsets = 3, map[string]int64{"": 9}
		w, b := randoms(rng, 2*3, 1), randoms(rng, 2, 0.1)
		g.input("data", typeFloat, 3)
		wn, bn := g.init("W", []int64{2, 3}, w), g.init("B", []int64{2}, b)
		g.inputs = append(g.inputs, valueInfo{name: wn, elem: typeFloat, width: 3}.encode(), valueInfo{name: bn, elem: typeFloat}.encode())
		z := g.op("Gemm", []string{"data", wn, bn}, ai("transB", 1))
		g.nodes = append(g.nodes, node{op: "Softmax", inputs: []string{z}, outputs: []string{"prob"}})
		g.output("prob", typeFloat, 2)
		out = append(out, foreign{name: "ir3-initializers-as-inputs", file: g.bytes(), readers: []string{"model", "network", "logistic"}, inputs: netRows(rng, 3),
			ref: func(x []float64) []float64 { return softmax(matmul(x, w, b, 3, 2, true)) }})
	}
	{ // operators that change nothing, constants computed from Constant
		// nodes (value_floats, value_float, value_ints) with Reshape and
		// Unsqueeze, an affine map between two layers, and the scaling of
		// the result with Div and a reversed Sub
		g := newFGraph()
		w1, b1, w2 := randoms(rng, 2*3, 1), randoms(rng, 1, 0.5), randoms(rng, 2, 1)
		v := []float64{0.5, -0.5} // value_ints {1, -1} times 0.5
		g.input("input", typeFloat, 3)
		x := g.op("Flatten", []string{"input"}, ai("axis", 1))
		x = g.op("Cast", []string{x}, ai("to", typeFloat))
		x = g.op("Reshape", []string{x, g.init("shape", []int64{2}, []float64{-1, 3})})
		cw := g.name("const")
		g.nodes = append(g.nodes, node{op: "Constant", outputs: []string{cw}, attrs: []attr{afs("value_floats", w1)}})
		wr := g.op("Reshape", []string{cw, g.init("shape", []int64{2}, []float64{2, -1})})
		cb := g.name("const")
		g.nodes = append(g.nodes, node{op: "Constant", outputs: []string{cb}, attrs: []attr{af("value_float", b1[0])}})
		br := g.op("Unsqueeze", []string{cb, g.init("axes", []int64{1}, []float64{0})})
		h := g.op("Gemm", []string{x, wr, br}, ai("transB", 1))
		h = g.op("Mul", []string{h, g.init("two", nil, []float64{2})})
		cv := g.name("const")
		g.nodes = append(g.nodes, node{op: "Constant", outputs: []string{cv}, attrs: []attr{ais("value_ints", []int64{1, -1})}})
		h = g.op("Sub", []string{h, g.op("Mul", []string{cv, g.init("half", nil, []float64{0.5})})})
		y := g.op("MatMul", []string{h, g.init("w2", []int64{2, 1}, w2)})
		y = g.op("Div", []string{y, g.init("four", nil, []float64{4})})
		y = g.op("Sub", []string{g.init("ten", nil, []float64{10}), y})
		g.nodes = append(g.nodes, node{op: "Identity", inputs: []string{y}, outputs: []string{"value"}})
		g.output("value", typeFloat, 1)
		out = append(out, foreign{name: "noops-constants-affine", file: g.bytes(), readers: []string{"model", "network"}, inputs: netRows(rng, 3),
			ref: func(x []float64) []float64 {
				h := matmul(x, w1, []float64{b1[0], b1[0]}, 3, 2, true)
				for i := range h {
					h[i] = 2*h[i] - v[i]
				}
				return []float64{10 - matmul(h, w2, nil, 2, 1, false)[0]/4}
			},
			check: func(t *testing.T, m *model.Model) {
				if m.TargetScaler == nil || m.TargetScaler.Factor[0] != -4 || m.TargetScaler.Offset[0] != 10 {
					t.Fatalf("target scaler %+v", m.TargetScaler)
				}
			}})
	}
	return out
}

func netRows(rng *rand.Rand, d int) [][]float64 {
	out := make([][]float64, 60)
	for i := range out {
		out[i] = randoms(rng, d, 1.5)
	}
	return out
}

func transpose(w []float64, rows, cols int) []float64 {
	out := make([]float64, len(w))
	for r := range rows {
		for c := range cols {
			out[c*rows+r] = w[r*cols+c]
		}
	}
	return out
}

// doubleScores evaluates trees on double inputs, as a runtime does for a
// double model.
func doubleScores(e *onnxTrees, x []float64) []float64 {
	c := *e
	return c.scoresWith(x, func(v float64) float64 { return v })
}

// withTensorAttrs adds double tensor attributes to the first node with the
// domain ai.onnx.ml.
func withTensorAttrs(t testing.TB, file []byte, attrs map[string][]float64) []byte {
	t.Helper()
	tensors := map[string]buf{}
	for k, v := range attrs {
		tensors[k] = doubleTensor("", []int64{int64(len(v))}, v)
	}
	return withTensors(t, file, tensors)
}

// withTensors adds tensor attributes to the first ai.onnx.ml node.
func withTensors(t testing.TB, file []byte, attrs map[string]buf) []byte {
	t.Helper()
	// The graph (field 7) and its first ai.onnx.ml node (field 1) are
	// encoded again with the attributes added.
	var out buf
	w := wire{b: file}
	for {
		f, typ, ok := w.next()
		if !ok {
			break
		}
		if f != 7 {
			copyField(&out, &w, f, typ)
			continue
		}
		var gb buf
		gw := wire{b: w.bytes()}
		done := false
		for {
			gf, gt, ok := gw.next()
			if !ok {
				break
			}
			if gf != 1 || done {
				copyField(&gb, &gw, gf, gt)
				continue
			}
			nb := buf(slices.Clone(gw.bytes()))
			n, err := pbNode(nb)
			if err != nil {
				t.Fatal(err)
			}
			if n.domain == mlDomain {
				names := make([]string, 0, len(attrs))
				for k := range attrs {
					names = append(names, k)
				}
				slices.Sort(names)
				for _, k := range names {
					var a buf
					a.string(1, k)
					a.message(5, attrs[k])
					a.int(20, 4)
					nb.message(5, a)
				}
				done = true
			}
			gb.message(1, nb)
		}
		out.message(7, gb)
	}
	return out
}

func copyField(to *buf, w *wire, f, typ int) {
	switch typ {
	case 0:
		to.int(f, int64(w.uvarint()))
	case 2:
		to.bytes(f, w.bytes())
	case 5:
		to.tag(f, 5)
		*to = binary32(*to, w.fixed32())
	case 1:
		to.tag(f, 1)
		*to = binary64(*to, w.fixed64())
	}
}

func binary32(b buf, v uint32) buf { return append(b, byte(v), byte(v>>8), byte(v>>16), byte(v>>24)) }
func binary64(b buf, v uint64) buf {
	return binary32(binary32(b, uint32(v)), uint32(v>>32))
}

// TestReadForeign reads graphs as other tools write them.
func TestReadForeign(t *testing.T) {
	for _, c := range foreignCases(t) {
		t.Run(c.name, func(t *testing.T) {
			var worst float64
			for _, kind := range allReaders {
				predict, m, err := readAs(kind, c.file)
				if !slices.Contains(c.readers, kind) {
					if !errors.Is(err, ErrUnsupported) {
						t.Fatalf("%s: read, want ErrUnsupported (err %v)", kind, err)
					}
					continue
				}
				if err != nil {
					t.Fatalf("%s: %v", kind, err)
				}
				for _, x := range c.inputs {
					want := c.ref(x)
					got := predict(t, x)
					d := relDiff(t, got, want)
					if d > 1e-5 {
						t.Fatalf("%s: input %v: got %v, want %v", kind, x, got, want)
					}
					worst = max(worst, d)
				}
				if m != nil && c.check != nil {
					c.check(t, m)
				}
			}
			t.Logf("%s: largest relative difference %.2g", c.name, worst)
		})
	}
}

// readAs reads a file with one of the readers and returns a prediction
// function giving the value or the probabilities.
func readAs(kind string, file []byte) (func(testing.TB, []float64) []float64, *model.Model, error) {
	r := bytes.NewReader(file)
	switch kind {
	case "model":
		m, err := ReadModel(r)
		if err != nil {
			return nil, nil, err
		}
		return func(t testing.TB, x []float64) []float64 { v, _ := predictModel(t, m, x); return v }, m, nil
	case "network":
		n, err := ReadNetwork(r)
		if err != nil {
			return nil, nil, err
		}
		return func(t testing.TB, x []float64) []float64 {
			o, err := n.Predict(x)
			if err != nil {
				t.Fatal(err)
			}
			return o
		}, nil, nil
	case "gbdt":
		m, err := ReadGBDT(r)
		if err != nil {
			return nil, nil, err
		}
		return func(t testing.TB, x []float64) []float64 {
			if m.Task == nn.Regression {
				v, _ := m.Predict(x)
				return []float64{v}
			}
			p, _ := m.Probabilities(x)
			return p
		}, nil, nil
	case "regression":
		m, err := ReadRegression(r)
		if err != nil {
			return nil, nil, err
		}
		return func(t testing.TB, x []float64) []float64 { v, _ := m.Predict(x); return []float64{v} }, nil, nil
	case "logistic":
		m, err := ReadLogistic(r)
		if err != nil {
			return nil, nil, err
		}
		return func(t testing.TB, x []float64) []float64 { p, _ := m.Probabilities(x); return p }, nil, nil
	}
	panic(kind)
}
