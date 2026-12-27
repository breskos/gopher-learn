package onnx

import (
	"bytes"
	"errors"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/linear"
)

// dense builds input [N, 3] → Gemm(4) → act → Gemm(k) and lets edit
// change the graph before the output is added.
func denseGraph(act string, k int64, edit func(g *fgraph, h string) string) []byte {
	rng := rand.New(rand.NewPCG(1, 2))
	g := newFGraph()
	g.input("input", typeFloat, 3)
	h := g.op("Gemm", []string{"input", g.init("w", []int64{4, 3}, randoms(rng, 12, 1)), g.init("b", []int64{4}, randoms(rng, 4, 1))}, ai("transB", 1))
	if act != "" {
		h = g.op(act, []string{h})
	}
	if edit != nil {
		h = edit(g, h)
	}
	z := g.op("Gemm", []string{h, g.init("w", []int64{k, 4}, randoms(rng, int(4*k), 1)), g.init("b", []int64{k}, randoms(rng, int(k), 1))}, ai("transB", 1))
	g.nodes = append(g.nodes, node{op: "Identity", inputs: []string{z}, outputs: []string{"value"}})
	g.output("value", typeFloat, k)
	return g.bytes()
}

func treeGraph(op string, extra ...attr) []byte {
	e := randomTrees(rand.New(rand.NewPCG(3, 4)), 3, 2, 3, 3, []string{"BRANCH_LEQ"}, func(int) []int64 { return []int64{0, 1, 2} })
	g := newFGraph()
	g.input("input", typeFloat, 3)
	prefix := "target_"
	if op == "TreeEnsembleClassifier" {
		prefix = "class_"
		extra = append(extra, ass("classlabels_strings", []string{"a", "b", "c"}))
		g.mlop(op, []string{"input"}, []string{"label", "probabilities"}, append(e.attrs(prefix), extra...)...)
		g.output("label", typeString, 0)
		g.output("probabilities", typeFloat, 3)
	} else {
		g.mlop(op, []string{"input"}, []string{"value"}, append(e.attrs(prefix), extra...)...)
		g.output("value", typeFloat, 1)
	}
	return g.bytes()
}

// scaled writes input → op(input, constant) → Gemm for three features.
func scaled(op string, dims []int64, v []float64) []byte {
	g := newFGraph()
	g.input("input", typeFloat, 3)
	x := g.op(op, []string{"input", g.init("c", dims, v)})
	g.nodes = append(g.nodes, node{op: "Gemm", inputs: []string{x, g.init("w", []int64{1, 3}, []float64{1, 2, 3})}, outputs: []string{"value"}, attrs: []attr{ai("transB", 1)}})
	g.output("value", typeFloat, 1)
	return g.bytes()
}

// withTail writes input → Gemm → op(result, constant).
func withTail(op string, v []float64) []byte {
	rng := rand.New(rand.NewPCG(1, 2))
	g := newFGraph()
	g.input("input", typeFloat, 3)
	h := g.op("Gemm", []string{"input", g.init("w", []int64{1, 3}, randoms(rng, 3, 1))}, ai("transB", 1))
	g.nodes = append(g.nodes, node{op: op, inputs: []string{h, g.init("k", []int64{int64(len(v))}, v)}, outputs: []string{"value"}})
	g.output("value", typeFloat, 1)
	return g.bytes()
}

// withNode is a LinearClassifier followed by an ai.onnx.ml node.
func withNode(op string, attrs ...attr) []byte {
	rng := rand.New(rand.NewPCG(3, 3))
	g := newFGraph()
	g.input("x", typeFloat, 2)
	g.mlop("LinearClassifier", []string{"x"}, []string{"label", "p"}, afs("coefficients", randoms(rng, 6, 1)), afs("intercepts", randoms(rng, 3, 1)),
		ass("classlabels_strings", []string{"a", "b", "c"}), as("post_transform", "SOFTMAX"))
	g.mlop(op, []string{"p"}, []string{"probabilities"}, attrs...)
	g.output("label", typeString, 0)
	g.output("probabilities", typeFloat, 3)
	return g.bytes()
}

func TestReadUnsupported(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 6))
	two := newFGraph()
	two.input("a", typeFloat, 2)
	two.input("b", typeFloat, 2)
	two.nodes = append(two.nodes, node{op: "Add", inputs: []string{"a", "b"}, outputs: []string{"value"}})
	two.output("value", typeFloat, 2)

	rank3 := newFGraph()
	var shape buf
	for _, d := range []int64{1, 2, 3} {
		var dim buf
		dim.int(1, d)
		shape.message(1, dim)
	}
	var tt buf
	tt.int(1, typeFloat)
	tt.message(2, shape)
	var tp buf
	tp.message(1, tt)
	var vi buf
	vi.string(1, "images")
	vi.message(2, tp)
	rank3.inputs = append(rank3.inputs, vi)
	rank3.output("images", typeFloat, 3)

	residual := newFGraph()
	residual.input("input", typeFloat, 3)
	h := residual.op("Gemm", []string{"input", residual.init("w", []int64{3, 3}, randoms(rng, 9, 1)), residual.init("b", []int64{3}, randoms(rng, 3, 1))}, ai("transB", 1))
	residual.nodes = append(residual.nodes, node{op: "Add", inputs: []string{h, "input"}, outputs: []string{"value"}})
	residual.output("value", typeFloat, 3)

	external := newFGraph()
	external.input("input", typeFloat, 2)
	var ext buf
	ext.packedInts(1, []int64{1, 2})
	ext.int(2, typeFloat)
	ext.string(8, "w")
	ext.int(14, 1) // data_location EXTERNAL
	external.inits = append(external.inits, ext)
	external.nodes = append(external.nodes, node{op: "Gemm", inputs: []string{"input", "w"}, outputs: []string{"value"}, attrs: []attr{ai("transB", 1)}})
	external.output("value", typeFloat, 1)

	msDomain := newFGraph()
	msDomain.input("input", typeFloat, 2)
	msDomain.nodes = append(msDomain.nodes, node{op: "FusedGemm", domain: "com.microsoft", inputs: []string{"input"}, outputs: []string{"value"}})
	msDomain.output("value", typeFloat, 1)

	linearClassifier := func(post string, labels int, rows int) []byte {
		g := newFGraph()
		g.input("x", typeFloat, 2)
		ls := []string{"a", "b", "c", "d"}[:labels]
		g.mlop("LinearClassifier", []string{"x"}, []string{"label", "probabilities"}, afs("coefficients", randoms(rng, 2*rows, 1)), afs("intercepts", randoms(rng, rows, 1)),
			ass("classlabels_strings", ls), as("post_transform", post))
		g.output("label", typeString, 0)
		g.output("probabilities", typeFloat, int64(labels))
		return g.bytes()
	}

	twoOutputs := newFGraph()
	twoOutputs.input("input", typeFloat, 2)
	w := twoOutputs.init("w", []int64{1, 2}, []float64{1, 2})
	twoOutputs.nodes = append(twoOutputs.nodes,
		node{op: "Gemm", inputs: []string{"input", w}, outputs: []string{"first"}, attrs: []attr{ai("transB", 1)}},
		node{op: "Gemm", inputs: []string{"input", w}, outputs: []string{"second"}, attrs: []attr{ai("transB", 1)}})
	twoOutputs.output("first", typeFloat, 1)
	twoOutputs.output("second", typeFloat, 1)

	constOut := newFGraph()
	constOut.input("input", typeFloat, 2)
	constOut.nodes = append(constOut.nodes, node{op: "Identity", inputs: []string{constOut.init("c", []int64{1}, []float64{1})}, outputs: []string{"value"}})
	constOut.output("value", typeFloat, 1)

	withMeta := func(file []byte, kv ...[2]string) []byte {
		out := append(buf(nil), file...)
		for _, e := range kv {
			var b buf
			b.string(1, e[0])
			b.string(2, e[1])
			out.message(14, b)
		}
		return out
	}

	badTree := func(edit func(e *onnxTrees)) []byte {
		e := randomTrees(rand.New(rand.NewPCG(7, 8)), 2, 2, 2, 1, []string{"BRANCH_LEQ"}, func(int) []int64 { return []int64{0} })
		edit(e)
		g := newFGraph()
		g.input("input", typeFloat, 2)
		g.mlop("TreeEnsembleRegressor", []string{"input"}, []string{"value"}, e.attrs("target_")...)
		g.output("value", typeFloat, 1)
		return g.bytes()
	}

	for _, c := range []struct {
		name, reader string
		file         []byte
		want         string
	}{
		{"two inputs", "model", two.bytes(), "2 inputs"},
		{"rank 3 input", "model", rank3.bytes(), "3 dimensions"},
		{"leaky relu", "model", denseGraph("LeakyRelu", 1, nil), "activations Sigmoid, Tanh, Relu and Softmax"},
		{"log softmax", "network", denseGraph("", 2, func(g *fgraph, h string) string { return g.op("LogSoftmax", []string{h}) }), "activations"},
		{"decomposed layer norm", "model", denseGraph("", 1, func(g *fgraph, h string) string { return g.op("ReduceMean", []string{h}) }), "one LayerNormalization node"},
		{"layer norm epsilon", "model", denseGraph("", 1, func(g *fgraph, h string) string {
			return g.op("LayerNormalization", []string{h, g.init("g", []int64{4}, []float64{1, 1, 1, 1})}, af("epsilon", 1e-3))
		}), "epsilon"},
		{"two activations", "model", denseGraph("Relu", 1, func(g *fgraph, h string) string { return g.op("Tanh", []string{h}) }), "one activation"},
		{"mul after activation", "model", denseGraph("Relu", 1, func(g *fgraph, h string) string {
			return g.op("Mul", []string{h, g.init("k", nil, []float64{2})})
		}), "after an activation"},
		{"residual", "model", residual.bytes(), "combines 2 inputs"},
		{"external data", "model", external.bytes(), "external file"},
		{"other domain", "model", msDomain.bytes(), "com.microsoft"},
		{"random forest classifier", "model", treeGraph("TreeEnsembleClassifier", as("post_transform", "NONE")), "random forest"},
		{"one-vs-rest trees", "gbdt", treeGraph("TreeEnsembleClassifier", as("post_transform", "LOGISTIC")), "one-vs-rest"},
		{"aggregate max", "model", treeGraph("TreeEnsembleRegressor", ai("n_targets", 3), as("aggregate_function", "MAX")), "MAX"},
		{"several targets", "model", treeGraph("TreeEnsembleRegressor", ai("n_targets", 3)), "predict one"},
		{"regressor post transform", "gbdt", treeGraph("TreeEnsembleRegressor", ai("n_targets", 3), as("post_transform", "SOFTMAX")), "add Sigmoid or Softmax"},
		{"branch eq", "gbdt", badTree(func(e *onnxTrees) { e.modes[0] = "BRANCH_EQ" }), "BRANCH_EQ"},
		{"weight on a branch", "gbdt", badTree(func(e *onnxTrees) { e.wNode[0] = e.nodeIDs[0] }), "not a leaf"},
		{"two roots", "gbdt", badTree(func(e *onnxTrees) { e.yes[0] = e.no[0] }), "several parents"},
		{"missing child", "gbdt", badTree(func(e *onnxTrees) { e.no[0] = 999 }), "missing node"},
		{"one-vs-rest linear", "model", linearClassifier("LOGISTIC", 3, 3), "one-vs-rest"},
		{"raw scores", "logistic", linearClassifier("NONE", 3, 3), "raw scores"},
		{"several float outputs", "model", twoOutputs.bytes(), "several float outputs"},
		{"constant output", "model", constOut.bytes(), "does not depend on the input"},
		{"labels count", "model", withMeta(denseGraph("", 3, func(g *fgraph, h string) string { return h }), [2]string{"labels", `["a","b"]`}), ""},
		{"labels count softmax", "network", func() []byte {
			g := newFGraph()
			g.input("input", typeFloat, 2)
			z := g.op("Gemm", []string{"input", g.init("w", []int64{3, 2}, randoms(rng, 6, 1))}, ai("transB", 1))
			g.nodes = append(g.nodes, node{op: "Softmax", inputs: []string{z}, outputs: []string{"probabilities"}, attrs: []attr{ai("axis", 1)}})
			g.output("probabilities", typeFloat, 3)
			g.meta = [][2]string{{"labels", `["a","b"]`}}
			return g.bytes()
		}(), "names 2 classes, the model has 3"},
		{"features count", "model", withMeta(denseGraph("Relu", 1, nil), [2]string{"features", `["a"]`}), "names 1 features"},
		{"features not json", "model", withMeta(denseGraph("Relu", 1, nil), [2]string{"features", `a,b,c`}), "JSON array"},
		{"learner mismatch", "model", withMeta(denseGraph("Relu", 1, nil), [2]string{"learner", "trees"}), "does not match"},
		{"linear learner of two layers", "model", withMeta(denseGraph("Relu", 1, nil), [2]string{"learner", "linear"}), "2 layers"},
		{"regression from a classifier", "regression", linearClassifier("SOFTMAX", 3, 3), "ReadLogistic"},
		{"logistic from a regression", "logistic", denseGraph("", 1, func(g *fgraph, h string) string { return h }), "linear model is one"},
		{"network from trees", "network", treeGraph("TreeEnsembleRegressor", ai("n_targets", 3)), "ReadGBDT"},
		{"trees from a network", "gbdt", denseGraph("Relu", 1, nil), "ReadNetwork"},
		{"two outputs as a model", "model", denseGraph("Relu", 2, nil), "ReadNetwork"},
		{"imputer", "model", func() []byte {
			g := newFGraph()
			g.input("input", typeFloat, 2)
			g.mlop("Imputer", []string{"input"}, []string{"value"})
			g.output("value", typeFloat, 2)
			return g.bytes()
		}(), "fill missing values"},
		{"dropout in training", "model", denseGraph("Relu", 1, func(g *fgraph, h string) string {
			return g.op("Dropout", []string{h, g.init("ratio", nil, []float64{0.5}), g.init("training", nil, []float64{1})})
		}), "training mode"},
		{"divide by zero", "model", func() []byte {
			g := newFGraph()
			g.input("input", typeFloat, 2)
			x := g.op("Div", []string{"input", g.init("z", []int64{2}, []float64{1, 0})})
			g.nodes = append(g.nodes, node{op: "Gemm", inputs: []string{x, g.init("w", []int64{1, 2}, []float64{1, 1})}, outputs: []string{"value"}, attrs: []attr{ai("transB", 1)}})
			g.output("value", typeFloat, 1)
			return g.bytes()
		}(), "divides by zero"},
		{"width mismatch", "model", func() []byte {
			g := newFGraph()
			g.input("input", typeFloat, 5)
			g.nodes = append(g.nodes, node{op: "Gemm", inputs: []string{"input", g.init("w", []int64{1, 2}, []float64{1, 1})}, outputs: []string{"value"}, attrs: []attr{ai("transB", 1)}})
			g.output("value", typeFloat, 1)
			return g.bytes()
		}(), "expects 2 features, the input has 5"},
		{"scaling as a matrix", "model", scaled("Sub", []int64{2, 3}, randoms(rng, 6, 1)), "does not apply per feature"},
		{"scaling of the wrong width", "model", scaled("Mul", []int64{2}, []float64{1, 2}), "expects 2 features, the input has 3"},
		{"batch norm without statistics", "model", denseGraph("", 1, func(g *fgraph, h string) string {
			return g.op("BatchNormalization", []string{h, g.init("s", []int64{4}, []float64{1, 1, 1, 1})})
		}), "needs scale, bias, mean and variance"},
		{"batch norm lengths", "model", denseGraph("", 1, func(g *fgraph, h string) string {
			four := []float64{1, 1, 1, 1}
			return g.op("BatchNormalization", []string{h, g.init("s", []int64{4}, four), g.init("b", []int64{4}, four), g.init("m", []int64{3}, four[:3]), g.init("v", []int64{4}, four)})
		}), "differ in length"},
		{"batch norm in training", "model", denseGraph("", 1, func(g *fgraph, h string) string {
			four := []float64{1, 1, 1, 1}
			return g.op("BatchNormalization", []string{h, g.init("s", []int64{4}, four), g.init("b", []int64{4}, four), g.init("m", []int64{4}, four), g.init("v", []int64{4}, four)}, ai("training_mode", 1))
		}), "training mode"},
		{"normalizer L2", "logistic", withNode("Normalizer", as("norm", "L2")), "only an L1 Normalizer"},
		{"divide the result by zero", "model", withTail("Div", []float64{0}), "divides by the result or by zero"},
		{"result scaling of the wrong shape", "model", withTail("Add", []float64{1, 2, 3}), "for 1 values"},
		{"scaling after a sigmoid of trees", "gbdt", func() []byte {
			e := randomTrees(rand.New(rand.NewPCG(1, 1)), 2, 2, 2, 1, []string{"BRANCH_LEQ"}, func(int) []int64 { return []int64{0} })
			g := newFGraph()
			g.input("input", typeFloat, 2)
			g.mlop("TreeEnsembleRegressor", []string{"input"}, []string{"raw"}, e.attrs("target_")...)
			p := g.op("Sigmoid", []string{"raw"})
			g.nodes = append(g.nodes, node{op: "Mul", inputs: []string{p, g.init("k", nil, []float64{2})}, outputs: []string{"value"}})
			g.output("value", typeFloat, 1)
			return g.bytes()
		}(), "affine map of a regression result"},
	} {
		t.Run(c.name, func(t *testing.T) {
			_, _, err := readAs(c.reader, c.file)
			if !errors.Is(err, ErrUnsupported) {
				t.Fatalf("err %v, want ErrUnsupported", err)
			}
			if !strings.Contains(err.Error(), c.want) {
				t.Fatalf("err %q does not mention %q", err, c.want)
			}
			t.Log(err)
		})
	}
}

func TestReadInvalid(t *testing.T) {
	var valid bytes.Buffer
	reg := &linear.Regression{Weights: []float64{1, 2}, Bias: 3}
	if err := Regression(&valid, reg); err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		name string
		file []byte
	}{
		{"empty", nil},
		{"json", []byte(`{"kind":"model","version":2,"data":{}}`)},
		{"truncated", valid.Bytes()[:valid.Len()/2]},
		{"no graph", func() []byte { var b buf; b.int(1, 8); return b }()},
		{"bad wire type", []byte{0x0b, 0x01}},
		{"huge length", []byte{0x3a, 0xff, 0xff, 0xff, 0xff, 0x0f}},
	} {
		t.Run(c.name, func(t *testing.T) {
			if _, err := ReadModel(bytes.NewReader(c.file)); !errors.Is(err, ErrFormat) {
				t.Fatalf("err %v, want ErrFormat", err)
			}
		})
	}
	defer func(old int64) { MaxFileSize = old }(MaxFileSize)
	MaxFileSize = 10
	if _, err := ReadModel(bytes.NewReader(valid.Bytes())); !errors.Is(err, ErrTooLarge) {
		t.Fatalf("err %v, want ErrTooLarge", err)
	}
}

func TestLoad(t *testing.T) {
	dir := t.TempDir()
	reg := &linear.Regression{Weights: []float64{1, 2}, Bias: 3, Features: []string{"a", "b"}}
	path := filepath.Join(dir, "reg.onnx")
	if err := SaveRegression(path, reg); err != nil {
		t.Fatal(err)
	}
	got, err := LoadRegression(path)
	if err != nil || got.Bias != 3 || got.Features[1] != "b" {
		t.Fatalf("%+v, %v", got, err)
	}
	if _, err := LoadModel(path); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadNetwork(path); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadLogistic(path); !errors.Is(err, ErrUnsupported) {
		t.Fatal(err)
	}
	if _, err := LoadGBDT(path); !errors.Is(err, ErrUnsupported) {
		t.Fatal(err)
	}
	if _, err := LoadModel(filepath.Join(dir, "missing.onnx")); !errors.Is(err, os.ErrNotExist) {
		t.Fatal(err)
	}
}

// FuzzReadONNX checks that no input makes a reader panic or loop.
func FuzzReadONNX(f *testing.F) {
	for _, c := range cases(f) {
		f.Add(c.onnx)
	}
	for _, c := range foreignCases(f) {
		f.Add(c.file)
	}
	rng := rand.New(rand.NewPCG(7, 7))
	e := randomTrees(rng, 3, 2, 2, 3, []string{"BRANCH_LEQ", "BRANCH_GT"}, func(t int) []int64 { return []int64{int64(t % 3)} })
	f.Add(ensemble5File(f, e, 2, typeFloat, []attr{ai("post_transform", 1)}, 3, nil))
	f.Fuzz(func(t *testing.T, b []byte) {
		for _, kind := range allReaders {
			_, m, err := readAs(kind, b)
			if err == nil && m != nil {
				if err := m.Validate(); err != nil {
					t.Fatalf("invalid model read: %v", err)
				}
			}
		}
	})
}

// TestReadTruncated cuts every graph of other tools at every byte: no cut
// file panics, and none reads as a model that does not validate.
func TestReadTruncated(t *testing.T) {
	files := [][]byte{ensemble5File(t, randomTrees(rand.New(rand.NewPCG(2, 2)), 2, 2, 2, 1, []string{"BRANCH_LT"}, func(int) []int64 { return []int64{0} }), 2, typeDouble, nil, 1, nil)}
	for _, c := range foreignCases(t) {
		files = append(files, c.file)
	}
	refused := 0
	for _, f := range files {
		for cut := range len(f) {
			m, err := ReadModel(bytes.NewReader(f[:cut]))
			if err == nil {
				if err := m.Validate(); err != nil {
					t.Fatalf("cut at %d: invalid model: %v", cut, err)
				}
				continue
			}
			if !errors.Is(err, ErrFormat) && !errors.Is(err, ErrUnsupported) {
				t.Fatalf("cut at %d: %v is neither ErrFormat nor ErrUnsupported", cut, err)
			}
			refused++
		}
	}
	if refused == 0 {
		t.Fatal("no cut file was refused")
	}
}
