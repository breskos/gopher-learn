// Package onnx exports gopher-learn models to ONNX, so they can be served by
// ONNX Runtime, loaded in Python, C#, Java or JavaScript, or converted for
// mobile and edge runtimes.
//
// The exporters write ONNX IR version 8 with opset 17 (and opset 3 of the
// ai.onnx.ml domain for trees) and have no dependencies: the protocol
// buffers are encoded by hand.
//
// All models take one float tensor "input" of shape [N, features] and
// compute in float32, so results agree with gopher-learn (float64) up to
// float32 rounding. The outputs:
//
//   - regression: "value", shape [N, 1]
//   - classification: "probabilities", shape [N, classes], and "label",
//     shape [N], the index of the most probable class (int64)
//   - networks: "output", shape [N, outputs], plus "label" if the
//     network has labels
//
// The class names, feature names and the kind of model are stored in the
// model's metadata ("labels", "features", "gopher-learn").
package onnx

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"strconv"

	"github.com/breskos/gopher-learn/gbdt"
	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/linear"
	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/nn"
)

const (
	irVersion = 8
	opset     = 17
	mlOpset   = 3
	mlDomain  = "ai.onnx.ml"
)

// graph builds an ONNX graph.
type graph struct {
	nodes   []node
	inits   []tensor
	inputs  []valueInfo
	outputs []valueInfo
	meta    [][2]string
	ml      bool
	count   int
}

func (g *graph) fresh(prefix string) string {
	g.count++
	return prefix + "_" + strconv.Itoa(g.count)
}

// constant adds a float initializer and returns its name.
func (g *graph) constant(prefix string, dims []int64, values []float64) string {
	name := g.fresh(prefix)
	f := make([]float32, len(values))
	for i, v := range values {
		f[i] = float32(v)
	}
	g.inits = append(g.inits, tensor{name: name, dims: dims, floats: f})
	return name
}

// op adds a node with one output and returns the output's name. An output
// name may be given; otherwise one is generated.
func (g *graph) op(op, out string, inputs []string, attrs ...attr) string {
	if out == "" {
		out = g.fresh(op)
	}
	g.nodes = append(g.nodes, node{op: op, inputs: inputs, outputs: []string{out}, attrs: attrs})
	return out
}

func (g *graph) encode(name string) []byte {
	var gb buf
	for i, n := range g.nodes {
		gb.message(1, n.encode(n.op+"_"+strconv.Itoa(i)))
	}
	gb.string(2, name)
	for _, t := range g.inits {
		gb.message(5, t.encode())
	}
	for _, v := range g.inputs {
		gb.message(11, v.encode())
	}
	for _, v := range g.outputs {
		gb.message(12, v.encode())
	}
	var m buf
	m.int(1, irVersion)
	m.string(2, "gopher-learn")
	var std buf
	std.string(1, "")
	std.int(2, opset)
	m.message(8, std)
	if g.ml {
		var ml buf
		ml.string(1, mlDomain)
		ml.int(2, mlOpset)
		m.message(8, ml)
	}
	m.message(7, gb)
	for _, kv := range g.meta {
		var e buf
		e.string(1, kv[0])
		e.string(2, kv[1])
		m.message(14, e)
	}
	return m
}

func (g *graph) metadata(key string, v any) {
	if s, ok := v.(string); ok {
		g.meta = append(g.meta, [2]string{key, s})
		return
	}
	b, _ := json.Marshal(v)
	g.meta = append(g.meta, [2]string{key, string(b)})
}

func write(w io.Writer, g *graph, name string) error {
	_, err := w.Write(g.encode(name))
	return err
}

func newGraph(kind string, inputs int, features []string) *graph {
	g := &graph{}
	g.inputs = []valueInfo{{name: "input", elem: typeFloat, width: int64(inputs)}}
	g.metadata("gopher-learn", kind)
	if len(features) == inputs {
		g.metadata("features", features)
	}
	return g
}

// classify adds the "probabilities" and "label" outputs.
func (g *graph) classify(probs string, labels []string) {
	g.op("Identity", "probabilities", []string{probs})
	g.op("ArgMax", "label", []string{"probabilities"}, attr{name: "axis", kind: attrInt, i: 1}, attr{name: "keepdims", kind: attrInt, i: 0})
	g.outputs = append(g.outputs,
		valueInfo{name: "probabilities", elem: typeFloat, width: int64(len(labels))},
		valueInfo{name: "label", elem: typeInt64})
	g.metadata("labels", labels)
}

// Network writes a network as ONNX. Dropout is left out (it only acts
// during training); layer normalization uses LayerNormalization.
func Network(w io.Writer, net *nn.Network) error {
	g, err := networkGraph(net, nil)
	if err != nil {
		return err
	}
	return write(w, g, "network")
}

// layers adds the network's layers to x and returns the output name.
func (g *graph) layers(net *nn.Network, x string) (string, error) {
	for i, l := range net.Layers {
		x = g.op("Gemm", "", []string{x,
			g.constant("W"+strconv.Itoa(i), []int64{int64(l.Outputs), int64(l.Inputs)}, l.Weights),
			g.constant("B"+strconv.Itoa(i), []int64{int64(l.Outputs)}, l.Biases)},
			attr{name: "transB", kind: attrInt, i: 1})
		if l.Norm {
			x = g.op("LayerNormalization", "", []string{x,
				g.constant("gain"+strconv.Itoa(i), []int64{int64(l.Outputs)}, l.Gain),
				g.constant("shift"+strconv.Itoa(i), []int64{int64(l.Outputs)}, l.Shift)},
				attr{name: "axis", kind: attrInt, i: -1}, attr{name: "epsilon", kind: attrFloat, f: 1e-5})
		}
		switch l.Activation {
		case nn.Sigmoid:
			x = g.op("Sigmoid", "", []string{x})
		case nn.Tanh:
			x = g.op("Tanh", "", []string{x})
		case nn.ReLU:
			x = g.op("Relu", "", []string{x})
		case nn.Softmax:
			x = g.op("Softmax", "", []string{x}, attr{name: "axis", kind: attrInt, i: 1})
		case nn.Linear:
		default:
			return "", fmt.Errorf("onnx: layer %d has unsupported activation %v", i, l.Activation)
		}
	}
	return x, nil
}

func networkGraph(net *nn.Network, features []string) (*graph, error) {
	if net == nil {
		return nil, errors.New("onnx: nil network")
	}
	if err := net.Validate(); err != nil {
		return nil, err
	}
	g := newGraph("network", net.InputSize(), features)
	out, err := g.layers(net, "input")
	if err != nil {
		return nil, err
	}
	g.op("Identity", "output", []string{out})
	g.outputs = []valueInfo{{name: "output", elem: typeFloat, width: int64(net.OutputSize())}}
	if len(net.Labels) > 0 {
		g.op("ArgMax", "label", []string{"output"}, attr{name: "axis", kind: attrInt, i: 1}, attr{name: "keepdims", kind: attrInt, i: 0})
		g.outputs = append(g.outputs, valueInfo{name: "label", elem: typeInt64})
		g.metadata("labels", net.Labels)
	}
	return g, nil
}

// Regression writes a linear regression as ONNX.
func Regression(w io.Writer, m *linear.Regression) error {
	if m == nil || m.Validate() != nil {
		return errors.New("onnx: invalid linear regression")
	}
	g := newGraph("linear-regression", len(m.Weights), m.Features)
	g.regression(m, "input")
	return write(w, g, "linear-regression")
}

// regression adds a linear regression on x with the output "value".
func (g *graph) regression(m *linear.Regression, x string) {
	d := len(m.Weights)
	g.op("Gemm", "value", []string{x,
		g.constant("W", []int64{1, int64(d)}, m.Weights),
		g.constant("B", []int64{1}, []float64{m.Bias})},
		attr{name: "transB", kind: attrInt, i: 1})
	g.outputs = []valueInfo{{name: "value", elem: typeFloat, width: 1}}
}

// Logistic writes a logistic regression as ONNX.
func Logistic(w io.Writer, m *linear.Logistic) error {
	if m == nil || m.Validate() != nil {
		return errors.New("onnx: invalid logistic regression")
	}
	g := newGraph("logistic-regression", len(m.Weights[0]), m.Features)
	g.logistic(m, "input")
	return write(w, g, "logistic-regression")
}

// logistic adds a logistic regression on x with the outputs
// "probabilities" and "label".
func (g *graph) logistic(m *linear.Logistic, x string) {
	k, d := len(m.Labels), len(m.Weights[0])
	flat := make([]float64, 0, k*d)
	for _, row := range m.Weights {
		flat = append(flat, row...)
	}
	z := g.op("Gemm", "", []string{x,
		g.constant("W", []int64{int64(k), int64(d)}, flat),
		g.constant("B", []int64{int64(k)}, m.Biases)},
		attr{name: "transB", kind: attrInt, i: 1})
	g.classify(g.op("Softmax", "", []string{z}, attr{name: "axis", kind: attrInt, i: 1}), m.Labels)
}

// float32Below returns the largest float32 that is not above v. A tree
// compares x <= threshold; for float32 inputs, this threshold gives exactly
// the decisions of the float64 one.
func float32Below(v float64) float32 {
	f := float32(v)
	if float64(f) > v {
		f = math.Nextafter32(f, float32(math.Inf(-1)))
	}
	return f
}

// trees adds a TreeEnsembleRegressor on x with the raw scores of a model.
func (g *graph) trees(m *gbdt.Model, x string) string {
	g.ml = true
	var treeIDs, nodeIDs, featureIDs, trueIDs, falseIDs []int64
	var values []float32
	var modes []string
	var tTree, tNode, tID []int64
	var tWeight []float32
	for t := range m.Trees {
		tr := &m.Trees[t]
		for n, f := range tr.Feature {
			treeIDs = append(treeIDs, int64(t))
			nodeIDs = append(nodeIDs, int64(n))
			if f < 0 {
				featureIDs = append(featureIDs, 0)
				modes = append(modes, "LEAF")
				values = append(values, 0)
				trueIDs = append(trueIDs, 0)
				falseIDs = append(falseIDs, 0)
				tTree = append(tTree, int64(t))
				tNode = append(tNode, int64(n))
				tID = append(tID, int64(t%m.Outputs))
				tWeight = append(tWeight, float32(tr.Value[n]))
				continue
			}
			featureIDs = append(featureIDs, int64(f))
			modes = append(modes, "BRANCH_LEQ")
			values = append(values, float32Below(tr.Threshold[n]))
			trueIDs = append(trueIDs, int64(tr.Left[n]))
			falseIDs = append(falseIDs, int64(tr.Right[n]))
		}
	}
	base := make([]float32, len(m.Base))
	for i, b := range m.Base {
		base[i] = float32(b)
	}
	ints := func(name string, v []int64) attr { return attr{name: name, kind: attrInts, ints: v} }
	out := g.fresh("scores")
	g.nodes = append(g.nodes, node{op: "TreeEnsembleRegressor", domain: mlDomain, inputs: []string{x}, outputs: []string{out}, attrs: []attr{
		ints("nodes_treeids", treeIDs), ints("nodes_nodeids", nodeIDs), ints("nodes_featureids", featureIDs),
		{name: "nodes_modes", kind: attrStrings, strings: modes},
		{name: "nodes_values", kind: attrFloats, floats: values},
		ints("nodes_truenodeids", trueIDs), ints("nodes_falsenodeids", falseIDs),
		ints("target_treeids", tTree), ints("target_nodeids", tNode), ints("target_ids", tID),
		{name: "target_weights", kind: attrFloats, floats: tWeight},
		{name: "n_targets", kind: attrInt, i: int64(m.Outputs)},
		{name: "base_values", kind: attrFloats, floats: base},
		{name: "aggregate_function", kind: attrString, s: "SUM"},
		{name: "post_transform", kind: attrString, s: "NONE"},
	}})
	return out
}

// GBDT writes gradient-boosted trees as ONNX, with the TreeEnsembleRegressor
// operator for the raw scores followed by Sigmoid or Softmax for
// classification.
func GBDT(w io.Writer, m *gbdt.Model) error {
	g, err := gbdtGraph(m)
	if err != nil {
		return err
	}
	return write(w, g, "gbdt")
}

func gbdtGraph(m *gbdt.Model) (*graph, error) {
	if m == nil {
		return nil, errors.New("onnx: nil model")
	}
	if err := m.Validate(); err != nil {
		return nil, err
	}
	g := newGraph("gbdt", m.Inputs, m.Features)
	s := g.trees(m, "input")
	if m.Task == nn.Regression {
		g.op("Identity", "value", []string{s})
		g.outputs = []valueInfo{{name: "value", elem: typeFloat, width: 1}}
		return g, nil
	}
	g.classify(g.link(s, m.Outputs), m.Labels)
	return g, nil
}

// link turns raw class scores into probabilities.
func (g *graph) link(scores string, outputs int) string {
	if outputs > 1 {
		return g.op("Softmax", "", []string{scores}, attr{name: "axis", kind: attrInt, i: 1})
	}
	p := g.op("Sigmoid", "", []string{scores})
	q := g.op("Sub", "", []string{g.constant("one", []int64{1}, []float64{1}), p})
	return g.op("Concat", "", []string{q, p}, attr{name: "axis", kind: attrInt, i: 1})
}

// Model writes a model as ONNX. The input holds the numeric columns in the
// order of m.Columns; the scaling of inputs and regression targets is part
// of the graph, so the ONNX model takes and returns raw values. Models with
// categorical, date, duration or boolean columns or missing-value
// indicators cannot be exported, because their encoders have no ONNX
// equivalent; the input of a formatted numeric column (12 %, € 9,99) is the
// plain number. The fill values of
// imputation are not part of the graph: it needs every input.
func Model(w io.Writer, m *model.Model) error {
	if m == nil {
		return errors.New("onnx: nil model")
	}
	if err := m.Validate(); err != nil {
		return err
	}
	var names []string
	for _, c := range m.Columns {
		if c.Kind != model.Numeric {
			return fmt.Errorf("onnx: column %q is %v; only models with numeric columns can be exported", c.Name, c.Kind)
		}
		if c.Indicator {
			return fmt.Errorf("onnx: column %q has a missing-value indicator, which the ONNX graph cannot compute", c.Name)
		}
		names = append(names, c.Name)
	}
	x := "input"
	g := newGraph("model", len(names), names)
	g.metadata("target", m.Target)
	if sc := m.Scaler; sc != nil {
		x = g.scale(x, sc)
	}
	switch {
	case m.Trees != nil:
		s := g.trees(m.Trees, x)
		if m.Task == nn.Regression {
			g.op("Identity", "value", []string{s})
			g.outputs = []valueInfo{{name: "value", elem: typeFloat, width: 1}}
		} else {
			g.classify(g.link(s, m.Trees.Outputs), m.Trees.Labels)
		}
		return write(w, g, "model")
	case m.Linear != nil:
		g.regression(m.Linear, x)
		return write(w, g, "model")
	case m.Logistic != nil:
		g.logistic(m.Logistic, x)
		return write(w, g, "model")
	}
	out, err := g.layers(m.Network, x)
	if err != nil {
		return err
	}
	if m.Task == nn.Regression {
		if ts := m.TargetScaler; ts != nil {
			out = g.op("Mul", "", []string{out, g.constant("target_scale", []int64{1}, []float64{1 / ts.Factor[0]})})
			out = g.op("Add", "", []string{out, g.constant("target_offset", []int64{1}, []float64{ts.Offset[0]})})
		}
		g.op("Identity", "value", []string{out})
		g.outputs = []valueInfo{{name: "value", elem: typeFloat, width: 1}}
	} else {
		g.classify(out, m.Network.Labels)
	}
	return write(w, g, "model")
}

// scale adds (x - Offset) · Factor.
func (g *graph) scale(x string, sc *learn.Scaler) string {
	d := int64(sc.Size())
	x = g.op("Sub", "", []string{x, g.constant("offset", []int64{d}, sc.Offset)})
	return g.op("Mul", "", []string{x, g.constant("factor", []int64{d}, sc.Factor)})
}

// save writes a file through fn.
func save(path string, fn func(io.Writer) error) (err error) {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer func() {
		if cerr := f.Close(); err == nil {
			err = cerr
		}
	}()
	return fn(f)
}

// SaveNetwork, SaveGBDT, SaveRegression, SaveLogistic and SaveModel write
// an ONNX file.
func SaveNetwork(path string, n *nn.Network) error {
	return save(path, func(w io.Writer) error { return Network(w, n) })
}

// SaveGBDT writes gradient-boosted trees to an ONNX file.
func SaveGBDT(path string, m *gbdt.Model) error {
	return save(path, func(w io.Writer) error { return GBDT(w, m) })
}

// SaveRegression writes a linear regression to an ONNX file.
func SaveRegression(path string, m *linear.Regression) error {
	return save(path, func(w io.Writer) error { return Regression(w, m) })
}

// SaveLogistic writes a logistic regression to an ONNX file.
func SaveLogistic(path string, m *linear.Logistic) error {
	return save(path, func(w io.Writer) error { return Logistic(w, m) })
}

// SaveModel writes a model to an ONNX file.
func SaveModel(path string, m *model.Model) error {
	return save(path, func(w io.Writer) error { return Model(w, m) })
}
