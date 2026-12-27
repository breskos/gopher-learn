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

// finish adds the "probabilities" and "label" outputs of a model's class
// scores: calibrated if the model is, the label decided by the threshold
// if it has one.
func (g *graph) finish(m *model.Model, raw string, labels []string) error {
	probs, decide := raw, raw
	// The calibration and threshold are stored in the metadata as well, so
	// that ReadModel can restore them: "scores" names the class scores
	// before calibration.
	if m.Calibration != nil {
		g.metadata("calibration", m.Calibration)
		g.metadata("scores", raw)
	}
	if m.Threshold != nil {
		g.metadata("threshold", m.Threshold)
	}
	if c := m.Calibration; c != nil {
		switch c.Method {
		case model.Platt:
			probs = g.platt(c, raw, len(labels))
		case model.Isotonic:
			probs = g.isotonic(c, raw, len(labels))
		default:
			return fmt.Errorf("onnx: %v calibration cannot be exported", c.Method)
		}
		if !c.KeepLabels {
			decide = probs
		}
	}
	g.op("Identity", "probabilities", []string{probs})
	if t := m.Threshold; t != nil {
		g.threshold(t, probs, labels)
	} else {
		g.op("ArgMax", "label", []string{decide}, attr{name: "axis", kind: attrInt, i: 1}, attr{name: "keepdims", kind: attrInt, i: 0})
	}
	g.outputs = append(g.outputs,
		valueInfo{name: "probabilities", elem: typeFloat, width: int64(len(labels))},
		valueInfo{name: "label", elem: typeInt64})
	g.metadata("labels", labels)
	return nil
}

// column returns column j of the k columns of x, as a [N, 1] tensor.
func (g *graph) column(x string, j, k int) string {
	sel := make([]float64, k)
	sel[j] = 1
	return g.op("Gemm", "", []string{x, g.constant("select", []int64{1, int64(k)}, sel), g.constant("zero", []int64{1}, []float64{0})},
		attr{name: "transB", kind: attrInt, i: 1})
}

// platt adds Platt scaling of the k class scores p (see model.Calibration).
// The scores are kept within 1e-12 and the largest float32 below 1 before
// their log odds are taken.
func (g *graph) platt(c *model.Calibration, p string, k int) string {
	one := g.constant("one", nil, []float64{1})
	logit := func(x string) string {
		x = g.op("Clip", "", []string{x, g.constant("low", nil, []float64{1e-12}), g.constant("high", nil, []float64{float64(math.Nextafter32(1, 0))})})
		return g.op("Sub", "", []string{g.op("Log", "", []string{x}), g.op("Log", "", []string{g.op("Sub", "", []string{one, x})})})
	}
	if k == 2 {
		z := g.op("Mul", "", []string{logit(g.column(p, 1, 2)), g.constant("platt_a", nil, []float64{c.Platt[0][0]})})
		q := g.op("Sigmoid", "", []string{g.op("Add", "", []string{z, g.constant("platt_b", nil, []float64{c.Platt[0][1]})})})
		return g.op("Concat", "", []string{g.op("Sub", "", []string{one, q}), q}, attr{name: "axis", kind: attrInt, i: 1})
	}
	a, b := make([]float64, k), make([]float64, k)
	for i, ab := range c.Platt {
		a[i], b[i] = ab[0], ab[1]
	}
	z := g.op("Mul", "", []string{logit(p), g.constant("platt_a", []int64{int64(k)}, a)})
	q := g.op("Sigmoid", "", []string{g.op("Add", "", []string{z, g.constant("platt_b", []int64{int64(k)}, b)})})
	return g.normalize(q, k)
}

// rowSum returns the sum of the k columns of x, as a [N, 1] tensor.
func (g *graph) rowSum(x string, k int) string {
	return g.op("Gemm", "", []string{x, g.constant("ones", []int64{1, int64(k)}, filled(k, 1)), g.constant("zero", []int64{1}, []float64{0})},
		attr{name: "transB", kind: attrInt, i: 1})
}

func filled(k int, v float64) []float64 {
	s := make([]float64, k)
	for i := range s {
		s[i] = v
	}
	return s
}

// normalize scales the k calibrated class probabilities q to sum to 1, or
// makes them all 1/k if they sum to 0, as model.Calibration does.
func (g *graph) normalize(q string, k int) string {
	sum := g.rowSum(q, k)
	pos := g.op("Greater", "", []string{sum, g.constant("zero", nil, []float64{0})})
	return g.op("Where", "", []string{pos, g.op("Div", "", []string{q, sum}), g.constant("uniform", []int64{int64(k)}, filled(k, 1/float64(k)))})
}

// isotonic adds isotonic calibration of the k class scores p (see
// model.Calibration). Per class, the number i of points below the score
// picks the piece of the function, as model.Steps does: a gather of its
// start value, slope and start point gives start value + slope · (score -
// start point), constant before the first point and after the last.
func (g *graph) isotonic(c *model.Calibration, p string, k int) string {
	steps := func(s model.Steps, x string) string {
		n := len(s.X)
		y0, slope, x0 := make([]float64, n+1), make([]float64, n+1), make([]float64, n+1)
		y0[0], y0[n] = s.Y[0], s.Y[n-1]
		for i := 1; i < n; i++ {
			if d := s.X[i] - s.X[i-1]; d > 0 {
				y0[i], slope[i], x0[i] = s.Y[i-1], (s.Y[i]-s.Y[i-1])/d, s.X[i-1]
			} else {
				y0[i] = s.Y[i]
			}
		}
		below := g.op("Cast", "", []string{g.op("Less", "", []string{g.constant("iso_x", []int64{int64(n)}, s.X), x})},
			attr{name: "to", kind: attrInt, i: typeFloat})
		i := g.op("Cast", "", []string{g.rowSum(below, n)}, attr{name: "to", kind: attrInt, i: typeInt64})
		gather := func(prefix string, v []float64) string {
			return g.op("Gather", "", []string{g.constant(prefix, []int64{int64(n + 1)}, v), i}, attr{name: "axis", kind: attrInt, i: 0})
		}
		rise := g.op("Mul", "", []string{gather("iso_slope", slope), g.op("Sub", "", []string{x, gather("iso_start", x0)})})
		return g.op("Add", "", []string{gather("iso_y", y0), rise})
	}
	if k == 2 {
		q := steps(c.Isotonic[0], g.column(p, 1, 2))
		return g.op("Concat", "", []string{g.op("Sub", "", []string{g.constant("one", nil, []float64{1}), q}), q}, attr{name: "axis", kind: attrInt, i: 1})
	}
	cols := make([]string, k)
	for j := range k {
		cols[j] = steps(c.Isotonic[j], g.column(p, j, k))
	}
	return g.normalize(g.op("Concat", "", cols, attr{name: "axis", kind: attrInt, i: 1}), k)
}

// threshold adds the "label" output of a binary classifier with a decision
// threshold: the positive class if its probability is at least the
// threshold, rounded up to float32. The ArgMax of (d, -d) or (-d, d), with
// d the probability minus the float32 just below the threshold, picks it.
func (g *graph) threshold(t *model.Threshold, probs string, labels []string) {
	pos := 0
	if labels[1] == t.Positive {
		pos = 1
	}
	v := float32(t.Value)
	if float64(v) < t.Value {
		v = math.Nextafter32(v, float32(math.Inf(1)))
	}
	below := math.Nextafter32(v, float32(math.Inf(-1)))
	d := g.op("Sub", "", []string{g.column(probs, pos, 2), g.constant("threshold", nil, []float64{float64(below)})})
	neg := g.op("Mul", "", []string{d, g.constant("minus", nil, []float64{-1})})
	pair := []string{neg, d}
	if pos == 0 {
		pair = []string{d, neg}
	}
	g.op("ArgMax", "label", []string{g.op("Concat", "", pair, attr{name: "axis", kind: attrInt, i: 1})},
		attr{name: "axis", kind: attrInt, i: 1}, attr{name: "keepdims", kind: attrInt, i: 0})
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
// during training); layer normalization uses LayerNormalization, batch
// normalization BatchNormalization in inference mode, with the running
// statistics.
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
		if b := l.Batch; b != nil && b.Inputs {
			x = g.batchNorm(x, "in"+strconv.Itoa(i), b)
		}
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
		if b := l.Batch; b != nil && !b.Inputs {
			x = g.batchNorm(x, "bn"+strconv.Itoa(i), b)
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

// batchNorm adds a BatchNormalization in inference mode with the running
// statistics of b.
func (g *graph) batchNorm(x, name string, b *nn.LayerBatchNorm) string {
	d := []int64{int64(len(b.Gain))}
	return g.op("BatchNormalization", "", []string{x,
		g.constant(name+"_scale", d, b.Gain), g.constant(name+"_bias", d, b.Shift),
		g.constant(name+"_mean", d, b.Mean), g.constant(name+"_var", d, b.Var)},
		attr{name: "epsilon", kind: attrFloat, f: float32(b.Eps)})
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
	g.classify(g.logistic(m, "input"), m.Labels)
	return write(w, g, "logistic-regression")
}

// logistic adds a logistic regression on x and returns its probabilities.
func (g *graph) logistic(m *linear.Logistic, x string) string {
	k, d := len(m.Labels), len(m.Weights[0])
	flat := make([]float64, 0, k*d)
	for _, row := range m.Weights {
		flat = append(flat, row...)
	}
	z := g.op("Gemm", "", []string{x,
		g.constant("W", []int64{int64(k), int64(d)}, flat),
		g.constant("B", []int64{int64(k)}, m.Biases)},
		attr{name: "transB", kind: attrInt, i: 1})
	return g.op("Softmax", "", []string{z}, attr{name: "axis", kind: attrInt, i: 1})
}

// treesExportable refuses trees that split by sets of categories, which
// TreeEnsembleRegressor of ai.onnx.ml opset 3 cannot express.
func treesExportable(m *gbdt.Model) error {
	for i := range m.Trees {
		for _, cs := range m.Trees[i].Categories {
			if cs != nil {
				return errors.New("onnx: the trees split by sets of categories (gbdt.Config.Categorical), which TreeEnsembleRegressor of ai.onnx.ml opset 3 cannot express; train with the categories one-hot or as numbers to export")
			}
		}
	}
	return nil
}

// trees adds a TreeEnsembleRegressor on x with the raw scores of a model.
func (g *graph) trees(m *gbdt.Model, x string) string {
	g.ml = true
	var treeIDs, nodeIDs, featureIDs, trueIDs, falseIDs, missing []int64
	anyMissing := false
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
				missing = append(missing, 0)
				continue
			}
			// the true branch is Left: a missing value tracks it if it goes
			// left
			if tr.MissingLeft != nil && tr.MissingLeft[n] {
				missing, anyMissing = append(missing, 1), true
			} else {
				missing = append(missing, 0)
			}
			featureIDs = append(featureIDs, int64(f))
			modes = append(modes, "BRANCH_LEQ")
			values = append(values, float32(tr.Threshold[n]))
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
	var extra []attr
	if anyMissing {
		extra = append(extra, ints("nodes_missing_value_tracks_true", missing))
	}
	g.nodes = append(g.nodes, node{op: "TreeEnsembleRegressor", domain: mlDomain, inputs: []string{x}, outputs: []string{out}, attrs: append([]attr{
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
	}, extra...)})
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
	if err := treesExportable(m); err != nil {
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
// plain number, and of a column with different units of one quantity (500
// g, 1,2 kg) the number in its base unit (500, 1200; see
// model.Column.Family). The fill values of
// imputation are not part of the graph: it needs every input. A calibration
// (Platt scaling or isotonic regression) and a decision threshold are part
// of the graph. The graph computes in float32, so a score within float32
// rounding of the threshold may get the other label.
func Model(w io.Writer, m *model.Model) error {
	if m == nil {
		return errors.New("onnx: nil model")
	}
	if err := m.Validate(); err != nil {
		return err
	}
	if m.Ensemble != nil {
		return fmt.Errorf("onnx: %v ensembles cannot be exported yet; export a member", m.Ensemble.Method)
	}
	if m.Forest != nil {
		return errors.New("onnx: forests of Hoeffding trees cannot be exported; their leaves predict with Naive Bayes or linear models, which the ONNX tree operators cannot express")
	}
	if m.Intervals != nil {
		return errors.New("onnx: models with intervals cannot be exported yet")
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
	g.metadata("learner", m.Learner().String())
	if sc := m.Scaler; sc != nil {
		x = g.scale(x, sc)
	}
	switch {
	case m.Trees != nil:
		if err := treesExportable(m.Trees); err != nil {
			return err
		}
		s := g.trees(m.Trees, x)
		if m.Task == nn.Regression {
			g.op("Identity", "value", []string{s})
			g.outputs = []valueInfo{{name: "value", elem: typeFloat, width: 1}}
		} else if err := g.finish(m, g.link(s, m.Trees.Outputs), m.Trees.Labels); err != nil {
			return err
		}
		return write(w, g, "model")
	case m.Linear != nil:
		g.regression(m.Linear, x)
		return write(w, g, "model")
	case m.Logistic != nil:
		if err := g.finish(m, g.logistic(m.Logistic, x), m.Logistic.Labels); err != nil {
			return err
		}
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
	} else if err := g.finish(m, out, m.Network.Labels); err != nil {
		return err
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
