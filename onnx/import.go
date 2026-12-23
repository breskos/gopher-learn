package onnx

import (
	"encoding/json"
	"io"
	"slices"
	"strconv"

	"github.com/breskos/gopher-learn/gbdt"
	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/linear"
	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/nn"
)

// linear reads LinearRegressor or LinearClassifier as one dense layer.
func (p *pipeline) linear(s step) error {
	n := s.n
	var coef, icpt []float64
	if a := n.attrs["coefficients"]; a != nil {
		coef = a.floats
	}
	if a := n.attrs["intercepts"]; a != nil {
		icpt = a.floats
	}
	post := getString(n, "post_transform", "NONE")
	rows := 0
	var labels []string
	if s.op == "LinearRegressor" {
		rows = int(getInt(n, "targets", 1))
		if post != "NONE" {
			return unsupported("%s has post_transform %s", s, post)
		}
	} else {
		if len(n.outputs) < 2 || s.out != n.outputs[1] {
			return unsupported("%s: the model output must be the scores (the second output), not the label", s)
		}
		if a := n.attrs["classlabels_strings"]; a != nil && len(a.strings) > 0 {
			labels = a.strings
		} else if a := n.attrs["classlabels_ints"]; a != nil {
			for _, v := range a.ints {
				labels = append(labels, itoa(v))
			}
		}
		if len(labels) < 2 {
			return unsupported("%s has %d classes", s, len(labels))
		}
		rows = len(icpt)
		if rows == 0 {
			rows = len(labels)
		}
	}
	if rows < 1 || len(coef) == 0 || len(coef)%rows != 0 || len(icpt) != 0 && len(icpt) != rows {
		return unsupported("%s: %d coefficients and %d intercepts for %d rows", s, len(coef), len(icpt), rows)
	}
	d := len(coef) / rows
	if err := p.setWidth(d, s); err != nil {
		return err
	}
	if err := p.expandScalar(); err != nil {
		return err
	}
	l := &layer{in: d, out: rows, w: slicesClone(coef), b: make([]float64, rows), bias: true}
	copy(l.b, icpt)
	p.kind, p.layers, p.outputs = kindLinear, []*layer{l}, rows
	if s.op == "LinearRegressor" {
		return nil
	}
	k := len(labels)
	switch {
	case post == "SOFTMAX" && rows == k:
		l.act, l.hasAct = nn.Softmax, true
	case post == "LOGISTIC" && k == 2 && rows == 1:
		// One score for the second class: P = sigmoid(z) = softmax(0, z).
		l.out, l.w, l.b = 2, append(make([]float64, d), l.w...), []float64{0, l.b[0]}
		l.act, l.hasAct = nn.Softmax, true
	case post == "LOGISTIC" && k == 2 && rows == 2 && opposite(l, d):
		// Scores -z and z, as scikit-learn writes binary logistic
		// regression: sigmoid(z) = softmax(0, z).
		l.w = append(make([]float64, d), l.w[d:]...)
		l.b = []float64{0, l.b[1]}
		l.act, l.hasAct = nn.Softmax, true
	case post == "LOGISTIC":
		p.linearOvR = true
		return unsupported("%s gives one-vs-rest probabilities (LOGISTIC for %d classes), which a logistic regression cannot express; train a multinomial model (softmax)", s, k)
	case post == "NONE":
		return unsupported("%s gives raw scores (post_transform NONE), not probabilities", s)
	default:
		return unsupported("%s has post_transform %s with %d rows for %d classes", s, post, rows, k)
	}
	p.probs, p.labels, p.outputs = true, labels, k
	return nil
}

// opposite reports whether the two rows of a binary classifier are z and -z.
func opposite(l *layer, d int) bool {
	for i := range d {
		if l.w[i] != -l.w[d+i] {
			return false
		}
	}
	return l.b[0] == -l.b[1]
}

// classes returns the number of classes and whether the result is a
// classification.
func (p *pipeline) classes() (int, bool, error) {
	meta, err := p.g.metaStrings("labels")
	if err != nil {
		return 0, false, err
	}
	switch {
	case p.binary || p.probs && p.kind == kindTrees && p.link == linkSigmoid:
		return 2, true, nil
	case p.probs:
		return p.outputs, true, nil
	case len(meta) == 2 && p.outputs == 1 && p.postC == nil &&
		(p.kind == kindDense && p.lastLayer().act == nn.Sigmoid && p.lastLayer().hasAct):
		// One sigmoid output and two labels in the metadata: a binary
		// classifier that gives the probability of the second class.
		return 2, true, nil
	}
	return 0, false, nil
}

func (p *pipeline) lastLayer() *layer { return p.layers[len(p.layers)-1] }

// labelNames returns the class names: from the metadata entry "labels",
// else from the operators, else 0, 1, …
func (p *pipeline) labelNames(k int) ([]string, error) {
	meta, err := p.g.metaStrings("labels")
	if err != nil {
		return nil, err
	}
	switch {
	case meta != nil && len(meta) != k:
		return nil, unsupported("metadata labels names %d classes, the model has %d", len(meta), k)
	case meta != nil:
		return meta, nil
	case len(p.labels) == k:
		return p.labels, nil
	}
	return defaultLabels(k), nil
}

// featureNames returns the names of the inputs: from the metadata entry
// "features", else x0, x1, …
func (p *pipeline) featureNames() ([]string, error) {
	meta, err := p.g.metaStrings("features")
	if err != nil {
		return nil, err
	}
	if meta != nil {
		if len(meta) != p.width {
			return nil, unsupported("metadata features names %d features, the model has %d", len(meta), p.width)
		}
		seen := map[string]bool{}
		for _, f := range meta {
			if f == "" || seen[f] {
				return nil, unsupported("metadata features has an empty or repeated name %q", f)
			}
			seen[f] = true
		}
		return meta, nil
	}
	names := make([]string, p.width)
	for i := range names {
		names[i] = "x" + strconv.Itoa(i)
	}
	return names, nil
}

// network builds the layers. foldPre folds the input scaling into the first
// layer, foldPost the affine map of the result into the last one.
func (p *pipeline) network(foldPre, foldPost bool) (*nn.Network, error) {
	if p.kind == kindTrees {
		return nil, unsupported("the model is a tree ensemble, not a network; read it with ReadGBDT or ReadModel")
	}
	k, classify, err := p.classes()
	if err != nil {
		return nil, err
	}
	net := &nn.Network{}
	for _, l := range p.layers {
		act := nn.Linear
		if l.hasAct {
			act = l.act
		}
		nl := &nn.Layer{Inputs: l.in, Outputs: l.out, Weights: slicesClone(l.w), Biases: slicesClone(l.b), Activation: act}
		if l.norm {
			nl.Norm, nl.Gain, nl.Shift = true, slicesClone(l.gain), slicesClone(l.shift)
		}
		net.Layers = append(net.Layers, nl)
	}
	last := net.Layers[len(net.Layers)-1]
	if last.Norm {
		return nil, unsupported("the output layer has layer normalization, which gopher-learn networks only have in hidden layers")
	}
	for _, l := range net.Layers[:len(net.Layers)-1] {
		if l.Activation == nn.Softmax {
			return nil, unsupported("softmax is only allowed on the output layer")
		}
	}
	if foldPre && p.preA != nil {
		first := net.Layers[0]
		for r := range first.Outputs {
			row := first.Weights[r*first.Inputs : (r+1)*first.Inputs]
			for j := range row {
				first.Biases[r] += row[j] * p.preC[j]
				row[j] *= p.preA[j]
			}
		}
	}
	if foldPost && p.postC != nil {
		if last.Activation != nn.Linear {
			return nil, unsupported("the result of a %v output layer is scaled afterwards; a network can only fold that into a linear output layer (read it with ReadModel)", last.Activation)
		}
		for r := range last.Outputs {
			for j := range last.Inputs {
				last.Weights[r*last.Inputs+j] *= p.postC[r]
			}
			last.Biases[r] = last.Biases[r]*p.postC[r] + p.postD[r]
		}
	}
	if classify {
		if last.Outputs == 1 {
			// One sigmoid output: softmax(0, z) = (1 - sigmoid(z), sigmoid(z)).
			last.Outputs = 2
			last.Weights = append(make([]float64, last.Inputs), last.Weights...)
			last.Biases = []float64{0, last.Biases[0]}
			last.Activation = nn.Softmax
		}
		if net.Labels, err = p.labelNames(k); err != nil {
			return nil, err
		}
	}
	if err := net.Validate(); err != nil {
		return nil, unsupported("%v", err)
	}
	return net, nil
}

// linearModel returns the single layer of a linear model, with the input
// scaling folded in if foldPre.
func (p *pipeline) linearModel(foldPre bool) (*linear.Regression, *linear.Logistic, error) {
	if p.kind == kindTrees {
		return nil, nil, unsupported("the model is a tree ensemble, not a linear model")
	}
	if len(p.layers) != 1 || p.layers[0].norm {
		return nil, nil, unsupported("the model has %d layers; a linear model is one Gemm, MatMul, LinearRegressor or LinearClassifier", len(p.layers))
	}
	net, err := p.network(foldPre, true)
	if err != nil {
		return nil, nil, err
	}
	l := net.Layers[0]
	features, err := p.featureNames()
	if err != nil {
		return nil, nil, err
	}
	if net.Labels == nil {
		if l.Outputs != 1 || l.Activation != nn.Linear {
			return nil, nil, unsupported("a linear regression has one output without activation; this layer has %d outputs and %v", l.Outputs, l.Activation)
		}
		m := &linear.Regression{Weights: l.Weights, Bias: l.Biases[0], Features: features}
		return m, nil, m.Validate()
	}
	if l.Activation != nn.Softmax {
		return nil, nil, unsupported("a logistic regression ends with softmax or sigmoid, this layer with %v", l.Activation)
	}
	m := &linear.Logistic{Labels: net.Labels, Biases: l.Biases, Features: features, Converged: true}
	for r := range l.Outputs {
		m.Weights = append(m.Weights, l.Weights[r*l.Inputs:(r+1)*l.Inputs])
	}
	return nil, m, m.Validate()
}

// gbdtModel builds the trees. foldPre folds the input scaling into the
// thresholds; the affine map of a regression result goes into the leaves.
func (p *pipeline) gbdtModel(foldPre bool) (*gbdt.Model, error) {
	if p.kind != kindTrees {
		return nil, unsupported("the model is not a tree ensemble; read it with ReadNetwork or ReadModel")
	}
	t := p.trees
	k, classify, err := p.classes()
	if err != nil {
		return nil, err
	}
	features, err := p.featureNames()
	if err != nil {
		return nil, err
	}
	m := &gbdt.Model{Task: nn.Regression, Inputs: p.width, Features: features, Gain: make([]float64, p.width)}
	if classify {
		m.Task = nn.Classification
		if m.Labels, err = p.labelNames(k); err != nil {
			return nil, err
		}
	}
	var fold func(int) (float64, float64)
	if foldPre && p.preA != nil {
		fold = func(f int) (float64, float64) { return p.preA[f], p.preC[f] }
	}
	scale := 1.0
	if t.average {
		scale = 1 / float64(len(t.trees))
	}
	c, d := 1.0, 0.0
	if p.postC != nil {
		c, d = p.postC[0], p.postD[0]
	}
	add := func(tr *onnxTree, value func(map[int64]float64) float64) error {
		gt, err := t.build(tr, value, fold)
		if err != nil {
			return err
		}
		m.Trees = append(m.Trees, gt)
		return nil
	}
	switch {
	case !classify:
		if t.targets != 1 {
			return nil, unsupported("the tree ensemble has %d targets; gopher-learn trees predict one", t.targets)
		}
		m.Outputs, m.Base = 1, []float64{t.base[0]*c + d}
		for _, tr := range t.trees {
			if err := add(tr, func(w map[int64]float64) float64 { return w[0] * scale * c }); err != nil {
				return nil, err
			}
		}
	case t.targets == 1: // one score for the second class
		m.Outputs, m.Base = 1, []float64{t.base[0]}
		for _, tr := range t.trees {
			if err := add(tr, func(w map[int64]float64) float64 { return w[0] * scale }); err != nil {
				return nil, err
			}
		}
	case t.targets == 2: // softmax(s0, s1) = sigmoid(s1 - s0)
		m.Outputs, m.Base = 1, []float64{t.base[1] - t.base[0]}
		for _, tr := range t.trees {
			if err := add(tr, func(w map[int64]float64) float64 { return (w[1] - w[0]) * scale }); err != nil {
				return nil, err
			}
		}
	default:
		// Tree i of a gopher-learn model adds to class i % classes: the
		// trees of every class in turn, a tree with weights for several
		// classes once per class, and single leaves of 0 where a class has
		// fewer trees.
		m.Outputs, m.Base = t.targets, slicesClone(t.base)
		per := make([][]*onnxTree, t.targets)
		for _, tr := range t.trees {
			for j := range t.targets {
				if tr.uses(int64(j)) {
					per[j] = append(per[j], tr)
				}
			}
		}
		rounds := 0
		for _, trs := range per {
			rounds = max(rounds, len(trs))
		}
		if rounds*t.targets > 1<<22 {
			return nil, unsupported("the tree ensemble is too large")
		}
		for r := range rounds {
			for j := range t.targets {
				if r >= len(per[j]) {
					m.Trees = append(m.Trees, gbdt.Tree{Feature: []int32{-1}, Threshold: []float64{0}, Left: []int32{0}, Right: []int32{0}, Value: []float64{0}})
					continue
				}
				id := int64(j)
				if err := add(per[j][r], func(w map[int64]float64) float64 { return w[id] * scale }); err != nil {
					return nil, err
				}
			}
		}
	}
	m.Rounds = len(m.Trees) / m.Outputs
	if err := m.Validate(); err != nil {
		return nil, unsupported("%v", err)
	}
	return m, nil
}

// columns returns numeric columns for the features.
func (p *pipeline) columns() ([]model.Column, error) {
	names, err := p.featureNames()
	if err != nil {
		return nil, err
	}
	cols := make([]model.Column, len(names))
	for i, n := range names {
		cols[i] = model.Column{Name: n, Kind: model.Numeric}
	}
	return cols, nil
}

// scaler returns the input scaling as a learn.Scaler: x' = (x - offset) ·
// factor.
func (p *pipeline) scaler() (*learn.Scaler, error) {
	if p.preA == nil {
		return nil, nil
	}
	sc := &learn.Scaler{Method: learn.Standardize, Offset: make([]float64, p.width), Factor: make([]float64, p.width)}
	for i := range p.width {
		a, c := p.preA[i], p.preC[i]
		if a == 0 {
			return nil, unsupported("the scaling multiplies feature %d by zero", i)
		}
		sc.Factor[i], sc.Offset[i] = a, -c/a
	}
	return sc, sc.Validate()
}

// learnerOf chooses the learner of a model: the metadata entry "learner"
// if there is one, else trees for tree ensembles, linear for LinearRegressor
// and LinearClassifier and for files that gopher-learn wrote from a linear
// model, and a network for Gemm and MatMul layers.
func (p *pipeline) learnerOf() (model.Learner, error) {
	if s, ok := p.g.m.meta["learner"]; ok {
		l, err := model.ParseLearner(s)
		if err != nil || l == model.Combined {
			return 0, unsupported("metadata learner %q; use network, trees or linear", s)
		}
		switch {
		case l == model.Trees && p.kind != kindTrees, l != model.Trees && p.kind == kindTrees:
			return 0, unsupported("metadata learner %q does not match the operators %s", s, p.g.describeOps())
		}
		return l, nil
	}
	switch p.kind {
	case kindTrees:
		return model.Trees, nil
	case kindLinear:
		return model.Linear, nil
	}
	switch p.g.m.meta["gopher-learn"] {
	case "linear-regression", "logistic-regression":
		return model.Linear, nil
	}
	return model.Network, nil
}

func (p *pipeline) modelOf() (*model.Model, error) {
	learner, err := p.learnerOf()
	if err != nil {
		return nil, err
	}
	cols, err := p.columns()
	if err != nil {
		return nil, err
	}
	target := p.g.m.meta["target"]
	if target == "" {
		target = "target"
		for slices.ContainsFunc(cols, func(c model.Column) bool { return c.Name == target }) {
			target += "_"
		}
	}
	sc, err := p.scaler()
	if err != nil {
		return nil, err
	}
	m := &model.Model{Target: target, Columns: cols, Scaler: sc}
	switch learner {
	case model.Trees:
		if m.Trees, err = p.gbdtModel(false); err != nil {
			return nil, err
		}
		m.Task = m.Trees.Task
		// trees that define the side of missing values take gaps: an empty
		// or NA value becomes NaN, as in the runtime that wrote them
		if slices.ContainsFunc(m.Trees.Trees, func(t gbdt.Tree) bool { return slices.Contains(t.MissingLeft, true) }) {
			for i := range m.Columns {
				m.Columns[i].Gaps = true
			}
		}
	case model.Linear:
		if m.Linear, m.Logistic, err = p.linearModel(false); err != nil {
			return nil, err
		}
		m.Task = nn.Regression
		if m.Logistic != nil {
			m.Task = nn.Classification
		}
	default:
		if m.Network, err = p.network(false, false); err != nil {
			return nil, err
		}
		m.Task = nn.Regression
		if m.Network.Labels != nil {
			m.Task = nn.Classification
		} else if m.Network.OutputSize() != 1 {
			return nil, unsupported("the network has %d outputs and no labels; a regression model has one output (read the network alone with ReadNetwork)", m.Network.OutputSize())
		}
		if p.postC != nil {
			// The scaling of the result: y = c · s + d = s / factor + offset.
			if p.postC[0] == 0 {
				return nil, unsupported("the result is multiplied by zero")
			}
			m.TargetScaler = &learn.Scaler{Method: learn.Standardize, Offset: []float64{p.postD[0]}, Factor: []float64{1 / p.postC[0]}}
		}
	}
	for _, e := range []struct {
		key string
		to  any
	}{{"calibration", &m.Calibration}, {"threshold", &m.Threshold}} {
		if s, ok := p.g.m.meta[e.key]; ok {
			if err := json.Unmarshal([]byte(s), e.to); err != nil {
				return nil, unsupported("metadata %s: %v", e.key, err)
			}
		}
	}
	if err := m.Validate(); err != nil {
		return nil, unsupported("%v", err)
	}
	return m, nil
}

func readPipeline(r io.Reader) (*pipeline, error) {
	g, err := parseModel(r)
	if err != nil {
		return nil, err
	}
	return g.readPipeline()
}

// ReadModel reads an ONNX model into a model.Model with numeric columns, so
// it can be saved, served, explained and trained further like a model that
// gopher-learn trained. The columns are named by the metadata entry
// "features", else x0, x1, …; the scaling of the inputs becomes the model's
// Scaler, the scaling of a network's regression result its TargetScaler.
// Tree ensembles become the learner Trees, LinearRegressor and
// LinearClassifier the learner Linear, and Gemm and MatMul layers a network,
// unless the metadata entry "learner" says linear. See the package
// documentation for the graphs it reads; others fail with ErrUnsupported.
func ReadModel(r io.Reader) (*model.Model, error) {
	p, err := readPipeline(r)
	if err != nil {
		return nil, err
	}
	return p.modelOf()
}

// ReadNetwork reads Gemm or MatMul layers (or a linear operator of
// ai.onnx.ml) into a network. Scaling of the inputs is folded into the
// first layer and scaling of the result into a linear output layer, so the
// network takes and returns the values of the ONNX model.
func ReadNetwork(r io.Reader) (*nn.Network, error) {
	p, err := readPipeline(r)
	if err != nil {
		return nil, err
	}
	return p.network(true, true)
}

// ReadGBDT reads TreeEnsembleRegressor or TreeEnsembleClassifier into
// gradient-boosted trees. Scaling of the inputs is folded into the
// thresholds and scaling of a regression result into the leaves.
func ReadGBDT(r io.Reader) (*gbdt.Model, error) {
	p, err := readPipeline(r)
	if err != nil {
		return nil, err
	}
	return p.gbdtModel(true)
}

// ReadRegression reads one Gemm or MatMul layer without activation, or
// LinearRegressor, into a linear regression. Scaling of the inputs and the
// result is folded into the weights.
func ReadRegression(r io.Reader) (*linear.Regression, error) {
	p, err := readPipeline(r)
	if err != nil {
		return nil, err
	}
	m, _, err := p.linearModel(true)
	if err == nil && m == nil {
		err = unsupported("the model is a classifier; read it with ReadLogistic")
	}
	return m, err
}

// ReadLogistic reads one Gemm or MatMul layer with softmax (or sigmoid for
// two classes), or LinearClassifier, into a logistic regression. Scaling
// of the inputs is folded into the weights.
func ReadLogistic(r io.Reader) (*linear.Logistic, error) {
	p, err := readPipeline(r)
	if err != nil {
		return nil, err
	}
	_, m, err := p.linearModel(true)
	if err == nil && m == nil {
		err = unsupported("the model is a regression; read it with ReadRegression")
	}
	return m, err
}

// LoadModel reads a model from an ONNX file (see ReadModel).
func LoadModel(path string) (*model.Model, error) { return load(path, ReadModel) }

// LoadNetwork reads a network from an ONNX file (see ReadNetwork).
func LoadNetwork(path string) (*nn.Network, error) { return load(path, ReadNetwork) }

// LoadGBDT reads trees from an ONNX file (see ReadGBDT).
func LoadGBDT(path string) (*gbdt.Model, error) { return load(path, ReadGBDT) }

// LoadRegression reads a linear regression from an ONNX file (see
// ReadRegression).
func LoadRegression(path string) (*linear.Regression, error) { return load(path, ReadRegression) }

// LoadLogistic reads a logistic regression from an ONNX file (see
// ReadLogistic).
func LoadLogistic(path string) (*linear.Logistic, error) { return load(path, ReadLogistic) }
