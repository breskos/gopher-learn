package onnx

import (
	"math"

	"github.com/breskos/gopher-learn/nn"
)

// The reader turns the path from the input to the output into a pipeline:
// optional scaling of the inputs, a learner (dense layers, a tree ensemble
// or a linear operator of ai.onnx.ml) and an optional affine map of the
// result.

type learnerKind int

const (
	kindNone   learnerKind = iota
	kindDense              // Gemm or MatMul layers
	kindTrees              // TreeEnsembleRegressor or TreeEnsembleClassifier
	kindLinear             // LinearRegressor or LinearClassifier
)

type linkKind int

const (
	linkNone    linkKind = iota
	linkSigmoid          // one score, P(second class) = sigmoid
	linkSoftmax          // one score per class
)

// layer is a dense layer being read: z = W x + b, then optional layer
// normalization and an activation.
type layer struct {
	in, out int
	w       []float64 // out × in, row-major as in nn.Layer
	b       []float64
	bias    bool // b was given (a MatMul without Add has none yet)
	norm    bool
	gain    []float64
	shift   []float64
	act     nn.Activation
	hasAct  bool
}

// pipeline is what the reader found on the path.
type pipeline struct {
	g     *graphReader
	width int // features of the input; 0 while unknown

	// pre maps the input before the learner: x' = preA ⊙ x + preC. Nil
	// without scaling.
	preA, preC []float64
	// midA and midC map the outputs of the last layer, after its
	// activation, before the next layer: a batch normalization of the
	// inputs of that layer, folded into its weights. Nil without.
	midA, midC []float64

	kind   learnerKind
	layers []*layer
	trees  *treeDraft

	link   linkKind // trees: the transform of the raw scores
	binary bool     // the result is (1 - p, p) of a probability p
	probs  bool     // the result is class probabilities
	labels []string // class names given by the operators

	// postC and postD map the result: c · s + d, one value or one per
	// output. Nil without.
	postC, postD []float64

	outputs int // width of the learner's result

	linearOvR bool // LinearClassifier with one-vs-rest probabilities
}

// readPipeline reads the path of a graph.
func (g *graphReader) readPipeline() (*pipeline, error) {
	p := &pipeline{g: g, width: g.width}
	for i := 0; i < len(g.path); i++ {
		s := g.path[i]
		width := p.width
		if p.kind != kindNone {
			width = p.outputs
		}
		if ok, err := g.noop(s, width); err != nil {
			return nil, err
		} else if ok {
			continue
		}
		var err error
		switch {
		case p.kind == kindNone:
			err = p.before(s)
		case p.postC != nil:
			err = p.after(s)
		case p.kind == kindDense:
			err = p.dense(s, i)
		default:
			err = p.afterLearner(s, i)
		}
		if err != nil {
			return nil, err
		}
	}
	if p.midA != nil {
		return nil, unsupported("batch normalization after the activation of the last layer; it must be followed by a layer or follow Gemm or MatMul directly")
	}
	if p.kind == kindNone {
		return nil, unsupported("the path %s has no learner: gopher-learn reads Gemm or MatMul layers, TreeEnsembleRegressor, TreeEnsembleClassifier, TreeEnsemble, LinearRegressor and LinearClassifier", g.describeOps())
	}
	if p.width == 0 {
		return nil, unsupported("the number of input features is unknown; give the input the shape [N, features]")
	}
	if g.width != 0 && g.width != p.width {
		return nil, unsupported("the input has %d features, the model uses %d", g.width, p.width)
	}
	if p.kind == kindTrees {
		if err := p.trees.check(p.width); err != nil {
			return nil, err
		}
	}
	return p, nil
}

// setWidth sets or checks the number of input features.
func (p *pipeline) setWidth(w int, s step) error {
	switch {
	case w <= 0:
		return unsupported("%s has no inputs", s)
	case p.width == 0:
		p.width = w
	case p.width != w:
		return unsupported("%s expects %d features, the input has %d", s, w, p.width)
	}
	return nil
}

// perFeature expands a constant to one value per feature; it may hold one
// value or one per feature, as a vector or a [1, features] matrix.
func (p *pipeline) perFeature(c *constant, s step) ([]float64, error) {
	if len(c.dims) > 2 || len(c.dims) == 2 && c.dims[0] != 1 {
		return nil, unsupported("%s: constant of shape %v does not apply per feature", s, c.dims)
	}
	if c.size() == 1 && (p.width == 0 || len(c.dims) == 0 || c.dims[len(c.dims)-1] == 1) {
		if p.width == 0 {
			// The width is not known yet: keep the scalar and expand it
			// when the learner tells.
			return []float64{c.v[0]}, nil
		}
		return filled(p.width, c.v[0]), nil
	}
	if err := p.setWidth(c.size(), s); err != nil {
		return nil, err
	}
	return c.v, nil
}

// before reads a node before the learner: scaling or the learner itself.
func (p *pipeline) before(s step) error {
	g := p.g
	switch s.op {
	case "Sub", "Add", "Mul", "Div":
		c, err := g.other(s)
		if err != nil {
			return err
		}
		v, err := p.perFeature(c, s)
		if err != nil {
			return err
		}
		return p.scale(s, v)
	case "Scaler":
		if s.n.domain != mlDomain {
			break
		}
		offset, scale := s.n.attrs["offset"], s.n.attrs["scale"]
		if offset == nil || scale == nil {
			return unsupported("%s needs offset and scale", s)
		}
		o, err := p.perFeature(&constant{dims: []int64{int64(len(offset.floats))}, v: offset.floats}, s)
		if err != nil {
			return err
		}
		f, err := p.perFeature(&constant{dims: []int64{int64(len(scale.floats))}, v: scale.floats}, s)
		if err != nil {
			return err
		}
		c := make([]float64, len(f))
		if len(o) != len(f) {
			if len(o) == 1 {
				o = filled(len(f), o[0])
			} else {
				f = filled(len(o), f[0])
				c = make([]float64, len(o))
			}
		}
		for i := range c {
			c[i] = -f[i] * o[i]
		}
		p.affine(s, f, c)
		return nil
	case "BatchNormalization":
		a, c, err := p.batchNorm(s)
		if err != nil {
			return err
		}
		if err := p.setWidth(len(a), s); err != nil {
			return err
		}
		p.affine(s, a, c)
		return nil
	case "Gemm", "MatMul":
		p.kind = kindDense
		return p.dense(s, -1)
	case "TreeEnsembleRegressor", "TreeEnsembleClassifier":
		if s.n.domain != mlDomain {
			break
		}
		t, err := readTrees(s)
		if err != nil {
			return err
		}
		return p.setTrees(t)
	case "TreeEnsemble":
		if s.n.domain != mlDomain {
			break
		}
		t, err := readTreeEnsemble(s)
		if err != nil {
			return err
		}
		if t.link != linkNone {
			p.link, p.probs = t.link, true
		}
		return p.setTrees(t)

	case "LinearRegressor", "LinearClassifier":
		if s.n.domain != mlDomain {
			break
		}
		return p.linear(s)
	}
	return p.unknown(s)
}

func (p *pipeline) unknown(s step) error {
	switch s.op {
	case "LeakyRelu", "Elu", "Selu", "Gelu", "Softplus", "HardSigmoid", "PRelu", "Mish", "LogSoftmax":
		return unsupported("%s: gopher-learn networks use the activations Sigmoid, Tanh, Relu and Softmax", s)
	case "ReduceMean", "Pow", "Sqrt":
		return unsupported("%s: layer normalization must be one LayerNormalization node (opset 17 or newer)", s)
	case "Imputer":
		return unsupported("%s: fill missing values before the model; gopher-learn models take complete inputs", s)
	case "OneHotEncoder", "LabelEncoder", "CategoryMapper", "DictVectorizer", "StringNormalizer", "TfIdfVectorizer":
		return unsupported("%s: encoders of text are not read; encode the columns before the model", s)
	}
	return unsupported("%s is not supported here; the path is %s (see the package documentation for what gopher-learn reads)", s, p.g.describeOps())
}

// scale applies an elementwise operation with constant v to the scaling
// of the inputs.
func (p *pipeline) scale(s step, v []float64) error {
	n := len(v)
	switch s.op {
	case "Add":
		p.affine(s, filled(n, 1), v)
	case "Sub":
		if s.in == 0 { // x - v
			p.affine(s, filled(n, 1), mul(v, -1))
		} else { // v - x
			p.affine(s, filled(n, -1), v)
		}
	case "Mul":
		p.affine(s, v, make([]float64, n))
	case "Div":
		if s.in != 0 {
			return unsupported("%s divides by the input", s)
		}
		inv := make([]float64, n)
		for i, x := range v {
			if x == 0 {
				return unsupported("%s divides by zero", s)
			}
			inv[i] = 1 / x
		}
		p.affine(s, inv, make([]float64, n))
	}
	return nil
}

// affine composes x' = a ⊙ x + c with the scaling so far.
func (p *pipeline) affine(_ step, a, c []float64) {
	if p.preA == nil {
		p.preA, p.preC = a, c
		return
	}
	if len(p.preA) == 1 && len(a) > 1 {
		p.preA, p.preC = filled(len(a), p.preA[0]), filled(len(a), p.preC[0])
	}
	if len(a) == 1 && len(p.preA) > 1 {
		a, c = filled(len(p.preA), a[0]), filled(len(p.preA), c[0])
	}
	for i := range p.preA {
		p.preA[i], p.preC[i] = a[i]*p.preA[i], a[i]*p.preC[i]+c[i]
	}
}

// expandScalar expands scaling given as one value once the width is known.
func (p *pipeline) expandScalar() error {
	if len(p.preA) == 1 && p.width > 1 {
		p.preA, p.preC = filled(p.width, p.preA[0]), filled(p.width, p.preC[0])
	}
	if p.preA != nil && p.width > 0 && len(p.preA) != p.width {
		return unsupported("the scaling has %d values for %d features", len(p.preA), p.width)
	}
	return nil
}

func mul(v []float64, k float64) []float64 {
	out := make([]float64, len(v))
	for i, x := range v {
		out[i] = k * x
	}
	return out
}

// batchNorm reads BatchNormalization in inference mode as y = a ⊙ x + c.
func (p *pipeline) batchNorm(s step) (a, c []float64, err error) {
	if getInt(s.n, "training_mode", 0) != 0 || len(s.n.outputs) > 1 && s.n.outputs[1] != "" {
		return nil, nil, unsupported("%s is in training mode", s)
	}
	if s.in != 0 {
		return nil, nil, unsupported("%s normalizes a constant", s)
	}
	var in [4]*constant
	for i := range in {
		c, err := p.g.constIn(s, i+1)
		if err != nil {
			return nil, nil, err
		}
		if c == nil {
			return nil, nil, unsupported("%s needs scale, bias, mean and variance", s)
		}
		in[i] = c
	}
	n := in[0].size()
	for _, c := range in {
		if c.size() != n {
			return nil, nil, unsupported("%s: scale, bias, mean and variance differ in length", s)
		}
	}
	eps := getFloat(s.n, "epsilon", 1e-5)
	a, c = make([]float64, n), make([]float64, n)
	for i := range n {
		a[i] = in[0].v[i] / math.Sqrt(in[3].v[i]+eps)
		c[i] = in[1].v[i] - a[i]*in[2].v[i]
	}
	return a, c, nil
}

// dense reads a node of a network. i is its index on the path, -1 for the
// first layer.
func (p *pipeline) dense(s step, i int) error {
	g := p.g
	last := func() *layer {
		if len(p.layers) == 0 {
			return nil
		}
		return p.layers[len(p.layers)-1]
	}
	l := last()
	switch s.op {
	case "Gemm", "MatMul":
		if s.in != 0 {
			return unsupported("%s multiplies a constant by the input; the input must be the first operand", s)
		}
		w, err := g.constIn(s, 1)
		if err != nil {
			return err
		}
		if w == nil || len(w.dims) != 2 {
			return unsupported("%s needs a constant weight matrix", s)
		}
		rows, cols := int(w.dims[0]), int(w.dims[1])
		if rows <= 0 || cols <= 0 || rows*cols != len(w.v) {
			return unsupported("%s has a weight matrix of shape %v with %d values", s, w.dims, len(w.v))
		}
		trans := s.op == "Gemm" && getInt(s.n, "transB", 0) != 0
		if s.op == "Gemm" && getInt(s.n, "transA", 0) != 0 {
			return unsupported("%s transposes the input", s)
		}
		nl := &layer{}
		if trans {
			nl.out, nl.in = rows, cols
			nl.w = slicesClone(w.v)
		} else {
			nl.in, nl.out = rows, cols
			nl.w = make([]float64, rows*cols)
			for r := range rows {
				for c := range cols {
					nl.w[c*rows+r] = w.v[r*cols+c]
				}
			}
		}
		nl.b = make([]float64, nl.out)
		if s.op == "Gemm" {
			alpha, beta := getFloat(s.n, "alpha", 1), getFloat(s.n, "beta", 1)
			for j := range nl.w {
				nl.w[j] *= alpha
			}
			c, err := g.constIn(s, 2)
			if err != nil {
				return err
			}
			if c != nil {
				switch {
				case c.size() == 1:
					nl.b = filled(nl.out, beta*c.v[0])
				case c.size() == nl.out && (len(c.dims) == 1 || len(c.dims) == 2 && c.dims[0] == 1):
					nl.b = mul(c.v, beta)
				default:
					return unsupported("%s: bias of shape %v for %d outputs", s, c.dims, nl.out)
				}
			}
			nl.bias = true
		}
		if l == nil {
			if err := p.setWidth(nl.in, s); err != nil {
				return err
			}
			if err := p.expandScalar(); err != nil {
				return err
			}
		} else if nl.in != l.out {
			return unsupported("%s expects %d inputs, the previous layer has %d outputs", s, nl.in, l.out)
		}
		if p.midA != nil {
			// W·(a ⊙ x + c) + b = (W·diag(a))·x + (W·c + b)
			for r := range nl.out {
				row := nl.w[r*nl.in : (r+1)*nl.in]
				for k := range row {
					nl.b[r] += row[k] * p.midC[k]
					row[k] *= p.midA[k]
				}
			}
			nl.bias, p.midA, p.midC = true, nil, nil
		}
		p.layers = append(p.layers, nl)
		p.outputs = nl.out
		return nil
	case "Add", "Sub", "Mul", "Div":
		other, err := g.other(s)
		if err != nil {
			return err
		}
		switch {
		case !l.hasAct && !l.norm && !l.bias && s.op == "Add":
			// A MatMul followed by Add: the bias.
			b, err := perOutput(other, l.out, s)
			if err != nil {
				return err
			}
			l.b, l.bias = b, true
			return nil
		case p.tail(i):
			return p.after(s)
		case !l.hasAct && !l.norm:
			// An affine map between a layer and the next one changes the
			// layer's weights.
			v, err := perOutput(other, l.out, s)
			if err != nil {
				return err
			}
			return foldOutput(l, s, v)
		}
		return unsupported("%s after an activation or normalization; gopher-learn layers are Gemm, LayerNormalization, activation", s)
	case "BatchNormalization":
		a, c, err := p.batchNorm(s)
		if err != nil {
			return err
		}
		if l.hasAct || l.norm || p.midA != nil {
			// the inputs of the next layer, as nn.BatchNorm.Inputs exports
			if len(a) != l.out {
				return unsupported("%s normalizes %d values, the layer has %d outputs", s, len(a), l.out)
			}
			if p.midA == nil {
				p.midA, p.midC = a, c
				return nil
			}
			for r := range a {
				p.midA[r], p.midC[r] = a[r]*p.midA[r], a[r]*p.midC[r]+c[r]
			}
			return nil
		}
		if len(a) != l.out {
			return unsupported("%s normalizes %d values, the layer has %d outputs", s, len(a), l.out)
		}
		for r := range l.out {
			for k := range l.in {
				l.w[r*l.in+k] *= a[r]
			}
			l.b[r] = a[r]*l.b[r] + c[r]
		}
		l.bias = true
		return nil
	case "LayerNormalization":
		if l.hasAct || l.norm {
			return unsupported("%s after an activation; gopher-learn layers are Gemm, LayerNormalization, activation", s)
		}
		if ax := getInt(s.n, "axis", -1); ax != -1 && ax != 1 {
			return unsupported("%s normalizes along axis %d", s, ax)
		}
		if eps := getFloat(s.n, "epsilon", 1e-5); math.Abs(eps-1e-5) > 1e-7 {
			return unsupported("%s has epsilon %g; gopher-learn layer normalization uses 1e-5", s, eps)
		}
		gain, err := g.constIn(s, 1)
		if err != nil {
			return err
		}
		if gain == nil {
			return unsupported("%s needs a scale", s)
		}
		shift, err := g.constIn(s, 2)
		if err != nil {
			return err
		}
		gv, err := perOutput(gain, l.out, s)
		if err != nil {
			return err
		}
		sv := make([]float64, l.out)
		if shift != nil {
			if sv, err = perOutput(shift, l.out, s); err != nil {
				return err
			}
		}
		l.norm, l.gain, l.shift, l.bias = true, gv, sv, true
		return nil
	case "Sigmoid", "Tanh", "Relu", "Softmax":
		if l.hasAct {
			return unsupported("%s: a layer has one activation", s)
		}
		switch s.op {
		case "Sigmoid":
			l.act = nn.Sigmoid
		case "Tanh":
			l.act = nn.Tanh
		case "Relu":
			l.act = nn.ReLU
		case "Softmax":
			if ax := getInt(s.n, "axis", -1); ax != -1 && ax != 1 {
				return unsupported("%s along axis %d", s, ax)
			}
			l.act = nn.Softmax
			p.probs = true
		}
		l.hasAct, l.bias = true, true
		return nil
	case "binary":
		if l.act != nn.Sigmoid || l.out != 1 {
			return unsupported("%s: (1 - p, p) needs one sigmoid output", s)
		}
		p.binary, p.probs = true, true
		p.outputs = 2
		return nil
	case "Normalizer":
		return p.normalizer(s)
	case "ZipMap":
		return p.zipMap(s)
	}
	return p.unknown(s)
}

// tail reports whether the nodes from index i on are only elementwise
// operations with one constant value (and nodes that change nothing): an
// affine map of the result, such as the scaling of regression targets.
func (p *pipeline) tail(i int) bool {
	if i < 0 {
		return false
	}
	for _, s := range p.g.path[i:] {
		if ok, err := p.g.noop(s, p.outputs); ok && err == nil {
			continue
		}
		switch s.op {
		case "Add", "Sub", "Mul", "Div":
			if len(s.n.inputs) != 2 {
				return false
			}
			c := p.g.consts[s.n.inputs[1-s.in]]
			if c == nil || c.size() != 1 && c.size() != p.outputs {
				return false
			}
		default:
			return false
		}
	}
	return true
}

func perOutput(c *constant, n int, s step) ([]float64, error) {
	if c == nil {
		return nil, unsupported("%s needs a constant", s)
	}
	switch {
	case c.size() == 1:
		return filled(n, c.v[0]), nil
	case c.size() == n && (len(c.dims) <= 1 || len(c.dims) == 2 && c.dims[0] == 1):
		return slicesClone(c.v), nil
	}
	return nil, unsupported("%s: constant of shape %v for %d values", s, c.dims, n)
}

// foldOutput applies an elementwise operation with v to the outputs of a
// layer without activation.
func foldOutput(l *layer, s step, v []float64) error {
	for r := range l.out {
		a, c := 1.0, 0.0
		switch s.op {
		case "Add":
			c = v[r]
		case "Sub":
			if s.in == 0 {
				c = -v[r]
			} else {
				a, c = -1, v[r]
			}
		case "Mul":
			a = v[r]
		case "Div":
			if s.in != 0 || v[r] == 0 {
				return unsupported("%s divides by the input or by zero", s)
			}
			a = 1 / v[r]
		}
		for k := range l.in {
			l.w[r*l.in+k] *= a
		}
		l.b[r] = a*l.b[r] + c
	}
	l.bias = true
	return nil
}

// after reads an elementwise operation on the result.
func (p *pipeline) after(s step) error {
	switch s.op {
	case "Add", "Sub", "Mul", "Div":
	case "ZipMap":
		return p.zipMap(s)
	default:
		return unsupported("%s after the scaling of the result; only Add, Sub, Mul and Div can follow", s)
	}
	if p.probs {
		return unsupported("%s changes probabilities", s)
	}
	c, err := p.g.other(s)
	if err != nil {
		return err
	}
	v, err := perOutput(c, p.outputs, s)
	if err != nil {
		return err
	}
	if p.postC == nil {
		p.postC, p.postD = filled(p.outputs, 1), make([]float64, p.outputs)
	}
	for r := range v {
		switch s.op {
		case "Add":
			p.postD[r] += v[r]
		case "Sub":
			if s.in == 0 {
				p.postD[r] -= v[r]
			} else {
				p.postC[r], p.postD[r] = -p.postC[r], v[r]-p.postD[r]
			}
		case "Mul":
			p.postC[r], p.postD[r] = p.postC[r]*v[r], p.postD[r]*v[r]
		case "Div":
			if s.in != 0 || v[r] == 0 {
				return unsupported("%s divides by the result or by zero", s)
			}
			p.postC[r], p.postD[r] = p.postC[r]/v[r], p.postD[r]/v[r]
		}
	}
	return nil
}

// setTrees makes a tree ensemble the learner.
func (p *pipeline) setTrees(t *treeDraft) error {
	g := p.g
	p.kind, p.trees = kindTrees, t
	// With float inputs a runtime compares float32 values; the
	// thresholds then reproduce that for float64 inputs (see build).
	t.float32 = g.elem == typeFloat && !t.double
	p.outputs = t.targets
	if t.classifier {
		p.probs, p.labels = true, t.labels
		p.link = t.link
	}
	if t.width > 0 {
		if p.width == 0 {
			p.width = t.width
		}
	}
	return p.expandScalar()
}

// afterLearner reads a node after a tree ensemble or linear operator.
func (p *pipeline) afterLearner(s step, i int) error {
	switch s.op {
	case "Sigmoid":
		if p.kind != kindTrees || p.trees.classifier || p.link != linkNone || p.outputs != 1 {
			return unsupported("%s: sigmoid needs one raw score of a TreeEnsembleRegressor", s)
		}
		p.link, p.probs = linkSigmoid, true
		return nil
	case "Softmax":
		if p.kind != kindTrees || p.trees.classifier || p.link != linkNone || p.outputs < 2 {
			return unsupported("%s: softmax needs the raw scores of a TreeEnsembleRegressor with several targets", s)
		}
		if ax := getInt(s.n, "axis", -1); ax != -1 && ax != 1 {
			return unsupported("%s along axis %d", s, ax)
		}
		p.link, p.probs = linkSoftmax, true
		return nil
	case "binary":
		if p.link != linkSigmoid || p.binary || p.outputs != 1 {
			return unsupported("%s: (1 - p, p) needs one sigmoid output", s)
		}
		p.binary = true
		p.outputs = 2
		return nil
	case "Normalizer":
		return p.normalizer(s)
	case "ZipMap":
		return p.zipMap(s)
	case "Add", "Sub", "Mul", "Div":
		if p.probs || !p.tail(i) {
			return unsupported("%s after the learner: only an affine map of a regression result can follow", s)
		}
		return p.after(s)
	}
	return p.unknown(s)
}

// normalizer accepts an L1 normalization of probabilities that already sum
// to one.
func (p *pipeline) normalizer(s step) error {
	if s.n.domain != mlDomain || getString(s.n, "norm", "MAX") != "L1" || !p.probs {
		return unsupported("%s: only an L1 Normalizer of probabilities is read", s)
	}
	if p.kind == kindLinear && p.linearOvR {
		return unsupported("%s: one-vs-rest probabilities (LinearClassifier with LOGISTIC for more than two classes) cannot be read; use a multinomial model", s)
	}
	return nil
}

// zipMap accepts the ZipMap that turns probabilities into a sequence of
// maps; its keys are the class names.
func (p *pipeline) zipMap(s step) error {
	if s.n.domain != mlDomain || !p.probs {
		return unsupported("%s needs probabilities", s)
	}
	var labels []string
	if a := s.n.attrs["classlabels_strings"]; a != nil {
		labels = a.strings
	} else if a := s.n.attrs["classlabels_int64s"]; a != nil {
		for _, v := range a.ints {
			labels = append(labels, itoa(v))
		}
	}
	if labels != nil && p.labels == nil {
		p.labels = labels
	}
	return nil
}

func slicesClone(v []float64) []float64 { return append([]float64(nil), v...) }
