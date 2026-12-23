package onnx

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"slices"
	"strconv"
	"strings"
)

// ErrFormat is returned for data that is not a well-formed ONNX model.
var ErrFormat = errors.New("onnx: invalid ONNX file")

// ErrUnsupported is returned for a well-formed ONNX model that is not in the
// profile the reader understands (see the package documentation). The
// message names the node or attribute that is the reason.
var ErrUnsupported = errors.New("onnx: unsupported model")

// ErrTooLarge is returned for files larger than MaxFileSize.
var ErrTooLarge = errors.New("onnx: file too large")

// MaxFileSize is the largest file the Read and Load functions accept, in
// bytes. It protects services that read files from untrusted sources from
// running out of memory; lower it on small devices.
var MaxFileSize int64 = 1 << 30

func unsupported(format string, args ...any) error {
	return fmt.Errorf("%w: "+format, append([]any{ErrUnsupported}, args...)...)
}

// readAll reads a file of at most MaxFileSize bytes.
func readAll(r io.Reader) ([]byte, error) {
	b, err := io.ReadAll(io.LimitReader(r, MaxFileSize+1))
	if err != nil {
		return nil, err
	}
	if int64(len(b)) > MaxFileSize {
		return nil, ErrTooLarge
	}
	return b, nil
}

// load opens a file and reads it with fn.
func load[T any](path string, fn func(io.Reader) (T, error)) (T, error) {
	f, err := os.Open(path)
	if err != nil {
		var zero T
		return zero, err
	}
	defer func() { _ = f.Close() }()
	return fn(f)
}

// constant is a tensor whose value is known when the model is read.
type constant struct {
	dims []int64
	v    []float64
}

func (c *constant) size() int { return len(c.v) }

// all reports whether every value of c equals v.
func (c *constant) all(v float64) bool {
	for _, x := range c.v {
		if x != v {
			return false
		}
	}
	return len(c.v) > 0
}

// step is a node on the path from the input to the output the reader
// follows. op is the operator, or "binary" for the pair (1 - p, p) the
// reader recognizes as one step.
type step struct {
	n   *nodeProto
	op  string
	in  int    // the input on the path
	out string // the output on the path
}

func (s step) String() string { return describe(s.n) }

func describe(n *nodeProto) string {
	name := n.name
	if name == "" && len(n.outputs) > 0 {
		name = n.outputs[0]
	}
	return fmt.Sprintf("node %q (%s)", name, n.op)
}

// graphReader holds the parts of a model that the reader works with.
type graphReader struct {
	m        *modelProto
	consts   map[string]*constant
	producer map[string]*nodeProto
	dynamic  map[string]bool // tensors that depend on the input
	input    string
	elem     int64 // element type of the input: float or double
	width    int   // features; 0 while unknown
	output   string
	path     []step
}

// parseModel decodes a model and finds the path from its input to the
// output the reader takes.
func parseModel(r io.Reader) (*graphReader, error) {
	b, err := readAll(r)
	if err != nil {
		return nil, err
	}
	if len(bytes.TrimSpace(b)) == 0 {
		return nil, fmt.Errorf("%w: empty file", ErrFormat)
	}
	m, err := pbModel(b)
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrFormat, err)
	}
	if m.graph == nil {
		return nil, fmt.Errorf("%w: no graph (is this an ONNX model?)", ErrFormat)
	}
	g := &graphReader{m: m, consts: map[string]*constant{}, producer: map[string]*nodeProto{}, dynamic: map[string]bool{}}
	if err := g.prepare(); err != nil {
		return nil, err
	}
	return g, nil
}

func (g *graphReader) prepare() error {
	gr := g.m.graph
	if gr.sparse {
		return unsupported("the graph has sparse initializers")
	}
	for _, t := range gr.inits {
		v, err := t.values()
		if err != nil {
			return unsupported("%v", err)
		}
		g.consts[t.name] = &constant{dims: t.dims, v: v}
	}
	// The graph input: one tensor that is not an initializer (models of IR
	// version 3 and older list the initializers as inputs, too).
	var inputs []valueInfoProto
	for _, in := range gr.inputs {
		if _, ok := g.consts[in.name]; !ok {
			inputs = append(inputs, in)
		}
	}
	if len(inputs) != 1 {
		names := make([]string, len(inputs))
		for i, in := range inputs {
			names[i] = in.name
		}
		return unsupported("the model has %d inputs %v; gopher-learn reads models with one input [N, features]", len(inputs), names)
	}
	in := inputs[0]
	if in.kind != "tensor" || in.elem != typeFloat && in.elem != typeDouble {
		return unsupported("input %q is not a float or double tensor", in.name)
	}
	if in.shape != nil && len(in.shape) != 2 {
		return unsupported("input %q has %d dimensions; gopher-learn reads inputs of shape [N, features]", in.name, len(in.shape))
	}
	if len(in.shape) == 2 && in.shape[1] > 0 {
		if in.shape[1] > math.MaxInt32 {
			return unsupported("input %q is too wide", in.name)
		}
		g.width = int(in.shape[1])
	}
	g.input, g.elem = in.name, in.elem
	g.dynamic[in.name] = true
	for _, n := range gr.nodes {
		if n.domain != "" && n.domain != mlDomain {
			return unsupported("%s is in the domain %q; gopher-learn reads the domains ai.onnx and ai.onnx.ml", describe(n), n.domain)
		}
		dyn := false
		for _, i := range n.inputs {
			if g.dynamic[i] {
				dyn = true
			}
		}
		for _, o := range n.outputs {
			if o != "" {
				g.producer[o] = n
				g.dynamic[o] = dyn
			}
		}
		if !dyn {
			// Constants and operations on constants alone are computed now
			// when the reader knows them; others fail later if needed.
			if err := g.fold(n); err != nil {
				return err
			}
		}
	}
	if err := g.chooseOutput(); err != nil {
		return err
	}
	return g.follow()
}

// fold computes a node whose inputs are all constants, if the reader knows
// its operator.
func (g *graphReader) fold(n *nodeProto) error {
	if len(n.outputs) != 1 {
		return nil
	}
	in := func(i int) *constant {
		if i < len(n.inputs) {
			return g.consts[n.inputs[i]]
		}
		return nil
	}
	var c *constant
	switch n.op {
	case "Constant":
		switch a := n.attrs; {
		case a["value"] != nil && a["value"].t != nil:
			v, err := a["value"].t.values()
			if err != nil {
				return unsupported("%s: %v", describe(n), err)
			}
			c = &constant{dims: a["value"].t.dims, v: v}
		case a["value_float"] != nil:
			c = &constant{v: []float64{a["value_float"].f}}
		case a["value_floats"] != nil:
			c = &constant{dims: []int64{int64(len(a["value_floats"].floats))}, v: a["value_floats"].floats}
		case a["value_int"] != nil:
			c = &constant{v: []float64{float64(a["value_int"].i)}}
		case a["value_ints"] != nil:
			v := make([]float64, len(a["value_ints"].ints))
			for i, x := range a["value_ints"].ints {
				v[i] = float64(x)
			}
			c = &constant{dims: []int64{int64(len(v))}, v: v}
		default:
			return nil
		}
	case "Identity", "Cast":
		c = in(0)
	case "Add", "Sub", "Mul", "Div":
		a, b := in(0), in(1)
		if a == nil || b == nil || a.size() == 0 || b.size() == 0 || a.size() != b.size() && a.size() != 1 && b.size() != 1 {
			return nil
		}
		size, dims := max(a.size(), b.size()), a.dims
		if b.size() > a.size() {
			dims = b.dims
		}
		v := make([]float64, size)
		for i := range v {
			x, y := a.v[i%a.size()], b.v[i%b.size()]
			switch n.op {
			case "Add":
				v[i] = x + y
			case "Sub":
				v[i] = x - y
			case "Mul":
				v[i] = x * y
			case "Div":
				v[i] = x / y
			}
		}
		c = &constant{dims: dims, v: v}
	case "Transpose":
		x := in(0)
		if x == nil || len(x.dims) != 2 {
			return nil
		}
		if p := n.attrs["perm"]; p != nil && !slices.Equal(p.ints, []int64{1, 0}) {
			return nil
		}
		rows, cols := int(x.dims[0]), int(x.dims[1])
		v := make([]float64, len(x.v))
		for i := range rows {
			for j := range cols {
				v[j*rows+i] = x.v[i*cols+j]
			}
		}
		c = &constant{dims: []int64{x.dims[1], x.dims[0]}, v: v}
	case "Reshape", "Squeeze", "Unsqueeze", "Flatten":
		x := in(0)
		if x == nil {
			return nil
		}
		// The values keep their order; the reader only needs the number of
		// rows and columns of matrices, so reshapes to two dimensions keep
		// the shape and others drop it.
		dims := []int64(nil)
		if n.op == "Reshape" {
			if s := in(1); s != nil && len(s.v) == 2 {
				r, k := s.v[0], s.v[1]
				switch {
				case r > 0 && k > 0:
					dims = []int64{int64(r), int64(k)}
				case r == -1 && k > 0:
					dims = []int64{int64(len(x.v)) / int64(k), int64(k)}
				case k == -1 && r > 0:
					dims = []int64{int64(r), int64(len(x.v)) / int64(r)}
				}
			}
		}
		c = &constant{dims: dims, v: x.v}
	default:
		return nil
	}
	if c != nil {
		// A shape that does not fit the values (a wrong Reshape) is dropped:
		// the readers then refuse the constant where they need a matrix.
		count := int64(1)
		for _, d := range c.dims {
			if d <= 0 || d > int64(len(c.v)) {
				count = -1
				break
			}
			count *= d
		}
		if count != int64(len(c.v)) {
			c = &constant{v: c.v}
		}
		g.consts[n.outputs[0]] = c
	}
	return nil
}

// chooseOutput picks the output the reader takes: the only float tensor
// output, or among several the one named probabilities, value or output.
// Outputs of labels (integer or string tensors) are left out: gopher-learn
// computes the labels itself. A sequence of maps (ZipMap) counts as the
// probabilities.
func (g *graphReader) chooseOutput() error {
	if _, ok := g.m.meta["calibration"]; ok {
		// A calibrated model that gopher-learn wrote: read the scores before
		// the calibration, which ReadModel restores from the metadata.
		if s := g.m.meta["scores"]; s != "" && g.producer[s] != nil {
			g.output = s
			return nil
		}
		return unsupported("the metadata has a calibration but no tensor \"scores\" with the scores before it")
	}
	var cands []string
	for _, o := range g.m.graph.outputs {
		switch {
		case o.kind == "tensor" && (o.elem == typeFloat || o.elem == typeDouble):
			cands = append(cands, o.name)
		case o.kind == "sequence" || o.kind == "map":
			if p := g.producer[o.name]; p != nil && p.op == "ZipMap" {
				cands = append(cands, o.name)
			}
		}
	}
	switch len(cands) {
	case 0:
		return unsupported("the model has no float output")
	case 1:
		g.output = cands[0]
		return nil
	}
	for _, want := range []string{"probabilities", "value", "output", "variable", "output_probability", "probability"} {
		if slices.Contains(cands, want) {
			g.output = want
			return nil
		}
	}
	return unsupported("the model has several float outputs %v; name the one to read probabilities, value or output", cands)
}

// follow walks back from the output to the input and records the path.
// Every node on it has one input that depends on the graph input, except
// the pair (1 - p, p) that turns a probability into two.
func (g *graphReader) follow() error {
	cur := g.output
	if !g.dynamic[cur] {
		return unsupported("the output %q does not depend on the input", cur)
	}
	var rev []step
	for cur != g.input {
		n := g.producer[cur]
		if n == nil {
			if !g.dynamic[cur] {
				return unsupported("the output %q does not depend on the input", g.output)
			}
			return unsupported("tensor %q has no producer", cur)
		}
		if len(rev) > 10000 {
			return unsupported("the graph is too long")
		}
		var dyn []int
		for i, in := range n.inputs {
			if g.dynamic[in] {
				dyn = append(dyn, i)
			}
		}
		switch {
		case len(dyn) == 1:
			rev = append(rev, step{n: n, op: n.op, in: dyn[0], out: cur})
			cur = n.inputs[dyn[0]]
			continue
		case n.op == "Concat" && len(n.inputs) == 2 && len(dyn) == 2:
			if p, ok := g.complement(n); ok {
				rev = append(rev, step{n: n, op: "binary", in: 1, out: cur})
				cur = p
				continue
			}
		}
		return unsupported("%s combines %d inputs that depend on the model input; gopher-learn reads a chain of operators (see the package documentation)", describe(n), len(dyn))
	}
	slices.Reverse(rev)
	g.path = rev
	return nil
}

// complement reports whether a Concat node joins 1 - p and p along the
// last axis, and returns p.
func (g *graphReader) complement(n *nodeProto) (string, bool) {
	if a := n.attrs["axis"]; a == nil || a.i != 1 && a.i != -1 {
		return "", false
	}
	sub := g.producer[n.inputs[0]]
	p := n.inputs[1]
	if sub == nil || sub.op != "Sub" || len(sub.inputs) != 2 || sub.inputs[1] != p {
		return "", false
	}
	one := g.consts[sub.inputs[0]]
	if one == nil || !one.all(1) {
		return "", false
	}
	return p, true
}

// constIn returns the constant input i of a node on the path.
func (g *graphReader) constIn(s step, i int) (*constant, error) {
	if i >= len(s.n.inputs) || s.n.inputs[i] == "" {
		return nil, nil
	}
	c := g.consts[s.n.inputs[i]]
	if c == nil {
		return nil, unsupported("%s: input %q is neither the model input nor a constant the reader can compute", s, s.n.inputs[i])
	}
	return c, nil
}

// other returns the constant operand of an elementwise operation with two
// inputs, one of them on the path.
func (g *graphReader) other(s step) (*constant, error) {
	if len(s.n.inputs) != 2 {
		return nil, unsupported("%s has %d inputs, want 2", s, len(s.n.inputs))
	}
	c, err := g.constIn(s, 1-s.in)
	if err == nil && c == nil {
		err = unsupported("%s needs a constant operand", s)
	}
	return c, err
}

// attrInt returns an integer attribute or its default.
func getInt(n *nodeProto, name string, def int64) int64 {
	if a := n.attrs[name]; a != nil {
		return a.i
	}
	return def
}

func getFloat(n *nodeProto, name string, def float64) float64 {
	if a := n.attrs[name]; a != nil {
		return a.f
	}
	return def
}

func getString(n *nodeProto, name, def string) string {
	if a := n.attrs[name]; a != nil {
		return a.s
	}
	return def
}

// metaStrings reads a metadata entry holding a JSON array of strings.
func (g *graphReader) metaStrings(key string) ([]string, error) {
	s, ok := g.m.meta[key]
	if !ok {
		return nil, nil
	}
	var v []string
	if err := json.Unmarshal([]byte(s), &v); err != nil {
		return nil, unsupported("metadata %q must be a JSON array of strings, got %q", key, s)
	}
	return v, nil
}

// defaultLabels names k classes 0, 1, …
func defaultLabels(k int) []string {
	l := make([]string, k)
	for i := range l {
		l[i] = strconv.Itoa(i)
	}
	return l
}

// noop reports whether a node on the path leaves a [N, features] tensor as
// it is.
func (g *graphReader) noop(s step, width int) (bool, error) {
	n := s.n
	switch s.op {
	case "Identity":
		return true, nil
	case "Dropout":
		if c, err := g.constIn(s, 2); err != nil || c != nil && !c.all(0) {
			return false, unsupported("%s is in training mode", s)
		}
		return true, nil
	case "Cast":
		to := getInt(n, "to", 0)
		if to != typeFloat && to != typeDouble {
			return false, unsupported("%s casts to %s", s, typeName(to))
		}
		return true, nil
	case "Flatten":
		if getInt(n, "axis", 1) != 1 {
			return false, unsupported("%s flattens along axis %d", s, getInt(n, "axis", 1))
		}
		return true, nil
	case "Reshape":
		c, err := g.constIn(s, 1)
		if err != nil {
			return false, err
		}
		if c != nil && len(c.v) == 2 && (c.v[0] == -1 || c.v[0] == 0) && (width == 0 || c.v[1] == float64(width) || c.v[1] == -1 || c.v[1] == 0) {
			return true, nil
		}
		return false, unsupported("%s changes the shape of the features", s)
	}
	return false, nil
}

// describeOps lists the operators of the path, for error messages.
func (g *graphReader) describeOps() string {
	ops := make([]string, len(g.path))
	for i, s := range g.path {
		ops[i] = s.op
	}
	return strings.Join(ops, " → ")
}
