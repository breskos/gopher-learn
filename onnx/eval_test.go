package onnx

import (
	"encoding/binary"
	"fmt"
	"math"
	"slices"
	"testing"
)

// A small ONNX decoder and reference evaluator for the operators the
// exporters use. It checks that the exported graphs compute what the Go
// models compute; the ONNX Runtime check in CI (testdata/check.py) checks
// that real runtimes agree.

type field struct {
	num, wire int
	v         uint64
	b         []byte
}

func decode(t testing.TB, b []byte) []field {
	t.Helper()
	var out []field
	for len(b) > 0 {
		key, n := binary.Uvarint(b)
		if n <= 0 {
			t.Fatal("bad key")
		}
		b = b[n:]
		f := field{num: int(key >> 3), wire: int(key & 7)}
		switch f.wire {
		case 0:
			f.v, n = binary.Uvarint(b)
			b = b[n:]
		case 2:
			l, n := binary.Uvarint(b)
			b = b[n:]
			f.b, b = b[:l], b[l:]
		case 5:
			f.v, b = uint64(binary.LittleEndian.Uint32(b)), b[4:]
		default:
			t.Fatalf("wire type %d", f.wire)
		}
		out = append(out, f)
	}
	return out
}

func packedInts(b []byte) []int64 {
	var out []int64
	for len(b) > 0 {
		v, n := binary.Uvarint(b)
		out = append(out, int64(v))
		b = b[n:]
	}
	return out
}

func packedFloats(b []byte) []float64 {
	out := make([]float64, len(b)/4)
	for i := range out {
		out[i] = float64(math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:])))
	}
	return out
}

type dnode struct {
	op, domain      string
	inputs, outputs []string
	attrs           map[string]dattr
}

type dattr struct {
	kind    int
	f       float64
	i       int64
	s       string
	floats  []float64
	ints    []int64
	strings []string
}

type value struct {
	shape []int
	data  []float64
	ints  []int64
}

type dmodel struct {
	ir      int64
	opsets  map[string]int64
	nodes   []dnode
	inits   map[string]value
	inputs  []string
	outputs []string
	meta    map[string]string
}

func decodeModel(t testing.TB, b []byte) *dmodel {
	t.Helper()
	m := &dmodel{opsets: map[string]int64{}, inits: map[string]value{}, meta: map[string]string{}}
	for _, f := range decode(t, b) {
		switch f.num {
		case 1:
			m.ir = int64(f.v)
		case 8:
			var dom string
			var ver int64
			for _, g := range decode(t, f.b) {
				switch g.num {
				case 1:
					dom = string(g.b)
				case 2:
					ver = int64(g.v)
				}
			}
			m.opsets[dom] = ver
		case 14:
			kv := decode(t, f.b)
			m.meta[string(kv[0].b)] = string(kv[1].b)
		case 7:
			for _, g := range decode(t, f.b) {
				switch g.num {
				case 1:
					m.nodes = append(m.nodes, decodeNode(t, g.b))
				case 5:
					name, v := decodeTensor(t, g.b)
					m.inits[name] = v
				case 11, 12:
					name := string(decode(t, g.b)[0].b)
					if g.num == 11 {
						m.inputs = append(m.inputs, name)
					} else {
						m.outputs = append(m.outputs, name)
					}
				}
			}
		}
	}
	return m
}

func decodeTensor(t testing.TB, b []byte) (string, value) {
	var v value
	var name string
	for _, f := range decode(t, b) {
		switch f.num {
		case 1:
			for _, d := range packedInts(f.b) {
				v.shape = append(v.shape, int(d))
			}
		case 4:
			v.data = packedFloats(f.b)
		case 7:
			v.ints = packedInts(f.b)
		case 8:
			name = string(f.b)
		}
	}
	return name, v
}

func decodeNode(t testing.TB, b []byte) dnode {
	n := dnode{attrs: map[string]dattr{}}
	for _, f := range decode(t, b) {
		switch f.num {
		case 1:
			n.inputs = append(n.inputs, string(f.b))
		case 2:
			n.outputs = append(n.outputs, string(f.b))
		case 4:
			n.op = string(f.b)
		case 7:
			n.domain = string(f.b)
		case 5:
			var a dattr
			var name string
			for _, g := range decode(t, f.b) {
				switch g.num {
				case 1:
					name = string(g.b)
				case 2:
					a.f = float64(math.Float32frombits(uint32(g.v)))
				case 3:
					a.i = int64(g.v)
				case 4:
					a.s = string(g.b)
				case 7:
					a.floats = packedFloats(g.b)
				case 8:
					a.ints = packedInts(g.b)
				case 9:
					a.strings = append(a.strings, string(g.b))
				case 20:
					a.kind = int(g.v)
				}
			}
			n.attrs[name] = a
		}
	}
	return n
}

func f32(v float64) float64 { return float64(float32(v)) }

// run evaluates the graph on a batch of inputs.
func (m *dmodel) run(t testing.TB, x [][]float64) map[string]value {
	t.Helper()
	vals := map[string]value{}
	for k, v := range m.inits {
		vals[k] = v
	}
	in := value{shape: []int{len(x), len(x[0])}}
	for _, row := range x {
		for _, v := range row {
			in.data = append(in.data, f32(v))
		}
	}
	vals["input"] = in
	get := func(name string) value {
		v, ok := vals[name]
		if !ok {
			t.Fatalf("value %q not computed", name)
		}
		return v
	}
	for _, n := range m.nodes {
		ins := make([]value, len(n.inputs))
		for i, name := range n.inputs {
			ins[i] = get(name)
		}
		vals[n.outputs[0]] = eval(t, n, ins)
	}
	out := map[string]value{}
	for _, name := range m.outputs {
		out[name] = get(name)
	}
	return out
}

func unary(a value, fn func(float64) float64) value {
	out := value{shape: a.shape, data: make([]float64, len(a.data))}
	for i, v := range a.data {
		out.data[i] = f32(fn(v))
	}
	return out
}

// dims returns the shape of v as rows and columns: a scalar is 1 × 1, a
// vector one row.
func dims(v value) (int, int) {
	switch len(v.shape) {
	case 0:
		return 1, 1
	case 1:
		return 1, v.shape[0]
	}
	return v.shape[0], v.shape[1]
}

// broadcast applies fn element-wise with the broadcasting of ONNX for
// scalars, vectors and matrices.
func broadcast(a, b value, fn func(x, y float64) float64) value {
	return broadcastN([]value{a, b}, func(x []float64) float64 { return fn(x[0], x[1]) })
}

func broadcastN(in []value, fn func(x []float64) float64) value {
	rows, cols, matrix := 1, 1, false
	for _, v := range in {
		r, c := dims(v)
		rows, cols = max(rows, r), max(cols, c)
		matrix = matrix || len(v.shape) == 2
	}
	out := value{shape: []int{rows, cols}}
	if !matrix {
		out.shape = []int{cols}
	}
	x := make([]float64, len(in))
	for r := range rows {
		for c := range cols {
			for i, v := range in {
				vr, vc := dims(v)
				x[i] = v.data[(r%vr)*vc+c%vc]
			}
			out.data = append(out.data, f32(fn(x)))
		}
	}
	return out
}

func boolean(b bool) float64 {
	if b {
		return 1
	}
	return 0
}

func eval(t testing.TB, n dnode, in []value) value {
	t.Helper()
	switch n.op {
	case "Identity":
		return in[0]
	case "Gemm":
		a, b, c := in[0], in[1], in[2]
		if n.attrs["transB"].i != 1 {
			t.Fatal("Gemm without transB")
		}
		rows, k, m := a.shape[0], a.shape[1], b.shape[0]
		if b.shape[1] != k {
			t.Fatalf("Gemm shapes %v %v", a.shape, b.shape)
		}
		out := value{shape: []int{rows, m}, data: make([]float64, rows*m)}
		for r := range rows {
			for j := range m {
				var s float64
				for q := range k {
					s += a.data[r*k+q] * b.data[j*k+q]
				}
				out.data[r*m+j] = f32(s + c.data[j%len(c.data)])
			}
		}
		return out
	case "Sigmoid":
		return unary(in[0], func(v float64) float64 { return 1 / (1 + math.Exp(-v)) })
	case "Tanh":
		return unary(in[0], math.Tanh)
	case "Relu":
		return unary(in[0], func(v float64) float64 { return max(v, 0) })
	case "Add":
		return broadcast(in[0], in[1], func(x, y float64) float64 { return x + y })
	case "Sub":
		return broadcast(in[0], in[1], func(x, y float64) float64 { return x - y })
	case "Mul":
		return broadcast(in[0], in[1], func(x, y float64) float64 { return x * y })
	case "Div":
		return broadcast(in[0], in[1], func(x, y float64) float64 { return x / y })
	case "Log":
		return unary(in[0], math.Log)
	case "Less": // booleans are 0 and 1
		return broadcast(in[0], in[1], func(x, y float64) float64 { return boolean(x < y) })
	case "Greater":
		return broadcast(in[0], in[1], func(x, y float64) float64 { return boolean(x > y) })
	case "Where":
		return broadcastN(in, func(x []float64) float64 {
			if x[0] != 0 {
				return x[1]
			}
			return x[2]
		})
	case "Cast":
		a := in[0]
		switch n.attrs["to"].i {
		case 1:
			return value{shape: a.shape, data: slices.Clone(a.data)}
		case 7:
			out := value{shape: a.shape}
			for _, v := range a.data {
				out.ints = append(out.ints, int64(v))
			}
			return out
		}
		t.Fatalf("Cast to %d", n.attrs["to"].i)
	case "Gather":
		if n.attrs["axis"].i != 0 || len(in[0].shape) != 1 {
			t.Fatal("Gather supported on vectors only")
		}
		out := value{shape: in[1].shape}
		for _, i := range in[1].ints {
			out.data = append(out.data, in[0].data[i])
		}
		return out
	case "Clip":
		lo, hi := in[1].data[0], in[2].data[0]
		return unary(in[0], func(v float64) float64 { return min(max(v, lo), hi) })
	case "BatchNormalization": // inference mode, on rows of (N, C)
		a := in[0]
		w := a.shape[len(a.shape)-1]
		out := value{shape: a.shape, data: make([]float64, len(a.data))}
		for i, v := range a.data {
			j := i % w
			out.data[i] = f32((v-in[3].data[j])/math.Sqrt(in[4].data[j]+n.attrs["epsilon"].f)*in[1].data[j] + in[2].data[j])
		}
		return out
	case "Softmax", "LayerNormalization":
		a := in[0]
		w := a.shape[len(a.shape)-1]
		out := value{shape: a.shape, data: make([]float64, len(a.data))}
		for r := 0; r < len(a.data); r += w {
			row := a.data[r : r+w]
			if n.op == "Softmax" {
				mx := slices.Max(row)
				var sum float64
				for _, v := range row {
					sum += math.Exp(v - mx)
				}
				for j, v := range row {
					out.data[r+j] = f32(math.Exp(v-mx) / sum)
				}
				continue
			}
			var mean, variance float64
			for _, v := range row {
				mean += v
			}
			mean /= float64(w)
			for _, v := range row {
				variance += (v - mean) * (v - mean)
			}
			istd := 1 / math.Sqrt(variance/float64(w)+n.attrs["epsilon"].f)
			for j, v := range row {
				out.data[r+j] = f32((v-mean)*istd*in[1].data[j] + in[2].data[j])
			}
		}
		return out
	case "Concat":
		rows := in[0].shape[0]
		width := 0
		for _, v := range in {
			width += v.shape[1]
		}
		out := value{shape: []int{rows, width}}
		for r := range rows {
			for _, v := range in {
				w := v.shape[1]
				out.data = append(out.data, v.data[r*w:(r+1)*w]...)
			}
		}
		return out
	case "ArgMax":
		a := in[0]
		w := a.shape[1]
		out := value{shape: []int{a.shape[0]}}
		for r := 0; r < len(a.data); r += w {
			row := a.data[r : r+w]
			out.ints = append(out.ints, int64(slices.Index(row, slices.Max(row))))
		}
		return out
	case "TreeEnsembleRegressor":
		return trees(t, n, in[0])
	}
	t.Fatalf("operator %s not supported by the reference evaluator", n.op)
	return value{}
}

func trees(t testing.TB, n dnode, x value) value {
	a := n.attrs
	type key struct{ tree, node int64 }
	idx := map[key]int{}
	for i := range a["nodes_nodeids"].ints {
		idx[key{a["nodes_treeids"].ints[i], a["nodes_nodeids"].ints[i]}] = i
	}
	leaves := map[key][]int{}
	for i := range a["target_nodeids"].ints {
		k := key{a["target_treeids"].ints[i], a["target_nodeids"].ints[i]}
		leaves[k] = append(leaves[k], i)
	}
	ntrees := slices.Max(a["nodes_treeids"].ints) + 1
	targets := int(a["n_targets"].i)
	if a["aggregate_function"].s != "SUM" || a["post_transform"].s != "NONE" {
		t.Fatal("unexpected aggregation")
	}
	d := x.shape[1]
	out := value{shape: []int{x.shape[0], targets}}
	for r := range x.shape[0] {
		row := x.data[r*d : (r+1)*d]
		sums := slices.Clone(a["base_values"].floats)
		for tr := range ntrees {
			i := idx[key{tr, 0}]
			for a["nodes_modes"].strings[i] != "LEAF" {
				if a["nodes_modes"].strings[i] != "BRANCH_LEQ" {
					t.Fatalf("mode %s", a["nodes_modes"].strings[i])
				}
				next := a["nodes_falsenodeids"].ints[i]
				if row[a["nodes_featureids"].ints[i]] <= a["nodes_values"].floats[i] {
					next = a["nodes_truenodeids"].ints[i]
				}
				i = idx[key{tr, next}]
			}
			for _, l := range leaves[key{tr, a["nodes_nodeids"].ints[i]}] {
				sums[a["target_ids"].ints[l]] += a["target_weights"].floats[l]
			}
		}
		for _, s := range sums {
			out.data = append(out.data, f32(s))
		}
	}
	return out
}

func (v value) row(r int) []float64 {
	w := len(v.data) / v.shape[0]
	return v.data[r*w : (r+1)*w]
}

func (v value) String() string { return fmt.Sprintf("%v %v %v", v.shape, v.data, v.ints) }
