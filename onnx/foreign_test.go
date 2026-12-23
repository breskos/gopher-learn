package onnx

import (
	"encoding/binary"
	"math"
	"math/rand/v2"
	"slices"
	"sort"
)

// A builder for ONNX graphs as other tools write them (PyTorch,
// scikit-learn, LightGBM): raw tensor data, Constant nodes, double
// tensors, other input and output names. The tests read such graphs and
// compare the result with a reference computation of the ONNX operators.

type fgraph struct {
	ir      int64
	opsets  map[string]int64
	nodes   []node
	inits   []buf
	inputs  []buf
	outputs []buf
	meta    [][2]string
	count   int
	raw     map[int]buf // nodes encoded by hand
}

func newFGraph() *fgraph {
	return &fgraph{ir: 8, opsets: map[string]int64{"": 17, mlDomain: 3}, raw: map[int]buf{}}
}

func (g *fgraph) name(prefix string) string {
	g.count++
	return prefix + "_" + itoa(int64(g.count))
}

// rawTensor encodes a tensor with raw_data of the given element type.
func rawTensor(name string, dims []int64, elem int, v []float64) buf {
	var b buf
	b.packedInts(1, dims)
	b.int(2, int64(elem))
	var raw []byte
	for _, x := range v {
		switch elem {
		case typeFloat:
			raw = binary.LittleEndian.AppendUint32(raw, math.Float32bits(float32(x)))
		case typeDouble:
			raw = binary.LittleEndian.AppendUint64(raw, math.Float64bits(x))
		case typeFloat16:
			raw = binary.LittleEndian.AppendUint16(raw, toHalf(x))
		case typeInt64:
			raw = binary.LittleEndian.AppendUint64(raw, uint64(int64(x)))
		}
	}
	b.string(8, name)
	b.bytes(9, raw)
	return b
}

// doubleTensor encodes a tensor with double_data.
func doubleTensor(name string, dims []int64, v []float64) buf {
	var b buf
	b.packedInts(1, dims)
	b.int(2, typeDouble)
	p := make([]byte, 0, 8*len(v))
	for _, x := range v {
		p = binary.LittleEndian.AppendUint64(p, math.Float64bits(x))
	}
	b.bytes(10, p)
	b.string(8, name)
	return b
}

// toHalf converts to IEEE half precision (normal numbers, rounding down).
func toHalf(x float64) uint16 {
	if x == 0 {
		return 0
	}
	var sign uint16
	if x < 0 {
		sign, x = 0x8000, -x
	}
	frac, exp := math.Frexp(x) // x = frac · 2^exp, frac in [0.5, 1)
	e := exp - 1 + 15
	m := uint16((frac*2 - 1) * 1024)
	return sign | uint16(e)<<10 | m
}

// init adds a float initializer stored as raw data.
func (g *fgraph) init(prefix string, dims []int64, v []float64) string {
	n := g.name(prefix)
	g.inits = append(g.inits, rawTensor(n, dims, typeFloat, v))
	return n
}

// constNode adds a Constant node.
func (g *fgraph) constNode(dims []int64, v []float64) string {
	out := g.name("const")
	var t buf
	t.packedInts(1, dims)
	t.int(2, typeFloat)
	f := make([]float32, len(v))
	for i, x := range v {
		f[i] = float32(x)
	}
	t.packedFloats(4, f)
	var a buf
	a.string(1, "value")
	a.message(5, t)
	a.int(20, 4) // TENSOR
	g.nodes = append(g.nodes, node{op: "Constant", outputs: []string{out}, attrs: []attr{{name: "value", kind: -1}}})
	g.raw[len(g.nodes)-1] = a
	return out
}

func (g *fgraph) op(op string, inputs []string, attrs ...attr) string {
	out := g.name(op)
	g.nodes = append(g.nodes, node{op: op, inputs: inputs, outputs: []string{out}, attrs: attrs})
	return out
}

func (g *fgraph) mlop(op string, inputs, outputs []string, attrs ...attr) {
	g.nodes = append(g.nodes, node{op: op, domain: mlDomain, inputs: inputs, outputs: outputs, attrs: attrs})
}

func (g *fgraph) input(name string, elem int, width int64) {
	g.inputs = append(g.inputs, valueInfo{name: name, elem: elem, width: width}.encode())
}

func (g *fgraph) output(name string, elem int, width int64) {
	g.outputs = append(g.outputs, valueInfo{name: name, elem: elem, width: width}.encode())
}

// sequenceOutput adds an output of type sequence(map), as ZipMap gives.
func (g *fgraph) sequenceOutput(name string) {
	var seq buf
	seq.message(1, buf{}) // elem_type: an empty TypeProto
	var tp buf
	tp.message(4, seq)
	var b buf
	b.string(1, name)
	b.message(2, tp)
	g.outputs = append(g.outputs, b)
}

func (g *fgraph) bytes() []byte {
	var gb buf
	for i, n := range g.nodes {
		if a, ok := g.raw[i]; ok {
			var nb buf
			for _, out := range n.outputs {
				nb.string(2, out)
			}
			nb.string(4, n.op)
			nb.message(5, a)
			gb.message(1, nb)
			continue
		}
		gb.message(1, n.encode(n.op+"_"+itoa(int64(i))))
	}
	gb.string(2, "foreign")
	for _, t := range g.inits {
		gb.message(5, t)
	}
	for _, v := range g.inputs {
		gb.message(11, v)
	}
	for _, v := range g.outputs {
		gb.message(12, v)
	}
	var m buf
	m.int(1, g.ir)
	m.string(2, "test")
	domains := make([]string, 0, len(g.opsets))
	for d := range g.opsets {
		domains = append(domains, d)
	}
	sort.Strings(domains)
	for _, d := range domains {
		var o buf
		o.string(1, d)
		o.int(2, g.opsets[d])
		m.message(8, o)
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

func ai(name string, v int64) attr     { return attr{name: name, kind: attrInt, i: v} }
func af(name string, v float64) attr   { return attr{name: name, kind: attrFloat, f: float32(v)} }
func as(name, v string) attr           { return attr{name: name, kind: attrString, s: v} }
func ais(name string, v []int64) attr  { return attr{name: name, kind: attrInts, ints: v} }
func ass(name string, v []string) attr { return attr{name: name, kind: attrStrings, strings: v} }
func afs(name string, v []float64) attr {
	f := make([]float32, len(v))
	for i, x := range v {
		f[i] = float32(x)
	}
	return attr{name: name, kind: attrFloats, floats: f}
}

// randoms returns n values from a normal distribution times scale, rounded
// to float32 so that the reference and the file hold the same numbers.
func randoms(rng *rand.Rand, n int, scale float64) []float64 {
	v := make([]float64, n)
	for i := range v {
		v[i] = f32(rng.NormFloat64() * scale)
	}
	return v
}

// The reference computations of the ONNX operators, in float64.

// matmul multiplies a row by W given as [in, out] (trans false) or [out,
// in] (trans true) and adds b.
func matmul(x, w, b []float64, in, out int, trans bool) []float64 {
	y := make([]float64, out)
	for o := range out {
		s := 0.0
		if b != nil {
			s = b[o]
		}
		for i := range in {
			if trans {
				s += w[o*in+i] * x[i]
			} else {
				s += w[i*out+o] * x[i]
			}
		}
		y[o] = s
	}
	return y
}

func apply(v []float64, fn func(float64) float64) []float64 {
	out := make([]float64, len(v))
	for i, x := range v {
		out[i] = fn(x)
	}
	return out
}

func sigmoid(x float64) float64 { return 1 / (1 + math.Exp(-x)) }
func relu(x float64) float64    { return max(0, x) }

func softmax(v []float64) []float64 {
	m := slices.Max(v)
	out := make([]float64, len(v))
	s := 0.0
	for i, x := range v {
		out[i] = math.Exp(x - m)
		s += out[i]
	}
	for i := range out {
		out[i] /= s
	}
	return out
}

func layerNorm(v, gain, shift []float64) []float64 {
	mean, variance := 0.0, 0.0
	for _, x := range v {
		mean += x
	}
	mean /= float64(len(v))
	for _, x := range v {
		variance += (x - mean) * (x - mean)
	}
	variance /= float64(len(v))
	out := make([]float64, len(v))
	for i, x := range v {
		out[i] = (x-mean)/math.Sqrt(variance+1e-5)*gain[i] + shift[i]
	}
	return out
}

// onnxTrees is a tree ensemble given as the attributes of the ONNX
// operator, with a reference evaluation that follows the specification.
type onnxTrees struct {
	treeIDs, nodeIDs, features, yes, no []int64
	modes                               []string
	values                              []float64
	wTree, wNode, wID                   []int64
	weights                             []float64
	base                                []float64
	targets                             int
	average                             bool
}

// scores evaluates the raw scores (before post_transform) of a row of
// float inputs.
func (e *onnxTrees) scores(x []float64) []float64 { return e.scoresWith(x, f32) }

// scoresWith evaluates the raw scores of a row converted by conv.
func (e *onnxTrees) scoresWith(x []float64, conv func(float64) float64) []float64 {
	type key struct{ t, n int64 }
	idx := map[key]int{}
	var trees []int64
	for i := range e.nodeIDs {
		idx[key{e.treeIDs[i], e.nodeIDs[i]}] = i
		if !slices.Contains(trees, e.treeIDs[i]) {
			trees = append(trees, e.treeIDs[i])
		}
	}
	out := make([]float64, e.targets)
	for _, t := range trees {
		// the root is the node no other node points to
		child := map[int64]bool{}
		for i := range e.nodeIDs {
			if e.treeIDs[i] == t && e.modes[i] != "LEAF" {
				child[e.yes[i]], child[e.no[i]] = true, true
			}
		}
		var n int64 = -1
		for i := range e.nodeIDs {
			if e.treeIDs[i] == t && !child[e.nodeIDs[i]] {
				n = e.nodeIDs[i]
			}
		}
		for {
			i := idx[key{t, n}]
			if e.modes[i] == "LEAF" {
				break
			}
			v, thr := conv(x[e.features[i]]), e.values[i]
			var cond bool
			switch e.modes[i] {
			case "BRANCH_LEQ":
				cond = v <= thr
			case "BRANCH_LT":
				cond = v < thr
			case "BRANCH_GTE":
				cond = v >= thr
			case "BRANCH_GT":
				cond = v > thr
			}
			if cond {
				n = e.yes[i]
			} else {
				n = e.no[i]
			}
		}
		for j := range e.wTree {
			if e.wTree[j] == t && e.wNode[j] == n {
				out[e.wID[j]] += e.weights[j]
			}
		}
	}
	for j := range out {
		if e.average {
			out[j] /= float64(len(trees))
		}
		if e.base != nil {
			out[j] += e.base[j]
		}
	}
	return out
}

// randomTrees builds an ensemble of random trees with node ids in a
// shuffled order, the given modes and weights for the targets.
func randomTrees(rng *rand.Rand, trees, depth, features, targets int, modes []string, leafTargets func(t int) []int64) *onnxTrees {
	e := &onnxTrees{targets: targets}
	for t := range trees {
		tid := int64(10 + 3*t) // tree ids need not start at 0 or be dense
		// node ids: a permutation, so the root is not always node 0
		n := 1<<(depth+1) - 1
		perm := rng.Perm(n)
		var build func(pos, d int) int64
		build = func(pos, d int) int64 {
			id := int64(perm[pos])
			if d == depth {
				e.treeIDs = append(e.treeIDs, tid)
				e.nodeIDs = append(e.nodeIDs, id)
				e.features = append(e.features, 0)
				e.modes = append(e.modes, "LEAF")
				e.values = append(e.values, 0)
				e.yes = append(e.yes, 0)
				e.no = append(e.no, 0)
				for _, k := range leafTargets(t) {
					e.wTree = append(e.wTree, tid)
					e.wNode = append(e.wNode, id)
					e.wID = append(e.wID, k)
					e.weights = append(e.weights, f32(rng.NormFloat64()))
				}
				return id
			}
			i := len(e.nodeIDs)
			e.treeIDs = append(e.treeIDs, tid)
			e.nodeIDs = append(e.nodeIDs, id)
			e.features = append(e.features, int64(rng.IntN(features)))
			e.modes = append(e.modes, modes[rng.IntN(len(modes))])
			// thresholds on a coarse grid, so inputs on the grid hit them
			e.values = append(e.values, math.Round(rng.NormFloat64()*4)/4)
			e.yes = append(e.yes, 0)
			e.no = append(e.no, 0)
			l := build(2*pos+1, d+1)
			r := build(2*pos+2, d+1)
			e.yes[i], e.no[i] = l, r
			return id
		}
		build(0, 0)
	}
	return e
}

// attrs returns the attributes of the operator; prefix is target_ or
// class_.
func (e *onnxTrees) attrs(prefix string) []attr {
	a := []attr{
		ais("nodes_treeids", e.treeIDs), ais("nodes_nodeids", e.nodeIDs), ais("nodes_featureids", e.features),
		ass("nodes_modes", e.modes), afs("nodes_values", e.values),
		ais("nodes_truenodeids", e.yes), ais("nodes_falsenodeids", e.no),
		ais(prefix+"treeids", e.wTree), ais(prefix+"nodeids", e.wNode), ais(prefix+"ids", e.wID), afs(prefix+"weights", e.weights),
	}
	if e.base != nil {
		a = append(a, afs("base_values", e.base))
	}
	return a
}

// gridRows returns rows on a grid of quarters, some of them exactly on
// tree thresholds.
func gridRows(rng *rand.Rand, n, d int) [][]float64 {
	out := make([][]float64, n)
	for i := range out {
		out[i] = make([]float64, d)
		for j := range out[i] {
			if rng.IntN(2) == 0 {
				out[i][j] = math.Round(rng.NormFloat64()*4) / 4
			} else {
				out[i][j] = f32(rng.NormFloat64() * 1.5)
			}
		}
	}
	return out
}
