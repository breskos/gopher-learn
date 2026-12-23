package onnx

import (
	"errors"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
)

// ensemble5 converts trees to the attributes of TreeEnsemble
// (ai.onnx.ml opset 5): the integer attributes and the tensors. Every
// leaf must have at most one weight. splitType is typeFloat or typeDouble.
func (e *onnxTrees) ensemble5(t testing.TB, splitType int64) ([]attr, map[string]buf) {
	t.Helper()
	type key struct{ t, n int64 }
	at := map[key]int{}
	var trees []int64
	for i := range e.nodeIDs {
		at[key{e.treeIDs[i], e.nodeIDs[i]}] = i
		if !slices.Contains(trees, e.treeIDs[i]) {
			trees = append(trees, e.treeIDs[i])
		}
	}
	weight := map[key][2]float64{} // target, weight
	for i := range e.wTree {
		k := key{e.wTree[i], e.wNode[i]}
		if _, ok := weight[k]; ok {
			t.Fatal("a leaf with several weights")
		}
		weight[k] = [2]float64{float64(e.wID[i]), e.weights[i]}
	}
	codes := map[string]float64{"BRANCH_LEQ": 0, "BRANCH_LT": 1, "BRANCH_GTE": 2, "BRANCH_GT": 3}
	var features, yes, no, yesLeaf, noLeaf, targets, roots []int64
	var modes, splits, weights []float64
	addLeaf := func(k key) int64 {
		w := weight[k]
		targets = append(targets, int64(w[0]))
		weights = append(weights, w[1])
		return int64(len(weights) - 1)
	}
	// nodes are numbered in reverse preorder, so roots are not node 0
	var node func(tree, id int64) (int64, bool)
	node = func(tree, id int64) (int64, bool) {
		i := at[key{tree, id}]
		if e.modes[i] == "LEAF" {
			return addLeaf(key{tree, id}), true
		}
		idx := int64(len(features))
		features = append(features, e.features[i])
		modes = append(modes, codes[e.modes[i]])
		splits = append(splits, e.values[i])
		yes, no, yesLeaf, noLeaf = append(yes, 0), append(no, 0), append(yesLeaf, 0), append(noLeaf, 0)
		y, yl := node(tree, e.yes[i])
		n, nl := node(tree, e.no[i])
		yes[idx], no[idx] = y, n
		if yl {
			yesLeaf[idx] = 1
		}
		if nl {
			noLeaf[idx] = 1
		}
		return idx, false
	}
	for _, tr := range trees {
		// the root: the node that is nobody's child
		child := map[int64]bool{}
		for i := range e.nodeIDs {
			if e.treeIDs[i] == tr && e.modes[i] != "LEAF" {
				child[e.yes[i]], child[e.no[i]] = true, true
			}
		}
		for i := range e.nodeIDs {
			if e.treeIDs[i] == tr && !child[e.nodeIDs[i]] {
				r, leaf := node(tr, e.nodeIDs[i])
				if leaf { // a single leaf: one node whose branches both end in it
					features, modes, splits = append(features, 0), append(modes, 0), append(splits, 0)
					yes, no, yesLeaf, noLeaf = append(yes, r), append(no, r), append(yesLeaf, 1), append(noLeaf, 1)
					r = int64(len(features) - 1)
				}
				roots = append(roots, r)
			}
		}
	}
	tensor := func(elem int64, v []float64) buf {
		if elem == typeDouble {
			return doubleTensor("", []int64{int64(len(v))}, v)
		}
		var b buf
		b.packedInts(1, []int64{int64(len(v))})
		b.int(2, elem)
		if elem == typeUint8 {
			ints := make([]int64, len(v))
			for i, x := range v {
				ints[i] = int64(x)
			}
			b.packedInts(5, ints)
		} else {
			fs := make([]float32, len(v))
			for i, x := range v {
				fs[i] = float32(x)
			}
			b.packedFloats(4, fs)
		}
		return b
	}
	attrs := []attr{ais("nodes_featureids", features), ais("nodes_truenodeids", yes), ais("nodes_falsenodeids", no),
		ais("nodes_trueleafs", yesLeaf), ais("nodes_falseleafs", noLeaf), ais("leaf_targetids", targets), ais("tree_roots", roots),
		ai("n_targets", int64(e.targets))}
	if e.average {
		attrs = append(attrs, ai("aggregate_function", 0))
	}
	return attrs, map[string]buf{"nodes_modes": tensor(typeUint8, modes), "nodes_splits": tensor(splitType, splits), "leaf_weights": tensor(typeFloat, weights)}
}

// ensemble5File writes a model of one TreeEnsemble node.
func ensemble5File(t testing.TB, e *onnxTrees, d, elem int, extra []attr, outputs int64, meta [][2]string) []byte {
	g := newFGraph()
	g.opsets[mlDomain] = 5
	g.input("input", elem, int64(d))
	split := int64(typeFloat)
	if elem == typeDouble {
		split = typeDouble
	}
	attrs, tensors := e.ensemble5(t, split)
	g.mlop("TreeEnsemble", []string{"input"}, []string{"Y"}, append(attrs, extra...)...)
	g.output("Y", elem, outputs)
	g.meta = meta
	return withTensors(t, g.bytes(), tensors)
}

// TestReadTreeEnsemble5 reads TreeEnsemble of ai.onnx.ml opset 5 against
// the reference evaluation of the trees.
func TestReadTreeEnsemble5(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 5))
	every := []string{"BRANCH_LEQ", "BRANCH_LT", "BRANCH_GTE", "BRANCH_GT"}
	one := func(int) []int64 { return []int64{0} }
	identity := func(s []float64) []float64 { return s }
	binary := func(s []float64) []float64 { p := sigmoid(s[0]); return []float64{1 - p, p} }
	for _, c := range []struct {
		name    string
		e       *onnxTrees
		d       int
		elem    int
		extra   []attr
		outputs int64
		meta    [][2]string
		ref     func([]float64) []float64
		labels  []string
	}{
		{name: "regressor-every-mode", e: randomTrees(rng, 8, 3, 3, 1, every, one), d: 3, elem: typeFloat, outputs: 1, ref: identity},
		{name: "random-forest", e: func() *onnxTrees { e := randomTrees(rng, 5, 2, 2, 1, every, one); e.average = true; return e }(), d: 2, elem: typeFloat, outputs: 1, ref: identity},
		{name: "single-leaf-trees", e: randomTrees(rng, 4, 0, 2, 1, every, one), d: 2, elem: typeFloat, outputs: 1, ref: identity},
		{name: "double", e: randomTrees(rng, 4, 3, 2, 1, every, one), d: 2, elem: typeDouble, outputs: 1, ref: identity},
		{name: "logistic-binary", e: randomTrees(rng, 6, 2, 3, 1, every, one), d: 3, elem: typeFloat, outputs: 1,
			extra: []attr{ai("post_transform", 2)}, meta: [][2]string{{"labels", `["no","yes"]`}}, ref: binary, labels: []string{"no", "yes"}},
		{name: "softmax-3", e: randomTrees(rng, 9, 2, 3, 3, every, func(t int) []int64 { return []int64{int64(t % 3)} }), d: 3, elem: typeFloat, outputs: 3,
			extra: []attr{ai("post_transform", 1)}, meta: [][2]string{{"labels", `["a","b","c"]`}}, ref: softmax, labels: []string{"a", "b", "c"}},
	} {
		t.Run(c.name, func(t *testing.T) {
			file := ensemble5File(t, c.e, c.d, c.elem, c.extra, c.outputs, c.meta)
			rows := gridRows(rng, 300, c.d)
			for _, kind := range []string{"model", "gbdt"} {
				predict, m, err := readAs(kind, file)
				if err != nil {
					t.Fatalf("%s: %v", kind, err)
				}
				for _, x := range rows {
					want := c.e.scores(x)
					if c.elem == typeDouble {
						want = doubleScores(c.e, x)
					}
					want = c.ref(want)
					if got := predict(t, x); relDiff(t, got, want) > 1e-6 {
						t.Fatalf("%s: input %v: got %v, want %v", kind, x, got, want)
					}
				}
				if m != nil && c.labels != nil && !slices.Equal(m.Labels(), c.labels) {
					t.Fatalf("labels %v", m.Labels())
				}
			}
			if _, _, err := readAs("network", file); !errors.Is(err, ErrUnsupported) {
				t.Fatalf("network: %v", err)
			}
		})
	}
}

// TestReadTreeEnsemble5Unsupported checks the refusals of TreeEnsemble.
func TestReadTreeEnsemble5Unsupported(t *testing.T) {
	rng := rand.New(rand.NewPCG(6, 6))
	one := func(int) []int64 { return []int64{0} }
	e := randomTrees(rng, 3, 2, 2, 1, []string{"BRANCH_LEQ"}, one)
	base, tensors := e.ensemble5(t, typeFloat)
	write := func(extra []attr, change func(map[string]buf, []attr) []attr) []byte {
		g := newFGraph()
		g.input("input", typeFloat, 2)
		ts := map[string]buf{}
		for k, v := range tensors {
			ts[k] = v
		}
		attrs := append(slices.Clone(base), extra...)
		if change != nil {
			attrs = change(ts, attrs)
		}
		g.mlop("TreeEnsemble", []string{"input"}, []string{"Y"}, attrs...)
		g.output("Y", typeFloat, 1)
		return withTensors(t, g.bytes(), ts)
	}
	setInts := func(name string, v []int64) func(map[string]buf, []attr) []attr {
		return func(_ map[string]buf, a []attr) []attr {
			for i := range a {
				if a[i].name == name {
					a[i].ints = v
				}
			}
			return a
		}
	}
	member := func(ts map[string]buf, a []attr) []attr {
		n := 0
		for _, x := range a {
			if x.name == "nodes_featureids" {
				n = len(x.ints)
			}
		}
		var b buf
		b.packedInts(1, []int64{int64(n)})
		b.int(2, typeUint8)
		modes := make([]int64, n)
		modes[0] = 6
		b.packedInts(5, modes)
		ts["nodes_modes"] = b
		return a
	}
	length := func(a []attr, name string) int {
		for _, x := range a {
			if x.name == name {
				return len(x.ints)
			}
		}
		return 0
	}
	// setAll sets every value of an integer attribute
	setAll := func(name string, v int64) func(map[string]buf, []attr) []attr {
		return func(_ map[string]buf, a []attr) []attr {
			for i := range a {
				if a[i].name == name {
					a[i].ints = slices.Repeat([]int64{v}, len(a[i].ints))
				}
			}
			return a
		}
	}
	both := func(fs ...func(map[string]buf, []attr) []attr) func(map[string]buf, []attr) []attr {
		return func(ts map[string]buf, a []attr) []attr {
			for _, f := range fs {
				a = f(ts, a)
			}
			return a
		}
	}
	// setTensor sets every value of a float tensor; the length is that of
	// the integer attribute of the same items
	setTensor := func(name, items string, v float64) func(map[string]buf, []attr) []attr {
		return func(ts map[string]buf, a []attr) []attr {
			n := length(a, items)
			var b buf
			b.packedInts(1, []int64{int64(n)})
			b.int(2, typeFloat)
			b.packedFloats(4, slices.Repeat([]float32{float32(v)}, n))
			ts[name] = b
			return a
		}
	}
	strings8 := func(ts map[string]buf, a []attr) []attr {
		var b buf
		b.packedInts(1, []int64{1})
		b.int(2, 8) // STRING
		ts["nodes_modes"] = b
		return a
	}
	for _, c := range []struct {
		name, want string
		file       []byte
	}{
		{"member", "BRANCH_MEMBER", write(nil, member)},
		{"no nodes", "no nodes", write(nil, setInts("nodes_featureids", nil))},
		{"targets", "leaf_targetids and leaf_weights", write(nil, setInts("leaf_targetids", []int64{0}))},
		{"n_targets", "has 0 targets", write(nil, func(_ map[string]buf, a []attr) []attr {
			for i := range a {
				if a[i].name == "n_targets" {
					a[i].i = 0
				}
			}
			return a
		})},
		{"feature", "splits on feature -1", write(nil, setAll("nodes_featureids", -1))},
		{"threshold", "threshold NaN", write(nil, setTensor("nodes_splits", "nodes_featureids", math.NaN()))},
		{"leaf target", "is for target 3 of 1", write(nil, setAll("leaf_targetids", 3))},
		{"leaf weight", "leaf weight +Inf", write(nil, setTensor("leaf_weights", "leaf_targetids", math.Inf(1)))},
		{"missing leaf", "missing leaf 999", write(nil, both(setAll("nodes_truenodeids", 999), setAll("nodes_trueleafs", 1)))},
		{"missing node", "missing node 999", write(nil, both(setAll("nodes_falsenodeids", 999), setAll("nodes_falseleafs", 0)))},
		// node 0 goes to leaf 0 and node 1, which goes to leaf 0 too
		{"leaf twice", "reaches leaf 0 twice", write(nil, both(setAll("nodes_truenodeids", 0), setAll("nodes_trueleafs", 1),
			setAll("nodes_falsenodeids", 1), setAll("nodes_falseleafs", 1),
			func(_ map[string]buf, a []attr) []attr {
				for i := range a {
					if a[i].name == "nodes_falseleafs" {
						a[i].ints[0] = 0
					}
				}
				return a
			}, setInts("tree_roots", []int64{0})))},
		{"mode tensor", "nodes_modes", write(nil, strings8)},
		{"max", "aggregates with MAX", write([]attr{ai("aggregate_function", 3)}, nil)},
		{"probit", "post_transform 4", write([]attr{ai("post_transform", 4)}, nil)},
		{"softmax one score", "post_transform 1 for 1 scores", write([]attr{ai("post_transform", 1)}, nil)},
		{"bad root", "root", write(nil, setInts("tree_roots", []int64{0, 99, 1}))},
		{"shared node", "reached twice", write(nil, setInts("tree_roots", []int64{0, 0, 1}))},
		{"lengths", "differ in length", write(nil, setInts("nodes_truenodeids", []int64{1}))},
	} {
		t.Run(c.name, func(t *testing.T) {
			_, err := ReadGBDT(strings.NewReader(string(c.file)))
			if !errors.Is(err, ErrUnsupported) || !strings.Contains(err.Error(), c.want) {
				t.Fatalf("got %v, want %q", err, c.want)
			}
		})
	}
}
