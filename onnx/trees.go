package onnx

import (
	"math"
	"slices"
	"strconv"

	"github.com/breskos/gopher-learn/gbdt"
)

// treeNode is a node of a tree of TreeEnsembleRegressor or
// TreeEnsembleClassifier.
type treeNode struct {
	feature int64
	mode    string
	value   float64
	yes, no int64 // the nodes taken when the condition holds and when not
	weights map[int64]float64
	known   bool // the node is defined in the nodes_ attributes
	// missYes: a missing value (NaN) takes yes, not no
	// (nodes_missing_value_tracks_true)
	missYes bool
}

// missingTracks reads nodes_missing_value_tracks_true for k nodes: absent
// means no node, otherwise one value per node.
func missingTracks(s step, k int) ([]int64, error) {
	tracks := intsAttr(s, "nodes_missing_value_tracks_true")
	if len(tracks) != 0 && len(tracks) != k {
		return nil, unsupported("%s: nodes_missing_value_tracks_true has %d values for %d nodes", s, len(tracks), k)
	}
	return tracks, nil
}

type onnxTree struct {
	id    int64
	nodes map[int64]*treeNode
}

// treeDraft is a tree ensemble as the ONNX operator defines it.
type treeDraft struct {
	trees      []*onnxTree
	targets    int // raw scores: n_targets or classes
	base       []float64
	average    bool
	classifier bool
	link       linkKind
	labels     []string
	ids        []int64 // classifier: the class ids with weights
	width      int     // largest feature id + 1
	double     bool    // thresholds are doubles
	float32    bool    // the runtime compares float32 inputs with float32 thresholds
}

func itoa(v int64) string { return strconv.FormatInt(v, 10) }

// floatsAttr returns a list of floats, from the float attribute or its
// _as_tensor variant (opset 3 of ai.onnx.ml) of doubles.
func floatsAttr(s step, name string) ([]float64, bool, error) {
	if a := s.n.attrs[name+"_as_tensor"]; a != nil && a.t != nil {
		v, err := a.t.values()
		if err != nil {
			return nil, false, unsupported("%s: %s: %v", s, name, err)
		}
		return v, true, nil
	}
	if a := s.n.attrs[name]; a != nil {
		return a.floats, false, nil
	}
	return nil, false, nil
}

func intsAttr(s step, name string) []int64 {
	if a := s.n.attrs[name]; a != nil {
		return a.ints
	}
	return nil
}

// readTrees reads a TreeEnsembleRegressor or TreeEnsembleClassifier.
func readTrees(s step) (*treeDraft, error) {
	n := s.n
	t := &treeDraft{classifier: s.op == "TreeEnsembleClassifier"}
	if t.classifier && (len(n.outputs) < 2 || s.out != n.outputs[1]) {
		return nil, unsupported("%s: the model output must be the probabilities (the second output), not the label", s)
	}
	treeIDs, nodeIDs, featureIDs := intsAttr(s, "nodes_treeids"), intsAttr(s, "nodes_nodeids"), intsAttr(s, "nodes_featureids")
	yes, no := intsAttr(s, "nodes_truenodeids"), intsAttr(s, "nodes_falsenodeids")
	var modes []string
	if a := n.attrs["nodes_modes"]; a != nil {
		modes = a.strings
	}
	values, dbl, err := floatsAttr(s, "nodes_values")
	if err != nil {
		return nil, err
	}
	t.double = dbl
	k := len(nodeIDs)
	if k == 0 {
		return nil, unsupported("%s has no nodes", s)
	}
	if len(treeIDs) != k || len(featureIDs) != k || len(modes) != k || len(yes) != k || len(no) != k || len(values) != k {
		return nil, unsupported("%s: the nodes_ attributes differ in length", s)
	}
	tracks, err := missingTracks(s, k)
	if err != nil {
		return nil, err
	}
	trees := map[int64]*onnxTree{}
	for i := range k {
		tr := trees[treeIDs[i]]
		if tr == nil {
			tr = &onnxTree{id: treeIDs[i], nodes: map[int64]*treeNode{}}
			trees[treeIDs[i]] = tr
			t.trees = append(t.trees, tr)
		}
		if nd := tr.nodes[nodeIDs[i]]; nd != nil && nd.known {
			return nil, unsupported("%s: tree %d has node %d twice", s, treeIDs[i], nodeIDs[i])
		}
		nd := &treeNode{feature: featureIDs[i], mode: modes[i], value: values[i], yes: yes[i], no: no[i], known: true, missYes: len(tracks) > 0 && tracks[i] != 0}
		switch nd.mode {
		case "LEAF":
		case "BRANCH_LEQ", "BRANCH_LT", "BRANCH_GTE", "BRANCH_GT":
			if nd.feature < 0 || nd.feature >= math.MaxInt32 {
				return nil, unsupported("%s: node %d splits on feature %d", s, nodeIDs[i], nd.feature)
			}
			if math.IsNaN(nd.value) || math.IsInf(nd.value, 0) {
				return nil, unsupported("%s: node %d has threshold %v", s, nodeIDs[i], nd.value)
			}
			t.width = max(t.width, int(nd.feature)+1)
		default:
			return nil, unsupported("%s: node mode %s; gopher-learn trees split with BRANCH_LEQ, BRANCH_LT, BRANCH_GTE or BRANCH_GT", s, nd.mode)
		}
		tr.nodes[nodeIDs[i]] = nd
	}
	prefix := "target_"
	if t.classifier {
		prefix = "class_"
	}
	wTree, wNode, wID := intsAttr(s, prefix+"treeids"), intsAttr(s, prefix+"nodeids"), intsAttr(s, prefix+"ids")
	weights, _, err := floatsAttr(s, prefix+"weights")
	if err != nil {
		return nil, err
	}
	if len(wTree) != len(wNode) || len(wTree) != len(wID) || len(wTree) != len(weights) {
		return nil, unsupported("%s: the %s attributes differ in length", s, prefix)
	}
	for i := range wTree {
		tr := trees[wTree[i]]
		var nd *treeNode
		if tr != nil {
			nd = tr.nodes[wNode[i]]
		}
		if nd == nil || nd.mode != "LEAF" {
			return nil, unsupported("%s: a weight belongs to tree %d node %d, which is not a leaf", s, wTree[i], wNode[i])
		}
		if wID[i] < 0 || wID[i] > 1<<20 {
			return nil, unsupported("%s: weight for target %d", s, wID[i])
		}
		if !(math.Abs(weights[i]) < math.Inf(1)) {
			return nil, unsupported("%s: leaf weight %v", s, weights[i])
		}
		if nd.weights == nil {
			nd.weights = map[int64]float64{}
		}
		nd.weights[wID[i]] += weights[i]
		if !slices.Contains(t.ids, wID[i]) {
			t.ids = append(t.ids, wID[i])
		}
	}
	slices.Sort(t.ids)
	if t.base, _, err = floatsAttr(s, "base_values"); err != nil {
		return nil, err
	}
	post := getString(n, "post_transform", "NONE")
	if !t.classifier {
		t.targets = int(getInt(n, "n_targets", 1))
		if t.targets < 1 || t.targets > 1<<16 {
			return nil, unsupported("%s has %d targets", s, t.targets)
		}
		switch agg := getString(n, "aggregate_function", "SUM"); agg {
		case "SUM":
		case "AVERAGE":
			t.average = true
		default:
			return nil, unsupported("%s aggregates with %s; gopher-learn adds up trees (SUM or AVERAGE)", s, agg)
		}
		if post != "NONE" {
			return nil, unsupported("%s has post_transform %s; give the regressor NONE and add Sigmoid or Softmax", s, post)
		}
		for _, id := range t.ids {
			if id >= int64(t.targets) {
				return nil, unsupported("%s: weight for target %d of %d", s, id, t.targets)
			}
		}
	} else {
		if a := n.attrs["classlabels_strings"]; a != nil && len(a.strings) > 0 {
			t.labels = a.strings
		} else if a := n.attrs["classlabels_int64s"]; a != nil {
			for _, v := range a.ints {
				t.labels = append(t.labels, itoa(v))
			}
		}
		c := len(t.labels)
		if c < 2 {
			return nil, unsupported("%s has %d classes", s, c)
		}
		for _, id := range t.ids {
			if id >= int64(c) {
				return nil, unsupported("%s: weight for class %d of %d", s, id, c)
			}
		}
		switch {
		case post == "LOGISTIC" && c == 2 && (len(t.ids) == 0 || slices.Equal(t.ids, []int64{0})):
			// One score for the second class, as scikit-learn, XGBoost and
			// LightGBM write binary classifiers.
			t.link, t.targets = linkSigmoid, 1
		case post == "SOFTMAX":
			t.link, t.targets = linkSoftmax, c
		case post == "NONE":
			return nil, unsupported("%s has post_transform NONE: its leaves hold probabilities (a random forest classifier), which gopher-learn trees cannot express; gradient-boosted classifiers (LOGISTIC or SOFTMAX) can be read", s)
		case post == "LOGISTIC":
			return nil, unsupported("%s: LOGISTIC for %d classes with weights for the classes %v is one-vs-rest, which gopher-learn trees cannot express", s, c, t.ids)
		default:
			return nil, unsupported("%s has post_transform %s", s, post)
		}
	}
	if len(t.base) != 0 && len(t.base) != t.targets {
		return nil, unsupported("%s has %d base values for %d scores", s, len(t.base), t.targets)
	}
	if len(t.base) == 0 {
		t.base = make([]float64, t.targets)
	}
	for _, b := range t.base {
		if math.IsNaN(b) || math.IsInf(b, 0) {
			return nil, unsupported("%s has base value %v", s, b)
		}
	}
	return t, nil
}

// check validates the structure of every tree for the input width.
func (t *treeDraft) check(width int) error {
	if t.width > width {
		return unsupported("a tree splits on feature %d, the input has %d features", t.width-1, width)
	}
	for _, tr := range t.trees {
		if _, err := tr.root(); err != nil {
			return err
		}
	}
	return nil
}

// root finds the root: the one node that is no node's child.
func (tr *onnxTree) root() (int64, error) {
	child := map[int64]int{}
	for id, nd := range tr.nodes {
		if nd.mode == "LEAF" {
			continue
		}
		for _, c := range []int64{nd.yes, nd.no} {
			if tr.nodes[c] == nil {
				return 0, unsupported("tree %d: node %d points to the missing node %d", tr.id, id, c)
			}
			child[c]++
			if child[c] > 1 || c == id {
				return 0, unsupported("tree %d: node %d has several parents", tr.id, c)
			}
		}
	}
	var roots []int64
	for id := range tr.nodes {
		if child[id] == 0 {
			roots = append(roots, id)
		}
	}
	if len(roots) != 1 {
		return 0, unsupported("tree %d has %d roots", tr.id, len(roots))
	}
	return roots[0], nil
}

// below returns the largest number below v in the precision of the
// thresholds: x < v holds for exactly the x ≤ below(v).
func (t *treeDraft) below(v float64) float64 {
	if t.double {
		return math.Nextafter(v, math.Inf(-1))
	}
	return float64(math.Nextafter32(float32(v), float32(math.Inf(-1))))
}

// build converts a tree into a gopher-learn tree whose leaves hold value of
// their weights, with the nodes in preorder. scale, if not nil, gives the
// scaling x' = a·x + c of a feature that the trees see, which is folded
// into the thresholds so that the tree takes x.
func (t *treeDraft) build(tr *onnxTree, value func(map[int64]float64) float64, scale func(feature int) (a, c float64)) (gbdt.Tree, error) {
	root, err := tr.root()
	if err != nil {
		return gbdt.Tree{}, err
	}
	var out gbdt.Tree
	var add func(id int64, depth int) (int32, error)
	add = func(id int64, depth int) (int32, error) {
		if depth > 1000 || len(out.Feature) > len(tr.nodes) {
			return 0, unsupported("tree %d is too deep or has a cycle", tr.id)
		}
		nd := tr.nodes[id]
		i := int32(len(out.Feature))
		out.Feature = append(out.Feature, -1)
		out.Threshold = append(out.Threshold, 0)
		out.Left = append(out.Left, 0)
		out.Right = append(out.Right, 0)
		out.Value = append(out.Value, 0)
		if out.MissingLeft != nil {
			out.MissingLeft = append(out.MissingLeft, false)
		}
		if nd.mode == "LEAF" {
			out.Value[i] = value(nd.weights)
			return i, nil
		}
		// The condition as x ≤ v or x < v (strict), going left if it
		// holds: x ≥ v is not x < v, x > v not x ≤ v.
		v, strict, left, right := nd.value, false, nd.yes, nd.no
		switch nd.mode {
		case "BRANCH_LT":
			strict = true
		case "BRANCH_GTE":
			strict, left, right = true, nd.no, nd.yes
		case "BRANCH_GT":
			left, right = nd.no, nd.yes
		}
		below := t.below
		if scale != nil {
			a, c := scale(int(nd.feature))
			below = func(u float64) float64 { return math.Nextafter(u, math.Inf(-1)) }
			switch {
			case a == 0: // a constant input: the split always goes one way
				if c < v || !strict && c == v {
					v, strict = math.MaxFloat64, false
				} else {
					v, strict = -math.MaxFloat64, false
				}
			case a > 0: // a·x + c ≤ v ⇔ x ≤ (v - c) / a
				v = (v - c) / a
			default: // a·x + c ≤ v ⇔ x ≥ u ⇔ not x < u, and < becomes not ≤
				v, strict, left, right = (v-c)/a, !strict, right, left
			}
		}
		thr := v
		switch {
		case scale == nil && t.float32:
			// ONNX rounds the input to float32 before it compares: x goes
			// left if float32(x) ≤ v (< v: ≤ the float32 below v).
			if strict {
				v = t.below(v)
			}
			thr = roundsDownTo(float32(v))
		case strict: // gopher-learn goes left if x ≤ threshold
			thr = below(v)
		}
		out.Feature[i] = int32(nd.feature)
		out.Threshold[i] = thr
		// a comparison with NaN fails, so NaN takes no unless it tracks yes
		missing := nd.no
		if nd.missYes {
			missing = nd.yes
		}
		if missing == left {
			if out.MissingLeft == nil {
				out.MissingLeft = make([]bool, len(out.Feature), len(tr.nodes))
			}
			out.MissingLeft[i] = true
		}
		l, err := add(left, depth+1)
		if err != nil {
			return 0, err
		}
		r, err := add(right, depth+1)
		if err != nil {
			return 0, err
		}
		out.Left[i], out.Right[i] = l, r
		return i, nil
	}
	if _, err := add(root, 0); err != nil {
		return gbdt.Tree{}, err
	}
	return out, nil
}

// uses reports whether a tree has a weight for target j.
func (tr *onnxTree) uses(j int64) bool {
	for _, nd := range tr.nodes {
		if _, ok := nd.weights[j]; ok {
			return true
		}
	}
	return false
}

// roundsDownTo returns the largest float64 that rounds to v or less as a
// float32 (to nearest, ties to even): x ≤ roundsDownTo(v) ⇔ float32(x) ≤ v.
func roundsDownTo(v float32) float64 {
	up := float64(math.Nextafter32(v, float32(math.Inf(1))))
	if math.IsInf(up, 1) {
		up = math.Ldexp(1, 128)
	}
	mid := (float64(v) + up) / 2 // exact in float64
	if math.Float32bits(v)&1 == 0 {
		return mid // a tie rounds to v
	}
	return math.Nextafter(mid, math.Inf(-1))
}

// readTreeEnsemble reads TreeEnsemble of ai.onnx.ml opset 5, which replaces
// TreeEnsembleRegressor and TreeEnsembleClassifier: nodes and leaves are in
// separate lists, every tree has a root index, and the modes, thresholds
// and leaf weights are tensors. It becomes the same draft as a regressor;
// post_transform LOGISTIC (one score) and SOFTMAX (several) give the link.
func readTreeEnsemble(s step) (*treeDraft, error) {
	n := s.n
	t := &treeDraft{}
	tensor := func(name string) ([]float64, int64, error) {
		a := n.attrs[name]
		if a == nil || a.t == nil {
			return nil, 0, nil
		}
		v, err := a.t.values()
		if err != nil {
			return nil, 0, unsupported("%s: %s: %v", s, name, err)
		}
		return v, a.t.dataType, nil
	}
	modes, _, err := tensor("nodes_modes")
	if err != nil {
		return nil, err
	}
	splits, splitType, err := tensor("nodes_splits")
	if err != nil {
		return nil, err
	}
	t.double = splitType == typeDouble
	weights, _, err := tensor("leaf_weights")
	if err != nil {
		return nil, err
	}
	features, yes, no := intsAttr(s, "nodes_featureids"), intsAttr(s, "nodes_truenodeids"), intsAttr(s, "nodes_falsenodeids")
	yesLeaf, noLeaf := intsAttr(s, "nodes_trueleafs"), intsAttr(s, "nodes_falseleafs")
	targets, roots := intsAttr(s, "leaf_targetids"), intsAttr(s, "tree_roots")
	k, leaves := len(features), len(weights)
	if k == 0 || len(roots) == 0 {
		return nil, unsupported("%s has no nodes", s)
	}
	if len(modes) != k || len(splits) != k || len(yes) != k || len(no) != k || len(yesLeaf) != k || len(noLeaf) != k {
		return nil, unsupported("%s: the nodes_ attributes differ in length", s)
	}
	if len(targets) != leaves {
		return nil, unsupported("%s: leaf_targetids and leaf_weights differ in length", s)
	}
	tracks, err := missingTracks(s, k)
	if err != nil {
		return nil, err
	}
	t.targets = int(getInt(n, "n_targets", 1))
	if t.targets < 1 || t.targets > 1<<16 {
		return nil, unsupported("%s has %d targets", s, t.targets)
	}
	switch agg := getInt(n, "aggregate_function", 1); agg {
	case 1:
	case 0:
		t.average = true
	default:
		return nil, unsupported("%s aggregates with %s; gopher-learn adds up trees (SUM or AVERAGE)", s, [...]string{"AVERAGE", "SUM", "MIN", "MAX"}[min(max(agg, 0), 3)])
	}
	switch post := getInt(n, "post_transform", 0); {
	case post == 0:
	case post == 2 && t.targets == 1:
		t.link = linkSigmoid
	case post == 1 && t.targets >= 2:
		t.link = linkSoftmax
	default:
		return nil, unsupported("%s has post_transform %d for %d scores; gopher-learn reads NONE, LOGISTIC for one score and SOFTMAX for several", s, post, t.targets)
	}
	names := [...]string{"BRANCH_LEQ", "BRANCH_LT", "BRANCH_GTE", "BRANCH_GT", "BRANCH_EQ", "BRANCH_NEQ", "BRANCH_MEMBER"}
	for i := range k {
		m := int(modes[i])
		if float64(m) != modes[i] || m < 0 || m > 3 {
			name := "mode " + strconv.FormatFloat(modes[i], 'g', -1, 64)
			if m >= 0 && m < len(names) && float64(m) == modes[i] {
				name = names[m]
			}
			return nil, unsupported("%s: node %d has %s; gopher-learn trees split with BRANCH_LEQ, BRANCH_LT, BRANCH_GTE or BRANCH_GT", s, i, name)
		}
		if features[i] < 0 || features[i] >= math.MaxInt32 {
			return nil, unsupported("%s: node %d splits on feature %d", s, i, features[i])
		}
		if math.IsNaN(splits[i]) || math.IsInf(splits[i], 0) {
			return nil, unsupported("%s: node %d has threshold %v", s, i, splits[i])
		}
		t.width = max(t.width, int(features[i])+1)
	}
	for j := range leaves {
		if targets[j] < 0 || targets[j] >= int64(t.targets) {
			return nil, unsupported("%s: leaf %d is for target %d of %d", s, j, targets[j], t.targets)
		}
		if !(math.Abs(weights[j]) < math.Inf(1)) {
			return nil, unsupported("%s: leaf weight %v", s, weights[j])
		}
		if !slices.Contains(t.ids, targets[j]) {
			t.ids = append(t.ids, targets[j])
		}
	}
	slices.Sort(t.ids)
	// Node i keeps the id i, leaf j becomes the node k+j. Every tree gets
	// the nodes it reaches from its root; a node reached twice is an error.
	owner := make([]int, k)
	for i := range owner {
		owner[i] = -1
	}
	for r, root := range roots {
		if root < 0 || root >= int64(k) {
			return nil, unsupported("%s: tree %d has the root %d of %d nodes", s, r, root, k)
		}
		tr := &onnxTree{id: int64(r), nodes: map[int64]*treeNode{}}
		t.trees = append(t.trees, tr)
		leaf := func(j int64) (int64, error) {
			if j < 0 || j >= int64(leaves) {
				return 0, unsupported("%s: tree %d points to the missing leaf %d", s, r, j)
			}
			id := int64(k) + j
			if tr.nodes[id] != nil {
				return 0, unsupported("%s: tree %d reaches leaf %d twice", s, r, j)
			}
			tr.nodes[id] = &treeNode{mode: "LEAF", known: true, weights: map[int64]float64{targets[j]: weights[j]}}
			return id, nil
		}
		stack := []int64{root}
		for len(stack) > 0 {
			i := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			if owner[i] != -1 {
				return nil, unsupported("%s: node %d is reached twice", s, i)
			}
			owner[i] = r
			if yesLeaf[i] != 0 && noLeaf[i] != 0 && yes[i] == no[i] {
				// both branches end in the same leaf: the node is that leaf
				if _, err := leaf(yes[i]); err != nil {
					return nil, err
				}
				tr.nodes[i] = tr.nodes[int64(k)+yes[i]]
				delete(tr.nodes, int64(k)+yes[i])
				continue
			}
			nd := &treeNode{feature: features[i], mode: names[int(modes[i])], value: splits[i], known: true, missYes: len(tracks) > 0 && tracks[i] != 0}
			for side, c := range [2]struct {
				id     int64
				isLeaf bool
			}{{yes[i], yesLeaf[i] != 0}, {no[i], noLeaf[i] != 0}} {
				id := c.id
				if c.isLeaf {
					if id, err = leaf(c.id); err != nil {
						return nil, err
					}
				} else {
					if id < 0 || id >= int64(k) {
						return nil, unsupported("%s: node %d points to the missing node %d", s, i, id)
					}
					stack = append(stack, id)
				}
				if side == 0 {
					nd.yes = id
				} else {
					nd.no = id
				}
			}
			tr.nodes[i] = nd
		}
	}
	t.base = make([]float64, t.targets)
	return t, nil
}
