package hoeffding

import (
	"encoding/json"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/nn"
)

// mutated returns the JSON of v with change applied to its decoded form.
func mutated(t *testing.T, v any, change func(m map[string]any)) []byte {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	var m map[string]any
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatal(err)
	}
	change(m)
	if b, err = json.Marshal(m); err != nil {
		t.Fatal(err)
	}
	return b
}

func object(v any) map[string]any { return v.(map[string]any) }

// splitTree returns a classification tree with splits, histograms and a buffer.
func splitTree(t *testing.T) *Tree {
	t.Helper()
	cfg := DefaultConfig(nn.Classification, 5, []string{"a", "b", "c"})
	cfg.Seed = 3
	tr, err := New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(1, 2))
	for range 3000 {
		if err := tr.Learn(boxes(rng, 0.05)); err != nil {
			t.Fatal(err)
		}
	}
	if tr.Root.Leaf != nil {
		t.Fatal("the tree did not split")
	}
	return tr
}

// firstLeaf returns the leftmost leaf of the decoded tree.
func firstLeaf(m map[string]any) map[string]any {
	n := object(m["root"])
	for n["leaf"] == nil {
		n = object(n["left"])
	}
	return object(n["leaf"])
}

func TestBrokenTreeFiles(t *testing.T) {
	tr := splitTree(t)
	var ok Tree
	if err := json.Unmarshal(mutated(t, tr, func(map[string]any) {}), &ok); err != nil {
		t.Fatalf("unchanged tree: %v", err)
	}
	config := func(key string, v any) func(map[string]any) {
		return func(m map[string]any) { object(m["config"])[key] = v }
	}
	for name, change := range map[string]func(map[string]any){
		"too many inputs": config("inputs", 2_000_000),
		"grace":           config("grace", 0),
		"bins":            config("bins", 5000),
		"delta":           config("delta", 1),
		"learning rate":   config("learning_rate", 11),
		"no inputs":       func(m map[string]any) { m["inputs"] = []any{} },
		"rng":             func(m map[string]any) { m["rng"] = "AAAA" },
		"no right child":  func(m map[string]any) { delete(object(m["root"]), "right") },
		"split feature":   func(m map[string]any) { object(m["root"])["feature"] = 9 },
		"leaf classes":    func(m map[string]any) { firstLeaf(m)["classes"] = []any{1} },
		"histogram": func(m map[string]any) {
			firstLeaf(m)["hists"] = []any{map[string]any{"feature": 0, "edges": []any{2, 1}, "counts": []any{0, 0, 0, 0, 0, 0, 0, 0, 0}, "totals": []any{0, 0, 0}}}
		},
		"buffer": func(m map[string]any) { m["buffer"] = []any{map[string]any{"x": []any{1}, "class": 0}} },
		"edges":  func(m map[string]any) { m["edges"] = []any{[]any{1}} },
	} {
		var b Tree
		if err := json.Unmarshal(mutated(t, tr, change), &b); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	if err := (&Tree{}).UnmarshalJSON([]byte("[")); err == nil {
		t.Error("broken JSON accepted")
	}
}

func TestBrokenForestFiles(t *testing.T) {
	cfg := DefaultForestConfig(nn.Classification, 5, []string{"a", "b", "c"})
	cfg.Trees, cfg.Seed = 3, 1
	f, err := NewForest(cfg)
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(1, 2))
	for range 500 {
		if err := f.Learn(boxes(rng, 0.05)); err != nil {
			t.Fatal(err)
		}
	}
	forest := func(key string, v any) func(map[string]any) {
		return func(m map[string]any) { object(m["config"])[key] = v }
	}
	for name, change := range map[string]func(map[string]any){
		"tree config": func(m map[string]any) { object(object(m["config"])["tree"])["grace"] = 0 },
		"trees":       forest("trees", 0),
		"warning":     forest("warning", 1),
		"members":     func(m map[string]any) { m["members"] = m["members"].([]any)[:2] },
		"member inputs": func(m map[string]any) {
			member := object(m["members"].([]any)[0])
			object(object(member["tree"])["config"])["inputs"] = 4
		},
		"no warning": func(m map[string]any) { delete(object(m["members"].([]any)[1]), "warning") },
		"rng":        func(m map[string]any) { m["rng"] = "AAAA" },
	} {
		var b Forest
		if err := json.Unmarshal(mutated(t, f, change), &b); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	if err := (&Forest{}).UnmarshalJSON([]byte("[")); err == nil {
		t.Error("broken JSON accepted")
	}
}

func TestForestConfigErrors(t *testing.T) {
	for name, change := range map[string]func(*ForestConfig){
		"too many trees": func(c *ForestConfig) { c.Trees = 1001 },
		"warning":        func(c *ForestConfig) { c.Warning = 1 },
		"drift":          func(c *ForestConfig) { c.Drift = 1 },
		"tree":           func(c *ForestConfig) { c.Tree.Bins = 5000 },
	} {
		cfg := DefaultForestConfig(nn.Regression, 2, nil)
		change(&cfg)
		if _, err := NewForest(cfg); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	f, _ := NewForest(DefaultForestConfig(nn.Regression, 2, nil))
	if _, err := f.Predict([]float64{1, math.NaN()}); err == nil {
		t.Error("Predict with NaN: no error")
	}
	if err := f.Learn(learn.NewRegressionSample([]float64{1, 2}, math.NaN())); err == nil {
		t.Error("a target of NaN: no error")
	}
}
