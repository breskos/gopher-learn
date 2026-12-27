package persist

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/hoeffding"
	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-learn/online"
)

func TestForestFile(t *testing.T) {
	f, err := hoeffding.NewForest(hoeffding.ForestConfig{Tree: hoeffding.DefaultConfig(nn.Classification, 2, []string{"a", "b"}), Trees: 3, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	for i := range 600 {
		x := []float64{float64(i%10) / 10, float64(i%7) / 7}
		label := "a"
		if x[0] > 0.5 {
			label = "b"
		}
		if err := f.Learn(learn.NewClassificationSample(x, label)); err != nil {
			t.Fatal(err)
		}
	}
	path := filepath.Join(t.TempDir(), "forest.json")
	if err := SaveForest(path, f); err != nil {
		t.Fatal(err)
	}
	g, err := LoadForest(path)
	if err != nil {
		t.Fatal(err)
	}
	a, _ := f.Predict([]float64{0.9, 0.1})
	b, _ := g.Predict([]float64{0.9, 0.1})
	if !slices.Equal(a, b) {
		t.Errorf("predictions differ: %v vs %v", a, b)
	}
	if _, err := ReadForest(strings.NewReader(`{"kind":"forest","version":` + jsonInt(Version) + `,"data":{"trees":[]}}`)); err == nil {
		t.Error("a broken forest: no error")
	}
	if _, err := LoadForest(filepath.Join(t.TempDir(), "missing.json")); err == nil {
		t.Error("a missing file: no error")
	}
}

func jsonInt(v int) string { b, _ := json.Marshal(v); return string(b) }

// onlineDoc writes an online learner and returns its envelope with the
// data as a map, so tests can break single fields.
func onlineDoc(t *testing.T) map[string]any {
	t.Helper()
	set := learn.NewSet(nn.Classification)
	_ = set.AddClass("x")
	_ = set.AddClass("y")
	o, err := online.New(set, 2, []int{3}, online.DefaultConfig())
	if err != nil {
		t.Fatal(err)
	}
	if err := o.Inject(learn.NewClassificationSample([]float64{1, 2}, "y"), false); err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	if err := WriteOnline(&buf, o); err != nil {
		t.Fatal(err)
	}
	var doc map[string]any
	if err := json.Unmarshal(buf.Bytes(), &doc); err != nil {
		t.Fatal(err)
	}
	return doc
}

func readDoc(doc map[string]any) (*online.Online, error) {
	b, _ := json.Marshal(doc)
	return ReadOnline(bytes.NewReader(b))
}

func TestReadOnlineBroken(t *testing.T) {
	data := func(doc map[string]any) map[string]any { return doc["data"].(map[string]any) }
	for name, breakIt := range map[string]func(map[string]any){
		"no network":     func(d map[string]any) { delete(data(d), "network") },
		"no data":        func(d map[string]any) { delete(data(d), "data") },
		"broken network": func(d map[string]any) { data(d)["network"] = map[string]any{"layers": []any{}} },
		"broken config":  func(d map[string]any) { data(d)["config"].(map[string]any)["training_split"] = 2 },
		"wrong inputs": func(d map[string]any) {
			s := data(d)["data"].(map[string]any)["samples"].([]any)[0].(map[string]any)
			s["vector"] = []any{1, 2, 3}
		},
		"not json": func(d map[string]any) { d["data"] = "x" },
	} {
		doc := onlineDoc(t)
		breakIt(doc)
		if _, err := readDoc(doc); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	// a file written before v0.6 has no prequential window
	doc := onlineDoc(t)
	delete(data(doc)["config"].(map[string]any), "prequential_window")
	o, err := readDoc(doc)
	if err != nil || o.Config.PrequentialWindow != 500 {
		t.Fatalf("old file: %v, window %v", err, o)
	}
}

func TestReadSetInvalid(t *testing.T) {
	var buf bytes.Buffer
	s := learn.NewSet(nn.Classification)
	_ = s.AddClass("a")
	s.Samples = append(s.Samples, &learn.Sample{Vector: []float64{1}, Output: []float64{1, 0, 0}, Label: "a"})
	if err := WriteSet(&buf, s); err != nil {
		t.Fatal(err)
	}
	if _, err := ReadSet(&buf); err == nil {
		t.Error("a sample whose output does not fit the classes: no error")
	}
}

func TestSaveErrors(t *testing.T) {
	dir := t.TempDir()
	broken := errors.New("broken")
	if err := save(filepath.Join(dir, "x.json"), func(io.Writer) error { return broken }); !errors.Is(err, broken) {
		t.Errorf("a failing writer: %v", err)
	}
	if entries, _ := os.ReadDir(dir); len(entries) != 0 {
		t.Errorf("left %d files behind", len(entries))
	}
	if err := SaveSet(filepath.Join(dir, "missing", "x.json"), learn.NewSet(nn.Regression)); err == nil {
		t.Error("a missing folder: no error")
	}
}
