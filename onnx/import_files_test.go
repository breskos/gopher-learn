package onnx

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// TestForeignFiles reads models that scikit-learn, PyTorch, LightGBM and
// XGBoost wrote (testdata/foreign, made by testdata/foreign.py) and
// compares the predictions with those of ONNX Runtime. ONNX_FOREIGN names
// another folder, such as one that CI fills with the newest versions of the
// libraries.
func TestForeignFiles(t *testing.T) {
	dir := os.Getenv("ONNX_FOREIGN")
	if dir == "" {
		dir = filepath.Join("testdata", "foreign")
	}
	files, _ := filepath.Glob(filepath.Join(dir, "*.json"))
	if len(files) == 0 {
		t.Skipf("no models in %s (run testdata/foreign.py)", dir)
	}
	for _, path := range files {
		name := strings.TrimSuffix(filepath.Base(path), ".json")
		t.Run(name, func(t *testing.T) {
			var fx struct {
				Input       [][]float64 `json:"input"`
				Want        [][]float64 `json:"want"`
				Readers     []string    `json:"readers"`
				Labels      []string    `json:"labels"`
				Unsupported *string     `json:"unsupported"`
			}
			b, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			if err := json.Unmarshal(b, &fx); err != nil {
				t.Fatal(err)
			}
			file, err := os.ReadFile(strings.TrimSuffix(path, ".json") + ".onnx")
			if err != nil {
				t.Fatal(err)
			}
			if fx.Unsupported != nil {
				_, err := ReadModel(bytes.NewReader(file))
				if !errors.Is(err, ErrUnsupported) || !strings.Contains(err.Error(), *fx.Unsupported) {
					t.Fatalf("err %v, want ErrUnsupported with %q", err, *fx.Unsupported)
				}
				t.Log(err)
				return
			}
			var worst float64
			for _, kind := range fx.Readers {
				predict, labels, err := readLabeled(kind, file)
				if err != nil {
					t.Fatalf("%s: %v", kind, err)
				}
				// the order of the classes in the expected probabilities
				order := make([]int, len(fx.Labels))
				for i, l := range fx.Labels {
					if order[i] = slices.Index(labels, l); order[i] < 0 {
						t.Fatalf("%s: labels %v, want %v", kind, labels, fx.Labels)
					}
				}
				for r, x := range fx.Input {
					got := predict(t, x)
					if fx.Labels != nil {
						sorted := make([]float64, len(order))
						for i, j := range order {
							sorted[i] = got[j]
						}
						got = sorted
					}
					d := relDiff(t, got, fx.Want[r])
					if d > 1e-4 {
						t.Fatalf("%s: row %d %v: got %v, ONNX Runtime %v", kind, r, x, got, fx.Want[r])
					}
					worst = max(worst, d)
				}
			}
			t.Logf("%s: %v agree with ONNX Runtime, largest relative difference %.2g", name, fx.Readers, worst)
		})
	}
}

// readLabeled reads a file with one of the readers and returns the class
// names of its outputs, nil for a regression.
func readLabeled(kind string, file []byte) (func(testing.TB, []float64) []float64, []string, error) {
	predict, m, err := readAs(kind, file)
	if err != nil {
		return nil, nil, err
	}
	var labels []string
	r := bytes.NewReader(file)
	switch kind {
	case "model":
		labels = m.Labels()
	case "network":
		n, _ := ReadNetwork(r)
		labels = n.Labels
	case "gbdt":
		g, _ := ReadGBDT(r)
		labels = g.Labels
	case "logistic":
		l, _ := ReadLogistic(r)
		labels = l.Labels
	}
	return predict, labels, nil
}
