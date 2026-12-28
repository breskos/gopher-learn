package hoeffding

import (
	"encoding/json"
	"testing"
)

func TestHistEdges(t *testing.T) {
	if e, d := quantileEdges([]float64{2, 2, 2}, 4); e != nil || !d {
		t.Errorf("one value: %v %v", e, d)
	}
	// discrete edges: the right side of the last cut has no edge left
	disc := &Hist{Edges: []float64{1, 2}, Discrete: true, Counts: make([]float64, 9)}
	if e, d := disc.childEdges(1, false, 4, 3); e != nil || !d {
		t.Errorf("discrete side without edges: %v %v", e, d)
	}
	// continuous: no weight on the side
	empty := &Hist{Edges: []float64{1, 2}, Min: 0, Max: 3, Counts: make([]float64, 9)}
	if e, d := empty.childEdges(0, true, 4, 3); e != nil || d {
		t.Errorf("side without weight: %v %v", e, d)
	}
	// all weight in the last bin, which ends where the values end
	last := &Hist{Edges: []float64{1, 2}, Min: 0, Max: 3, Counts: []float64{0, 0, 0, 0, 0, 0, 5, 0, 0}}
	if e, _ := last.childEdges(-1, true, 4, 3); len(e) > 0 && e[len(e)-1] >= 3 {
		t.Errorf("an edge at the end of the values: %v", e)
	}
	// no weight: no split
	if _, ok := (&Hist{Edges: []float64{1}, Counts: make([]float64, 4), Totals: []float64{0, 0}}).bestSplit(0.1); ok {
		t.Error("split of a class histogram without weight")
	}
	if _, ok := (&Hist{Edges: []float64{1}, Counts: make([]float64, 6)}).bestSplit(0.1); ok {
		t.Error("split of a regression histogram without weight")
	}
}

func TestForestCloneSizeAndJSON(t *testing.T) {
	f, err := NewForest(ForestConfig{Trees: 2, Tree: Config{Inputs: 2, Labels: []string{"a", "b"}}})
	if err != nil {
		t.Fatal(err)
	}
	f.Members[0].Drift = nil
	if err := f.startBackground(f.Members[1]); err != nil {
		t.Fatal(err)
	}
	c := f.Clone()
	if c.Members[0].Drift != nil || c.Members[1].Background == nil || c.Members[1].Background == f.Members[1].Background {
		t.Fatal("clone of drift detectors and background trees")
	}
	if f.Size() <= f.Members[0].Tree.Size()+f.Members[1].Tree.Size() {
		t.Error("the size leaves out the background tree")
	}
	fresh, err := NewForest(ForestConfig{Trees: 2, Tree: Config{Inputs: 2, Labels: []string{"a", "b"}}})
	if err != nil {
		t.Fatal(err)
	}
	b, err := json.Marshal(fresh)
	if err != nil {
		t.Fatal(err)
	}
	var v map[string]any
	if err := json.Unmarshal(b, &v); err != nil {
		t.Fatal(err)
	}
	delete(v, "rng")
	if b, err = json.Marshal(v); err != nil {
		t.Fatal(err)
	}
	var g Forest
	if err := json.Unmarshal(b, &g); err != nil {
		t.Fatalf("forest without the state of its random numbers: %v", err)
	}
}
