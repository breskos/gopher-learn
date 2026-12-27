package model

import (
	"context"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/nn"
)

func TestModelDiagnose(t *testing.T) {
	records := orders(1500, 2)
	cities := []string{"Berlin", "Hamburg", "München", "Köln", "Leipzig", "Dresden"}
	for i, r := range records {
		r["city"] = cities[i%len(cities)]
		r["shop"] = "web"  // constant, and text: an encoder column
		r["const"] = "7.5" // constant number
	}
	m, h, err := Train(context.Background(), records, Config{Target: "late", Learner: Network, Impute: true,
		Fit: nn.FitConfig{Epochs: 15}, Rand: rand.New(rand.NewPCG(1, 1))})
	if err != nil {
		t.Fatal(err)
	}
	names := m.featureLabels()
	if len(names) != m.Network.InputSize() {
		t.Fatalf("%d names for %d inputs", len(names), m.Network.InputSize())
	}
	for _, c := range m.Columns {
		if n := m.Features(c.Name); n > 0 && !slices.ContainsFunc(names, func(s string) bool { return s == c.Name || strings.HasPrefix(s, c.Name+"[") }) {
			t.Errorf("column %s has %d features but no name", c.Name, n)
		}
	}
	fs, err := m.Diagnose(records, h)
	if err != nil {
		t.Fatal(err)
	}
	var constant string
	for _, f := range fs {
		if f.Check == "constant" {
			constant = f.Problem
		}
		if f.Check == "unscaled" {
			t.Errorf("the model scales its inputs: %v", f)
		}
	}
	if !strings.Contains(constant, "const") {
		t.Errorf("constant column not named: %v", fs)
	}
	if fs, err := (&Model{}).Diagnose(records, nil); fs != nil || err != nil {
		t.Errorf("a model without a network: %v %v", fs, err)
	}
	if _, err := m.Diagnose([]Record{{"x": "1"}}, nil); err == nil {
		t.Error("no record encodes: no error")
	}
}
