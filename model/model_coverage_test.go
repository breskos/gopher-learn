package model

import (
	"context"
	"errors"
	"fmt"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/encoders"
	"github.com/breskos/gopher-learn/explain"
	"github.com/breskos/gopher-learn/gbdt"
	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/nn"
)

func trainRecords(t *testing.T, records []Record, cfg Config) *Model {
	t.Helper()
	if cfg.Rand == nil {
		cfg.Rand = rand.New(rand.NewPCG(5, 5))
	}
	m, _, err := Train(context.Background(), records, cfg)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

// TestValidateBrokenColumns: Validate refuses columns that the learner
// cannot take.
func TestValidateBrokenColumns(t *testing.T) {
	net := trained(t)
	color := slices.IndexFunc(net.Columns, func(c Column) bool { return c.Name == "color" })
	x := slices.IndexFunc(net.Columns, func(c Column) bool { return c.Name == "x" })
	for name, c := range map[string]struct {
		change func(m *Model)
		want   string
	}{
		"gaps of a network":     {func(m *Model) { m.Columns[x].Gaps = true }, "only trees take"},
		"codes of a number":     {func(m *Model) { m.Columns[x].Codes = []string{"a"} }, "has codes but is"},
		"codes of a network":    {func(m *Model) { m.Columns[color].Codes = []string{"red"} }, "codes, which only trees take"},
		"intervals of a linear": {nil, "intervals need"},
	} {
		m := copied(t, net)
		if c.change == nil {
			m = trainRecords(t, mixedRecords(60, rand.New(rand.NewPCG(1, 1))), Config{Target: "y", Task: nn.Regression, Learner: Linear, Ignore: []string{"class"}})
			m.Intervals = []float64{0.1, 0.9}
		} else {
			c.change(m)
		}
		if err := m.Validate(); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: err %v, want %q", name, err, c.want)
		}
	}

	series, _ := seriesModel(t, nn.Regression)
	names := series.Series.Names()
	series.Columns[slices.IndexFunc(series.Columns, func(c Column) bool { return c.Name == names[0] })].Name = "renamed"
	if err := series.Validate(); err == nil || !strings.Contains(err.Error(), "is not a column") {
		t.Errorf("series feature without column: err %v", err)
	}

	members, _ := ensembleMembers(t, nn.Regression)
	vote, err := Vote(members, nil)
	if err != nil {
		t.Fatal(err)
	}
	vote.Encoder = encoders.New("x")
	if err := vote.Validate(); err == nil || !strings.Contains(err.Error(), "no encoder") {
		t.Errorf("ensemble with an encoder: err %v", err)
	}
}

// TestPredictBrokenLearners: a learner whose parameters do not fit the
// features fails in Predict instead of panicking.
func TestPredictBrokenLearners(t *testing.T) {
	records := mixedRecords(120, rand.New(rand.NewPCG(1, 1)))
	r := records[0]
	logistic := trainRecords(t, records, Config{Target: "class", Task: nn.Classification, Learner: Linear, Ignore: []string{"y"}})
	logistic.Logistic.Weights[0] = logistic.Logistic.Weights[0][:1]
	trees := trainRecords(t, records, Config{Target: "class", Task: nn.Classification, Learner: Trees, Ignore: []string{"y"}, Trees: gbdt.Config{Trees: 3, MaxDepth: 2}})
	trees.Trees.Inputs = 1
	forest := trainRecords(t, records, Config{Target: "y", Task: nn.Regression, Learner: Forest, Ignore: []string{"class"}})
	forest.Forest.Members[0].Tree.Config.Inputs = 1
	bounds := trainRecords(t, records, Config{Target: "y", Task: nn.Regression, Learner: Trees, Ignore: []string{"class"}, Trees: gbdt.Config{Trees: 3, MaxDepth: 2}, Intervals: []float64{0.1, 0.9}})
	bounds.Bounds[1].Inputs = 1
	for name, m := range map[string]*Model{"logistic": logistic, "trees": trees, "forest": forest, "bounds": bounds} {
		if _, err := m.Predict(r); err == nil {
			t.Errorf("%s: predicted with a broken learner", name)
		}
	}
}

func TestEvaluatePredictionsCount(t *testing.T) {
	m := trained(t)
	if _, err := m.EvaluatePredictions([]Record{{}}, nil, 0.5); err == nil {
		t.Fatal("evaluated one record without a prediction")
	}
}

func TestImportanceOfRegression(t *testing.T) {
	records := mixedRecords(80, rand.New(rand.NewPCG(1, 1)))
	m := trainRecords(t, records, Config{Target: "y", Task: nn.Regression, Learner: Linear, Ignore: []string{"class"}})
	imp, err := m.Importance(records, explain.Config{Rand: rand.New(rand.NewPCG(1, 2))})
	if err != nil || len(imp) != 2 || imp[0].Feature != "a" {
		t.Fatalf("importance %+v, err %v", imp, err)
	}
}

func TestDiagnoseEdges(t *testing.T) {
	// series features of the records first
	records := demand(rand.New(rand.NewPCG(4, 4)), 2, 24*7)
	m := trainRecords(t, records, Config{Target: "demand", Task: nn.Regression, Ignore: []string{"t"}, Fit: nn.FitConfig{Epochs: 2}, Series: &Series{Time: "t", Entity: "store", Lags: map[string][]int{"demand": {1}}}})
	if _, err := m.Diagnose(records, nil); err != nil {
		t.Fatal(err)
	}
	if _, err := m.Diagnose([]Record{{"store": "a"}}, nil); err == nil {
		t.Fatal("diagnosed records without time")
	}
	// a record that cannot be encoded is left out
	net := trained(t)
	recs := shop(rand.New(rand.NewPCG(1, 1)), 20)
	recs[0] = Record{"x": "abc", "income": "1", "color": "red", "buys": "yes"}
	if _, err := net.Diagnose(recs, nil); err != nil {
		t.Fatal(err)
	}
	// without names for the features when the model is broken
	for name, change := range map[string]func(m *Model){
		"no encoder":    func(m *Model) { m.Encoder = nil },
		"no dimension":  func(m *Model) { clear(m.Encoder.Dimensions) },
		"other network": func(m *Model) { m.Network, _ = nn.New(nn.Config{Inputs: 99, Outputs: 2}) },
	} {
		b := copied(t, net)
		change(b)
		if labels := b.featureLabels(); labels != nil {
			t.Errorf("%s: names %v", name, labels)
		}
	}
	_ = learn.ErrMissing
	_ = errors.New
}

func TestNamesOfChoices(t *testing.T) {
	for v, want := range map[fmt.Stringer]string{
		MedianFill: "median", TreeGaps: "trees", Gaps(9): "Gaps(9)",
		Encoders: "encoders", TreeCategories: "trees", Categories(9): "Categories(9)",
	} {
		if got := v.String(); got != want {
			t.Errorf("%q, want %q", got, want)
		}
	}
}

func TestDetectColumnInvalidKind(t *testing.T) {
	if _, err := DetectColumn([]Record{{"a": "1"}}, "a", Config{Kinds: map[string]Kind{"a": Kind(99)}}); err == nil || !strings.Contains(err.Error(), "invalid kind") {
		t.Fatalf("err %v", err)
	}
}

func TestHistoryInvalidSource(t *testing.T) {
	m, recs := seriesModel(t, nn.Regression)
	h, err := m.NewHistory()
	if err != nil {
		t.Fatal(err)
	}
	if err := h.Add(recs[:10]...); err != nil {
		t.Fatal(err)
	}
	if err := h.Add(Record{"t": "2000", "store": "s0", "demand": "abc"}); !errors.Is(err, ErrInvalid) {
		t.Fatalf("source that is no number: err %v", err)
	}
}

func TestLearnForestEdges(t *testing.T) {
	records := mixedRecords(60, rand.New(rand.NewPCG(1, 1)))
	m := trainRecords(t, records, Config{Target: "y", Task: nn.Regression, Learner: Forest, Ignore: []string{"class"}})
	if _, err := m.Learn(records[0]); err != nil {
		t.Fatal(err)
	}
	if _, err := m.Learn(Record{"a": "x", "b": "1", "y": "2"}); !errors.Is(err, ErrInvalid) {
		t.Fatalf("invalid record: err %v", err)
	}
	m.Forest.Members[0].Tree.Config.Inputs = 1
	if _, err := m.Learn(records[1]); err == nil {
		t.Fatal("learned with a broken forest")
	}
}

func TestValidateBrokenBounds(t *testing.T) {
	records := mixedRecords(60, rand.New(rand.NewPCG(1, 1)))
	m := trainRecords(t, records, Config{Target: "y", Task: nn.Regression, Learner: Trees, Ignore: []string{"class"}, Trees: gbdt.Config{Trees: 3, MaxDepth: 2}, Intervals: []float64{0.1, 0.9}})
	m.Bounds[0].Outputs = 2
	if err := m.Validate(); err == nil {
		t.Fatal("broken quantile trees validate")
	}
}
