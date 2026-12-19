package model

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math/rand/v2"
	"testing"
)

func TestIsMissing(t *testing.T) {
	for _, s := range []string{"", "  ", "NA", "n/a", "NaN", "null", "None", " ? "} {
		if !IsMissing(s) {
			t.Errorf("%q is missing", s)
		}
	}
	for _, s := range []string{"0", "nano", "-", "x"} {
		if IsMissing(s) {
			t.Errorf("%q is not missing", s)
		}
	}
}

// gaps returns records whose class depends on x and on whether x is
// missing: a missing x means class "b", which only the indicator can tell.
func gaps(n int, seed uint64) []Record {
	rng := rand.New(rand.NewPCG(seed, seed))
	out := make([]Record, n)
	for i := range out {
		x, y := rng.Float64(), rng.Float64()
		r := Record{"x": fmt.Sprint(x), "y": fmt.Sprint(y), "c": "a"}
		switch {
		case i%5 == 0:
			r["x"], r["c"] = []string{"", "NA", "?"}[i%3], "b"
		case x > 0.6:
			r["c"] = "b"
		}
		out[i] = r
	}
	return out
}

func TestImpute(t *testing.T) {
	records := gaps(1500, 1)
	blank := make([]Record, len(records))
	for i, r := range records {
		blank[i] = Record{"x": r["x"], "y": r["y"], "c": r["c"]}
		if IsMissing(r["x"]) {
			blank[i]["x"] = ""
		}
	}
	if _, _, err := Train(context.Background(), blank, Config{Target: "c", Learner: Linear}); !errors.Is(err, ErrMissing) {
		t.Fatalf("without Impute: %v", err)
	}
	for _, l := range []Learner{Linear, Trees, Network} {
		m, _, err := Train(context.Background(), records[:1000], Config{Target: "c", Learner: l, Impute: true, Rand: rand.New(rand.NewPCG(2, 3))})
		if err != nil {
			t.Fatal(l, err)
		}
		x, y := m.Columns[0], m.Columns[1]
		if x.Name != "x" || x.Kind != Numeric || x.Fill == nil || !x.Indicator || y.Fill == nil || y.Indicator {
			t.Fatalf("%v: columns %+v %+v", l, x, y)
		}
		if *x.Fill < 0.4 || *x.Fill > 0.6 || m.inputs() != 3 {
			t.Fatalf("%v: fill %v, %d inputs", l, *x.Fill, m.inputs())
		}
		if l == Trees {
			// trees separate the missing values with the indicator
			e, err := m.Evaluate(records[1000:], 0)
			if err != nil || e.CorrectRatio() < 0.95 {
				t.Fatalf("trees: %v %v", e.CorrectRatio(), err)
			}
		}
		// a missing value in a column without missing training values
		if _, err := m.Predict(Record{"x": "0.9"}); err != nil {
			t.Fatalf("%v: predict without y: %v", l, err)
		}
		if _, err := m.Predict(Record{"x": "abc", "y": "1"}); !errors.Is(err, ErrInvalid) {
			t.Fatalf("%v: invalid value: %v", l, err)
		}
		b, err := json.Marshal(m)
		if err != nil {
			t.Fatal(err)
		}
		var back Model
		if err := json.Unmarshal(b, &back); err != nil || back.Validate() != nil {
			t.Fatalf("%v: round trip: %v %v", l, err, back.Validate())
		}
		p1, _ := m.Predict(Record{"x": "NA", "y": "0.3"})
		p2, _ := back.Predict(Record{"x": "NA", "y": "0.3"})
		if p1.Label != p2.Label || p1.Label != "b" {
			t.Fatalf("%v: predictions %v %v", l, p1, p2)
		}
	}

	// a column of text and NA tokens only stays categorical, with Impute
	// the NA tokens do not make a numeric column categorical
	mixed := []Record{{"x": "1", "t": "a", "c": "p"}, {"x": "NA", "t": "NA", "c": "q"}, {"x": "3", "t": "b", "c": "p"}, {"x": "2", "t": "c", "c": "q"}}
	m, _, err := Train(context.Background(), mixed, Config{Target: "c", Learner: Linear, Impute: true})
	if err != nil || m.Columns[0].Name != "t" || m.Columns[0].Kind != Categorical || m.Columns[0].Fill != nil || m.Columns[1].Kind != Numeric {
		t.Fatalf("kinds: %+v %v", m.Columns, err)
	}
	m, _, err = Train(context.Background(), mixed, Config{Target: "c", Learner: Linear})
	if err != nil || m.Columns[1].Kind != Categorical {
		t.Fatalf("NA without Impute must be text: %+v %v", m.Columns, err)
	}

	// a numeric column without any value in the training data fills with 0
	empty := []Record{{"x": "", "z": "1", "c": "p"}, {"x": "", "z": "2", "c": "q"}, {"x": "", "z": "3", "c": "p"}}
	m, _, err = Train(context.Background(), empty, Config{Target: "c", Learner: Linear, Impute: true, Kinds: map[string]Kind{"x": Numeric}})
	if err != nil || *m.Columns[0].Fill != 0 || !m.Columns[0].Indicator {
		t.Fatalf("empty column: %+v %v", m.Columns, err)
	}
}

func TestValidateImpute(t *testing.T) {
	m, _, err := Train(context.Background(), gaps(300, 4), Config{Target: "c", Learner: Linear, Impute: true})
	if err != nil {
		t.Fatal(err)
	}
	bad := *m
	bad.Columns = []Column{m.Columns[0], m.Columns[1]}
	bad.Columns[0].Indicator = false
	if err := bad.Validate(); err == nil {
		t.Fatal("dropped indicator must change the width")
	}
	nan := 0.0
	nan /= nan
	bad.Columns[0].Indicator, bad.Columns[0].Fill = true, &nan
	if err := bad.Validate(); err == nil {
		t.Fatal("NaN fill accepted")
	}
	one := 1.0
	cat := Model{Task: m.Task, Target: "c", Columns: []Column{{Name: "t", Kind: Categorical, Fill: &one}}, Logistic: m.Logistic}
	if err := cat.Validate(); err == nil {
		t.Fatal("fill on a categorical column accepted")
	}
}
