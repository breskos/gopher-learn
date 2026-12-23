package model

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-learn/encoders"
	"github.com/breskos/gopher-learn/nn"
)

// machines returns records whose wear depends on one of 120 machines, each
// with an effect of its own, and on the hours.
func machines(rng *rand.Rand, n int, effects []float64) []Record {
	out := make([]Record, n)
	for i := range out {
		mc, hours := rng.IntN(len(effects)), rng.Float64()*100
		y := effects[mc] + hours/20 + 0.2*rng.NormFloat64()
		out[i] = Record{"machine": fmt.Sprintf("M%03d", mc), "hours": fmt.Sprintf("%.1f", hours), "site": []string{"north", "south"}[mc%2], "wear": fmt.Sprintf("%.3f", y)}
	}
	return out
}

func TestTreeCategories(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 3))
	effects := make([]float64, 120)
	for i := range effects {
		effects[i] = rng.NormFloat64() * 2
	}
	records := machines(rng, 6000, effects)
	train, test := records[:5000], records[5000:]
	cfg := Config{Target: "wear", Task: nn.Regression, Learner: Trees, Rand: rand.New(rand.NewPCG(1, 1))}
	enc, _, err := Train(context.Background(), train, cfg)
	if err != nil {
		t.Fatal(err)
	}
	cfg.Categories, cfg.Rand = TreeCategories, rand.New(rand.NewPCG(1, 1))
	cat, _, err := Train(context.Background(), train, cfg)
	if err != nil {
		t.Fatal(err)
	}
	ee, _ := enc.Evaluate(test, 0)
	ec, _ := cat.Evaluate(test, 0)
	we, _ := enc.width()
	wc, _ := cat.width()
	t.Logf("R² %.4f with categorical splits (%d features), %.4f with the encoders (%d features)", ec.R2(), wc, ee.R2(), we)
	if ec.R2() < ee.R2() || wc != 3 {
		t.Errorf("R² %.4f with categorical splits, %.4f with the encoders; %d features", ec.R2(), ee.R2(), wc)
	}
	if len(cat.Trees.Categorical) != 2 || cat.Encoder != nil {
		t.Errorf("categorical %v, encoder %v", cat.Trees.Categorical, cat.Encoder)
	}

	// an unknown machine and a blank one predict; JSON keeps the codes;
	// the explanation adds up and names the column
	for _, r := range []Record{{"machine": "M999", "hours": "50", "site": "west"}, {"machine": "", "hours": "50", "site": ""}, test[0]} {
		p, err := cat.Predict(r)
		if err != nil || math.IsNaN(p.Value) {
			t.Fatalf("%v: %v %v", r, p, err)
		}
		e, err := cat.Explain(r)
		if err != nil {
			t.Fatal(err)
		}
		sum := e.Base
		for _, c := range e.Contributions {
			sum += c.Value
		}
		if math.Abs(sum-e.Value) > 1e-6 {
			t.Errorf("%v: base and contributions %v, value %v", r, sum, e.Value)
		}
	}
	var buf bytes.Buffer
	_ = json.NewEncoder(&buf).Encode(cat)
	var back Model
	if err := json.NewDecoder(&buf).Decode(&back); err != nil {
		t.Fatal(err)
	}
	if err := back.Validate(); err != nil {
		t.Fatal(err)
	}
	p, _ := cat.Predict(test[1])
	q, _ := back.Predict(test[1])
	if p.Value != q.Value {
		t.Errorf("%v after JSON, %v before", q.Value, p.Value)
	}

	// a column with an encoding keeps it; errors
	cfg.Encodings, cfg.Rand = map[string]encoders.Type{"site": encoders.StringDictionary}, rand.New(rand.NewPCG(1, 1))
	mixed, _, err := Train(context.Background(), train[:1000], cfg)
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range mixed.Columns {
		if c.Name == "site" && c.Codes != nil || c.Name == "machine" && c.Codes == nil {
			t.Errorf("column %s: codes %v", c.Name, c.Codes)
		}
	}
	for name, c := range map[string]Config{
		"network": {Target: "wear", Task: nn.Regression, Categories: TreeCategories},
		"invalid": {Target: "wear", Task: nn.Regression, Learner: Trees, Categories: 5},
	} {
		if _, _, err := Train(context.Background(), records[:300], c); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	bad := *cat
	bad.Columns = append([]Column(nil), cat.Columns...)
	for i := range bad.Columns {
		if bad.Columns[i].Codes != nil {
			bad.Columns[i].Codes = append(bad.Columns[i].Codes, bad.Columns[i].Codes[0])
			break
		}
	}
	if bad.Validate() == nil {
		t.Error("repeated codes accepted")
	}
}
