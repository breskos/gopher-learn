package model

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/nn"
)

// sensors returns records where a temperature sensor fails mostly when it
// is hot, so a gap tells something, and the pressure has random gaps.
func sensors(rng *rand.Rand, n int) []Record {
	out := make([]Record, n)
	for i := range out {
		temp, pressure := 20+rng.Float64()*60, 1+rng.Float64()
		load := []string{"low", "medium", "high"}[rng.IntN(3)]
		y := 0.05*temp*temp/10 + 4*pressure + 2*float64(strings.Index("lmh", load[:1])) + 0.3*rng.NormFloat64()
		r := Record{"temp": fmt.Sprintf("%.1f °C", temp), "pressure": fmt.Sprintf("%.3f", pressure), "load": load, "wear": fmt.Sprintf("%.3f", y)}
		if temp > 65 && rng.Float64() < 0.7 {
			r["temp"] = "NA"
		}
		if rng.Float64() < 0.15 {
			r["pressure"] = ""
		}
		out[i] = r
	}
	return out
}

func TestTreeGaps(t *testing.T) {
	rng := rand.New(rand.NewPCG(4, 4))
	records := sensors(rng, 5000)
	train, test := records[:4000], records[4000:]
	cfg := Config{Target: "wear", Task: nn.Regression, Learner: Trees, Rand: rand.New(rand.NewPCG(1, 1))}
	cfg.Gaps = TreeGaps
	gaps, _, err := Train(context.Background(), train, cfg)
	if err != nil {
		t.Fatal(err)
	}
	cfg.Gaps, cfg.Impute, cfg.Rand = MedianFill, true, rand.New(rand.NewPCG(1, 1))
	median, _, err := Train(context.Background(), train, cfg)
	if err != nil {
		t.Fatal(err)
	}
	eg, _ := gaps.Evaluate(test, 0)
	em, _ := median.Evaluate(test, 0)
	t.Logf("R² %.4f with gaps in the trees, %.4f with the median and indicators", eg.R2(), em.R2())
	if eg.R2() < em.R2()-0.01 {
		t.Errorf("R² %.4f with gaps in the trees, %.4f with the median", eg.R2(), em.R2())
	}
	for _, c := range gaps.Columns {
		if c.Fill != nil || c.Indicator || c.Gaps != (c.Kind != Categorical) {
			t.Errorf("column %+v", c)
		}
	}
	w, _ := gaps.width()
	if wm, _ := median.width(); w != wm-2 {
		t.Errorf("%d features with gaps, %d with indicators", w, wm)
	}

	// a gap at prediction time, in a column that had none: no error; the
	// explanation adds up; JSON keeps it
	p, err := gaps.Predict(Record{"temp": "", "pressure": "1.5", "load": "high"})
	if err != nil || math.IsNaN(p.Value) {
		t.Fatalf("%v %v", p, err)
	}
	e, err := gaps.Explain(Record{"temp": "NA", "pressure": "", "load": "low"})
	if err != nil {
		t.Fatal(err)
	}
	sum := e.Base
	for _, c := range e.Contributions {
		sum += c.Value
	}
	if math.Abs(sum-e.Value) > 1e-6 {
		t.Errorf("base and contributions %v, value %v", sum, e.Value)
	}
	var buf bytes.Buffer
	_ = json.NewEncoder(&buf).Encode(gaps)
	var back Model
	if err := json.NewDecoder(&buf).Decode(&back); err != nil {
		t.Fatal(err)
	}
	if err := back.Validate(); err != nil {
		t.Fatal(err)
	}
	q, _ := back.Predict(Record{"temp": "", "pressure": "1.5", "load": "high"})
	if q.Value != p.Value {
		t.Errorf("%v after JSON, %v before", q.Value, p.Value)
	}

	for name, c := range map[string]Config{
		"network": {Target: "wear", Task: nn.Regression, Gaps: TreeGaps},
		"invalid": {Target: "wear", Task: nn.Regression, Learner: Trees, Gaps: 7},
	} {
		if _, _, err := Train(context.Background(), records[:300], c); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	bad := *gaps
	bad.Columns = append([]Column(nil), gaps.Columns...)
	bad.Columns[0].Indicator = true
	if bad.Validate() == nil {
		t.Error("gaps and an indicator accepted")
	}
}
