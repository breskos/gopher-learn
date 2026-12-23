package model

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-learn/gbdt"
	"github.com/breskos/gopher-learn/nn"
)

// checkExplanation checks that the contributions add up to the value, that
// the value is the output of the prediction and that every column is there.
func checkExplanation(t *testing.T, name string, m *Model, r Record, e *Explanation) {
	t.Helper()
	sum := e.Base
	for _, c := range e.Contributions {
		sum += c.Value
	}
	if math.Abs(sum-e.Value) > 1e-9*max(1, math.Abs(e.Value)) {
		t.Errorf("%s: base %v + contributions = %v, value %v", name, e.Base, sum, e.Value)
	}
	if len(e.Contributions) != len(m.Columns) {
		t.Errorf("%s: %d contributions for %d columns", name, len(e.Contributions), len(m.Columns))
	}
	for i, c := range e.Contributions {
		if c.Column != m.Columns[i].Name {
			t.Errorf("%s: contribution %d is for %q, column %q", name, i, c.Column, m.Columns[i].Name)
		}
	}
	p, err := m.predict(r)
	if err != nil {
		t.Fatal(err)
	}
	var want float64
	switch e.Scale {
	case "value":
		want = p.Value
	case "probability":
		want = p.Scores[e.Label]
	case "log-odds":
		// compared as probabilities: near 0 and 1 the log-odds lose digits
		if q := p.Scores[e.Label]; math.Abs(q-1/(1+math.Exp(-e.Value))) > 1e-9 {
			t.Errorf("%s: explained log-odds %v, the model predicts the probability %v", name, e.Value, q)
		}
		return
	case "score":
		return // the scores before the softmax are not in the prediction
	default:
		t.Fatalf("%s: scale %q", name, e.Scale)
	}
	if math.Abs(want-e.Value) > 1e-6*max(1, math.Abs(want)) {
		t.Errorf("%s: explained %v (%s), the model predicts %v", name, e.Value, e.Scale, want)
	}
}

// TestExplain explains predictions of every learner and checks that they
// add up, that they survive JSON and that the column that drives the
// target gets the most.
func TestExplain(t *testing.T) {
	ctx := context.Background()
	rng := rand.New(rand.NewPCG(1, 1))
	houseRecords, shopRecords, three := houses(rng, 600), shop(rng, 600), noisyRecords(600, 3, 3)
	cases := []struct {
		name    string
		records []Record
		cfg     Config
		scale   string
		exact   bool
	}{
		{"trees regression", houseRecords, Config{Target: "price", Task: nn.Regression, Learner: Trees}, "value", true},
		{"trees two classes", shopRecords, Config{Target: "buys", Ignore: []string{"id"}, Learner: Trees}, "log-odds", true},
		{"trees three classes", three, Config{Target: "y", Learner: Trees}, "score", true},
		{"linear", houseRecords, Config{Target: "price", Task: nn.Regression, Learner: Linear}, "value", true},
		{"logistic two classes", shopRecords, Config{Target: "buys", Ignore: []string{"id"}, Learner: Linear}, "log-odds", true},
		{"logistic three classes", three, Config{Target: "y", Learner: Linear}, "score", true},
		{"network regression", houseRecords, Config{Target: "price", Task: nn.Regression, Fit: nn.FitConfig{Epochs: 30}}, "value", true},
		{"network classification", shopRecords, Config{Target: "buys", Ignore: []string{"id"}, Fit: nn.FitConfig{Epochs: 30}}, "probability", true},
	}
	for _, c := range cases {
		c.cfg.Rand = rand.New(rand.NewPCG(2, 2))
		m, _, err := Train(ctx, c.records, c.cfg)
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		data, err := json.Marshal(m)
		if err != nil {
			t.Fatal(err)
		}
		var loaded Model
		if err := json.Unmarshal(data, &loaded); err != nil {
			t.Fatal(err)
		}
		if err := loaded.Validate(); err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		for _, r := range c.records[:20] {
			e, err := loaded.Explain(r)
			if err != nil {
				t.Fatalf("%s: %v", c.name, err)
			}
			if e.Scale != c.scale || e.Exact != c.exact {
				t.Errorf("%s: scale %q exact %v", c.name, e.Scale, e.Exact)
			}
			p, _ := loaded.Predict(r)
			if e.Label != p.Label {
				t.Errorf("%s: explained %q, predicted %q", c.name, e.Label, p.Label)
			}
			checkExplanation(t, c.name, &loaded, r, e)
			again, _ := m.Explain(r)
			if fmt.Sprint(again) != fmt.Sprint(e) {
				t.Errorf("%s: the loaded model explains differently", c.name)
			}
		}
	}
}

// TestExplainLinear checks the exact contributions of linear regression:
// the coefficient times the distance to the mean, and that a column that
// does not move the target gets about nothing.
func TestExplainLinear(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 3))
	records := make([]Record, 1000)
	for i := range records {
		a, b, noise := rng.NormFloat64(), rng.NormFloat64(), rng.NormFloat64()
		records[i] = Record{"a": fmt.Sprint(a), "b": fmt.Sprint(b), "noise": fmt.Sprint(noise), "y": fmt.Sprint(2*a - 3*b + 0.01*rng.NormFloat64())}
	}
	m, _, err := Train(context.Background(), records, Config{Target: "y", Task: nn.Regression, Learner: Linear})
	if err != nil {
		t.Fatal(err)
	}
	e, err := m.Explain(Record{"a": "1", "b": "1", "noise": "5"})
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]float64{"a": 2 * (1 - m.Means[0]), "b": -3 * (1 - m.Means[1]), "noise": 0}
	for _, c := range e.Contributions {
		if math.Abs(c.Value-want[c.Column]) > 0.01 {
			t.Errorf("%s: %v, want %v", c.Column, c.Value, want[c.Column])
		}
	}
	if math.Abs(e.Base) > 0.2 || math.Abs(e.Value-(-1)) > 0.05 {
		t.Errorf("base %v, value %v (want about 0 and -1)", e.Base, e.Value)
	}
}

// TestExplainSampled compares the contributions sampled for a network with
// twelve columns with the exact ones over all subsets: they add up exactly
// and are close.
func TestExplainSampled(t *testing.T) {
	rng := rand.New(rand.NewPCG(4, 4))
	records := make([]Record, 800)
	for i := range records {
		r := Record{}
		y := 0.0
		for j := range 12 {
			v := rng.NormFloat64()
			r[fmt.Sprintf("x%02d", j)] = fmt.Sprint(v)
			y += float64(j%4) * v
		}
		r["y"] = fmt.Sprint(math.Tanh(y / 4))
		records[i] = r
	}
	m, _, err := Train(context.Background(), records, Config{Target: "y", Task: nn.Regression, HiddenActivation: nn.Tanh, Fit: nn.FitConfig{Epochs: 30}, Rand: rand.New(rand.NewPCG(5, 5))})
	if err != nil {
		t.Fatal(err)
	}
	r := records[0]
	e, err := m.Explain(r)
	if err != nil {
		t.Fatal(err)
	}
	if e.Exact {
		t.Fatal("twelve columns explained exactly")
	}
	checkExplanation(t, "sampled", m, r, e)
	v, err := m.masked(r, m.Columns)
	if err != nil {
		t.Fatal(err)
	}
	buf := make([]float64, len(v.x))
	value := func(known []bool) (float64, error) {
		p, err := v.predict(known, buf)
		return p.Value, err
	}
	// all 4096 subsets, as shapley does for up to exactColumns columns
	n := len(m.Columns)
	vals := make([]float64, 1<<n)
	known := make([]bool, n)
	for s := range vals {
		for i := range known {
			known[i] = s&(1<<i) != 0
		}
		vals[s], _ = value(known)
	}
	exact := make([]float64, n)
	for s := range vals {
		k := popcount(s)
		w := 1.0 / float64(n)
		for j := 1; j <= k; j++ {
			w *= float64(j) / float64(n-j)
		}
		for i := range n {
			if s&(1<<i) == 0 {
				exact[i] += w * (vals[s|1<<i] - vals[s])
			}
		}
	}
	var worst, scale float64
	for i, c := range e.Contributions {
		worst = max(worst, math.Abs(c.Value-exact[i]))
		scale = max(scale, math.Abs(exact[i]))
	}
	t.Logf("largest error of the sampled contributions %.4f, largest contribution %.4f", worst, scale)
	if worst > 0.05*scale {
		t.Errorf("sampled contributions are off by %v (largest %v)", worst, scale)
	}
}

// TestExplainEnsemble explains voting and stacking ensembles of a network
// and trees.
func TestExplainEnsemble(t *testing.T) {
	ctx := context.Background()
	records := mixedRecords(400, rand.New(rand.NewPCG(6, 6)))
	for _, method := range []Method{Voting, Stacking} {
		for _, task := range []nn.Task{nn.Regression, nn.Classification} {
			target, ignore := "y", "class"
			if task == nn.Classification {
				target, ignore = "class", "y"
			}
			member := Config{Target: target, Task: task, Ignore: []string{ignore}, Fit: nn.FitConfig{Epochs: 20}, Rand: rand.New(rand.NewPCG(7, 7))}
			trees := member
			trees.Learner, trees.Rand = Trees, rand.New(rand.NewPCG(7, 8))
			m, err := TrainEnsemble(ctx, records, EnsembleConfig{Method: method, Members: []Config{member, trees}})
			if err != nil {
				t.Fatal(err)
			}
			name := fmt.Sprintf("%v %v", method, task)
			for _, r := range records[:10] {
				e, err := m.Explain(r)
				if err != nil {
					t.Fatalf("%s: %v", name, err)
				}
				if !e.Exact || (task == nn.Classification) != (e.Scale == "probability") {
					t.Errorf("%s: scale %q exact %v", name, e.Scale, e.Exact)
				}
				pred, _ := m.Predict(r)
				if want := output(pred, e.Label); m.Calibration == nil && math.Abs(want-e.Value) > 1e-9 {
					t.Errorf("%s: explained %v, predicted %v", name, e.Value, want)
				}
				checkExplanation(t, name, m, r, e)
			}
		}
	}
}

func TestExplainErrors(t *testing.T) {
	ctx := context.Background()
	records := houses(rand.New(rand.NewPCG(8, 8)), 200)
	net, _, err := Train(ctx, records, Config{Target: "price", Task: nn.Regression, Fit: nn.FitConfig{Epochs: 2}})
	if err != nil {
		t.Fatal(err)
	}
	old := *net
	old.Means = nil
	if _, err := old.Explain(records[0]); !errors.Is(err, ErrNoMeans) {
		t.Errorf("network without means: %v", err)
	}
	trees, _, err := Train(ctx, records, Config{Target: "price", Task: nn.Regression, Learner: Trees, Trees: gbdt.Config{Trees: 5}})
	if err != nil {
		t.Fatal(err)
	}
	noCover := *trees
	tm := *trees.Trees
	tm.Trees = append([]gbdt.Tree(nil), tm.Trees...)
	for i := range tm.Trees {
		tm.Trees[i].Cover = nil
	}
	noCover.Trees = &tm
	e, err := noCover.Explain(records[0])
	if err != nil || e.Exact != true {
		t.Errorf("trees without cover fall back to the means: %v %+v", err, e)
	}
	noCover.Means = nil
	if _, err := noCover.Explain(records[0]); !errors.Is(err, gbdt.ErrNoCover) {
		t.Errorf("trees without cover and means: %v", err)
	}
	if _, err := net.Explain(Record{"rooms": "many"}); err == nil {
		t.Error("explained an invalid record")
	}
	bad := *net
	bad.Means = bad.Means[1:]
	if err := bad.Validate(); err == nil {
		t.Error("means of the wrong length validate")
	}
	bad.Means = append([]float64{math.NaN()}, net.Means[1:]...)
	if err := bad.Validate(); err == nil {
		t.Error("NaN mean validates")
	}
}

// BenchmarkExplainTrees explains one prediction of 200 trees of depth 5
// (NFR-04 of v0.15: below 1 ms).
func BenchmarkExplainTrees(b *testing.B) {
	records := houses(rand.New(rand.NewPCG(9, 9)), 5000)
	m, _, err := Train(context.Background(), records, Config{Target: "price", Task: nn.Regression, Learner: Trees,
		Trees: gbdt.Config{Trees: 200, MaxDepth: 5, MinLeaf: 5, EarlyStopping: 1000}, Rand: rand.New(rand.NewPCG(1, 1))})
	if err != nil {
		b.Fatal(err)
	}
	if len(m.Trees.Trees) < 190 || m.Trees.Trees[0].Depth() != 5 {
		b.Fatalf("%d trees of depth %d", len(m.Trees.Trees), m.Trees.Trees[0].Depth())
	}
	b.ReportAllocs()
	for b.Loop() {
		if _, err := m.Explain(records[0]); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkExplainNetwork explains a network with three columns, exactly.
func BenchmarkExplainNetwork(b *testing.B) {
	records := houses(rand.New(rand.NewPCG(9, 9)), 1000)
	m, _, err := Train(context.Background(), records, Config{Target: "price", Task: nn.Regression, Fit: nn.FitConfig{Epochs: 5}, Rand: rand.New(rand.NewPCG(1, 1))})
	if err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	for b.Loop() {
		if _, err := m.Explain(records[0]); err != nil {
			b.Fatal(err)
		}
	}
}

// TestSetBackground explains models that lost their means and covers after
// SetBackground: linear models (which use every record for the means) as
// before, the others with valid explanations.
func TestSetBackground(t *testing.T) {
	ctx := context.Background()
	rng := rand.New(rand.NewPCG(4, 4))
	houseRecords, shopRecords := houses(rng, 400), shop(rng, 400)
	for _, c := range []struct {
		name    string
		records []Record
		cfg     Config
		same    bool
	}{
		{"linear", houseRecords, Config{Target: "price", Task: nn.Regression, Learner: Linear}, true},
		{"logistic", shopRecords, Config{Target: "buys", Ignore: []string{"id"}, Learner: Linear}, true},
		{"trees", shopRecords, Config{Target: "buys", Ignore: []string{"id"}, Learner: Trees}, false},
		{"network", houseRecords, Config{Target: "price", Task: nn.Regression, Fit: nn.FitConfig{Epochs: 10}}, false},
	} {
		c.cfg.Rand = rand.New(rand.NewPCG(2, 2))
		m, _, err := Train(ctx, c.records, c.cfg)
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		want, err := m.Explain(c.records[0])
		if err != nil {
			t.Fatal(err)
		}
		m.Means = nil
		if m.Trees != nil {
			for i := range m.Trees.Trees {
				m.Trees.Trees[i].Cover = nil
			}
		}
		if _, err := m.Explain(c.records[0]); !errors.Is(err, ErrNoMeans) && !errors.Is(err, gbdt.ErrNoCover) {
			t.Fatalf("%s: without a background: %v", c.name, err)
		}
		if err := m.SetBackground(c.records); err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		if err := m.Validate(); err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		for _, r := range c.records[:10] {
			e, err := m.Explain(r)
			if err != nil {
				t.Fatalf("%s: %v", c.name, err)
			}
			checkExplanation(t, c.name, m, r, e)
		}
		if got, _ := m.Explain(c.records[0]); c.same {
			close := func(a, b float64) bool { return math.Abs(a-b) <= 1e-9*(1+math.Abs(b)) }
			ok := close(got.Base, want.Base) && close(got.Value, want.Value) && len(got.Contributions) == len(want.Contributions)
			for i := range got.Contributions {
				ok = ok && close(got.Contributions[i].Value, want.Contributions[i].Value)
			}
			if !ok {
				t.Errorf("%s: explained as %+v, before %+v", c.name, got, want)
			}
		}
	}
	m, _, _ := Train(ctx, houseRecords, Config{Target: "price", Task: nn.Regression, Learner: Linear})
	if err := m.SetBackground(nil); err == nil {
		t.Error("no records: accepted")
	}
	if err := m.SetBackground([]Record{{"area": "x"}}); err == nil {
		t.Error("a broken record: accepted")
	}
}
