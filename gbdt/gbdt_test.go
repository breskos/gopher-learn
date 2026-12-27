package gbdt

import (
	"encoding/json"
	"errors"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/nn"
)

// friedman returns samples of Friedman #1: y = 10 sin(π x1 x2) + 20 (x3 -
// 0.5)² + 10 x4 + 5 x5 + noise, with five irrelevant features.
func friedman(n int, seed uint64) *learn.Set {
	rng := rand.New(rand.NewPCG(seed, seed))
	s := learn.NewSet(nn.Regression)
	for range n {
		x := make([]float64, 10)
		for j := range x {
			x[j] = rng.Float64()
		}
		y := 10*math.Sin(math.Pi*x[0]*x[1]) + 20*(x[2]-0.5)*(x[2]-0.5) + 10*x[3] + 5*x[4] + rng.NormFloat64()
		_ = s.Add(learn.NewRegressionSample(x, y))
	}
	return s
}

// rings returns k classes on concentric rings in 2D, with noise features.
func rings(n, k int, seed uint64) *learn.Set {
	rng := rand.New(rand.NewPCG(seed, seed))
	labels := []string{"a", "b", "c", "d", "e"}[:k]
	s := learn.NewSet(nn.Classification)
	for _, l := range labels {
		_ = s.AddClass(l)
	}
	for i := range n {
		c := i % k
		r := float64(c+1) + 0.25*rng.NormFloat64()
		phi := 2 * math.Pi * rng.Float64()
		_ = s.Add(learn.NewClassificationSample([]float64{r * math.Cos(phi), r * math.Sin(phi), rng.NormFloat64()}, labels[c]))
	}
	return s
}

func TestRegression(t *testing.T) {
	train, test := friedman(5000, 1), friedman(2000, 2)
	m, err := Fit(train, Config{Trees: 300, MaxDepth: 4})
	if err != nil {
		t.Fatal(err)
	}
	e, err := m.Evaluate(test, 1)
	if err != nil {
		t.Fatal(err)
	}
	imp := m.Importance()
	t.Logf("R² %.3f, RMSE %.3f, importance %v", e.R2(), e.RMSE(), imp[:6])
	if e.R2() < 0.93 {
		t.Fatalf("R² %.3f", e.R2())
	}
	// the five relevant features carry nearly all the gain
	var relevant float64
	for _, f := range imp {
		if f.Index < 5 {
			relevant += f.Share
		}
	}
	if relevant < 0.97 {
		t.Fatalf("relevant features have %.3f of the gain", relevant)
	}
	if err := m.Validate(); err != nil {
		t.Fatal(err)
	}
}

func TestClassification(t *testing.T) {
	for _, k := range []int{2, 4} {
		train, test := rings(4000, k, 3), rings(2000, k, 4)
		m, err := Fit(train, Config{Trees: 100})
		if err != nil {
			t.Fatal(err)
		}
		e, err := m.Evaluate(test, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("%d classes: accuracy %.3f, log loss %.3f, macro AUC %.3f", k, e.CorrectRatio(), e.LogLoss(), e.MacroAUC())
		if e.CorrectRatio() < 0.92 || e.MacroAUC() < 0.98 {
			t.Fatalf("%d classes: accuracy %.3f", k, e.CorrectRatio())
		}
		wantOutputs := k
		if k == 2 {
			wantOutputs = 1
		}
		if m.Outputs != wantOutputs || len(m.Trees) != 100*wantOutputs {
			t.Fatalf("%d outputs, %d trees", m.Outputs, len(m.Trees))
		}
		p, _ := m.Probabilities(test.Samples[0].Vector)
		var sum float64
		for _, v := range p {
			sum += v
		}
		if math.Abs(sum-1) > 1e-12 {
			t.Fatalf("probabilities sum to %v", sum)
		}
		if l, _ := m.Classify(test.Samples[0].Vector); l != m.Labels[nn.ArgMax(p)] {
			t.Fatal("Classify")
		}
	}
}

// A step is learned exactly with one split.
func TestStep(t *testing.T) {
	s := learn.NewSet(nn.Regression)
	for i := range 100 {
		x := float64(i)
		y := 1.0
		if x > 41 {
			y = 5
		}
		_ = s.Add(learn.NewRegressionSample([]float64{x}, y))
	}
	m, err := Fit(s, Config{Trees: 200, LearningRate: 1, L2: 1e-9, MinLeaf: 1})
	if err != nil {
		t.Fatal(err)
	}
	if m.Trees[0].Threshold[0] != 41.5 || m.Trees[0].Depth() < 1 {
		t.Fatalf("first split at %v", m.Trees[0].Threshold[0])
	}
	for _, x := range []float64{-10, 41, 41.4, 41.6, 1000} {
		want := 1.0
		if x > 41.5 {
			want = 5
		}
		if y, _ := m.Predict([]float64{x}); math.Abs(y-want) > 1e-6 {
			t.Fatalf("f(%v) = %v, want %v", x, y, want)
		}
	}
}

func TestDeterministic(t *testing.T) {
	train := friedman(6000, 5)
	cfg := Config{Trees: 30, Subsample: 0.7, ColSample: 0.6, Seed: 9}
	var first []byte
	for _, workers := range []int{1, 3, 8} {
		cfg.Workers = workers
		m, err := Fit(train, cfg)
		if err != nil {
			t.Fatal(err)
		}
		b, _ := json.Marshal(m)
		if first == nil {
			first = b
		} else if string(b) != string(first) {
			t.Fatalf("%d workers give another model", workers)
		}
	}
	cfg.Seed = 10
	m, _ := Fit(train, cfg)
	if b, _ := json.Marshal(m); string(b) == string(first) {
		t.Fatal("another seed gives the same model")
	}
}

func TestEarlyStopping(t *testing.T) {
	train, val := friedman(1500, 6), friedman(500, 7)
	m, err := Fit(train, Config{Trees: 2000, LearningRate: 0.3, Validation: val, EarlyStopping: 10})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("stopped with %d rounds, validation MSE %.3f", m.Rounds, m.BestLoss)
	if m.Rounds < 10 || m.Rounds > 500 || len(m.Trees) != m.Rounds || m.BestLoss <= 0 {
		t.Fatalf("%d rounds, %d trees, loss %v", m.Rounds, len(m.Trees), m.BestLoss)
	}
	var gain float64
	for i := range m.Trees {
		for n, f := range m.Trees[i].Feature {
			if f >= 0 {
				gain += m.Trees[i].Gain[n]
			}
		}
	}
	var total float64
	for _, g := range m.Gain {
		total += g
	}
	if math.Abs(gain-total) > 1e-9*total {
		t.Fatalf("gain %v of kept trees, model %v", gain, total)
	}
	// multiclass with validation
	cls := rings(1000, 3, 8)
	if _, err := Fit(cls, Config{Trees: 50, Validation: rings(300, 3, 9)}); err != nil {
		t.Fatal(err)
	}
}

func TestBinning(t *testing.T) {
	// many distinct values: at most Bins ranges, every bin used
	rng := rand.New(rand.NewPCG(1, 1))
	var samples []*learn.Sample
	for range 10000 {
		samples = append(samples, &learn.Sample{Vector: []float64{rng.NormFloat64(), float64(rng.IntN(3))}})
	}
	b := binData(samples, 16, 4, nil)
	if len(b.edges[0]) != 15 || len(b.edges[1]) != 2 {
		t.Fatalf("edges %d and %d", len(b.edges[0]), len(b.edges[1]))
	}
	counts := make([]int, 16)
	for i := range 10000 {
		counts[b.bins[i]]++
	}
	for c, n := range counts {
		if n < 500 || n > 750 {
			t.Fatalf("bin %d holds %d values", c, n)
		}
	}
	// a skewed feature whose top quantiles coincide
	samples = samples[:0]
	for i := range 1000 {
		v := 0.0
		if i%10 == 0 {
			v = float64(i)
		}
		samples = append(samples, &learn.Sample{Vector: []float64{v}})
	}
	b = binData(samples, 8, 1, nil)
	seen := map[uint8]bool{}
	for _, x := range b.bins {
		seen[x] = true
	}
	if len(seen) != len(b.edges[0])+1 {
		t.Fatalf("%d bins used for %d edges", len(seen), len(b.edges[0]))
	}
}

func TestJSONAndAllocations(t *testing.T) {
	m, _ := Fit(rings(600, 3, 1), Config{Trees: 20})
	b, err := json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	var back Model
	if err := json.Unmarshal(b, &back); err != nil || back.Validate() != nil {
		t.Fatalf("round trip: %v", err)
	}
	x := []float64{0.5, 0.5, 0}
	p := make([]float64, 3)
	if n := testing.AllocsPerRun(100, func() { _ = back.ProbabilitiesInto(p, x) }); n != 0 {
		t.Fatalf("%v allocations", n)
	}
	q, _ := m.Probabilities(x)
	if p[0] != q[0] {
		t.Fatal("decoded model predicts differently")
	}
}

func TestErrors(t *testing.T) {
	reg := friedman(50, 1)
	for name, c := range map[string]Config{
		"trees":      {Trees: -1},
		"depth":      {MaxDepth: 31},
		"rate":       {LearningRate: 2},
		"l2":         {L2: -1},
		"subsample":  {Subsample: 1.5},
		"colsample":  {ColSample: -0.5},
		"bins":       {Bins: 300},
		"patience":   {EarlyStopping: -1},
		"validation": {Validation: rings(10, 2, 1)},
	} {
		if _, err := Fit(reg, c); err == nil {
			t.Errorf("%s: expected error", name)
		}
	}
	if _, err := Fit(nil, Config{}); err == nil {
		t.Error("nil set")
	}
	one := learn.NewSet(nn.Classification)
	_ = one.AddClass("a")
	_ = one.Add(learn.NewClassificationSample([]float64{1}, "a"))
	_ = one.Add(learn.NewClassificationSample([]float64{2}, "a"))
	if _, err := Fit(one, Config{}); err == nil {
		t.Error("one class")
	}
	cls := rings(40, 2, 1)
	other := rings(40, 3, 1)
	if _, err := Fit(cls, Config{Validation: other}); err == nil {
		t.Error("validation labels")
	}

	r, _ := Fit(reg, Config{Trees: 5})
	if _, err := r.Predict([]float64{1}); !errors.Is(err, nn.ErrDimension) {
		t.Error("Predict dimension")
	}
	if _, err := r.Probabilities(make([]float64, 10)); err == nil {
		t.Error("Probabilities on regression")
	}
	if _, err := r.Evaluate(cls, 0); err == nil {
		t.Error("Evaluate other task")
	}
	c, _ := Fit(cls, Config{Trees: 5})
	if _, err := c.Predict([]float64{1, 2, 3}); err == nil {
		t.Error("Predict on classification")
	}
	if err := c.ProbabilitiesInto(make([]float64, 3), []float64{1, 2, 3}); !errors.Is(err, nn.ErrDimension) {
		t.Error("ProbabilitiesInto dst")
	}
	if _, err := c.Evaluate(other, 0); err == nil {
		t.Error("Evaluate other labels")
	}
	if err := c.ScoresInto(make([]float64, 1), []float64{1}); !errors.Is(err, nn.ErrDimension) {
		t.Error("ScoresInto dimension")
	}

	for name, mutate := range map[string]func(*Model){
		"task":      func(m *Model) { m.Task = nn.Task(7) },
		"outputs":   func(m *Model) { m.Outputs = 3 },
		"inputs":    func(m *Model) { m.Inputs = 0 },
		"base":      func(m *Model) { m.Base = []float64{math.NaN()} },
		"gain":      func(m *Model) { m.Gain = nil },
		"empty":     func(m *Model) { m.Trees = []Tree{{}} },
		"feature":   func(m *Model) { m.Trees[0].Feature[0] = 99 },
		"cycle":     func(m *Model) { m.Trees[0].Left[0] = 0 },
		"leaf":      func(m *Model) { m.Trees[0].Value[len(m.Trees[0].Value)-1] = math.Inf(1) },
		"threshold": func(m *Model) { m.Trees[0].Threshold[0] = math.NaN() },
	} {
		b, _ := json.Marshal(c)
		var cp Model
		_ = json.Unmarshal(b, &cp)
		mutate(&cp)
		if cp.Validate() == nil {
			t.Errorf("Validate %s", name)
		}
	}
	regLabels := *r
	regLabels.Labels = []string{"a"}
	if regLabels.Validate() == nil {
		t.Error("regression with labels")
	}
	shared := Tree{Feature: []int32{0, 0, -1, -1}, Threshold: make([]float64, 4), Left: []int32{1, 2, 0, 0}, Right: []int32{2, 3, 0, 0}, Value: make([]float64, 4)}
	if shared.validate(1) == nil {
		t.Error("node with two parents")
	}
}

// The compact prediction form gives exactly the results of the trees, also
// for a model decoded from JSON and for one built by hand.
func TestCompiled(t *testing.T) {
	m, _ := Fit(friedman(3000, 11), Config{Trees: 50, Subsample: 0.8, Seed: 3})
	plain := *m
	plain.flat, plain.roots = nil, nil
	rng := rand.New(rand.NewPCG(12, 12))
	for range 500 {
		x := make([]float64, 10)
		for j := range x {
			x[j] = rng.Float64()*1.2 - 0.1
		}
		a, _ := m.Predict(x)
		b, _ := plain.Predict(x)
		if a != b {
			t.Fatalf("compiled %v, trees %v", a, b)
		}
	}
	// a hand-built tree whose nodes are not in preorder
	h := &Model{Task: nn.Regression, Inputs: 1, Outputs: 1, Base: []float64{0}, Gain: []float64{0},
		Trees: []Tree{{Feature: []int32{0, -1, 0, -1, -1}, Threshold: []float64{0, 0, 5, 0, 0},
			Left: []int32{1, 0, 3, 0, 0}, Right: []int32{2, 0, 4, 0, 0}, Value: []float64{0, 1, 0, 2, 3}}}}
	if err := h.Validate(); err != nil {
		t.Fatal(err)
	}
	for x, want := range map[float64]float64{-1: 1, 3: 2, 7: 3} {
		if y, _ := h.Predict([]float64{x}); y != want {
			t.Fatalf("f(%v) = %v, want %v", x, y, want)
		}
	}
}
