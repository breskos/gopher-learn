package model

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-learn/gbdt"
	"github.com/breskos/gopher-learn/nn"
)

// noisy returns records of y = 3·sin(x) + x with noise that grows with x;
// a share of the targets is far too high.
func noisy(rng *rand.Rand, n int, outliers float64) []Record {
	out := make([]Record, n)
	for i := range out {
		x := rng.Float64() * 3
		y := 3*math.Sin(x) + x + (0.2+0.5*x)*rng.NormFloat64()
		if rng.Float64() < outliers {
			y += 20 + 10*rng.Float64()
		}
		out[i] = Record{"x": fmt.Sprint(x), "z": fmt.Sprint(rng.NormFloat64()), "y": fmt.Sprint(y)}
	}
	return out
}

func TestLossConfigErrors(t *testing.T) {
	records := noisy(rand.New(rand.NewPCG(1, 1)), 50, 0)
	for _, c := range []struct {
		name string
		cfg  Config
	}{
		{"classification", Config{Target: "y", Task: nn.Classification, Fit: nn.FitConfig{Loss: nn.Huber{}}}},
		{"trees", Config{Target: "y", Task: nn.Regression, Learner: Trees, Fit: nn.FitConfig{Loss: nn.Huber{}}}},
		{"trees intervals with a quantile loss", Config{Target: "y", Task: nn.Regression, Learner: Trees, Intervals: []float64{0.1, 0.9}, Trees: gbdt.Config{Loss: gbdt.Quantile, Alpha: 0.5}}},
		{"linear intervals", Config{Target: "y", Task: nn.Regression, Learner: Linear, Intervals: []float64{0.1, 0.9}}},
		{"linear", Config{Target: "y", Task: nn.Regression, Learner: Linear, Fit: nn.FitConfig{Loss: nn.AbsoluteError{}}}},
		{"gaussian", Config{Target: "y", Task: nn.Regression, Fit: nn.FitConfig{Loss: nn.Gaussian{}}}},
		{"quantile levels", Config{Target: "y", Task: nn.Regression, Fit: nn.FitConfig{Loss: nn.Quantile{Levels: []float64{0.1, 0.9}}}}},
		{"invalid huber", Config{Target: "y", Task: nn.Regression, Fit: nn.FitConfig{Loss: nn.Huber{Delta: -1}}}},
		{"one level", Config{Target: "y", Task: nn.Regression, Intervals: []float64{0.9}}},
		{"levels in the wrong order", Config{Target: "y", Task: nn.Regression, Intervals: []float64{0.9, 0.1}}},
		{"level 1", Config{Target: "y", Task: nn.Regression, Intervals: []float64{0.1, 1}}},
	} {
		if _, _, err := Train(context.Background(), records, c.cfg); err == nil {
			t.Errorf("%s: no error", c.name)
		}
	}
}

// TestTrainHuber checks that a regression network trained with Huber stays
// closer to the true function than one trained with squared error when 5 %
// of the targets are outliers.
func TestTrainHuber(t *testing.T) {
	if testing.Short() {
		t.Skip("trains networks")
	}
	rng := rand.New(rand.NewPCG(2, 2))
	records := noisy(rng, 2000, 0.05)
	distance := func(loss nn.Loss) float64 {
		m, _, err := Train(context.Background(), records, Config{
			Target: "y", Task: nn.Regression, HiddenActivation: nn.Tanh,
			Fit: nn.FitConfig{Epochs: 200, Loss: loss}, Rand: rand.New(rand.NewPCG(3, 3)),
		})
		if err != nil {
			t.Fatal(err)
		}
		var sum float64
		for i := range 50 {
			x := 0.05 + 2.9*float64(i)/49
			p, err := m.Predict(Record{"x": fmt.Sprint(x), "z": "0"})
			if err != nil {
				t.Fatal(err)
			}
			d := p.Value - (3*math.Sin(x) + x)
			sum += d * d
		}
		return math.Sqrt(sum / 50)
	}
	squared, huber := distance(nil), distance(nn.Huber{Delta: 1})
	t.Logf("distance to the true function: squared error %.3f, Huber %.3f", squared, huber)
	if huber > squared/2 {
		t.Errorf("Huber %.3f is not clearly closer than squared error %.3f", huber, squared)
	}
}

// TestTrainIntervals checks the coverage and width of the interval on new
// records, its order and that it survives saving.
func TestTrainIntervals(t *testing.T) {
	if testing.Short() {
		t.Skip("trains networks")
	}
	rng := rand.New(rand.NewPCG(4, 4))
	m, _, err := Train(context.Background(), noisy(rng, 3000, 0), Config{
		Target: "y", Task: nn.Regression, HiddenActivation: nn.Tanh, Intervals: []float64{0.1, 0.9},
		Fit: nn.FitConfig{Epochs: 200}, Rand: rand.New(rand.NewPCG(5, 5)),
	})
	if err != nil {
		t.Fatal(err)
	}
	if m.Network.OutputSize() != 3 {
		t.Fatalf("%d outputs, want 3", m.Network.OutputSize())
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
		t.Fatal(err)
	}
	test := noisy(rng, 4000, 0)
	inside := 0
	for _, r := range test {
		p, err := loaded.Predict(r)
		if err != nil {
			t.Fatal(err)
		}
		if p.Interval == nil || p.Interval.Low > p.Interval.High {
			t.Fatalf("interval %+v", p.Interval)
		}
		var y float64
		_, _ = fmt.Sscan(r["y"], &y)
		if p.Interval.Low <= y && y <= p.Interval.High {
			inside++
		}
	}
	coverage := float64(inside) / float64(len(test))
	width := func(x float64) float64 {
		p, _ := loaded.Predict(Record{"x": fmt.Sprint(x), "z": "0"})
		return p.Interval.High - p.Interval.Low
	}
	t.Logf("coverage %.3f, width at 0.2: %.2f (true %.2f), at 2.8: %.2f (true %.2f)", coverage, width(0.2), 2*1.2816*0.3, width(2.8), 2*1.2816*1.6)
	if coverage < 0.75 || coverage > 0.85 {
		t.Errorf("an 80 %% interval covers %.3f of new records", coverage)
	}
	if width(2.8) < 2*width(0.2) {
		t.Errorf("the interval does not widen with the noise")
	}
}

func TestValidateIntervals(t *testing.T) {
	rng := rand.New(rand.NewPCG(6, 6))
	m, _, err := Train(context.Background(), noisy(rng, 100, 0), Config{
		Target: "y", Task: nn.Regression, Intervals: []float64{0.1, 0.9}, Fit: nn.FitConfig{Epochs: 2}, Rand: rand.New(rand.NewPCG(7, 7)),
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := m.Validate(); err != nil {
		t.Fatal(err)
	}
	bad := *m
	bad.Intervals = nil // three outputs, no levels
	if err := bad.Validate(); err == nil {
		t.Error("no error for a network with outputs for intervals but no levels")
	}
	bad.Intervals = []float64{0.9, 0.1}
	if err := bad.Validate(); err == nil {
		t.Error("no error for levels in the wrong order")
	}
	if _, err := Vote([]*Model{m, m}, nil); err == nil {
		t.Error("no error for an ensemble of models with intervals")
	}
	plain := Config{Target: "y", Task: nn.Regression, Fit: nn.FitConfig{Epochs: 2}}
	withIntervals := plain
	withIntervals.Intervals = []float64{0.1, 0.9}
	if _, err := TrainEnsemble(context.Background(), noisy(rng, 100, 0), EnsembleConfig{Members: []Config{plain, withIntervals}}); err == nil {
		t.Error("no error for an ensemble member with intervals")
	}
	trees, _, err := Train(context.Background(), noisy(rng, 100, 0), Config{Target: "y", Task: nn.Regression, Learner: Trees, Rand: rand.New(rand.NewPCG(8, 8))})
	if err != nil {
		t.Fatal(err)
	}
	trees.Intervals = []float64{0.1, 0.9}
	if err := trees.Validate(); err == nil {
		t.Error("no error for intervals on trees without quantile trees")
	}
	p, err := trees.Predict(Record{"x": "1", "z": "0"})
	if err == nil && p.Interval != nil {
		t.Error("trees predicted an interval")
	}
	q, _, err := Train(context.Background(), noisy(rng, 200, 0), Config{Target: "y", Task: nn.Regression, Learner: Trees, Intervals: []float64{0.1, 0.9}, Rand: rand.New(rand.NewPCG(8, 8))})
	if err != nil {
		t.Fatal(err)
	}
	if err := q.Validate(); err != nil {
		t.Fatal(err)
	}
	for name, change := range map[string]func(m *Model){
		"one bound":         func(m *Model) { m.Bounds = m.Bounds[:1] },
		"nil bound":         func(m *Model) { m.Bounds = []*gbdt.Model{m.Bounds[0], nil} },
		"bounds swapped":    func(m *Model) { m.Bounds = []*gbdt.Model{m.Bounds[1], m.Bounds[0]} },
		"mean as bound":     func(m *Model) { m.Bounds = []*gbdt.Model{m.Trees, m.Bounds[1]} },
		"bounds, no levels": func(m *Model) { m.Intervals = nil },
		"bounds on a net":   func(m *Model) { m.Bounds = q.Bounds; m.Trees = nil },
	} {
		bad := *q
		change(&bad)
		if name == "bounds on a net" {
			bad = *m
			bad.Bounds = q.Bounds
		}
		if err := bad.Validate(); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
}

// TestTrainTreeIntervals checks that the quantile trees of an 80 % interval
// cover 75 to 85 % of new records, widen with the noise and survive JSON.
func TestTrainTreeIntervals(t *testing.T) {
	rng := rand.New(rand.NewPCG(9, 9))
	m, _, err := Train(context.Background(), noisy(rng, 4000, 0), Config{
		Target: "y", Task: nn.Regression, Learner: Trees, Intervals: []float64{0.1, 0.9},
		Trees: gbdt.Config{MaxDepth: 3}, Rand: rand.New(rand.NewPCG(10, 10)),
	})
	if err != nil {
		t.Fatal(err)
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
		t.Fatal(err)
	}
	test := noisy(rng, 4000, 0)
	inside := 0
	for _, r := range test {
		p, err := loaded.Predict(r)
		if err != nil {
			t.Fatal(err)
		}
		if p.Interval == nil || p.Interval.Low > p.Interval.High {
			t.Fatalf("interval %+v", p.Interval)
		}
		var y float64
		_, _ = fmt.Sscan(r["y"], &y)
		if p.Interval.Low <= y && y <= p.Interval.High {
			inside++
		}
	}
	coverage := float64(inside) / float64(len(test))
	width := func(x float64) float64 {
		p, _ := loaded.Predict(Record{"x": fmt.Sprint(x), "z": "0"})
		return p.Interval.High - p.Interval.Low
	}
	t.Logf("coverage %.3f, width at 0.2: %.2f (true %.2f), at 2.8: %.2f (true %.2f)", coverage, width(0.2), 2*1.2816*0.3, width(2.8), 2*1.2816*1.6)
	if coverage < 0.75 || coverage > 0.85 {
		t.Errorf("an 80 %% interval covers %.3f of new records", coverage)
	}
	if width(2.8) < 2*width(0.2) {
		t.Errorf("the interval does not widen with the noise")
	}
}

func TestIntervalLoss(t *testing.T) {
	l := intervalLoss{levels: []float64{0.1, 0.9}}
	dy := make([]float64, 3)
	got := l.Loss([]float64{1, 0, 3}, []float64{2}, dy)
	// ½·1² + 0.1·(2−0) + 0.1·(3−2)
	if want := 0.5 + 0.2 + 0.1; math.Abs(got-want) > 1e-12 {
		t.Errorf("loss %v, want %v", got, want)
	}
	if dy[0] != -1 || dy[1] != -0.1 || math.Abs(dy[2]-0.1) > 1e-12 {
		t.Errorf("gradient %v", dy)
	}
	h := intervalLoss{point: nn.Huber{Delta: 0.5}, levels: []float64{0.1, 0.9}}
	h.Loss([]float64{1, 0, 3}, []float64{2}, dy)
	if dy[0] != -0.5 {
		t.Errorf("Huber gradient %v, want -0.5", dy[0])
	}
	if l.TargetSize(3) != 1 {
		t.Error("TargetSize")
	}
}
