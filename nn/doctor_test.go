package nn

import (
	"context"
	"math"
	"math/rand/v2"
	"strings"
	"testing"
)

func checks(fs []Finding) string {
	var c []string
	for _, f := range fs {
		c = append(c, f.Check)
	}
	return strings.Join(c, ",")
}

func twoClasses(rng *rand.Rand, n int, scale, rare float64) Data {
	var d Data
	for range n {
		a, b := rng.NormFloat64(), rng.NormFloat64()
		y := []float64{1, 0}
		if rng.Float64() < rare {
			a += 2
			y = []float64{0, 1}
		}
		d.X = append(d.X, []float64{a * scale, b, 1})
		d.Y = append(d.Y, y)
	}
	return d
}

func TestSummary(t *testing.T) {
	n, err := New(Config{Inputs: 8, Hidden: []int{32}, Outputs: 4, Labels: []string{"a", "b", "c", "d"}, HiddenActivation: ReLU, OutputActivation: Softmax, Dropout: 0.1, LayerNorm: true, Rand: rand.New(rand.NewPCG(1, 1))})
	if err != nil {
		t.Fatal(err)
	}
	s := n.Summary()
	want := 8*32 + 32 + 32 + 32 + 32*4 + 4
	if n.Params() != want {
		t.Errorf("params %d, want %d", n.Params(), want)
	}
	for _, w := range []string{"relu", "softmax", "dropout 0.1", "layer norm", "484 parameters: 3.8 KB as float64, 1.9 KB as float32", "labels: a, b, c, d"} {
		if !strings.Contains(s, w) {
			t.Errorf("no %q in\n%s", w, s)
		}
	}
}

func TestDiagnoseData(t *testing.T) {
	rng := rand.New(rand.NewPCG(2, 2))
	n, _ := New(Config{Inputs: 3, Hidden: []int{8}, Outputs: 2, Labels: []string{"ok", "fault"}, OutputActivation: Softmax, Rand: rng})
	d := twoClasses(rng, 1000, 500, 0.03)
	d.X[7][1] = math.NaN()
	got := checks(Diagnose(n, nil, d))
	for _, w := range []string{"non-finite", "unscaled", "constant", "imbalanced"} {
		if !strings.Contains(got, w) {
			t.Errorf("no %s in %s", w, got)
		}
	}
	if fs := Diagnose(n, nil, twoClasses(rng, 1000, 1, 0.4)); strings.Contains(checks(fs), "imbalanced") || strings.Contains(checks(fs), "unscaled") {
		t.Errorf("clean data: %v", fs)
	}
}

func hist(stop StopReason, best int, val bool, train ...float64) *History {
	h := &History{Stop: stop, BestEpoch: best}
	for i, l := range train {
		h.Epochs = append(h.Epochs, EpochStats{Epoch: i, TrainLoss: l, HasVal: val})
	}
	return h
}

func TestDiagnoseHistory(t *testing.T) {
	over := hist(StopPatience, 2, true, 1, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2)
	for i, v := range []float64{1, 0.8, 0.5, 0.55, 0.6, 0.65, 0.7} {
		over.Epochs[i].ValLoss = v
	}
	for name, c := range map[string]struct {
		h    *History
		want string
	}{
		"diverged":      {hist(StopDiverged, 0, false, 1, math.NaN()), "diverged"},
		"unstable":      {hist(StopEpochs, 1, false, 1, 0.5, 2, 0.6, 3, 0.7), "unstable"},
		"stagnant":      {hist(StopEpochs, 5, false, 1, 0.999, 0.998, 0.997, 0.996, 0.995), "stagnant"},
		"overfitting":   {over, "overfitting"},
		"not-converged": {hist(StopEpochs, 7, false, 1, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3), "not-converged"},
		"fine":          {hist(StopEpochs, 3, false, 1, 0.5, 0.4, 0.399, 0.3989, 0.3988), ""},
	} {
		if got := checks(Diagnose(nil, c.h, Data{})); got != c.want {
			t.Errorf("%s: %q, want %q", name, got, c.want)
		}
	}
}

func TestDiagnoseNeurons(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 3))
	d := twoClasses(rng, 500, 1, 0.5)
	n, _ := New(Config{Inputs: 3, Hidden: []int{8}, Outputs: 2, Labels: []string{"a", "b"}, OutputActivation: Softmax, Rand: rng})
	if got := checks(Diagnose(n, nil, d)); strings.Contains(got, "saturated") {
		t.Errorf("fresh sigmoid network: %s", got)
	}
	for i := range n.Layers[0].Weights {
		n.Layers[0].Weights[i] *= 200
	}
	if got := checks(Diagnose(n, nil, d)); !strings.Contains(got, "saturated") {
		t.Errorf("large weights: %s", got)
	}
	r, _ := New(Config{Inputs: 3, Hidden: []int{8}, Outputs: 2, Labels: []string{"a", "b"}, HiddenActivation: ReLU, OutputActivation: Softmax, Rand: rng})
	for i := range 4 {
		r.Layers[0].Biases[i] = -100
	}
	if got := checks(Diagnose(r, nil, d)); !strings.Contains(got, "dead") {
		t.Errorf("negative biases: %s", got)
	}
}

// TestDiagnoseTraining trains twice: with sane settings the doctor finds
// nothing, with a learning rate far too high on unscaled data it warns.
func TestDiagnoseTraining(t *testing.T) {
	rng := rand.New(rand.NewPCG(4, 4))
	train, val := twoClasses(rng, 2000, 1, 0.5), twoClasses(rng, 500, 1, 0.5)
	for _, d := range []*Data{&train, &val} {
		for _, x := range d.X {
			x[2] = rng.NormFloat64()
		}
	}
	n, _ := New(Config{Inputs: 3, Hidden: []int{16}, Outputs: 2, Labels: []string{"a", "b"}, HiddenActivation: ReLU, OutputActivation: Softmax, Rand: rng})
	h, err := Fit(context.Background(), n, train, val, FitConfig{Epochs: 30, LearningRate: 0.01, Optimizer: DefaultAdam(), Patience: 5, Rand: rng})
	if err != nil {
		t.Fatal(err)
	}
	if fs := Diagnose(n, h, train); len(fs) > 0 {
		t.Errorf("sane training: %v", fs)
	}
	bad := twoClasses(rng, 2000, 1000, 0.5)
	s, _ := New(Config{Inputs: 3, Hidden: []int{16}, Outputs: 2, Labels: []string{"a", "b"}, HiddenActivation: Tanh, OutputActivation: Softmax, Rand: rng})
	h, _ = Fit(context.Background(), s, bad, Data{}, FitConfig{Epochs: 20, LearningRate: 2, Rand: rng})
	got := checks(Diagnose(s, h, bad))
	if !strings.Contains(got, "unscaled") || !strings.Contains(got, "saturated") && !strings.Contains(got, "diverged") && !strings.Contains(got, "unstable") {
		t.Errorf("bad training: %s", got)
	}
	t.Logf("bad training: %v", Diagnose(s, h, bad))
}

// TestDiagnoseOverfittingFromStart is high-dim of the catalog in small: the
// validation loss is lowest after the second epoch and rises from there.
func TestDiagnoseOverfittingFromStart(t *testing.T) {
	h := hist(StopPatience, 1, true, 0.238, 0.155, 0.123, 0.101, 0.072, 0.047, 0.025, 0.013)
	for i, v := range []float64{0.167, 0.152, 0.170, 0.164, 0.176, 0.186, 0.211, 0.217} {
		h.Epochs[i].ValLoss = v
	}
	fs := Diagnose(nil, h, Data{})
	if checks(fs) != "overfitting" || !strings.Contains(fs[0].Problem, "(epoch 2)") {
		t.Errorf("%v", fs)
	}
}
