package nn

import (
	"context"
	"errors"
	"math"
	"math/rand/v2"
	"strings"
	"testing"
)

func newNet(t *testing.T, cfg Config) *Network {
	t.Helper()
	if cfg.Rand == nil {
		cfg.Rand = rand.New(rand.NewPCG(1, 2))
	}
	n, err := New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	return n
}

func TestInvalidOutputActivation(t *testing.T) {
	if _, err := New(Config{Inputs: 2, Outputs: 1, OutputActivation: Activation(99)}); err == nil || !strings.Contains(err.Error(), "output activation") {
		t.Fatalf("err %v", err)
	}
}

// TestShortDot checks the dot product of vectors under 8 values, which the
// layers of the tests never use.
func TestShortDot(t *testing.T) {
	if got := dot([]float64{1, 2, 3}, []float64{4, 5, 6, 7}); got != 32 {
		t.Fatalf("dot %v, want 32", got)
	}
}

// TestTrainStateFollowsShape changes the layers of a network between
// updates: the buffers of training follow every change of shape.
func TestTrainStateFollowsShape(t *testing.T) {
	xs := [][]float64{{0.1, 0.2}, {0.3, -0.4}, {-0.5, 0.6}}
	ys := [][]float64{{0.2}, {0.4}, {0.6}}
	n := newNet(t, Config{Inputs: 2, Hidden: []int{3}, Outputs: 1})
	train := func() {
		t.Helper()
		if _, err := n.TrainBatch(xs, ys, 0.1); err != nil {
			t.Fatal(err)
		}
	}
	train()
	for name, cfg := range map[string]Config{
		"more layers":   {Inputs: 2, Hidden: []int{3, 3}, Outputs: 1},
		"wider layer":   {Inputs: 2, Hidden: []int{4}, Outputs: 1},
		"batch norm":    {Inputs: 2, Hidden: []int{4}, Outputs: 1, BatchNorm: &BatchNorm{}},
		"batch inputs":  {Inputs: 2, Hidden: []int{4}, Outputs: 1, BatchNorm: &BatchNorm{Inputs: true}},
		"without norms": {Inputs: 2, Hidden: []int{4}, Outputs: 1},
	} {
		n.Layers = newNet(t, cfg).Layers
		train()
		if !n.state.fits(n) {
			t.Fatalf("%s: the buffers do not fit the network", name)
		}
	}
	// dropout switched on after the buffers were made
	n.Layers[0].Dropout = 0.5
	if _, err := n.TrainBatchWith(xs, ys, Step{Optimizer: SGD(), LearningRate: 0.1, Rand: rand.New(rand.NewPCG(3, 3))}); err != nil {
		t.Fatal(err)
	}
}

// TestPredictorAfterShapeChange: a Predictor refuses a network whose layer
// changed its width, and Predict makes a new one.
func TestPredictorAfterShapeChange(t *testing.T) {
	n := newNet(t, Config{Inputs: 2, Hidden: []int{3}, Outputs: 2, Labels: []string{"a", "b"}})
	p := n.NewPredictor()
	if _, err := p.Classify([]float64{1}); !errors.Is(err, ErrDimension) {
		t.Fatalf("Classify of a short input: err %v", err)
	}
	if _, err := n.Float32().NewPredictor().Classify([]float32{1}); !errors.Is(err, ErrDimension) {
		t.Fatalf("Classify32 of a short input: err %v", err)
	}
	n.Layers = newNet(t, Config{Inputs: 2, Hidden: []int{4}, Outputs: 2, Labels: []string{"a", "b"}}).Layers
	if _, err := p.Predict([]float64{1, 2}); !errors.Is(err, ErrDimension) {
		t.Fatalf("Predict after a change of shape: err %v", err)
	}
	if _, err := n.Classify([]float64{1, 2}); err != nil {
		t.Fatal(err)
	}
	p = n.NewPredictor()
	n.Layers = newNet(t, Config{Inputs: 2, Hidden: []int{4, 4}, Outputs: 2, Labels: []string{"a", "b"}}).Layers
	if _, err := p.Predict([]float64{1, 2}); !errors.Is(err, ErrDimension) {
		t.Fatalf("Predict after a new layer: err %v", err)
	}
}

func TestSummaryOfLargeNetwork(t *testing.T) {
	n := newNet(t, Config{Inputs: 512, Hidden: []int{256}, Outputs: 1})
	if s := n.Summary(); !strings.Contains(s, " MB") {
		t.Fatalf("summary without megabytes:\n%s", s)
	}
}

func TestDiagnoseManyColumns(t *testing.T) {
	xs := make([][]float64, 20)
	for i := range xs {
		xs[i] = make([]float64, 7) // seven constant features
	}
	f := Diagnose(nil, nil, Data{X: xs})
	if len(f) != 1 || !strings.Contains(f[0].Problem, "and 2 more") {
		t.Fatalf("findings %v", f)
	}
}

// TestDiagnoseNotConvergedWithValidation: a loss that still falls is
// judged by the validation loss when there is one.
func TestDiagnoseNotConvergedWithValidation(t *testing.T) {
	h := &History{Stop: StopEpochs, BestEpoch: 5}
	for i := range 6 {
		h.Epochs = append(h.Epochs, EpochStats{Epoch: i, TrainLoss: 1, HasVal: true, ValLoss: 1 / float64(i+1)})
	}
	var found bool
	for _, f := range Diagnose(nil, h, Data{}) {
		found = found || f.Check == "not-converged"
	}
	if !found {
		t.Fatal("no not-converged finding")
	}
}

// TestFitDivergedValidation stops when the validation loss overflows.
func TestFitDivergedValidation(t *testing.T) {
	n := newNet(t, Config{Inputs: 1, Outputs: 1, OutputActivation: Linear})
	train := Data{X: [][]float64{{0}, {1}}, Y: [][]float64{{0}, {1}}}
	val := Data{X: [][]float64{{1}}, Y: [][]float64{{1e300}}}
	h, err := Fit(context.Background(), n, train, val, FitConfig{Epochs: 3, BatchSize: 2, Rand: rand.New(rand.NewPCG(1, 1))})
	if err != nil {
		t.Fatal(err)
	}
	if h.Stop != StopDiverged || !math.IsInf(h.Epochs[0].ValLoss, 1) {
		t.Fatalf("stop %v, losses %+v", h.Stop, h.Epochs)
	}
}
