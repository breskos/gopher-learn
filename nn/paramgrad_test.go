package nn

import (
	"errors"
	"math"
	"testing"
)

// paramSlices returns the trained parameters of n in the order of
// ParameterGradient.
func paramSlices(n *Network) [][]float64 {
	var out [][]float64
	for _, l := range n.Layers {
		out = append(out, l.Weights, l.Biases)
		if l.Norm {
			out = append(out, l.Gain, l.Shift)
		}
		if l.Batch != nil {
			out = append(out, l.Batch.Gain, l.Batch.Shift)
		}
	}
	return out
}

// TestParameterGradientFiniteDifferences checks every entry against finite
// differences of the loss of the sample, with layer and batch
// normalization (which uses the running statistics).
func TestParameterGradientFiniteDifferences(t *testing.T) {
	nets := map[string]*Network{
		"plain":     gradNet(t, 4, []int{6, 5}, 3, Tanh, Sigmoid, false, 0),
		"layernorm": gradNet(t, 4, []int{6, 5}, 3, ReLU, Linear, true, 0.3),
		"batchnorm": bnNet(t, 4, []int{6, 5}, 3, Tanh, Softmax, BatchNorm{}, 0.2),
		"inputs":    bnNet(t, 4, []int{6, 5}, 3, Sigmoid, Tanh, BatchNorm{Inputs: true, RMax: 3, DMax: 5}, 0),
	}
	x := []float64{0.3, -1.2, 0.8, 2}
	for name, n := range nets {
		t.Run(name, func(t *testing.T) {
			out := n.Layers[len(n.Layers)-1].Activation
			before := n.Clone()
			g, err := n.ParameterGradient(x, objectiveGradient(out), nil)
			if err != nil {
				t.Fatal(err)
			}
			if len(g) != n.Params() {
				t.Fatalf("%d values for %d parameters", len(g), n.Params())
			}
			sameWeights(t, before, n, "ParameterGradient")
			sameBatchNorm(t, before, n)
			const h = 1e-6
			at := 0
			for _, p := range paramSlices(n) {
				for j := range p {
					orig := p[j]
					p[j] = orig + h
					up := meanObjective(n, [][]float64{x})
					p[j] = orig - h
					down := meanObjective(n, [][]float64{x})
					p[j] = orig
					if num := (up - down) / (2 * h); math.Abs(num-g[at]) > 1e-5*max(1, math.Abs(num)) {
						t.Fatalf("parameter %d: analytic %v, numeric %v", at, g[at], num)
					}
					at++
				}
			}
		})
	}
}

// TestParameterGradientMatchesStep checks the gradient bit for bit against
// the step of plain SGD with a learning rate of 1 on the same sample.
func TestParameterGradientMatchesStep(t *testing.T) {
	for _, norm := range []bool{false, true} {
		n := gradNet(t, 30, []int{200, 100}, 4, ReLU, Softmax, norm, 0)
		x := make([]float64, 30)
		for j := range x {
			x[j] = math.Sin(float64(j))
		}
		grad := builtinGradient(Softmax, [][]float64{{0, 1, 0, 0}}, nil)
		g, err := n.ParameterGradient(x, grad, nil)
		if err != nil {
			t.Fatal(err)
		}
		stepped := n.Clone()
		if _, err := stepped.TrainBatchGradient([][]float64{x}, grad, Step{Optimizer: SGD(), LearningRate: 1}); err != nil {
			t.Fatal(err)
		}
		before, after := paramSlices(n), paramSlices(stepped)
		at := 0
		for i, p := range before {
			for j := range p {
				if after[i][j] != p[j]-g[at] {
					t.Fatalf("norm %v, parameter %d: step %v, gradient %v", norm, at, p[j]-after[i][j], g[at])
				}
				at++
			}
		}
	}
}

func TestParameterGradientAllocations(t *testing.T) {
	if raceEnabled {
		t.Skip("the race detector allocates")
	}
	n := bnNet(t, 8, []int{64, 64}, 2, ReLU, Linear, BatchNorm{Inputs: true}, 0.1)
	x := make([]float64, 8)
	dst := make([]float64, n.Params())
	grad := func(_ int, y, dz []float64) float64 { dz[0] = y[0]; return 0 }
	_, _ = n.ParameterGradient(x, grad, dst)
	if a := testing.AllocsPerRun(50, func() { _, _ = n.ParameterGradient(x, grad, dst) }); a != 0 {
		t.Errorf("%v allocations", a)
	}
}

func TestParameterGradientErrors(t *testing.T) {
	n := gradNet(t, 2, []int{3}, 1, Tanh, Linear, false, 0)
	if _, err := n.ParameterGradient([]float64{1, 2}, nil, nil); err == nil {
		t.Error("nil gradient accepted")
	}
	if _, err := n.ParameterGradient([]float64{1}, objectiveGradient(Linear), nil); !errors.Is(err, ErrDimension) {
		t.Errorf("wrong dimension: %v", err)
	}
	g, err := n.ParameterGradient([]float64{1, 2}, func(_ int, _, dz []float64) float64 { dz[0] = math.NaN(); return 0 }, make([]float64, 2, 100))
	if !errors.Is(err, ErrNonFinite) || len(g) != n.Params() {
		t.Errorf("non-finite gradient: %v, %d values", err, len(g))
	}
}
