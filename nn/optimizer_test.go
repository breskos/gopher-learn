package nn

import (
	"errors"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
)

// TestOptimizerResume trains a network with layer normalization 20 steps
// and checks that saving the network and the optimizer after 10 steps and
// going on with the restored copies gives the same network bit for bit.
func TestOptimizerResume(t *testing.T) {
	for name, opt := range map[string]func() Optimizer{
		"sgd":      SGD,
		"momentum": func() Optimizer { return Momentum(0.9) },
		"adam":     DefaultAdam,
	} {
		for _, bn := range []*BatchNorm{nil, {Inputs: true}} {
			name := name
			if bn != nil {
				name += "/batchnorm"
			}
			t.Run(name, func(t *testing.T) {
				net, err := New(Config{Inputs: 3, Hidden: []int{8, 4}, Outputs: 2, OutputActivation: Linear, LayerNorm: bn == nil, BatchNorm: bn, Rand: rand.New(rand.NewPCG(1, 1))})
				if err != nil {
					t.Fatal(err)
				}
				rng := rand.New(rand.NewPCG(2, 2))
				batches := make([][2][][]float64, 20)
				for i := range batches {
					for range 16 {
						x := []float64{rng.NormFloat64(), rng.NormFloat64(), rng.NormFloat64()}
						batches[i][0] = append(batches[i][0], x)
						batches[i][1] = append(batches[i][1], []float64{x[0] * x[1], x[2] - x[0]})
					}
				}
				train := func(n *Network, o Optimizer, from, to int) {
					for _, b := range batches[from:to] {
						if _, err := n.TrainBatchWith(b[0], b[1], Step{Optimizer: o, LearningRate: 0.01}); err != nil {
							t.Fatal(err)
						}
					}
				}
				whole, o := net.Clone(), opt()
				train(whole, o, 0, 20)

				first, o := net.Clone(), opt()
				train(first, o, 0, 10)
				data, err := MarshalOptimizer(o)
				if err != nil {
					t.Fatal(err)
				}
				restored, err := UnmarshalOptimizer(data)
				if err != nil {
					t.Fatal(err)
				}
				again, err := MarshalOptimizer(restored)
				if err != nil || string(again) != string(data) {
					t.Fatalf("the state changes when restored: %v", err)
				}
				resumed := first.Clone()
				train(resumed, restored, 10, 20)
				for i := range whole.Layers {
					a, b := whole.Layers[i], resumed.Layers[i]
					if !slices.Equal(a.Weights, b.Weights) || !slices.Equal(a.Biases, b.Biases) || !slices.Equal(a.Gain, b.Gain) || !slices.Equal(a.Shift, b.Shift) {
						t.Fatalf("layer %d differs after resuming", i)
					}
				}
				sameBatchNorm(t, whole, resumed)
				// a new optimizer instead of the restored one trains another network
				if !strings.HasPrefix(name, "sgd") {
					fresh := first.Clone()
					train(fresh, opt(), 10, 20)
					if slices.Equal(fresh.Layers[0].Weights, whole.Layers[0].Weights) {
						t.Error("a new optimizer gives the same network: the test checks nothing")
					}
					if bn != nil && slices.Equal(fresh.Layers[0].Batch.Gain, whole.Layers[0].Batch.Gain) {
						t.Error("the gains of batch norm have no state in the optimizer")
					}
				}
			})
		}
	}
}

type ownOptimizer struct{}

func (ownOptimizer) Step(int, []float64, []float64, float64) {}

func TestOptimizerStateErrors(t *testing.T) {
	if _, err := MarshalOptimizer(ownOptimizer{}); !errors.Is(err, errors.ErrUnsupported) {
		t.Errorf("own optimizer: %v", err)
	}
	for name, data := range map[string]string{
		"not JSON":        `{`,
		"unknown kind":    `{"kind":"rmsprop"}`,
		"momentum beta":   `{"kind":"momentum","beta":1}`,
		"adam beta":       `{"kind":"adam","beta1":1.5,"beta2":0.999,"eps":1e-8}`,
		"adam eps":        `{"kind":"adam","beta1":0.9,"beta2":0.999}`,
		"adam missing v":  `{"kind":"adam","beta1":0.9,"beta2":0.999,"eps":1e-8,"m":{"0":[1]},"t":{"0":1}}`,
		"adam other keys": `{"kind":"adam","beta1":0.9,"beta2":0.999,"eps":1e-8,"m":{"0":[1]},"v":{"1":[1]},"t":{"0":1}}`,
		"adam lengths":    `{"kind":"adam","beta1":0.9,"beta2":0.999,"eps":1e-8,"m":{"0":[1]},"v":{"0":[1,2]},"t":{"0":1}}`,
		"adam step 0":     `{"kind":"adam","beta1":0.9,"beta2":0.999,"eps":1e-8,"m":{"0":[1]},"v":{"0":[1]},"t":{"0":0}}`,
		"adam negative v": `{"kind":"adam","beta1":0.9,"beta2":0.999,"eps":1e-8,"m":{"0":[1]},"v":{"0":[-1]},"t":{"0":1}}`,
	} {
		if _, err := UnmarshalOptimizer([]byte(data)); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	// a new optimizer, saved before its first step, restores and trains
	for _, o := range []Optimizer{Momentum(0.5), DefaultAdam(), SGD()} {
		data, err := MarshalOptimizer(o)
		if err != nil {
			t.Fatal(err)
		}
		r, err := UnmarshalOptimizer(data)
		if err != nil {
			t.Fatalf("%s: %v", data, err)
		}
		p := []float64{1}
		r.Step(0, p, []float64{1}, 0.1)
		if p[0] >= 1 {
			t.Errorf("%s: no step after restoring", data)
		}
	}
}

// TestOptimizerResumeAvoidsJump trains a network with Adam until its loss is
// small, then goes on 20 steps with the restored optimizer or with a new
// one: the new Adam takes steps of about the learning rate in every
// parameter, whatever the gradient, and throws the trained network back.
func TestOptimizerResumeAvoidsJump(t *testing.T) {
	sample := func(rng *rand.Rand) ([][]float64, [][]float64) {
		var xs, ys [][]float64
		for range 32 {
			x := []float64{rng.Float64()*4 - 2, rng.Float64()*4 - 2}
			xs, ys = append(xs, x), append(ys, []float64{math.Sin(x[0]) * math.Cos(x[1])})
		}
		return xs, ys
	}
	testRng := rand.New(rand.NewPCG(9, 9))
	var tx, ty [][]float64
	for range 30 {
		xs, ys := sample(testRng)
		tx, ty = append(tx, xs...), append(ty, ys...)
	}
	loss := func(n *Network) float64 {
		var s float64
		for i, x := range tx {
			p, _ := n.Predict(x)
			s += (p[0] - ty[i][0]) * (p[0] - ty[i][0])
		}
		return s / float64(len(tx))
	}
	net, err := New(Config{Inputs: 2, Hidden: []int{32, 16}, Outputs: 1, OutputActivation: Linear, HiddenActivation: Tanh, Rand: rand.New(rand.NewPCG(1, 1))})
	if err != nil {
		t.Fatal(err)
	}
	step := Step{Optimizer: DefaultAdam(), LearningRate: 0.003}
	rng := rand.New(rand.NewPCG(2, 2))
	for range 3000 {
		xs, ys := sample(rng)
		if _, err := net.TrainBatchWith(xs, ys, step); err != nil {
			t.Fatal(err)
		}
	}
	data, err := MarshalOptimizer(step.Optimizer)
	if err != nil {
		t.Fatal(err)
	}
	worst := func(o Optimizer) float64 {
		n, r := net.Clone(), rand.New(rand.NewPCG(3, 3))
		w := 0.0
		for range 20 {
			xs, ys := sample(r)
			if _, err := n.TrainBatchWith(xs, ys, Step{Optimizer: o, LearningRate: 0.003}); err != nil {
				t.Fatal(err)
			}
			w = max(w, loss(n))
		}
		return w
	}
	restored, err := UnmarshalOptimizer(data)
	if err != nil {
		t.Fatal(err)
	}
	before, resumed, fresh := loss(net), worst(restored), worst(DefaultAdam())
	t.Logf("loss before %.5f, worst of the next 20 steps: resumed %.5f, new Adam %.5f", before, resumed, fresh)
	if resumed > 3*before || fresh < 5*resumed {
		t.Errorf("resumed %.5f, new Adam %.5f, before %.5f", resumed, fresh, before)
	}
}
