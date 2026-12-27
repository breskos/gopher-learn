package nn_test

import (
	"context"
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-learn/nn"
)

func Example() {
	net, err := nn.New(nn.Config{
		Inputs:           2,
		Hidden:           []int{8},
		Labels:           []string{"same", "different"},
		HiddenActivation: nn.Tanh,
		OutputActivation: nn.Softmax,
		Rand:             rand.New(rand.NewPCG(1, 2)),
	})
	if err != nil {
		panic(err)
	}

	xs := [][]float64{{0, 0}, {0, 1}, {1, 0}, {1, 1}}
	ys := [][]float64{{1, 0}, {0, 1}, {0, 1}, {1, 0}}
	for range 5000 {
		if _, err := net.TrainBatch(xs, ys, 0.5); err != nil {
			panic(err)
		}
	}

	for _, x := range xs {
		label, _ := net.Classify(x)
		fmt.Println(x, label)
	}
	// Output:
	// [0 0] same
	// [0 1] different
	// [1 0] different
	// [1 1] same
}

// A policy gradient: a softmax policy learns which of three arms pays most,
// from rewards only. The gradient of −advantage·log π(arm) with respect to
// the logits is −advantage·(onehot(arm) − π).
func ExampleNetwork_TrainBatchGradient() {
	policy, err := nn.New(nn.Config{
		Inputs: 1, Hidden: []int{4}, Outputs: 3,
		HiddenActivation: nn.Tanh, OutputActivation: nn.Softmax,
		Rand: rand.New(rand.NewPCG(1, 2)),
	})
	if err != nil {
		panic(err)
	}
	pays := []float64{0.2, 0.8, 0.4} // chance of a reward per arm
	rng := rand.New(rand.NewPCG(3, 4))
	step := nn.Step{Optimizer: nn.DefaultAdam(), LearningRate: 0.05}
	xs := [][]float64{{1}, {1}, {1}, {1}, {1}, {1}, {1}, {1}}
	arms, rewards := make([]int, len(xs)), make([]float64, len(xs))
	for range 200 {
		probs, _ := policy.Predict(xs[0])
		var mean float64
		for k := range xs {
			arms[k] = pick(rng, probs)
			rewards[k] = 0
			if rng.Float64() < pays[arms[k]] {
				rewards[k] = 1
			}
			mean += rewards[k] / float64(len(xs))
		}
		_, err := policy.TrainBatchGradient(xs, func(k int, y, dz []float64) float64 {
			adv := rewards[k] - mean
			for o := range dz {
				dz[o] = adv * y[o]
			}
			dz[arms[k]] -= adv
			return -adv * math.Log(y[arms[k]])
		}, step)
		if err != nil {
			panic(err)
		}
	}
	probs, _ := policy.Predict(xs[0])
	fmt.Println("best arm:", nn.ArgMax(probs), "chosen with more than 0.9:", probs[1] > 0.9)
	// Output:
	// best arm: 1 chosen with more than 0.9: true
}

func pick(rng *rand.Rand, probs []float64) int {
	u := rng.Float64()
	for i, p := range probs {
		if u < p {
			return i
		}
		u -= p
	}
	return len(probs) - 1
}

// A network with two outputs learns the bounds of an 80 % interval: the
// quantiles 0.1 and 0.9 of a target whose noise grows with x.
func ExampleQuantile() {
	rng := rand.New(rand.NewPCG(5, 6))
	var train nn.Data
	for range 2000 {
		x := rng.Float64()
		y := x + (0.1+0.5*x)*rng.NormFloat64()
		train.X, train.Y = append(train.X, []float64{x}), append(train.Y, []float64{y, y}) // the target once per output
	}
	net, err := nn.New(nn.Config{Inputs: 1, Hidden: []int{16}, Outputs: 2, HiddenActivation: nn.Tanh, OutputActivation: nn.Linear, Rand: rand.New(rand.NewPCG(7, 8))})
	if err != nil {
		panic(err)
	}
	cfg := nn.FitConfig{Epochs: 100, Rand: rand.New(rand.NewPCG(9, 10)), Loss: nn.Quantile{Levels: []float64{0.1, 0.9}}}
	if _, err := nn.Fit(context.Background(), net, train, nn.Data{}, cfg); err != nil {
		panic(err)
	}
	narrow, _ := net.Predict([]float64{0.1})
	wide, _ := net.Predict([]float64{0.9})
	fmt.Println("low below high:", narrow[0] < narrow[1] && wide[0] < wide[1])
	fmt.Println("wider where the noise is larger:", wide[1]-wide[0] > 2*(narrow[1]-narrow[0]))
	// Output:
	// low below high: true
	// wider where the noise is larger: true
}

// ExampleDiagnose checks a network before training: the second feature is
// in the thousands, so it saturates the neurons, and the third never
// changes.
func ExampleDiagnose() {
	n, _ := nn.New(nn.Config{Inputs: 3, Hidden: []int{4}, Outputs: 1, Rand: rand.New(rand.NewPCG(1, 1))})
	var d nn.Data
	for i := range 100 {
		d.X = append(d.X, []float64{float64(i%10) / 10, float64(1000 * i), 1})
		d.Y = append(d.Y, []float64{0})
	}
	for _, f := range nn.Diagnose(n, nil, d, "speed", "price", "shop") {
		fmt.Println(f.Check+":", f.Problem)
	}
	// Output:
	// unscaled: 1 feature is far from mean 0 and standard deviation 1: price (mean 4.95e+04, std 2.9e+04)
	// constant: 1 feature never changes: shop
	// saturated: 4 of 4 sigmoid neurons of layer 1 are saturated on almost every sample
}

// TrainBatchGradients sees the outputs of the whole batch, so the target
// of one row can be the output of another. Here a network learns the
// discounted value of the states of a chain that pays 1 at its end (temporal
// difference learning): the batch holds the states and, behind them, the
// states that follow them, and the target of state k is the reward plus
// 0.9 times the value of its successor, which gets no gradient of its own.
func ExampleNetwork_TrainBatchGradients() {
	const states = 5
	onehot := func(s int) []float64 {
		x := make([]float64, states)
		x[s] = 1
		return x
	}
	values, err := nn.New(nn.Config{
		Inputs: states, Hidden: []int{16}, Outputs: 1,
		HiddenActivation: nn.Tanh, OutputActivation: nn.Linear,
		Rand: rand.New(rand.NewPCG(1, 2)),
	})
	if err != nil {
		panic(err)
	}
	var xs [][]float64
	for s := range states { // the states, then their successors
		xs = append(xs, onehot(s))
	}
	for s := range states {
		xs = append(xs, onehot(min(s+1, states-1)))
	}
	step := nn.Step{Optimizer: nn.DefaultAdam(), LearningRate: 0.01}
	for range 3000 {
		_, err := values.TrainBatchGradients(xs, func(ys, dzs [][]float64) float64 {
			var loss float64
			for s := range states {
				target := 0.9 * ys[states+s][0] // the successor's value
				if s == states-1 {
					target = 1 // the end pays 1 and stops
				}
				d := ys[s][0] - target
				dzs[s][0] = d // the successor rows keep a zero gradient
				loss += 0.5 * d * d
			}
			return loss
		}, step)
		if err != nil {
			panic(err)
		}
	}
	for s := range states {
		v, _ := values.Predict(onehot(s))
		fmt.Printf("%.2f ", v[0])
	}
	fmt.Println()
	// Output:
	// 0.66 0.73 0.81 0.90 1.00
}

// Batch normalization of the inputs of every layer with batch
// renormalization, as the critic of CrossQ uses it. The inputs here are on
// very different scales, which batch normalization takes care of.
// Training needs batches of at least two samples; predictions normalize
// with the running statistics and do not depend on other samples.
func ExampleBatchNorm() {
	n, err := nn.New(nn.Config{
		Inputs: 2, Hidden: []int{16}, Outputs: 1,
		HiddenActivation: nn.ReLU, OutputActivation: nn.Linear,
		BatchNorm: &nn.BatchNorm{Inputs: true, RMax: 3, DMax: 5, Warmup: 100},
		Rand:      rand.New(rand.NewPCG(1, 2)),
	})
	if err != nil {
		panic(err)
	}
	rng := rand.New(rand.NewPCG(3, 4))
	xs, ys := make([][]float64, 32), make([][]float64, 32)
	step := nn.Step{Optimizer: nn.DefaultAdam(), LearningRate: 0.01, Rand: rng}
	for range 1500 {
		for k := range xs {
			a, b := rng.Float64(), 1000*rng.Float64() // b is a thousand times larger
			xs[k], ys[k] = []float64{a, b}, []float64{a + b/1000}
		}
		if _, err := n.TrainBatchWith(xs, ys, step); err != nil {
			panic(err)
		}
	}
	y, _ := n.Predict([]float64{0.25, 500})
	fmt.Println("0.25 + 500/1000 = 0.75 within 0.05:", math.Abs(y[0]-0.75) < 0.05)
	_, err = n.TrainBatch(xs[:1], ys[:1], 0.01)
	fmt.Println(err)
	// Output:
	// 0.25 + 500/1000 = 0.75 within 0.05: true
	// nn: batch normalization needs at least two samples per batch
}

// ParameterGradient returns the gradient of one sample with respect to
// every parameter. Here its norm per sample: a sample the network already
// fits has a small gradient, an outlier a large one.
func ExampleNetwork_ParameterGradient() {
	n, err := nn.New(nn.Config{
		Inputs: 1, Hidden: []int{8}, Outputs: 1,
		HiddenActivation: nn.Tanh, OutputActivation: nn.Linear,
		Rand: rand.New(rand.NewPCG(1, 2)),
	})
	if err != nil {
		panic(err)
	}
	var xs, ys [][]float64
	for i := range 20 {
		x := float64(i)/10 - 1
		xs, ys = append(xs, []float64{x}), append(ys, []float64{2 * x})
	}
	for range 500 {
		if _, err := n.TrainBatchWith(xs, ys, nn.Step{Optimizer: nn.DefaultAdam(), LearningRate: 0.01}); err != nil {
			panic(err)
		}
	}
	norm := func(x, y float64) float64 {
		g, err := n.ParameterGradient([]float64{x}, func(_ int, out, dz []float64) float64 {
			dz[0] = out[0] - y // squared error, linear output
			return 0.5 * dz[0] * dz[0]
		}, nil)
		if err != nil {
			panic(err)
		}
		var s float64
		for _, v := range g {
			s += v * v
		}
		return math.Sqrt(s)
	}
	fmt.Println("parameters:", n.Params())
	fmt.Println("fitted sample smaller than the outlier:", norm(0.5, 1) < 0.1*norm(0.5, 3))
	// Output:
	// parameters: 25
	// fitted sample smaller than the outlier: true
}
