package nn

import (
	"context"
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
)

// shapes are typical network sizes: a tiny sensor model, the sonar data set
// and an MNIST-sized image classifier.
var shapes = []struct {
	name   string
	inputs int
	hidden []int
	out    int
}{
	{"tiny-4x8x2", 4, []int{8}, 2},
	{"sonar-60x100x2", 60, []int{100}, 2},
	{"mnist-784x128x64x10", 784, []int{128, 64}, 10},
}

func benchNet(b *testing.B, inputs int, hidden []int, out int, act Activation) *Network {
	b.Helper()
	n, err := New(Config{Inputs: inputs, Hidden: hidden, Outputs: out, HiddenActivation: act, OutputActivation: Softmax, Rand: rand.New(rand.NewPCG(1, 1))})
	if err != nil {
		b.Fatal(err)
	}
	return n
}

func benchData(inputs, out, n int) Data {
	rng := rand.New(rand.NewPCG(2, 2))
	d := Data{X: make([][]float64, n), Y: make([][]float64, n)}
	for i := range n {
		x := make([]float64, inputs)
		for j := range x {
			x[j] = rng.NormFloat64()
		}
		y := make([]float64, out)
		y[rng.IntN(out)] = 1
		d.X[i], d.Y[i] = x, y
	}
	return d
}

func BenchmarkPredict(b *testing.B) {
	for _, s := range shapes {
		b.Run(s.name, func(b *testing.B) {
			n := benchNet(b, s.inputs, s.hidden, s.out, Tanh)
			x := benchData(s.inputs, s.out, 1).X[0]
			b.ReportAllocs()
			for b.Loop() {
				_, _ = n.Predict(x)
			}
		})
	}
}

func BenchmarkTrainBatch32(b *testing.B) {
	for _, s := range shapes {
		b.Run(s.name, func(b *testing.B) {
			n := benchNet(b, s.inputs, s.hidden, s.out, Tanh)
			d := benchData(s.inputs, s.out, 32)
			step := Step{Optimizer: DefaultAdam(), LearningRate: 0.001}
			b.ReportAllocs()
			for b.Loop() {
				_, _ = n.TrainBatchWith(d.X, d.Y, step)
			}
		})
	}
}

// BenchmarkTrainBatchGradient32 is BenchmarkTrainBatch32 with the gradient
// of the same loss given by the caller.
func BenchmarkTrainBatchGradient32(b *testing.B) {
	for _, s := range shapes {
		b.Run(s.name, func(b *testing.B) {
			n := benchNet(b, s.inputs, s.hidden, s.out, Tanh)
			d := benchData(s.inputs, s.out, 32)
			step := Step{Optimizer: DefaultAdam(), LearningRate: 0.001}
			grad := func(k int, y, dz []float64) float64 {
				var l float64
				for o, v := range y {
					dz[o] = v - d.Y[k][o]
					if d.Y[k][o] > 0 {
						l -= math.Log(max(v, 1e-15))
					}
				}
				return l
			}
			b.ReportAllocs()
			for b.Loop() {
				_, _ = n.TrainBatchGradient(d.X, grad, step)
			}
		})
	}
}

// BenchmarkInputGradients32 measures the gradient of a batch of 32 inputs.
func BenchmarkInputGradients32(b *testing.B) {
	for _, s := range shapes {
		b.Run(s.name, func(b *testing.B) {
			n := benchNet(b, s.inputs, s.hidden, s.out, Tanh)
			d := benchData(s.inputs, s.out, 32)
			grad := func(_ int, _, dz []float64) float64 { dz[0] = 1; return 0 }
			b.ReportAllocs()
			for b.Loop() {
				_, _, _ = n.InputGradients(d.X, grad)
			}
		})
	}
}

func BenchmarkFitEpoch(b *testing.B) {
	for _, s := range shapes {
		b.Run(s.name, func(b *testing.B) {
			n := benchNet(b, s.inputs, s.hidden, s.out, ReLU)
			d := benchData(s.inputs, s.out, 1024)
			cfg := FitConfig{Epochs: 1, BatchSize: 32, LearningRate: 0.001, Rand: rand.New(rand.NewPCG(3, 3))}
			b.ReportAllocs()
			for b.Loop() {
				_, _ = Fit(context.Background(), n, d, Data{}, cfg)
			}
		})
	}
}

// BenchmarkFitEpochSequential is FitEpoch on one goroutine, the setting
// for single-core embedded systems.
func BenchmarkFitEpochSequential(b *testing.B) {
	for _, s := range shapes {
		b.Run(s.name, func(b *testing.B) {
			n := benchNet(b, s.inputs, s.hidden, s.out, ReLU)
			d := benchData(s.inputs, s.out, 1024)
			cfg := FitConfig{Epochs: 1, BatchSize: 32, LearningRate: 0.001, Workers: 1, Rand: rand.New(rand.NewPCG(3, 3))}
			b.ReportAllocs()
			for b.Loop() {
				_, _ = Fit(context.Background(), n, d, Data{}, cfg)
			}
		})
	}
}

func BenchmarkActivation(b *testing.B) {
	z := benchData(256, 1, 1).X[0]
	out := make([]float64, len(z))
	for _, a := range []Activation{Sigmoid, Tanh, ReLU, Softmax} {
		b.Run(fmt.Sprint(a), func(b *testing.B) {
			for b.Loop() {
				a.apply(z, out)
			}
		})
	}
}

func BenchmarkPredictor(b *testing.B) {
	for _, s := range shapes {
		b.Run(s.name, func(b *testing.B) {
			p := benchNet(b, s.inputs, s.hidden, s.out, Tanh).NewPredictor()
			x := benchData(s.inputs, s.out, 1).X[0]
			b.ReportAllocs()
			for b.Loop() {
				_, _ = p.Predict(x)
			}
		})
	}
}

func BenchmarkPredictor32(b *testing.B) {
	for _, s := range shapes {
		b.Run(s.name, func(b *testing.B) {
			p := benchNet(b, s.inputs, s.hidden, s.out, Tanh).Float32().NewPredictor()
			x := make([]float32, s.inputs)
			for i, v := range benchData(s.inputs, s.out, 1).X[0] {
				x[i] = float32(v)
			}
			b.ReportAllocs()
			for b.Loop() {
				_, _ = p.Predict(x)
			}
		})
	}
}

// workerShapes are networks of reinforcement learning, where large layers
// run on several goroutines on every update.
var workerShapes = []struct {
	name   string
	inputs int
	hidden []int
	out    int
	batch  int
}{
	{"dqn-8x64x64x4-b32", 8, []int{64, 64}, 4, 32},
	{"critic-23x256x256x1-b256", 23, []int{256, 256}, 1, 256},
	{"wide-64x1024x1024x1-b256", 64, []int{1024, 1024}, 1, 256},
}

// BenchmarkTrainWorkers trains with one goroutine and with GOMAXPROCS.
func BenchmarkTrainWorkers(b *testing.B) {
	for _, s := range workerShapes {
		for _, workers := range []int{1, 0} {
			b.Run(fmt.Sprintf("%s/workers=%d", s.name, workers), func(b *testing.B) {
				n := benchNet(b, s.inputs, s.hidden, s.out, ReLU)
				d := benchData(s.inputs, s.out, s.batch)
				step := Step{Optimizer: DefaultAdam(), LearningRate: 0.001, Workers: workers}
				b.ReportAllocs()
				for b.Loop() {
					_, _ = n.TrainBatchWith(d.X, d.Y, step)
				}
			})
		}
	}
}
