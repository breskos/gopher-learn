package nn

import (
	"errors"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
)

// bnNet builds a network with batch normalization for the tests.
func bnNet(t testing.TB, inputs int, hidden []int, outputs int, hiddenAct, outAct Activation, bn BatchNorm, dropout float64) *Network {
	t.Helper()
	n, err := New(Config{
		Inputs: inputs, Hidden: hidden, Outputs: outputs,
		HiddenActivation: hiddenAct, OutputActivation: outAct,
		BatchNorm: &bn, Dropout: dropout, Rand: rand.New(rand.NewPCG(3, 4)),
	})
	if err != nil {
		t.Fatal(err)
	}
	// move gains, shifts and running statistics away from their start, so
	// the tests see every term
	rng := rand.New(rand.NewPCG(5, 6))
	for _, l := range n.Layers {
		if b := l.Batch; b != nil {
			for j := range b.Gain {
				b.Gain[j] = 0.5 + rng.Float64()
				b.Shift[j] = rng.NormFloat64() * 0.3
				b.Mean[j] = rng.NormFloat64() * 0.2
				b.Var[j] = 0.5 + rng.Float64()
			}
		}
	}
	return n
}

// batchObjective is the mean objective of the network on xs in training
// mode: normalized with the statistics of the batch, without dropout.
func batchObjective(n *Network, xs [][]float64) float64 {
	s := n.trainState(len(xs))
	in := n.InputSize()
	for k, x := range xs {
		copy(s.acts[0][k*in:], x)
	}
	n.forwardBatch(s, len(xs), 1, nil, true)
	out := n.OutputSize()
	var l float64
	for k := range xs {
		l += objective(s.acts[len(n.Layers)][k*out:(k+1)*out], nil)
	}
	return l / float64(len(xs))
}

var bnConfigs = []struct {
	name string
	bn   BatchNorm
}{
	{"hidden", BatchNorm{}},
	{"inputs", BatchNorm{Inputs: true}},
	{"renorm", BatchNorm{RMax: 1.5, DMax: 0.2}},
	{"renorm-inputs", BatchNorm{Inputs: true, RMax: 1.2, DMax: 0.1}},
}

// TestBatchNormGradientFiniteDifferences checks the gradient of every
// parameter in training mode, where the samples are coupled through the
// statistics of the batch, against finite differences. Renormalization
// keeps r and d fixed in the gradient, so its finite differences hold the
// running statistics far enough that r and d are clipped, which makes them
// constant.
func TestBatchNormGradientFiniteDifferences(t *testing.T) {
	for _, c := range bnConfigs {
		for _, act := range []Activation{Tanh, ReLU} {
			t.Run(c.name+"/"+act.String(), func(t *testing.T) {
				n := bnNet(t, 4, []int{6, 5}, 3, act, Sigmoid, c.bn, 0)
				if c.bn.RMax > 0 {
					for _, l := range n.Layers {
						if b := l.Batch; b != nil {
							for j := range b.Var {
								b.Var[j], b.Mean[j] = 40, 30 // r and d at their bounds
							}
						}
					}
				}
				xs, _ := gradData(rand.New(rand.NewPCG(9, 10)), 7, 4, 3, false)
				stepped := n.Clone()
				if _, err := stepped.TrainBatchGradient(xs, objectiveGradient(Sigmoid), Step{Optimizer: SGD(), LearningRate: 1}); err != nil {
					t.Fatal(err)
				}
				const h = 1e-6
				for i, l := range n.Layers {
					params := []struct {
						name          string
						params, moved []float64
					}{
						{"weight", l.Weights, stepped.Layers[i].Weights},
						{"bias", l.Biases, stepped.Layers[i].Biases},
					}
					if l.Batch != nil {
						params = append(params, struct {
							name          string
							params, moved []float64
						}{"gain", l.Batch.Gain, stepped.Layers[i].Batch.Gain}, struct {
							name          string
							params, moved []float64
						}{"shift", l.Batch.Shift, stepped.Layers[i].Batch.Shift})
					}
					for _, p := range params {
						for j := range p.params {
							orig := p.params[j]
							p.params[j] = orig + h
							up := batchObjective(n, xs)
							p.params[j] = orig - h
							down := batchObjective(n, xs)
							p.params[j] = orig
							numeric := (up - down) / (2 * h)
							analytic := orig - p.moved[j]
							if math.Abs(numeric-analytic) > 1e-5*max(1, math.Abs(numeric)) {
								t.Fatalf("layer %d %s %d: analytic %v, numeric %v", i, p.name, j, analytic, numeric)
							}
						}
					}
				}
			})
		}
	}
}

// TestBatchNormInputGradients checks both modes of BatchInputGradients and
// InputGradients against finite differences.
func TestBatchNormInputGradients(t *testing.T) {
	for _, c := range bnConfigs[:2] {
		t.Run(c.name, func(t *testing.T) {
			n := bnNet(t, 4, []int{6}, 2, Tanh, Linear, c.bn, 0.2)
			xs, _ := gradData(rand.New(rand.NewPCG(1, 10)), 6, 4, 2, false)
			before := n.Clone()
			g := objectiveGradient(Linear)
			running, _, err := n.BatchInputGradients(xs, rowsGradient(g), RunningStatistics)
			if err != nil {
				t.Fatal(err)
			}
			plain, _, _ := n.InputGradients(xs, g)
			batch, _, err := n.BatchInputGradients(xs, rowsGradient(g), BatchStatistics)
			if err != nil {
				t.Fatal(err)
			}
			sameWeights(t, before, n, "input gradients")
			sameBatchNorm(t, before, n)
			const h = 1e-6
			for k := range xs {
				for j := range xs[k] {
					orig := xs[k][j]
					xs[k][j] = orig + h
					upR, upB := meanObjective(n, xs), batchObjective(n, xs)
					xs[k][j] = orig - h
					downR, downB := meanObjective(n, xs), batchObjective(n, xs)
					xs[k][j] = orig
					// the gradients are of the summed objective, the means of the mean
					numR, numB := (upR-downR)/(2*h)*float64(len(xs)), (upB-downB)/(2*h)*float64(len(xs))
					if math.Abs(running[k][j]-numR) > 1e-5 || plain[k][j] != running[k][j] {
						t.Fatalf("running %d,%d: %v and %v, numeric %v", k, j, running[k][j], plain[k][j], numR)
					}
					if math.Abs(batch[k][j]-numB) > 1e-5 {
						t.Fatalf("batch %d,%d: %v, numeric %v", k, j, batch[k][j], numB)
					}
				}
			}
		})
	}
}

func sameBatchNorm(t *testing.T, a, b *Network) {
	t.Helper()
	for i := range a.Layers {
		x, y := a.Layers[i].Batch, b.Layers[i].Batch
		if (x == nil) != (y == nil) {
			t.Fatalf("layer %d: batch norm %v and %v", i, x, y)
		}
		if x == nil {
			continue
		}
		if !slices.Equal(x.Gain, y.Gain) || !slices.Equal(x.Shift, y.Shift) || !slices.Equal(x.Mean, y.Mean) || !slices.Equal(x.Var, y.Var) || x.Steps != y.Steps || x.BatchNorm != y.BatchNorm {
			t.Fatalf("layer %d: batch norm differs", i)
		}
	}
}

// TestBatchNormPrediction checks that predictions normalize with the
// running statistics, agree on every path and change nothing.
func TestBatchNormPrediction(t *testing.T) {
	for _, c := range bnConfigs {
		for _, hidden := range [][]int{{3}, {40, 30}} {
			n := bnNet(t, 5, hidden, 2, ReLU, Softmax, c.bn, 0)
			before := n.Clone()
			x := []float64{0.5, -1, 2, 0.1, -0.3}
			// by hand: normalize, then the layer
			in := slices.Clone(x)
			for _, l := range n.Layers {
				if l.Batch != nil && l.Batch.Inputs {
					for j := range in {
						in[j] = l.Batch.Gain[j]*(in[j]-l.Batch.Mean[j])/math.Sqrt(l.Batch.Var[j]+l.Batch.Eps) + l.Batch.Shift[j]
					}
				}
				out := make([]float64, l.Outputs)
				for o := range out {
					z := l.Biases[o]
					for j, v := range in {
						z += l.Weights[o*l.Inputs+j] * v
					}
					if l.Batch != nil && !l.Batch.Inputs {
						z = l.Batch.Gain[o]*(z-l.Batch.Mean[o])/math.Sqrt(l.Batch.Var[o]+l.Batch.Eps) + l.Batch.Shift[o]
					}
					out[o] = z
				}
				l.Activation.apply(out, out)
				in = out
			}
			got, err := n.Predict(x)
			if err != nil {
				t.Fatal(err)
			}
			for o := range got {
				if math.Abs(got[o]-in[o]) > 1e-12 {
					t.Fatalf("%s %v: Predict %v, by hand %v", c.name, hidden, got, in)
				}
			}
			p := n.NewPredictor()
			if y, _ := p.Predict(x); !slices.Equal(y, got) {
				t.Fatalf("Predictor %v, Predict %v", y, got)
			}
			ys, _, _ := n.InputGradients([][]float64{x}, func(_ int, y, dz []float64) float64 {
				if !slices.Equal(y, got) {
					t.Fatalf("InputGradients sees %v, Predict %v", y, got)
				}
				return 0
			})
			_ = ys
			if l, _ := n.Loss([][]float64{x, x}, [][]float64{{1, 0}, {0, 1}}); math.IsNaN(l) {
				t.Fatal("loss")
			}
			_, _ = n.Classify(x)
			sameBatchNorm(t, before, n)
			if a := testing.AllocsPerRun(10, func() { _, _ = p.Predict(x) }); a != 0 && !raceEnabled {
				t.Errorf("Predictor allocates %v", a)
			}
		}
	}
}

// TestBatchNormRunningStatistics checks the update of the running
// statistics: towards the biased moments of the batch, by the momentum,
// once per applied update.
func TestBatchNormRunningStatistics(t *testing.T) {
	n := bnNet(t, 3, []int{4}, 1, Tanh, Linear, BatchNorm{Inputs: true, Momentum: 0.9}, 0)
	xs, ys := gradData(rand.New(rand.NewPCG(2, 2)), 8, 3, 1, false)
	b := n.Layers[0].Batch
	mean, vari := slices.Clone(b.Mean), slices.Clone(b.Var)
	if _, err := n.TrainBatch(xs, ys, 0.01); err != nil {
		t.Fatal(err)
	}
	for j := range 3 {
		var m, v float64
		for _, x := range xs {
			m += x[j] / 8
		}
		for _, x := range xs {
			v += (x[j] - m) * (x[j] - m) / 8
		}
		if wm, wv := 0.9*mean[j]+0.1*m, 0.9*vari[j]+0.1*v; math.Abs(b.Mean[j]-wm) > 1e-12 || math.Abs(b.Var[j]-wv) > 1e-12 {
			t.Fatalf("unit %d: mean %v var %v, want %v %v", j, b.Mean[j], b.Var[j], wm, wv)
		}
	}
	if b.Steps != 1 || n.Layers[1].Batch.Steps != 1 {
		t.Fatalf("steps %d", b.Steps)
	}
	// a failed update changes nothing
	before := n.Clone()
	bad := slices.Clone(xs)
	bad[0] = []float64{math.Inf(1), 0, 0}
	if _, err := n.TrainBatch(bad, ys, 0.01); !errors.Is(err, ErrNonFinite) {
		t.Fatalf("err %v", err)
	}
	sameBatchNorm(t, before, n)
}

// TestBatchRenormLimits checks that renormalization with RMax 1 and DMax 0
// computes the same bits as plain batch normalization, that the warm-up is
// plain too, and that renormalization changes training after it.
func TestBatchRenormLimits(t *testing.T) {
	train := func(bn BatchNorm) *Network {
		n := bnNet(t, 6, []int{20, 10}, 2, ReLU, Linear, bn, 0.1)
		xs, ys := gradData(rand.New(rand.NewPCG(4, 4)), 16, 6, 2, false)
		rng := rand.New(rand.NewPCG(1, 1))
		for range 5 {
			if _, err := n.TrainBatchWith(xs, ys, Step{Optimizer: DefaultAdam(), LearningRate: 0.01, Rand: rng}); err != nil {
				t.Fatal(err)
			}
		}
		return n
	}
	for _, inputs := range []bool{false, true} {
		plain := train(BatchNorm{Inputs: inputs})
		limits := train(BatchNorm{Inputs: inputs, RMax: 1, DMax: 0})
		warm := train(BatchNorm{Inputs: inputs, RMax: 3, DMax: 5, Warmup: 5})
		renorm := train(BatchNorm{Inputs: inputs, RMax: 3, DMax: 5})
		for _, other := range []*Network{limits, warm} {
			sameWeights(t, plain, other, "renorm")
			for i := range plain.Layers {
				if p, o := plain.Layers[i].Batch, other.Layers[i].Batch; p != nil && (!slices.Equal(p.Gain, o.Gain) || !slices.Equal(p.Mean, o.Mean)) {
					t.Fatalf("layer %d: batch norm differs", i)
				}
			}
		}
		if slices.Equal(plain.Layers[0].Weights, renorm.Layers[0].Weights) {
			t.Fatal("renormalization changes nothing")
		}
	}
}

// TestBatchNormWorkers checks that training with batch normalization does
// not depend on the number of workers.
func TestBatchNormWorkers(t *testing.T) {
	var ref *Network
	for _, w := range []int{1, 3, 0} {
		n := bnNet(t, 32, []int{256, 128}, 2, ReLU, Linear, BatchNorm{Inputs: true, RMax: 3, DMax: 5}, 0.1)
		xs, ys := gradData(rand.New(rand.NewPCG(4, 4)), 64, 32, 2, false)
		rng := rand.New(rand.NewPCG(1, 1))
		for range 3 {
			if _, err := n.TrainBatchWith(xs, ys, Step{Optimizer: DefaultAdam(), LearningRate: 0.01, Rand: rng, Workers: w}); err != nil {
				t.Fatal(err)
			}
		}
		if ref == nil {
			ref = n
			continue
		}
		sameWeights(t, ref, n, "workers")
		sameBatchNorm(t, ref, n)
	}
}

// TestBatchNormStopGradient checks that rows with a zero gradient change
// the result through the statistics of the batch: the first half of a
// batch trains differently with the second half beside it.
func TestBatchNormStopGradient(t *testing.T) {
	xs, _ := gradData(rand.New(rand.NewPCG(4, 1)), 8, 3, 1, false)
	grad := func(ys, dzs [][]float64) float64 {
		for k := range 4 {
			dzs[k][0] = ys[k][0] - 1
		}
		return 0
	}
	a := bnNet(t, 3, []int{5}, 1, Tanh, Linear, BatchNorm{Inputs: true}, 0)
	b := a.Clone()
	if _, err := a.TrainBatchGradients(xs, grad, Step{Optimizer: SGD(), LearningRate: 0.1}); err != nil {
		t.Fatal(err)
	}
	if _, err := b.TrainBatchGradients(xs[:4], grad, Step{Optimizer: SGD(), LearningRate: 0.1}); err != nil {
		t.Fatal(err)
	}
	if slices.Equal(a.Layers[0].Weights, b.Layers[0].Weights) {
		t.Fatal("the rows without gradient have no effect")
	}
}

func TestBatchNormErrors(t *testing.T) {
	if _, err := New(Config{Inputs: 2, Hidden: []int{3}, Outputs: 1, LayerNorm: true, BatchNorm: &BatchNorm{}}); err == nil {
		t.Error("layer and batch norm accepted")
	}
	for _, bn := range []BatchNorm{{Momentum: 1}, {Momentum: -0.1}, {Eps: -1}, {RMax: 0.5}, {DMax: 1}, {RMax: 2, DMax: -1}, {RMax: 2, Warmup: -1}, {Eps: math.NaN()}} {
		if _, err := New(Config{Inputs: 2, Hidden: []int{3}, Outputs: 1, BatchNorm: &bn}); err == nil {
			t.Errorf("%+v accepted", bn)
		}
	}
	n := bnNet(t, 2, []int{3}, 1, Tanh, Linear, BatchNorm{}, 0)
	if n.Layers[1].Batch != nil || n.Layers[0].Batch == nil {
		t.Fatal("batch norm before the activation belongs to the hidden layers")
	}
	if _, err := n.TrainBatch([][]float64{{1, 2}}, [][]float64{{1}}, 0.1); !errors.Is(err, ErrBatchTooSmall) {
		t.Errorf("batch of 1: %v", err)
	}
	if _, _, err := n.BatchInputGradients([][]float64{{1, 2}}, pairLoss, BatchStatistics); !errors.Is(err, ErrBatchTooSmall) {
		t.Errorf("batch of 1: %v", err)
	}
	if _, _, err := n.BatchInputGradients([][]float64{{1, 2}}, pairLoss, RunningStatistics); err != nil {
		t.Errorf("running statistics on one sample: %v", err)
	}
	for _, broken := range []func(*Network){
		func(n *Network) {
			n.Layers[0].Norm, n.Layers[0].Gain, n.Layers[0].Shift = true, []float64{1, 1, 1}, []float64{0, 0, 0}
		},
		func(n *Network) { n.Layers[0].Batch.Mean = n.Layers[0].Batch.Mean[:1] },
		func(n *Network) { n.Layers[0].Batch.Var[0] = -1 },
		func(n *Network) { n.Layers[0].Batch.Gain[0] = math.NaN() },
		func(n *Network) { n.Layers[0].Batch.Steps = -1 },
		func(n *Network) { n.Layers[0].Batch.Momentum = 2 },
		func(n *Network) { n.Layers[1].Batch = n.Layers[0].Batch.clone() },
	} {
		c := n.Clone()
		broken(c)
		if err := c.Validate(); err == nil {
			t.Errorf("broken network accepted")
		}
	}
	if err := n.Validate(); err != nil {
		t.Fatal(err)
	}
}

// TestBatchNormFloat32 checks that the folded float32 copy predicts as the
// network does, and the parameter count and summary.
func TestBatchNormFloat32(t *testing.T) {
	for _, c := range bnConfigs {
		n := bnNet(t, 5, []int{12, 7}, 3, Tanh, Softmax, c.bn, 0)
		f := n.Float32().NewPredictor()
		x := []float64{0.5, -1, 2, 0.1, -0.3}
		want, _ := n.Predict(x)
		got, err := f.Predict([]float32{0.5, -1, 2, 0.1, -0.3})
		if err != nil {
			t.Fatal(err)
		}
		for o := range want {
			if math.Abs(float64(got[o])-want[o]) > 1e-5 {
				t.Fatalf("%s: float32 %v, float64 %v", c.name, got, want)
			}
		}
		units := 12 + 7
		if c.bn.Inputs {
			units = 5 + 12 + 7
		}
		if p, want := n.Params(), 5*12+12+12*7+7+7*3+3+2*units; p != want {
			t.Errorf("%s: %d parameters, want %d", c.name, p, want)
		}
		if s := n.Summary(); !strings.Contains(s, "batch") {
			t.Errorf("summary: %s", s)
		}
	}
}

// TestBatchNormCloneBlend checks that Clone copies the state of batch
// normalization and Blend mixes it.
func TestBatchNormCloneBlend(t *testing.T) {
	n := bnNet(t, 3, []int{4}, 2, Tanh, Linear, BatchNorm{Inputs: true}, 0)
	c := n.Clone()
	sameBatchNorm(t, n, c)
	c.Layers[0].Batch.Mean[0] = 42
	if n.Layers[0].Batch.Mean[0] == 42 {
		t.Fatal("Clone shares the running mean")
	}
	target := n.Clone()
	src := bnNet(t, 3, []int{4}, 2, Tanh, Linear, BatchNorm{Inputs: true}, 0)
	for _, l := range src.Layers {
		for j := range l.Batch.Gain {
			l.Batch.Gain[j], l.Batch.Shift[j], l.Batch.Mean[j], l.Batch.Var[j] = 3, -2, 5, 7
		}
	}
	if err := target.Blend(src, 0.25); err != nil {
		t.Fatal(err)
	}
	for i, l := range target.Layers {
		o := n.Layers[i].Batch
		for j := range l.Batch.Gain {
			for _, p := range [][3]float64{{l.Batch.Gain[j], o.Gain[j], 3}, {l.Batch.Shift[j], o.Shift[j], -2}, {l.Batch.Mean[j], o.Mean[j], 5}, {l.Batch.Var[j], o.Var[j], 7}} {
				if want := 0.75*p[1] + 0.25*p[2]; math.Abs(p[0]-want) > 1e-14*math.Abs(want) {
					t.Fatalf("layer %d unit %d: %v, want %v", i, j, p[0], want)
				}
			}
		}
	}
	for _, other := range []*Network{
		gradNet(t, 3, []int{4}, 2, Tanh, Linear, false, 0),
		bnNet(t, 3, []int{4}, 2, Tanh, Linear, BatchNorm{}, 0),
	} {
		if err := target.Blend(other, 0.5); !errors.Is(err, ErrDimension) {
			t.Errorf("blend with another normalization: %v", err)
		}
	}
}
