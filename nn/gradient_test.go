package nn

import (
	"errors"
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

// gradNet builds a network for the gradient tests.
func gradNet(t testing.TB, inputs int, hidden []int, outputs int, hiddenAct, outAct Activation, norm bool, dropout float64) *Network {
	t.Helper()
	n, err := New(Config{
		Inputs: inputs, Hidden: hidden, Outputs: outputs,
		HiddenActivation: hiddenAct, OutputActivation: outAct,
		LayerNorm: norm, Dropout: dropout, Rand: rand.New(rand.NewPCG(3, 4)),
	})
	if err != nil {
		t.Fatal(err)
	}
	return n
}

// gradData returns random inputs and targets; targets of a softmax output
// are one-hot.
func gradData(rng *rand.Rand, b, inputs, outputs int, softmax bool) (xs, ys [][]float64) {
	for range b {
		x := make([]float64, inputs)
		for j := range x {
			x[j] = rng.NormFloat64()
		}
		y := make([]float64, outputs)
		if softmax {
			y[rng.IntN(outputs)] = 1
		} else {
			for o := range y {
				y[o] = rng.Float64()
			}
		}
		xs, ys = append(xs, x), append(ys, y)
	}
	return xs, ys
}

// builtinGradient is the gradient of the built-in loss, written as a
// caller would write it.
func builtinGradient(act Activation, ys [][]float64, weights []float64) Gradient {
	return func(k int, y, dz []float64) float64 {
		var l float64
		for o, v := range y {
			diff := v - ys[k][o]
			if act == Softmax {
				dz[o] = diff
				if ys[k][o] > 0 {
					l -= ys[k][o] * math.Log(max(v, 1e-15))
				}
			} else {
				dz[o] = diff
				l += 0.5 * diff * diff
			}
		}
		if act != Softmax {
			act.Backward(y, dz, dz)
		}
		if weights != nil {
			for o := range dz {
				dz[o] *= weights[k]
			}
			l *= weights[k]
		}
		return l
	}
}

func sameWeights(t *testing.T, a, b *Network, what string) {
	t.Helper()
	for i := range a.Layers {
		for _, p := range [][2][]float64{
			{a.Layers[i].Weights, b.Layers[i].Weights}, {a.Layers[i].Biases, b.Layers[i].Biases},
			{a.Layers[i].Gain, b.Layers[i].Gain}, {a.Layers[i].Shift, b.Layers[i].Shift},
		} {
			if !slices.Equal(p[0], p[1]) {
				t.Fatalf("%s: layer %d differs", what, i)
			}
		}
	}
}

// TestTrainBatchGradientMatchesBuiltin checks that the gradient of the
// built-in loss gives the same network, bit for bit, as TrainBatchWith and
// TrainBatchWeighted: on small and batched networks, with every output
// activation, layer normalization, dropout and weights.
func TestTrainBatchGradientMatchesBuiltin(t *testing.T) {
	cases := []struct {
		name    string
		inputs  int
		hidden  []int
		norm    bool
		dropout float64
	}{
		{"small", 3, []int{5}, false, 0},
		{"batched", 20, []int{40, 30}, false, 0},
		{"norm", 6, []int{12}, true, 0},
		{"dropout", 6, []int{24, 16}, false, 0.3},
	}
	for _, c := range cases {
		for _, act := range []Activation{Sigmoid, Tanh, ReLU, Linear, Softmax} {
			for _, weighted := range []bool{false, true} {
				name := c.name + "/" + act.String()
				if weighted {
					name += "/weighted"
				}
				t.Run(name, func(t *testing.T) {
					a := gradNet(t, c.inputs, c.hidden, 3, Tanh, act, c.norm, c.dropout)
					b := a.Clone()
					rng := rand.New(rand.NewPCG(5, 6))
					optA, optB := DefaultAdam(), DefaultAdam()
					randA, randB := rand.New(rand.NewPCG(7, 8)), rand.New(rand.NewPCG(7, 8))
					for range 4 {
						xs, ys := gradData(rng, 9, c.inputs, 3, act == Softmax)
						var ws []float64
						if weighted {
							for range xs {
								ws = append(ws, 2*rng.Float64())
							}
						}
						stepA := Step{Optimizer: optA, LearningRate: 0.05, WeightDecay: 1e-3, ClipNorm: 1, Rand: randA}
						stepB := Step{Optimizer: optB, LearningRate: 0.05, WeightDecay: 1e-3, ClipNorm: 1, Rand: randB}
						var la, lb float64
						var err error
						if weighted {
							la, err = a.TrainBatchWeighted(xs, ys, ws, stepA)
						} else {
							la, err = a.TrainBatchWith(xs, ys, stepA)
						}
						if err != nil {
							t.Fatal(err)
						}
						if lb, err = b.TrainBatchGradient(xs, builtinGradient(act, ys, ws), stepB); err != nil {
							t.Fatal(err)
						}
						if la != lb {
							t.Fatalf("loss %v vs %v", la, lb)
						}
					}
					sameWeights(t, a, b, name)
				})
			}
		}
	}
}

// objective is a smooth loss of the outputs for the finite-difference
// tests: a weighted sum of the outputs and their squares.
func objective(y []float64, dy []float64) float64 {
	var l float64
	for o, v := range y {
		c := float64(o+1) * 0.7
		l += c*v + 0.5*v*v
		if dy != nil {
			dy[o] = c + v
		}
	}
	return l
}

// meanObjective is the mean objective of the network on xs.
func meanObjective(n *Network, xs [][]float64) float64 {
	var l float64
	for _, x := range xs {
		y, _ := n.Predict(x)
		l += objective(y, nil)
	}
	return l / float64(len(xs))
}

func objectiveGradient(act Activation) Gradient {
	return func(_ int, y, dz []float64) float64 {
		l := objective(y, dz)
		act.Backward(y, dz, dz)
		return l
	}
}

// TestTrainBatchGradientFiniteDifferences checks the gradient of every
// parameter against finite differences of the mean loss: with plain SGD and
// a learning rate of 1, one step moves every parameter by minus its
// gradient.
func TestTrainBatchGradientFiniteDifferences(t *testing.T) {
	for _, hidden := range []Activation{Sigmoid, Tanh, ReLU, Linear} {
		for _, out := range []Activation{Sigmoid, Tanh, Linear, Softmax} {
			for _, norm := range []bool{false, true} {
				name := hidden.String() + "/" + out.String()
				if norm {
					name += "/norm"
				}
				t.Run(name, func(t *testing.T) {
					n := gradNet(t, 4, []int{6, 5}, 3, hidden, out, norm, 0)
					xs, _ := gradData(rand.New(rand.NewPCG(9, 10)), 5, 4, 3, false)
					stepped := n.Clone()
					if _, err := stepped.TrainBatchGradient(xs, objectiveGradient(out), Step{Optimizer: SGD(), LearningRate: 1}); err != nil {
						t.Fatal(err)
					}
					const h = 1e-6
					for i, l := range n.Layers {
						for _, p := range []struct {
							name   string
							params []float64
							moved  []float64
						}{
							{"weight", l.Weights, stepped.Layers[i].Weights},
							{"bias", l.Biases, stepped.Layers[i].Biases},
							{"gain", l.Gain, stepped.Layers[i].Gain},
							{"shift", l.Shift, stepped.Layers[i].Shift},
						} {
							for j := range p.params {
								orig := p.params[j]
								p.params[j] = orig + h
								up := meanObjective(n, xs)
								p.params[j] = orig - h
								down := meanObjective(n, xs)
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
}

// TestInputGradientsFiniteDifferences checks the gradient of the inputs
// against finite differences, and that the network does not change.
func TestInputGradientsFiniteDifferences(t *testing.T) {
	for _, hidden := range []Activation{Sigmoid, Tanh, ReLU} {
		for _, out := range []Activation{Linear, Sigmoid, Softmax} {
			for _, norm := range []bool{false, true} {
				for _, size := range []int{5, 70} { // 70 samples: two chunks
					n := gradNet(t, 4, []int{8, 6}, 3, hidden, out, norm, 0)
					before := n.Clone()
					xs, _ := gradData(rand.New(rand.NewPCG(11, 12)), size, 4, 3, false)
					grads, loss, err := n.InputGradients(xs, objectiveGradient(out))
					if err != nil {
						t.Fatal(err)
					}
					sameWeights(t, n, before, "InputGradients changed the network")
					if want := meanObjective(n, xs); math.Abs(loss-want) > 1e-12*max(1, math.Abs(want)) {
						t.Fatalf("loss %v, want %v", loss, want)
					}
					const h = 1e-6
					for k, x := range xs {
						for j := range x {
							orig := x[j]
							x[j] = orig + h
							up, _ := n.Predict(x)
							upL := objective(up, nil)
							x[j] = orig - h
							down, _ := n.Predict(x)
							downL := objective(down, nil)
							x[j] = orig
							numeric := (upL - downL) / (2 * h)
							if math.Abs(numeric-grads[k][j]) > 1e-5*max(1, math.Abs(numeric)) {
								t.Fatalf("%v/%v norm %v: sample %d input %d: analytic %v, numeric %v", hidden, out, norm, k, j, grads[k][j], numeric)
							}
						}
					}
				}
			}
		}
	}
}

// TestInputGradientsLarge checks the parallel path of a large network
// against the sequential one.
func TestInputGradientsLarge(t *testing.T) {
	n := gradNet(t, 200, []int{300}, 4, ReLU, Linear, false, 0)
	xs, _ := gradData(rand.New(rand.NewPCG(13, 14)), 64, 200, 4, false)
	grads, _, err := n.InputGradients(xs, objectiveGradient(Linear))
	if err != nil {
		t.Fatal(err)
	}
	defer func(v int) { parallelMinWork = v }(parallelMinWork)
	parallelMinWork = math.MaxInt
	seq, _, err := n.InputGradients(xs, objectiveGradient(Linear))
	if err != nil {
		t.Fatal(err)
	}
	for k := range grads {
		if !slices.Equal(grads[k], seq[k]) {
			t.Fatalf("sample %d differs between parallel and sequential", k)
		}
	}
}

// TestActivationBackward checks Backward against finite differences of the
// activation, the Jacobian of softmax included.
func TestActivationBackward(t *testing.T) {
	rng := rand.New(rand.NewPCG(15, 16))
	for _, act := range []Activation{Sigmoid, Tanh, ReLU, Linear, Softmax} {
		z := []float64{0.3, -1.2, 2.1, 0.05}
		dy := make([]float64, len(z))
		for i := range dy {
			dy[i] = rng.NormFloat64()
		}
		y := make([]float64, len(z))
		act.apply(z, y)
		dz := make([]float64, len(z))
		act.Backward(y, dy, dz)
		const h = 1e-6
		for i := range z {
			up, down := slices.Clone(z), slices.Clone(z)
			up[i] += h
			down[i] -= h
			act.apply(up, up)
			act.apply(down, down)
			var numeric float64
			for o := range y {
				numeric += dy[o] * (up[o] - down[o]) / (2 * h)
			}
			if math.Abs(numeric-dz[i]) > 1e-6 {
				t.Fatalf("%v input %d: analytic %v, numeric %v", act, i, dz[i], numeric)
			}
		}
		// dz may be dy
		alias := slices.Clone(dy)
		act.Backward(y, alias, alias)
		if !slices.Equal(alias, dz) {
			t.Fatalf("%v: aliased dz differs", act)
		}
	}
}

// TestTrainBatchGradientErrors checks the errors and that a non-finite
// gradient leaves the network unchanged.
func TestTrainBatchGradientErrors(t *testing.T) {
	n := gradNet(t, 2, []int{3}, 2, Tanh, Linear, false, 0)
	step := Step{Optimizer: SGD(), LearningRate: 0.1}
	ok := func(int, []float64, []float64) float64 { return 0 }
	if _, err := n.TrainBatchGradient([][]float64{{1, 2}}, nil, step); err == nil {
		t.Error("no error for a nil gradient")
	}
	if _, err := n.TrainBatchGradient(nil, ok, step); err == nil {
		t.Error("no error for an empty batch")
	}
	if _, err := n.TrainBatchGradient([][]float64{{1}}, ok, step); !errors.Is(err, ErrDimension) {
		t.Errorf("got %v, want ErrDimension", err)
	}
	if _, err := n.TrainBatchGradient([][]float64{{1, 2}}, ok, Step{}); err == nil {
		t.Error("no error without an optimizer")
	}
	before := n.Clone()
	nan := func(_ int, _, dz []float64) float64 { dz[0] = math.NaN(); return 1 }
	if _, err := n.TrainBatchGradient([][]float64{{1, 2}}, nan, step); !errors.Is(err, ErrNonFinite) {
		t.Errorf("got %v, want ErrNonFinite", err)
	}
	inf := func(int, []float64, []float64) float64 { return math.Inf(1) }
	if _, err := n.TrainBatchGradient([][]float64{{1, 2}}, inf, step); !errors.Is(err, ErrNonFinite) {
		t.Errorf("got %v, want ErrNonFinite", err)
	}
	sameWeights(t, n, before, "a non-finite step changed the network")

	if _, _, err := n.InputGradients([][]float64{{1, 2}}, nil); err == nil {
		t.Error("no error for a nil gradient")
	}
	if _, _, err := n.InputGradients([][]float64{{1}}, ok); !errors.Is(err, ErrDimension) {
		t.Errorf("got %v, want ErrDimension", err)
	}
	if g, l, err := n.InputGradients(nil, ok); g != nil || l != 0 || err != nil {
		t.Errorf("empty input: %v %v %v", g, l, err)
	}
	if _, _, err := n.InputGradients([][]float64{{1, 2}}, nan); !errors.Is(err, ErrNonFinite) {
		t.Errorf("got %v, want ErrNonFinite", err)
	}
	if _, _, err := n.InputGradients([][]float64{{1, 2}}, inf); !errors.Is(err, ErrNonFinite) {
		t.Errorf("got %v, want ErrNonFinite", err)
	}
}

// TestTrainBatchGradientWorkers checks that the result does not depend on
// the number of workers.
func TestTrainBatchGradientWorkers(t *testing.T) {
	base := gradNet(t, 64, []int{128, 64}, 4, ReLU, Softmax, true, 0)
	xs, _ := gradData(rand.New(rand.NewPCG(17, 18)), 48, 64, 4, false)
	var nets []*Network
	for _, workers := range []int{1, 3, 8} {
		n := base.Clone()
		opt := DefaultAdam()
		for range 3 {
			if _, err := n.TrainBatchGradient(xs, objectiveGradient(Softmax), Step{Optimizer: opt, LearningRate: 0.01, Workers: workers}); err != nil {
				t.Fatal(err)
			}
		}
		nets = append(nets, n)
	}
	for _, n := range nets[1:] {
		sameWeights(t, nets[0], n, "workers")
	}
}

// TestTrainingAllocations checks that a training step allocates nothing
// once the buffers exist.
func TestTrainingAllocations(t *testing.T) {
	for _, c := range []struct {
		name   string
		hidden []int
	}{{"small", []int{4}}, {"batched", []int{64}}} {
		n := gradNet(t, 16, c.hidden, 3, Tanh, Softmax, false, 0)
		xs, ys := gradData(rand.New(rand.NewPCG(19, 20)), 32, 16, 3, true)
		step := Step{Optimizer: DefaultAdam(), LearningRate: 0.01, Workers: 1}
		grad := builtinGradient(Softmax, ys, nil)
		if _, err := n.TrainBatchGradient(xs, grad, step); err != nil {
			t.Fatal(err)
		}
		if allocs := testing.AllocsPerRun(50, func() { _, _ = n.TrainBatchGradient(xs, grad, step) }); allocs != 0 {
			t.Errorf("%s: TrainBatchGradient allocates %v times per step", c.name, allocs)
		}
		if allocs := testing.AllocsPerRun(50, func() { _, _ = n.TrainBatchWith(xs, ys, step) }); allocs != 0 {
			t.Errorf("%s: TrainBatchWith allocates %v times per step", c.name, allocs)
		}
	}
}

func TestBlend(t *testing.T) {
	a := gradNet(t, 3, []int{4}, 2, Tanh, Linear, true, 0)
	b, err := New(Config{Inputs: 3, Hidden: []int{4}, Outputs: 2, HiddenActivation: Tanh, OutputActivation: Linear, LayerNorm: true, Rand: rand.New(rand.NewPCG(21, 22))})
	if err != nil {
		t.Fatal(err)
	}
	orig := a.Clone()
	if err := a.Blend(b, 0); err != nil {
		t.Fatal(err)
	}
	sameWeights(t, a, orig, "tau 0")
	half := a.Clone()
	if err := half.Blend(b, 0.25); err != nil {
		t.Fatal(err)
	}
	for i, l := range half.Layers {
		for j, w := range l.Weights {
			if want := 0.75*orig.Layers[i].Weights[j] + 0.25*b.Layers[i].Weights[j]; w != want {
				t.Fatalf("layer %d weight %d: %v, want %v", i, j, w, want)
			}
		}
		for j, g := range l.Gain {
			if want := 0.75*orig.Layers[i].Gain[j] + 0.25*b.Layers[i].Gain[j]; g != want {
				t.Fatalf("layer %d gain %d: %v, want %v", i, j, g, want)
			}
		}
	}
	if err := a.Blend(b, 1); err != nil {
		t.Fatal(err)
	}
	sameWeights(t, a, b, "tau 1")

	for _, tau := range []float64{-0.1, 1.1, math.NaN()} {
		if err := a.Blend(b, tau); err == nil {
			t.Errorf("no error for tau %v", tau)
		}
	}
	if err := a.Blend(nil, 0.5); err == nil {
		t.Error("no error for a nil source")
	}
	other := gradNet(t, 3, []int{5}, 2, Tanh, Linear, true, 0)
	if err := a.Blend(other, 0.5); !errors.Is(err, ErrDimension) {
		t.Errorf("got %v, want ErrDimension", err)
	}
	deeper := gradNet(t, 3, []int{4, 4}, 2, Tanh, Linear, true, 0)
	if err := a.Blend(deeper, 0.5); !errors.Is(err, ErrDimension) {
		t.Errorf("got %v, want ErrDimension", err)
	}
	plain := gradNet(t, 3, []int{4}, 2, Tanh, Linear, false, 0)
	if err := a.Blend(plain, 0.5); !errors.Is(err, ErrDimension) {
		t.Errorf("got %v, want ErrDimension for layer normalization", err)
	}
}

// TestPolicyGradient trains a softmax policy on a contextual bandit with
// the policy gradient (REINFORCE with a baseline) through
// TrainBatchGradient: in context 0 arm 2 pays most, in context 1 arm 0.
func TestPolicyGradient(t *testing.T) {
	policy := gradNet(t, 2, []int{8}, 3, Tanh, Softmax, false, 0)
	rng := rand.New(rand.NewPCG(23, 24))
	pay := [2][3]float64{{0.2, 0.5, 0.9}, {0.8, 0.3, 0.1}}
	step := Step{Optimizer: DefaultAdam(), LearningRate: 0.02, Rand: rng}
	xs := make([][]float64, 32)
	actions := make([]int, 32)
	rewards := make([]float64, 32)
	for range 300 {
		var mean float64
		for k := range xs {
			c := rng.IntN(2)
			xs[k] = []float64{float64(1 - c), float64(c)}
			probs, err := policy.Predict(xs[k])
			if err != nil {
				t.Fatal(err)
			}
			actions[k] = sample(rng, probs)
			rewards[k] = 0
			if rng.Float64() < pay[c][actions[k]] {
				rewards[k] = 1
			}
			mean += rewards[k] / float64(len(xs))
		}
		grad := func(k int, y, dz []float64) float64 {
			adv := rewards[k] - mean
			// the loss is −adv·log π(a); its gradient at the logits is −adv·(onehot(a) − π)
			for o := range dz {
				dz[o] = adv * y[o]
			}
			dz[actions[k]] -= adv
			return -adv * math.Log(max(y[actions[k]], 1e-15))
		}
		if _, err := policy.TrainBatchGradient(xs, grad, step); err != nil {
			t.Fatal(err)
		}
	}
	for c, best := range []int{2, 0} {
		probs, _ := policy.Predict([]float64{float64(1 - c), float64(c)})
		if probs[best] < 0.9 {
			t.Errorf("context %d: probability %v of the best arm %d", c, probs[best], best)
		}
	}
}

// sample draws an index with the given probabilities.
func sample(rng *rand.Rand, probs []float64) int {
	u := rng.Float64()
	for i, p := range probs {
		if u < p {
			return i
		}
		u -= p
	}
	return len(probs) - 1
}

// TestSoftUpdateTracksSource checks that repeated soft updates move a
// target network towards its source: after k updates with tau the
// remaining distance is (1−tau)^k of the first.
func TestSoftUpdateTracksSource(t *testing.T) {
	src := gradNet(t, 3, []int{4}, 2, Tanh, Linear, false, 0)
	target, err := New(Config{Inputs: 3, Hidden: []int{4}, Outputs: 2, HiddenActivation: Tanh, OutputActivation: Linear, Rand: rand.New(rand.NewPCG(25, 26))})
	if err != nil {
		t.Fatal(err)
	}
	dist := func() float64 {
		var d float64
		for i, l := range target.Layers {
			for j, w := range l.Weights {
				d += math.Abs(w - src.Layers[i].Weights[j])
			}
		}
		return d
	}
	first := dist()
	for range 100 {
		if err := target.Blend(src, 0.05); err != nil {
			t.Fatal(err)
		}
	}
	if got, want := dist(), first*math.Pow(0.95, 100); math.Abs(got-want) > 1e-9*first {
		t.Fatalf("distance %v, want %v", got, want)
	}
}
