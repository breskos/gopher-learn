package nn

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

// rowsGradient turns a Gradient into a BatchGradient that computes every
// row the same way and sums the losses in order.
func rowsGradient(g Gradient) BatchGradient {
	return func(ys, dzs [][]float64) float64 {
		var l float64
		for k := range ys {
			l += g(k, ys[k], dzs[k])
		}
		return l
	}
}

// TestTrainBatchGradientsMatchesRows checks that a batch gradient computed
// row by row gives the same network, bit for bit, as TrainBatchGradient.
func TestTrainBatchGradientsMatchesRows(t *testing.T) {
	for _, c := range []struct {
		name    string
		hidden  []int
		norm    bool
		dropout float64
		workers int
	}{
		{"small", []int{5}, false, 0, 1},
		{"norm-dropout", []int{16, 12}, true, 0.2, 1},
		{"large", []int{300, 200}, false, 0.1, 4},
	} {
		t.Run(c.name, func(t *testing.T) {
			a := gradNet(t, 9, c.hidden, 3, Tanh, Softmax, c.norm, c.dropout)
			b := a.Clone()
			xs, ys := gradData(rand.New(rand.NewPCG(1, 2)), 24, 9, 3, true)
			g := builtinGradient(Softmax, ys, nil)
			ra, rb := rand.New(rand.NewPCG(5, 6)), rand.New(rand.NewPCG(5, 6))
			for range 3 {
				la, err := a.TrainBatchGradient(xs, g, Step{Optimizer: DefaultAdam(), LearningRate: 0.01, Workers: c.workers, Rand: ra, ClipNorm: 1})
				if err != nil {
					t.Fatal(err)
				}
				lb, err := b.TrainBatchGradients(xs, rowsGradient(g), Step{Optimizer: DefaultAdam(), LearningRate: 0.01, Workers: c.workers, Rand: rb, ClipNorm: 1})
				if err != nil {
					t.Fatal(err)
				}
				if math.Float64bits(la) != math.Float64bits(lb) {
					t.Fatalf("loss %v, want %v", lb, la)
				}
			}
			sameWeights(t, a, b, c.name)
		})
	}
}

// pairLoss couples the rows of a batch: the first half is pulled towards
// the outputs of the second half, which are held fixed (a stop-gradient),
// as in the critic of CrossQ.
func pairLoss(ys, dzs [][]float64) float64 {
	half := len(ys) / 2
	var l float64
	for k := range half {
		for o, v := range ys[k] {
			d := v - (0.5 + 0.9*ys[half+k][o])
			dzs[k][o] = d
			l += 0.5 * d * d
		}
	}
	return l
}

// TestTrainBatchGradientsCrossRows checks a loss whose target comes from
// other rows against finite differences: with the targets held fixed, the
// loss of a network is that of the first half against constant targets.
func TestTrainBatchGradientsCrossRows(t *testing.T) {
	n := gradNet(t, 4, []int{7}, 2, Tanh, Linear, false, 0)
	xs, _ := gradData(rand.New(rand.NewPCG(3, 3)), 10, 4, 2, false)
	targets := make([][]float64, 5)
	for k := range targets {
		y, _ := n.Predict(xs[5+k])
		targets[k] = make([]float64, len(y))
		for o, v := range y {
			targets[k][o] = 0.5 + 0.9*v
		}
	}
	stepped := n.Clone()
	if _, err := stepped.TrainBatchGradients(xs, pairLoss, Step{Optimizer: SGD(), LearningRate: 1}); err != nil {
		t.Fatal(err)
	}
	loss := func() float64 { // the summed loss over the batch size, as the update averages
		var l float64
		for k := range 5 {
			y, _ := n.Predict(xs[k])
			for o, v := range y {
				d := v - targets[k][o]
				l += 0.5 * d * d
			}
		}
		return l / 10
	}
	const h = 1e-6
	for i, l := range n.Layers {
		for _, p := range [][2][]float64{{l.Weights, stepped.Layers[i].Weights}, {l.Biases, stepped.Layers[i].Biases}} {
			for j := range p[0] {
				orig := p[0][j]
				p[0][j] = orig + h
				up := loss()
				p[0][j] = orig - h
				down := loss()
				p[0][j] = orig
				if num, got := (up-down)/(2*h), orig-p[1][j]; math.Abs(num-got) > 1e-6 {
					t.Fatalf("layer %d parameter %d: analytic %v, numeric %v", i, j, got, num)
				}
			}
		}
	}
}

// TestBatchInputGradientsMatchesRows compares BatchInputGradients with a
// row-by-row gradient with InputGradients, on more rows than one chunk.
func TestBatchInputGradientsMatchesRows(t *testing.T) {
	n := gradNet(t, 6, []int{40, 30}, 2, ReLU, Linear, true, 0.3)
	xs, _ := gradData(rand.New(rand.NewPCG(8, 8)), 150, 6, 2, false)
	g := func(k int, y, dz []float64) float64 { dz[k%2] = 1; return y[k%2] }
	want, wl, err := n.InputGradients(xs, g)
	if err != nil {
		t.Fatal(err)
	}
	for _, stats := range []Statistics{RunningStatistics, BatchStatistics} {
		got, gl, err := n.BatchInputGradients(xs, rowsGradient(g), stats)
		if err != nil {
			t.Fatal(err)
		}
		if math.Abs(gl-wl) > 1e-12*math.Abs(wl) { // InputGradients sums in chunks
			t.Fatalf("loss %v, want %v", gl, wl)
		}
		for k := range want {
			if !slices.Equal(got[k], want[k]) {
				t.Fatalf("row %d: %v, want %v", k, got[k], want[k])
			}
		}
	}
}

func TestBatchGradientErrors(t *testing.T) {
	n := gradNet(t, 2, []int{3}, 1, Tanh, Linear, false, 0)
	if _, err := n.TrainBatchGradients([][]float64{{1, 2}}, nil, Step{Optimizer: SGD()}); err == nil {
		t.Error("nil gradient accepted")
	}
	if _, _, err := n.BatchInputGradients([][]float64{{1, 2}}, nil, RunningStatistics); err == nil {
		t.Error("nil gradient accepted")
	}
	if _, _, err := n.BatchInputGradients([][]float64{{1, 2}}, pairLoss, Statistics(7)); err == nil {
		t.Error("invalid statistics accepted")
	}
	if g, l, err := n.BatchInputGradients(nil, pairLoss, RunningStatistics); g != nil || l != 0 || err != nil {
		t.Error("empty batch")
	}
	if _, _, err := n.BatchInputGradients([][]float64{{1}}, pairLoss, RunningStatistics); err == nil {
		t.Error("wrong dimension accepted")
	}
	// the rows the gradient sees are the outputs of the batch, in order
	xs := [][]float64{{1, 2}, {-1, 0.5}, {0, 0}}
	_, err := n.TrainBatchGradients(xs, func(ys, dzs [][]float64) float64 {
		if len(ys) != 3 || len(dzs) != 3 {
			t.Fatalf("%d rows", len(ys))
		}
		for k := range ys {
			want, _ := n.Predict(xs[k])
			if !slices.Equal(ys[k], want) || len(dzs[k]) != 1 || dzs[k][0] != 0 {
				t.Fatalf("row %d: %v, want %v", k, ys[k], want)
			}
		}
		return 0
	}, Step{Optimizer: SGD()})
	if err != nil {
		t.Fatal(err)
	}
}

func TestTrainBatchGradientsAllocations(t *testing.T) {
	if raceEnabled {
		t.Skip("the race detector allocates")
	}
	n, xs, ys := poolNet(t, 1, 64)
	grad := func(rows, dzs [][]float64) float64 {
		for k := range rows {
			dzs[k][0] = rows[k][0] - ys[k][0]
		}
		return 0
	}
	step := Step{Optimizer: DefaultAdam(), LearningRate: 1e-3, Workers: 4}
	_, _ = n.TrainBatchGradients(xs, grad, step)
	if a := testing.AllocsPerRun(20, func() { _, _ = n.TrainBatchGradients(xs, grad, step) }); a != 0 {
		t.Errorf("%v allocations per update", a)
	}
}
