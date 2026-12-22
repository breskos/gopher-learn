package nn

import (
	"context"
	"math"
	"math/rand/v2"
	"slices"
	"sort"
	"testing"
)

// TestLossGradients checks every loss against finite differences away from
// its kinks, and its values at a few points.
func TestLossGradients(t *testing.T) {
	y := []float64{0.3, -1.7, 2.4, 0.9}
	target := []float64{1.0, -0.2, 0.1, 0.85}
	for _, c := range []struct {
		name string
		loss Loss
	}{
		{"squared", SquaredError{}},
		{"absolute", AbsoluteError{}},
		{"huber", Huber{}},
		{"huber-0.5", Huber{Delta: 0.5}},
		{"quantile", Quantile{}},
		{"quantile-0.9", Quantile{Levels: []float64{0.9}}},
		{"quantile-levels", Quantile{Levels: []float64{0.1, 0.5, 0.9, 0.3}}},
	} {
		dy := make([]float64, len(y))
		c.loss.Loss(y, target, dy)
		const h = 1e-6
		for o := range y {
			up, down := slices.Clone(y), slices.Clone(y)
			up[o] += h
			down[o] -= h
			numeric := (c.loss.Loss(up, target, make([]float64, len(y))) - c.loss.Loss(down, target, make([]float64, len(y)))) / (2 * h)
			if math.Abs(numeric-dy[o]) > 1e-6 {
				t.Errorf("%s output %d: analytic %v, numeric %v", c.name, o, dy[o], numeric)
			}
		}
	}

	dy := make([]float64, 1)
	for _, c := range []struct {
		name     string
		loss     Loss
		y, t     float64
		want, dw float64
	}{
		{"squared", SquaredError{}, 3, 1, 2, 2},
		{"absolute", AbsoluteError{}, 3, 1, 2, 1},
		{"absolute at target", AbsoluteError{}, 1, 1, 0, 0},
		{"huber inside", Huber{Delta: 1}, 1.5, 1, 0.125, 0.5},
		{"huber outside", Huber{Delta: 1}, 4, 1, 2.5, 1},
		{"huber below", Huber{Delta: 2}, -5, 1, 10, -2},
		{"quantile below target", Quantile{Levels: []float64{0.9}}, 0, 1, 0.9, -0.9},
		{"quantile above target", Quantile{Levels: []float64{0.9}}, 2, 1, 0.1, 0.1},
		{"median at target", Quantile{}, 1, 1, 0, 0},
	} {
		got := c.loss.Loss([]float64{c.y}, []float64{c.t}, dy)
		if math.Abs(got-c.want) > 1e-12 || math.Abs(dy[0]-c.dw) > 1e-12 {
			t.Errorf("%s: loss %v and gradient %v, want %v and %v", c.name, got, dy[0], c.want, c.dw)
		}
	}
}

func TestLossValidate(t *testing.T) {
	for _, bad := range []Loss{
		Huber{Delta: -1}, Huber{Delta: math.NaN()}, Huber{Delta: math.Inf(1)},
		Quantile{Levels: []float64{0}}, Quantile{Levels: []float64{1}}, Quantile{Levels: []float64{0.5, math.NaN()}},
	} {
		if err := validateLoss(bad, 2); err == nil {
			t.Errorf("no error for %#v", bad)
		}
	}
	if err := validateLoss(Quantile{Levels: []float64{0.1, 0.5, 0.9}}, 2); err == nil {
		t.Error("no error for three levels and two outputs")
	}
	for _, good := range []Loss{SquaredError{}, AbsoluteError{}, Huber{}, Quantile{}, Quantile{Levels: []float64{0.2}}, Quantile{Levels: []float64{0.1, 0.9}}} {
		if err := validateLoss(good, 2); err != nil {
			t.Errorf("%#v: %v", good, err)
		}
	}
}

// TestFitSquaredErrorMatchesDefault checks that Fit with SquaredError{}
// trains the same network, bit for bit, as Fit without a loss, with and
// without weights, and reports the same history.
func TestFitSquaredErrorMatchesDefault(t *testing.T) {
	for _, act := range []Activation{Linear, Sigmoid} {
		for _, weighted := range []bool{false, true} {
			rng := rand.New(rand.NewPCG(31, 32))
			xs, ys := gradData(rng, 80, 3, 2, false)
			train := Data{X: xs[:60], Y: ys[:60]}
			val := Data{X: xs[60:], Y: ys[60:]}
			if weighted {
				for range 60 {
					train.W = append(train.W, rng.Float64()*3)
				}
			}
			a := gradNet(t, 3, []int{6}, 2, Tanh, act, false, 0)
			b := a.Clone()
			ha, err := Fit(context.Background(), a, train, val, FitConfig{Epochs: 5, BatchSize: 8, Rand: rand.New(rand.NewPCG(1, 1))})
			if err != nil {
				t.Fatal(err)
			}
			hb, err := Fit(context.Background(), b, train, val, FitConfig{Epochs: 5, BatchSize: 8, Rand: rand.New(rand.NewPCG(1, 1)), Loss: SquaredError{}})
			if err != nil {
				t.Fatal(err)
			}
			sameWeights(t, a, b, act.String())
			for e := range ha.Epochs {
				if ha.Epochs[e].TrainLoss != hb.Epochs[e].TrainLoss || ha.Epochs[e].ValLoss != hb.Epochs[e].ValLoss {
					t.Fatalf("%v epoch %d: losses %v/%v vs %v/%v", act, e, ha.Epochs[e].TrainLoss, ha.Epochs[e].ValLoss, hb.Epochs[e].TrainLoss, hb.Epochs[e].ValLoss)
				}
			}
		}
	}
}

func TestFitLossErrors(t *testing.T) {
	n := gradNet(t, 2, []int{3}, 2, Tanh, Linear, false, 0)
	train := Data{X: [][]float64{{1, 2}}, Y: [][]float64{{1, 2}}}
	if _, err := Fit(context.Background(), n, train, Data{}, FitConfig{Loss: Huber{Delta: -1}}); err == nil {
		t.Error("no error for an invalid loss")
	}
	if _, err := Fit(context.Background(), n, train, Data{}, FitConfig{Loss: Quantile{Levels: []float64{0.1, 0.5, 0.9}}}); err == nil {
		t.Error("no error for three levels and two outputs")
	}
	short := Data{X: [][]float64{{1, 2}}, Y: [][]float64{{1}}}
	if _, err := Fit(context.Background(), n, short, Data{}, FitConfig{Loss: Huber{}}); err == nil {
		t.Error("no error for a short target")
	}
	if _, err := Fit(context.Background(), n, train, short, FitConfig{Loss: Huber{}}); err == nil {
		t.Error("no error for a short validation target")
	}
}

// curve is the true function of the regression quality tests.
func curve(x float64) float64 { return math.Sin(2*x) + 0.5*x }

// TestFitHuberIgnoresOutliers trains on data where one record in ten is an
// outlier far above the curve: squared error is pulled towards them, Huber
// stays close to the curve.
func TestFitHuberIgnoresOutliers(t *testing.T) {
	if testing.Short() {
		t.Skip("trains networks")
	}
	rng := rand.New(rand.NewPCG(33, 34))
	var train Data
	for range 800 {
		x := rng.Float64()*4 - 2
		y := curve(x) + 0.1*rng.NormFloat64()
		if rng.Float64() < 0.1 {
			y += 4 + 2*rng.Float64()
		}
		train.X, train.Y = append(train.X, []float64{x}), append(train.Y, []float64{y})
	}
	errOf := func(loss Loss) float64 {
		n := gradNet(t, 1, []int{32}, 1, Tanh, Linear, false, 0)
		if _, err := Fit(context.Background(), n, train, Data{}, FitConfig{Epochs: 150, LearningRate: 0.01, Rand: rand.New(rand.NewPCG(2, 2)), Loss: loss}); err != nil {
			t.Fatal(err)
		}
		var sum float64
		for i := range 100 {
			x := -1.9 + 3.8*float64(i)/99
			y, _ := n.Predict([]float64{x})
			sum += (y[0] - curve(x)) * (y[0] - curve(x))
		}
		return math.Sqrt(sum / 100)
	}
	squared, huber := errOf(nil), errOf(Huber{Delta: 0.5})
	t.Logf("distance to the curve: squared error %.3f, Huber %.3f", squared, huber)
	if huber > 0.2 || huber > squared/2 {
		t.Errorf("Huber is %.3f from the curve, squared error %.3f", huber, squared)
	}
}

// TestFitQuantileInterval trains one network with two outputs for the
// quantiles 0.1 and 0.9 on data whose noise grows with x; the interval must
// cover about 80 % of new records, and be wider where the noise is larger.
func TestFitQuantileInterval(t *testing.T) {
	if testing.Short() {
		t.Skip("trains networks")
	}
	rng := rand.New(rand.NewPCG(35, 36))
	draw := func(count int) Data {
		var d Data
		for range count {
			x := rng.Float64() * 2
			y := curve(x) + (0.1+0.4*x)*rng.NormFloat64()
			d.X, d.Y = append(d.X, []float64{x}), append(d.Y, []float64{y, y})
		}
		return d
	}
	train, val, test := draw(3000), draw(500), draw(4000)
	n := gradNet(t, 1, []int{32}, 2, Tanh, Linear, false, 0)
	if _, err := Fit(context.Background(), n, train, val, FitConfig{
		Epochs: 200, LearningRate: 0.01, Patience: 20, Rand: rand.New(rand.NewPCG(3, 3)),
		Loss: Quantile{Levels: []float64{0.1, 0.9}},
	}); err != nil {
		t.Fatal(err)
	}
	inside := 0
	var widths []float64
	for i, x := range test.X {
		p, _ := n.Predict(x)
		if p[0] <= test.Y[i][0] && test.Y[i][0] <= p[1] {
			inside++
		}
		widths = append(widths, p[1]-p[0])
	}
	coverage := float64(inside) / float64(len(test.X))
	low, _ := n.Predict([]float64{0.1})
	high, _ := n.Predict([]float64{1.9})
	sort.Float64s(widths)
	t.Logf("coverage %.3f, width at 0.1: %.2f, at 1.9: %.2f", coverage, low[1]-low[0], high[1]-high[0])
	if coverage < 0.75 || coverage > 0.85 {
		t.Errorf("an 80 %% interval covers %.3f of new records", coverage)
	}
	if high[1]-high[0] < 2*(low[1]-low[0]) {
		t.Errorf("the interval does not widen with the noise: %.2f at 0.1, %.2f at 1.9", low[1]-low[0], high[1]-high[0])
	}
	if widths[0] <= 0 {
		t.Errorf("the bounds cross: width %v", widths[0])
	}
}

// TestFitLossWeightedValidation checks that the validation loss with a
// Loss is the weighted mean of that loss.
func TestFitLossWeightedValidation(t *testing.T) {
	rng := rand.New(rand.NewPCG(37, 38))
	xs, ys := gradData(rng, 30, 2, 1, false)
	val := Data{X: xs[20:], Y: ys[20:], W: []float64{1, 2, 0, 1, 3, 1, 1, 2, 1, 1}}
	n := gradNet(t, 2, []int{4}, 1, Tanh, Sigmoid, false, 0)
	loss := Huber{Delta: 0.1}
	h, err := Fit(context.Background(), n, Data{X: xs[:20], Y: ys[:20]}, val, FitConfig{Epochs: 1, Rand: rand.New(rand.NewPCG(1, 1)), Loss: loss})
	if err != nil {
		t.Fatal(err)
	}
	var sum, total float64
	dy := make([]float64, 1)
	for i, x := range val.X {
		y, _ := n.Predict(x)
		sum += val.W[i] * loss.Loss(y, val.Y[i], dy)
		total += val.W[i]
	}
	if got, want := h.Epochs[0].ValLoss, sum/total; math.Abs(got-want) > 1e-12 {
		t.Fatalf("validation loss %v, want %v", got, want)
	}
}
