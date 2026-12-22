// Command custom-loss trains networks with losses other than squared error:
// Huber against outliers, quantiles for a prediction interval, a policy
// gradient for a contextual bandit, and gradients with respect to the
// inputs to see which input a network relies on. It needs no data files.
package main

import (
	"context"
	"fmt"
	"log"
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-learn/nn"
)

func main() {
	outliers()
	interval()
	bandit()
	saliency()
}

// curve is the function behind the data of the first two parts.
func curve(x float64) float64 { return math.Sin(2*x) + 0.5*x }

func network(inputs int, hidden []int, outputs int, out nn.Activation, seed uint64) *nn.Network {
	n, err := nn.New(nn.Config{
		Inputs: inputs, Hidden: hidden, Outputs: outputs,
		HiddenActivation: nn.Tanh, OutputActivation: out,
		Rand: rand.New(rand.NewPCG(seed, seed)),
	})
	if err != nil {
		log.Fatal(err)
	}
	return n
}

// outliers trains on measurements of which one in ten is far too high, for
// example a sensor that sometimes reports garbage.
func outliers() {
	rng := rand.New(rand.NewPCG(1, 1))
	var train nn.Data
	for range 800 {
		x := rng.Float64()*4 - 2
		y := curve(x) + 0.1*rng.NormFloat64()
		if rng.Float64() < 0.1 {
			y += 4 + 2*rng.Float64()
		}
		train.X, train.Y = append(train.X, []float64{x}), append(train.Y, []float64{y})
	}
	fmt.Println("1. Outliers: 10 % of the targets are 4 to 6 too high")
	for _, c := range []struct {
		name string
		loss nn.Loss
	}{
		{"squared error (default)", nil},
		{"absolute error", nn.AbsoluteError{}},
		{"Huber, delta 0.5", nn.Huber{Delta: 0.5}},
	} {
		n := network(1, []int{32}, 1, nn.Linear, 2)
		if _, err := nn.Fit(context.Background(), n, train, nn.Data{}, nn.FitConfig{
			Epochs: 150, Rand: rand.New(rand.NewPCG(3, 3)), Loss: c.loss,
		}); err != nil {
			log.Fatal(err)
		}
		var sum float64
		for i := range 100 {
			x := -1.9 + 3.8*float64(i)/99
			y, _ := n.Predict([]float64{x})
			sum += (y[0] - curve(x)) * (y[0] - curve(x))
		}
		fmt.Printf("   %-24s distance to the true curve %.3f\n", c.name, math.Sqrt(sum/100))
	}
}

// interval trains one network with two outputs for the quantiles 0.1 and
// 0.9 on data whose noise grows with x.
func interval() {
	rng := rand.New(rand.NewPCG(4, 4))
	draw := func(count int) nn.Data {
		var d nn.Data
		for range count {
			x := rng.Float64() * 2
			y := curve(x) + (0.1+0.4*x)*rng.NormFloat64()
			d.X, d.Y = append(d.X, []float64{x}), append(d.Y, []float64{y, y})
		}
		return d
	}
	train, val, test := draw(3000), draw(500), draw(10000)
	n := network(1, []int{32}, 2, nn.Linear, 5)
	if _, err := nn.Fit(context.Background(), n, train, val, nn.FitConfig{
		Epochs: 200, Patience: 20, Rand: rand.New(rand.NewPCG(6, 6)),
		Loss: nn.Quantile{Levels: []float64{0.1, 0.9}},
	}); err != nil {
		log.Fatal(err)
	}
	inside := 0
	for i, x := range test.X {
		p, _ := n.Predict(x)
		if p[0] <= test.Y[i][0] && test.Y[i][0] <= p[1] {
			inside++
		}
	}
	fmt.Println("\n2. Interval: one network learns the quantiles 0.1 and 0.9")
	fmt.Printf("   %.1f %% of 10,000 new records lie inside the 80 %% interval\n", 100*float64(inside)/float64(len(test.X)))
	for _, x := range []float64{0.1, 1.0, 1.9} {
		p, _ := n.Predict([]float64{x})
		sd := 0.1 + 0.4*x
		fmt.Printf("   x = %.1f: [%5.2f, %5.2f], width %.2f (true width %.2f)\n", x, p[0], p[1], p[1]-p[0], 2*1.2816*sd)
	}
}

// bandit learns which of three offers to show to two kinds of visitors,
// from clicks only: the policy gradient through TrainBatchGradient.
func bandit() {
	clicks := [2][3]float64{{0.02, 0.05, 0.09}, {0.08, 0.03, 0.01}} // per kind of visitor and offer
	policy := network(2, []int{8}, 3, nn.Softmax, 7)
	rng := rand.New(rand.NewPCG(8, 8))
	step := nn.Step{Optimizer: nn.DefaultAdam(), LearningRate: 0.02, Rand: rng}
	const batch = 256
	xs := make([][]float64, batch)
	offers := make([]int, batch)
	rewards := make([]float64, batch)
	fmt.Println("\n3. Bandit: a softmax policy learns from clicks (policy gradient)")
	var rate float64
	from, ends := 1, []int{10, 30, 100, 400}
	for round := 1; round <= 400; round++ {
		var mean float64
		for k := range batch {
			kind := rng.IntN(2)
			xs[k] = []float64{float64(1 - kind), float64(kind)}
			probs, _ := policy.Predict(xs[k])
			offers[k] = draw(rng, probs)
			rewards[k] = 0
			if rng.Float64() < clicks[kind][offers[k]] {
				rewards[k] = 1
			}
			mean += rewards[k] / batch
		}
		// The loss is −advantage·log π(offer); at the logits of a softmax its
		// gradient is −advantage·(onehot(offer) − π).
		grad := func(k int, y, dz []float64) float64 {
			adv := rewards[k] - mean
			for o := range dz {
				dz[o] = adv * y[o]
			}
			dz[offers[k]] -= adv
			return -adv * math.Log(max(y[offers[k]], 1e-15))
		}
		if _, err := policy.TrainBatchGradient(xs, grad, step); err != nil {
			log.Fatal(err)
		}
		rate += mean
		if round == ends[0] {
			fmt.Printf("   rounds %3d to %3d: click rate %.3f\n", from, round, rate/float64(round-from+1))
			from, ends, rate = round+1, ends[1:], 0
		}
	}
	for kind, name := range []string{"visitor A", "visitor B"} {
		probs, _ := policy.Predict([]float64{float64(1 - kind), float64(kind)})
		fmt.Printf("   %s: offers shown with %.2f, %.2f, %.2f (best: offer %d)\n", name, probs[0], probs[1], probs[2], best(clicks[kind][:]))
	}
	fmt.Printf("   best possible click rate %.3f, random offers %.3f\n", (0.09+0.08)/2, (0.02+0.05+0.09+0.08+0.03+0.01)/6)
}

func draw(rng *rand.Rand, probs []float64) int {
	u := rng.Float64()
	for i, p := range probs {
		if u < p {
			return i
		}
		u -= p
	}
	return len(probs) - 1
}

func best(v []float64) int {
	b := 0
	for i := range v {
		if v[i] > v[b] {
			b = i
		}
	}
	return b
}

// saliency trains a network on a target that depends strongly on the first
// input, weakly on the second and not at all on the third, and asks how the
// prediction reacts to each input.
func saliency() {
	rng := rand.New(rand.NewPCG(9, 9))
	var train nn.Data
	for range 2000 {
		x := []float64{rng.NormFloat64(), rng.NormFloat64(), rng.NormFloat64()}
		train.X, train.Y = append(train.X, x), append(train.Y, []float64{2*x[0] + 0.3*x[1]})
	}
	n := network(3, []int{16}, 1, nn.Linear, 10)
	if _, err := nn.Fit(context.Background(), n, train, nn.Data{}, nn.FitConfig{Epochs: 50, Rand: rand.New(rand.NewPCG(11, 11))}); err != nil {
		log.Fatal(err)
	}
	grads, _, err := n.InputGradients(train.X[:500], func(_ int, _, dz []float64) float64 {
		dz[0] = 1 // the gradient of the prediction itself
		return 0
	})
	if err != nil {
		log.Fatal(err)
	}
	mean := make([]float64, 3)
	for _, g := range grads {
		for j, v := range g {
			mean[j] += math.Abs(v) / float64(len(grads))
		}
	}
	fmt.Println("\n4. Saliency: target 2·x1 + 0.3·x2, x3 is noise")
	fmt.Printf("   mean |∂prediction/∂x|: x1 %.2f, x2 %.2f, x3 %.2f\n", mean[0], mean[1], mean[2])
}
