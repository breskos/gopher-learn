package hoeffding_test

import (
	"fmt"
	"math/rand/v2"

	"github.com/breskos/gopher-learn/hoeffding"
	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/nn"
)

// A Hoeffding tree learns a stream one sample at a time: it predicts every
// sample before it learns it (test then train), so the accuracy is
// measured on samples it has not seen.
func Example() {
	rng := rand.New(rand.NewPCG(1, 1))
	tree, err := hoeffding.New(hoeffding.DefaultConfig(nn.Classification, 2, []string{"low", "high"}))
	if err != nil {
		panic(err)
	}
	correct := 0
	for i := range 20_000 {
		x := []float64{rng.Float64(), rng.Float64()}
		label := "low"
		if x[0]+x[1] > 1 {
			label = "high"
		}
		p, err := tree.Predict(x)
		if err != nil {
			panic(err)
		}
		if i >= 10_000 && (p[1] > p[0]) == (label == "high") {
			correct++
		}
		if err := tree.Learn(&learn.Sample{Vector: x, Label: label}); err != nil {
			panic(err)
		}
	}
	fmt.Printf("accuracy on the last 10,000 samples before learning them: %.2f\n", float64(correct)/10_000)
	fmt.Println("the tree has split:", tree.Depth() > 0)
	// Output:
	// accuracy on the last 10,000 samples before learning them: 0.96
	// the tree has split: true
}

// An adaptive random forest replaces a tree whose errors rise after a
// drift. Here the rule flips after 10,000 samples.
func ExampleForest() {
	rng := rand.New(rand.NewPCG(2, 2))
	forest, err := hoeffding.NewForest(hoeffding.DefaultForestConfig(nn.Classification, 2, []string{"a", "b"}))
	if err != nil {
		panic(err)
	}
	replaced, correct := 0, 0
	for i := range 20_000 {
		x := []float64{rng.Float64(), rng.Float64()}
		b := x[0] > 0.5
		if i >= 10_000 {
			b = !b // the concept changes
		}
		label := map[bool]string{false: "a", true: "b"}[b]
		r, err := forest.LearnResult(&learn.Sample{Vector: x, Label: label})
		if err != nil {
			panic(err)
		}
		replaced += r.Replaced
		if i >= 15_000 && (r.Output[1] > r.Output[0]) == b {
			correct++
		}
	}
	fmt.Println("trees replaced after the drift:", replaced > 0)
	fmt.Printf("accuracy on the last 5,000 samples: %.2f\n", float64(correct)/5_000)
	// Output:
	// trees replaced after the drift: true
	// accuracy on the last 5,000 samples: 1.00
}
