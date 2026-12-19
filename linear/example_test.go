package linear_test

import (
	"fmt"
	"math/rand/v2"

	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/linear"
	"github.com/breskos/gopher-learn/nn"
)

// Fit price = 3000 · rooms + 50 · area + 20000 and read the coefficients in
// the original units.
func ExampleFitRegression() {
	rng := rand.New(rand.NewPCG(1, 2))
	set := learn.NewSet(nn.Regression)
	set.Features = []string{"rooms", "area"}
	for range 500 {
		rooms, area := float64(1+rng.IntN(6)), 30+rng.Float64()*120
		price := 3000*rooms + 50*area + 20000 + rng.NormFloat64()
		_ = set.Add(learn.NewRegressionSample([]float64{rooms, area}, price))
	}
	reg, err := linear.FitRegression(set, linear.RegressionConfig{})
	if err != nil {
		panic(err)
	}
	for i, f := range reg.Features {
		fmt.Printf("%s: %.0f\n", f, reg.Weights[i])
	}
	fmt.Printf("bias: %.0f\n", reg.Bias)
	y, _ := reg.Predict([]float64{3, 80})
	fmt.Printf("3 rooms, 80 m²: %.0f\n", y)
	// Output:
	// rooms: 3000
	// area: 50
	// bias: 20000
	// 3 rooms, 80 m²: 33000
}

// Classify with a logistic regression and get class probabilities.
func ExampleFitLogistic() {
	rng := rand.New(rand.NewPCG(3, 4))
	set := learn.NewSet(nn.Classification)
	_ = set.AddClass("fail")
	_ = set.AddClass("pass")
	for range 400 {
		hours := rng.Float64() * 10
		label := "fail"
		if hours+rng.NormFloat64() > 5 {
			label = "pass"
		}
		_ = set.Add(learn.NewClassificationSample([]float64{hours}, label))
	}
	clf, err := linear.FitLogistic(set, linear.LogisticConfig{})
	if err != nil {
		panic(err)
	}
	for _, h := range []float64{2, 8} {
		label, _ := clf.Classify([]float64{h})
		p, _ := clf.Probabilities([]float64{h})
		fmt.Printf("%v hours: %s (p(%s) > 0.9: %v)\n", h, label, label, max(p[0], p[1]) > 0.9)
	}
	fmt.Println("converged:", clf.Converged)
	// Output:
	// 2 hours: fail (p(fail) > 0.9: true)
	// 8 hours: pass (p(pass) > 0.9: true)
	// converged: true
}
