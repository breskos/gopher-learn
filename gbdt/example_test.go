package gbdt_test

import (
	"fmt"
	"math/rand/v2"

	"github.com/breskos/gopher-learn/gbdt"
	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/nn"
)

func Example() {
	// Is a machine about to fail? Two sensors, a nonlinear rule.
	rng := rand.New(rand.NewPCG(1, 1))
	set := learn.NewSet(nn.Classification)
	_ = set.AddClass("ok")
	_ = set.AddClass("fail")
	set.Features = []string{"temperature", "vibration", "noise"}
	for range 2000 {
		x := []float64{60 + 40*rng.Float64(), 5 * rng.Float64(), rng.NormFloat64()}
		label := "ok"
		if x[0] > 85 && x[1] > 2 || x[1] > 4.5 {
			label = "fail"
		}
		_ = set.Add(learn.NewClassificationSample(x, label))
	}
	train, test, _ := set.Split(0.8, rng)

	m, err := gbdt.Fit(train, gbdt.Config{Trees: 100, Seed: 1})
	if err != nil {
		panic(err)
	}
	e, _ := m.Evaluate(test, 0)
	fmt.Printf("accuracy above 98 %%: %v\n", e.CorrectRatio() > 0.98)
	label, _ := m.Classify([]float64{95, 3.5, 0})
	fmt.Println("95 °C, vibration 3.5:", label)
	fmt.Println("most important:", m.Importance()[0].Name)
	// Output:
	// accuracy above 98 %: true
	// 95 °C, vibration 3.5: fail
	// most important: vibration
}
