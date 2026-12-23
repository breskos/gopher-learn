package anomaly_test

import (
	"fmt"
	"math/rand/v2"

	"github.com/breskos/gopher-learn/anomaly"
)

// A detector learns readings of two sensors one at a time and flags the
// one that does not fit.
func Example() {
	d, err := anomaly.New(2, anomaly.Config{})
	if err != nil {
		panic(err)
	}
	rng := rand.New(rand.NewPCG(1, 2))
	for range 600 {
		temperature := 20 + rng.NormFloat64()
		_ = d.Learn([]float64{temperature, 2*temperature + rng.NormFloat64()})
	}
	for _, x := range [][]float64{{20, 40}, {21, 42}, {20, 55}} {
		s, _ := d.Score(x)
		fmt.Printf("%v: score %.2f, anomaly %v\n", x, s, s > d.Threshold())
	}
	// Output:
	// [20 40]: score 0.10, anomaly false
	// [21 42]: score 0.45, anomaly false
	// [20 55]: score 1.00, anomaly true
}
