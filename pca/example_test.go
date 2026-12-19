package pca_test

import (
	"fmt"
	"math/rand/v2"

	"github.com/breskos/gopher-learn/pca"
)

// Ten sensors that measure two underlying quantities compress to two
// components without losing information.
func Example() {
	rng := rand.New(rand.NewPCG(1, 2))
	var points [][]float64
	for range 1000 {
		temp, load := rng.NormFloat64(), rng.NormFloat64()
		x := make([]float64, 10)
		for j := range x {
			x[j] = float64(j+1)*temp + float64(10-j)*load + 0.01*rng.NormFloat64()
		}
		points = append(points, x)
	}
	p, err := pca.Fit(points, pca.Config{MinExplained: 0.99})
	if err != nil {
		panic(err)
	}
	z, _ := p.Transform(points[0])
	back, _ := p.Inverse(z)
	worst := 0.0
	for j := range back {
		worst = max(worst, abs(back[j]-points[0][j]))
	}
	fmt.Println("components:", len(p.Components))
	fmt.Printf("explained: %.3f\n", p.ExplainedRatio()[0]+p.ExplainedRatio()[1])
	fmt.Println("reconstruction error below 0.05:", worst < 0.05)
	// Output:
	// components: 2
	// explained: 1.000
	// reconstruction error below 0.05: true
}

func abs(x float64) float64 { return max(x, -x) }
