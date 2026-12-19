package cluster_test

import (
	"fmt"
	"math/rand/v2"

	"github.com/breskos/gopher-learn/cluster"
)

// Find three groups of customers by visits per month and basket size.
func Example() {
	rng := rand.New(rand.NewPCG(1, 2))
	centers := [][]float64{{2, 20}, {8, 30}, {15, 90}}
	var points [][]float64
	for i := range 300 {
		c := centers[i%3]
		points = append(points, []float64{c[0] + rng.NormFloat64(), c[1] + 3*rng.NormFloat64()})
	}
	m, labels, err := cluster.Fit(points, cluster.Config{K: 3, Rand: rand.New(rand.NewPCG(3, 4))})
	if err != nil {
		panic(err)
	}
	a, _ := m.Predict([]float64{15, 85})
	b, _ := m.Predict([]float64{14, 95})
	fmt.Println("clusters:", len(m.Centroids), "converged:", m.Converged)
	fmt.Println("similar customers share a cluster:", a == b, a == labels[2])
	// Output:
	// clusters: 3 converged: true
	// similar customers share a cluster: true true
}

// Choose the number of clusters with the silhouette coefficient.
func ExampleSilhouette() {
	rng := rand.New(rand.NewPCG(5, 6))
	var points [][]float64
	for i := range 200 {
		x := float64(i%2) * 10 // two groups
		points = append(points, []float64{x + rng.NormFloat64(), rng.NormFloat64()})
	}
	best, bestK := -1.0, 0
	for k := 2; k <= 5; k++ {
		_, labels, _ := cluster.Fit(points, cluster.Config{K: k, Rand: rand.New(rand.NewPCG(7, 8))})
		if s, _ := cluster.Silhouette(points, labels); s > best {
			best, bestK = s, k
		}
	}
	fmt.Println("best k:", bestK)
	// Output:
	// best k: 2
}
