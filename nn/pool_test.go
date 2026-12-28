package nn

import (
	"math/rand/v2"
	"runtime"
	"sync"
	"testing"
	"time"
)

// poolNet returns a network whose layers run on several goroutines with a
// batch of b, and the batch.
func poolNet(t testing.TB, seed uint64, b int) (*Network, [][]float64, [][]float64) {
	t.Helper()
	n, err := New(Config{Inputs: 23, Hidden: []int{256, 256}, Outputs: 2, HiddenActivation: ReLU, OutputActivation: Linear, Rand: rand.New(rand.NewPCG(seed, 1))})
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(seed, 2))
	xs, ys := make([][]float64, b), make([][]float64, b)
	for k := range xs {
		xs[k], ys[k] = make([]float64, 23), []float64{rng.Float64(), rng.Float64()}
		for j := range xs[k] {
			xs[k][j] = rng.NormFloat64()
		}
	}
	return n, xs, ys
}

func TestPoolNoAllocations(t *testing.T) {
	if raceEnabled {
		t.Skip("the race detector allocates")
	}
	n, xs, ys := poolNet(t, 1, 64)
	step := Step{Optimizer: DefaultAdam(), LearningRate: 1e-3, Workers: 4}
	grad := func(k int, y, dz []float64) float64 {
		dz[0] = y[0] - ys[k][0]
		return 0.5 * dz[0] * dz[0]
	}
	for name, fn := range map[string]func(){
		"TrainBatchWith":     func() { _, _ = n.TrainBatchWith(xs, ys, step) },
		"TrainBatchGradient": func() { _, _ = n.TrainBatchGradient(xs, grad, step) },
	} {
		fn() // warm up: buffers, optimizer state, workers
		if a := testing.AllocsPerRun(20, fn); a != 0 {
			t.Errorf("%s: %v allocations per update with 4 workers", name, a)
		}
	}
}

func TestPoolBoundedGoroutines(t *testing.T) {
	n, xs, ys := poolNet(t, 1, 64)
	step := Step{Optimizer: SGD(), LearningRate: 1e-3, Workers: 4}
	if _, err := n.TrainBatchWith(xs, ys, step); err != nil {
		t.Fatal(err)
	}
	runtime.GC()
	before := runtime.NumGoroutine()
	for i := range 200 {
		m, xs, ys := poolNet(t, uint64(i), 16)
		if _, err := m.TrainBatchWith(xs, ys, step); err != nil {
			t.Fatal(err)
		}
	}
	var after int
	for range 50 { // goroutines of the test framework may still end
		runtime.GC()
		if after = runtime.NumGoroutine(); after <= before {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if after > before {
		t.Fatalf("%d goroutines before 200 networks, %d after", before, after)
	}
}

// TestPoolParallelNetworks trains networks on several goroutines at once,
// which share the workers, and compares them with sequential training.
func TestPoolParallelNetworks(t *testing.T) {
	const nets = 6
	train := func(seed uint64) *Network {
		n, xs, ys := poolNet(t, seed, 32)
		step := Step{Optimizer: DefaultAdam(), LearningRate: 1e-3, Workers: 3}
		for range 5 {
			if _, err := n.TrainBatchWith(xs, ys, step); err != nil {
				t.Error(err)
			}
		}
		return n
	}
	want := make([]*Network, nets)
	for i := range want {
		want[i] = train(uint64(i))
	}
	got := make([]*Network, nets)
	var wg sync.WaitGroup
	for i := range got {
		wg.Add(1)
		go func() {
			defer wg.Done()
			got[i] = train(uint64(i))
		}()
	}
	wg.Wait()
	for i := range got {
		for l := range got[i].Layers {
			for j, w := range got[i].Layers[l].Weights {
				if w != want[i].Layers[l].Weights[j] {
					t.Fatalf("network %d, layer %d: weight %d differs", i, l, j)
				}
			}
		}
	}
}
