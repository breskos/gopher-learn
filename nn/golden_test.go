package nn

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"flag"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"runtime"
	"testing"
)

// updateGolden rewrites testdata/golden.json: go test ./nn -run TestGolden -update.
var updateGolden = flag.Bool("update", false, "rewrite the golden files of nn")

// goldenCase is a network shape whose training is recorded bit for bit.
type goldenCase struct {
	name string
	cfg  Config
}

func goldenCases() []goldenCase {
	return []goldenCase{
		{"small-sigmoid", Config{Inputs: 3, Hidden: []int{5}, Outputs: 2}},
		{"relu-softmax-dropout", Config{Inputs: 8, Hidden: []int{16, 16}, Labels: []string{"a", "b", "c"}, HiddenActivation: ReLU, OutputActivation: Softmax, Dropout: 0.1}},
		{"tanh-layernorm-linear", Config{Inputs: 12, Hidden: []int{32}, Outputs: 1, HiddenActivation: Tanh, OutputActivation: Linear, LayerNorm: true}},
		{"large-relu-layernorm-softmax", Config{Inputs: 64, Hidden: []int{256, 128}, Labels: []string{"a", "b", "c", "d"}, HiddenActivation: ReLU, OutputActivation: Softmax, LayerNorm: true, Dropout: 0.05}},
		{"large-linear", Config{Inputs: 96, Hidden: []int{192}, Outputs: 3, HiddenActivation: ReLU, OutputActivation: Linear}},
	}
}

// goldenHash records the bits of every float the run produces.
type goldenHash struct{ h []byte }

func (g *goldenHash) add(vs ...[]float64) {
	for _, v := range vs {
		for _, x := range v {
			g.h = binary.LittleEndian.AppendUint64(g.h, math.Float64bits(x))
		}
	}
}

func (g *goldenHash) network(n *Network) {
	for _, l := range n.Layers {
		g.add(l.Weights, l.Biases, l.Gain, l.Shift)
	}
}

func (g *goldenHash) sum() string {
	s := sha256.Sum256(g.h)
	return hex.EncodeToString(s[:])
}

// goldenRun trains a network of the case with every training method and
// returns the hash of the weights, losses, predictions and gradients.
func goldenRun(t *testing.T, c goldenCase, workers int) string {
	t.Helper()
	cfg := c.cfg
	cfg.Rand = rand.New(rand.NewPCG(7, 11))
	n, err := New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	data := rand.New(rand.NewPCG(3, 5))
	batch := func(size int) ([][]float64, [][]float64) {
		xs, ys := make([][]float64, size), make([][]float64, size)
		for k := range xs {
			xs[k] = make([]float64, cfg.Inputs)
			for j := range xs[k] {
				xs[k][j] = data.NormFloat64()
			}
			ys[k] = make([]float64, n.OutputSize())
			if cfg.OutputActivation == Softmax {
				ys[k][data.IntN(len(ys[k]))] = 1
			} else {
				for j := range ys[k] {
					ys[k][j] = data.Float64()
				}
			}
		}
		return xs, ys
	}
	var g goldenHash
	drop := rand.New(rand.NewPCG(13, 17))
	adam := DefaultAdam()
	for range 4 {
		xs, ys := batch(16)
		loss, err := n.TrainBatchWith(xs, ys, Step{Optimizer: adam, LearningRate: 0.01, WeightDecay: 1e-3, ClipNorm: 5, Workers: workers, Rand: drop})
		if err != nil {
			t.Fatal(err)
		}
		g.add([]float64{loss})
	}
	for range 2 {
		xs, _ := batch(9)
		loss, err := n.TrainBatchGradient(xs, func(k int, y, dz []float64) float64 {
			var l float64
			for o, v := range y {
				d := v - float64(k%3)/3
				dz[o] = d * 0.5
				l += d * d
			}
			return l
		}, Step{Optimizer: SGD(), LearningRate: 0.05, Workers: workers, Rand: drop})
		if err != nil {
			t.Fatal(err)
		}
		g.add([]float64{loss})
	}
	{
		xs, ys := batch(12)
		ws := make([]float64, len(xs))
		for k := range ws {
			ws[k] = float64(k%4) * 0.5
		}
		loss, err := n.TrainBatchWeighted(xs, ys, ws, Step{Optimizer: Momentum(0.9), LearningRate: 0.02, Workers: workers, Rand: drop})
		if err != nil {
			t.Fatal(err)
		}
		g.add([]float64{loss})
	}
	g.network(n)
	xs, ys := batch(70) // more than one chunk of Loss and InputGradients
	loss, err := n.Loss(xs, ys)
	if err != nil {
		t.Fatal(err)
	}
	g.add([]float64{loss})
	for _, x := range xs[:5] {
		y, err := n.Predict(x)
		if err != nil {
			t.Fatal(err)
		}
		g.add(y)
	}
	grads, gl, err := n.InputGradients(xs, func(k int, y, dz []float64) float64 {
		dz[k%len(dz)] = 1
		return y[k%len(y)]
	})
	if err != nil {
		t.Fatal(err)
	}
	g.add([]float64{gl})
	g.add(grads...)
	target := n.Clone()
	xs, ys = batch(8)
	if _, err := n.TrainBatchWith(xs, ys, Step{Optimizer: SGD(), LearningRate: 0.1, Workers: workers, Rand: drop}); err != nil {
		t.Fatal(err)
	}
	if err := target.Blend(n, 0.3); err != nil {
		t.Fatal(err)
	}
	g.network(target)
	return g.sum()
}

// TestGolden checks that training, prediction, InputGradients and Blend
// compute the same bits as v0.20.0 (whose nn computes as v0.15.0), for
// every number of workers. testdata/golden.json holds the hashes per
// architecture. Networks without the options added later must
// never change.
func TestGolden(t *testing.T) {
	path := filepath.Join("testdata", "golden.json")
	got := map[string]string{}
	for _, c := range goldenCases() {
		ref := ""
		for _, workers := range []int{1, 3, 0} {
			h := goldenRun(t, c, workers)
			if ref == "" {
				ref = h
			} else if h != ref {
				t.Errorf("%s: %d workers give other bits than 1", c.name, workers)
			}
		}
		got[c.name] = ref
	}
	// The bits depend on the architecture (arm64 fuses multiply-adds) and
	// on the race detector, which compiles the arithmetic differently.
	if raceEnabled {
		t.Skip("the race detector computes other bits; only the workers are compared")
	}
	all := map[string]map[string]string{}
	if b, err := os.ReadFile(path); err == nil {
		if err := json.Unmarshal(b, &all); err != nil {
			t.Fatal(err)
		}
	}
	if *updateGolden {
		all[runtime.GOARCH] = got
		b, _ := json.MarshalIndent(all, "", "  ")
		if err := os.WriteFile(path, append(b, '\n'), 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	want, ok := all[runtime.GOARCH]
	if !ok {
		t.Skipf("no reference bits for %s; record them with v0.20.0: go test ./nn -run TestGolden -update", runtime.GOARCH)
	}
	for name, h := range got {
		if want[name] != h {
			t.Errorf("%s: the bits changed (%s, want %s)", name, h, want[name])
		}
	}
	if len(want) != len(got) {
		t.Errorf("%d cases recorded, %d run", len(want), len(got))
	}
}
