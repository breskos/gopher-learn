package onnx

import (
	"bytes"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/breskos/gopher-learn/gbdt"
	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-learn/persist"
)

func f32all(v []float64) []float64 {
	out := make([]float64, len(v))
	for i, x := range v {
		out[i] = f32(x)
	}
	return out
}

// TestRoundTripRandomNetworks exports random networks and checks that
// reading them gives the same layers, with the weights rounded to float32.
func TestRoundTripRandomNetworks(t *testing.T) {
	rng := rand.New(rand.NewPCG(11, 12))
	acts := []nn.Activation{nn.Sigmoid, nn.Tanh, nn.ReLU, nn.Linear}
	for i := range 60 {
		cfg := nn.Config{Inputs: 1 + rng.IntN(8), HiddenActivation: acts[rng.IntN(len(acts))], LayerNorm: rng.IntN(2) == 0, Rand: rand.New(rand.NewPCG(uint64(i), 1))}
		for range rng.IntN(4) {
			cfg.Hidden = append(cfg.Hidden, 1+rng.IntN(10))
		}
		if rng.IntN(2) == 0 {
			k := 2 + rng.IntN(4)
			for j := range k {
				cfg.Labels = append(cfg.Labels, fmt.Sprintf("class %d", j))
			}
			cfg.OutputActivation = nn.Softmax
		} else {
			cfg.Outputs = 1 + rng.IntN(3)
			cfg.OutputActivation = acts[rng.IntN(len(acts))]
		}
		net, err := nn.New(cfg)
		if err != nil {
			t.Fatal(err)
		}
		for _, l := range net.Layers {
			for j := range l.Biases {
				l.Biases[j] = rng.NormFloat64()
			}
			for j := range l.Gain {
				l.Gain[j], l.Shift[j] = 1+rng.NormFloat64()/3, rng.NormFloat64()/3
			}
		}
		var b bytes.Buffer
		if err := Network(&b, net); err != nil {
			t.Fatal(err)
		}
		got, err := ReadNetwork(&b)
		if err != nil {
			t.Fatalf("network %d: %v", i, err)
		}
		if len(got.Layers) != len(net.Layers) || !slices.Equal(got.Labels, net.Labels) {
			t.Fatalf("network %d: %d layers, labels %v", i, len(got.Layers), got.Labels)
		}
		for j, l := range net.Layers {
			g := got.Layers[j]
			if g.Inputs != l.Inputs || g.Outputs != l.Outputs || g.Activation != l.Activation || g.Norm != l.Norm ||
				!slices.Equal(g.Weights, f32all(l.Weights)) || !slices.Equal(g.Biases, f32all(l.Biases)) ||
				!slices.Equal(g.Gain, f32all(l.Gain)) || !slices.Equal(g.Shift, f32all(l.Shift)) {
				t.Fatalf("network %d layer %d differs", i, j)
			}
		}
	}
}

// TestRoundTripRandomTrees exports trees fitted on random data and checks
// that reading them gives the same trees, with the values rounded to
// float32.
func TestRoundTripRandomTrees(t *testing.T) {
	for i := range 12 {
		k := []int{0, 2, 3, 4}[i%4]
		var set *learn.Set
		if k == 0 {
			set = regSet(300, 2+i%4, uint64(i))
		} else {
			set = classSet(400, max(k, 2+i%4), k, uint64(i))
		}
		m, err := gbdt.Fit(set, gbdt.Config{Trees: 5 + i, MaxDepth: 1 + i%5, Seed: uint64(i)})
		if err != nil {
			t.Fatal(err)
		}
		var b bytes.Buffer
		if err := GBDT(&b, m); err != nil {
			t.Fatal(err)
		}
		got, err := ReadGBDT(&b)
		if err != nil {
			t.Fatal(err)
		}
		if got.Task != m.Task || got.Outputs != m.Outputs || len(got.Trees) != len(m.Trees) || !slices.Equal(got.Labels, m.Labels) ||
			!slices.Equal(got.Base, f32all(m.Base)) || got.Inputs != m.Inputs {
			t.Fatalf("model %d: task %v, outputs %d, %d trees", i, got.Task, got.Outputs, len(got.Trees))
		}
		for j, tr := range m.Trees {
			g := got.Trees[j]
			// gopher-learn trees are in preorder already, so the order of
			// the nodes is kept
			if !slices.Equal(g.Feature, tr.Feature) || !slices.Equal(g.Left, tr.Left) || !slices.Equal(g.Right, tr.Right) {
				t.Fatalf("model %d tree %d: other structure", i, j)
			}
			for n := range tr.Feature {
				// a threshold is the largest float64 that rounds to the
				// float32 threshold
				thr := g.Threshold[n]
				if tr.Feature[n] < 0 && g.Value[n] != f32(tr.Value[n]) ||
					tr.Feature[n] >= 0 && (f32(thr) != f32(tr.Threshold[n]) || f32(math.Nextafter(thr, math.Inf(1))) == f32(tr.Threshold[n])) {
					t.Fatalf("model %d tree %d node %d: other values", i, j, n)
				}
			}
		}
	}
}

// TestImportedModelWorks checks that a read model works like any other:
// it saves and loads as JSON, exports to ONNX again with the same result,
// and a network keeps learning.
func TestImportedModelWorks(t *testing.T) {
	for _, c := range foreignCases(t) {
		m, err := ReadModel(bytes.NewReader(c.file))
		if err != nil {
			continue
		}
		t.Run(c.name, func(t *testing.T) {
			var js bytes.Buffer
			if err := persist.WriteModel(&js, m); err != nil {
				t.Fatal(err)
			}
			loaded, err := persist.ReadModel(&js)
			if err != nil {
				t.Fatal(err)
			}
			var again bytes.Buffer
			if err := Model(&again, loaded); err != nil {
				t.Fatal(err)
			}
			second, err := ReadModel(&again)
			if err != nil {
				t.Fatal(err)
			}
			for _, x := range c.inputs[:20] {
				want, _ := predictModel(t, m, x)
				for _, mm := range []*model.Model{loaded, second} {
					got, _ := predictModel(t, mm, x)
					if d := relDiff(t, got, want); d > 1e-5 {
						t.Fatalf("got %v, want %v", got, want)
					}
				}
			}
			if !slices.Equal(second.Labels(), m.Labels()) || second.Learner() != m.Learner() || second.Target != m.Target {
				t.Fatalf("labels %v, learner %v, target %q after a second export", second.Labels(), second.Learner(), second.Target)
			}
			// Explanations need the feature means or tree covers, which an
			// ONNX file does not hold.
			_, err = m.Explain(record(m, c.inputs[0]))
			switch m.Learner() {
			case model.Trees:
				if !errors.Is(err, gbdt.ErrNoCover) {
					t.Fatalf("explain: %v", err)
				}
			default:
				if !errors.Is(err, model.ErrNoMeans) {
					t.Fatalf("explain: %v", err)
				}
			}
			// with a background of records it explains: the contributions
			// add up to the explained value
			var background []model.Record
			for _, x := range c.inputs {
				background = append(background, record(m, x))
			}
			if err := m.SetBackground(background); err != nil {
				t.Fatal(err)
			}
			for _, x := range c.inputs[:10] {
				e, err := m.Explain(record(m, x))
				if err != nil {
					t.Fatal(err)
				}
				sum := e.Base
				for _, ct := range e.Contributions {
					sum += ct.Value
				}
				if math.Abs(sum-e.Value) > 1e-6*(1+math.Abs(e.Value)) {
					t.Fatalf("base %v + contributions = %v, value %v", e.Base, sum, e.Value)
				}
			}
		})
	}
}

// TestImportedNetworkLearns trains a network read from ONNX further on raw
// records: the loss falls.
func TestImportedNetworkLearns(t *testing.T) {
	var file []byte
	for _, c := range foreignCases(t) {
		if c.name == "sklearn-mlp-binary" {
			file = c.file
		}
	}
	m, err := ReadModel(bytes.NewReader(file))
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(9, 9))
	var records []model.Record
	for range 400 {
		x := []float64{rng.NormFloat64(), rng.NormFloat64(), rng.NormFloat64()}
		label := "0"
		if x[0]+x[1] > 0 {
			label = "1"
		}
		r := record(m, x)
		r[m.Target] = label
		records = append(records, r)
	}
	accuracy := func() float64 {
		ev, err := m.Evaluate(records, 0)
		if err != nil {
			t.Fatal(err)
		}
		return ev.CorrectRatio()
	}
	before := accuracy()
	// what serve -learn does: train the network on encoded records
	var xs, ys [][]float64
	for _, r := range records {
		x, err := m.Encode(r)
		if err != nil {
			t.Fatal(err)
		}
		y := []float64{1, 0}
		if r[m.Target] == "1" {
			y = []float64{0, 1}
		}
		xs, ys = append(xs, x), append(ys, y)
	}
	for range 200 {
		if _, err := m.Network.TrainBatch(xs, ys, 0.1); err != nil {
			t.Fatal(err)
		}
	}
	after := accuracy()
	t.Logf("accuracy %.3f → %.3f", before, after)
	if after <= before || after < 0.9 {
		t.Fatalf("accuracy %.3f → %.3f", before, after)
	}
}

// TestRoundsDownTo checks x ≤ roundsDownTo(v) ⇔ float32(x) ≤ v, also for
// inputs halfway between two float32 values.
func TestRoundsDownTo(t *testing.T) {
	rng := rand.New(rand.NewPCG(13, 14))
	for i := range 200000 {
		v := float32(rng.NormFloat64() * math.Pow(10, float64(rng.IntN(10)-5)))
		if i%1000 == 0 {
			v = []float32{0, math.MaxFloat32, -math.MaxFloat32, math.SmallestNonzeroFloat32}[i/1000%4]
		}
		lo := float64(math.Nextafter32(v, float32(math.Inf(-1))))
		hi := float64(math.Nextafter32(v, float32(math.Inf(1))))
		if math.IsInf(hi, 1) {
			hi = math.Ldexp(1, 128)
		}
		thr := roundsDownTo(v)
		for _, x := range []float64{(lo + float64(v)) / 2, (float64(v) + hi) / 2, float64(v), thr, math.Nextafter(thr, math.Inf(1)),
			float64(v) + (hi-float64(v))*rng.Float64(), lo + (float64(v)-lo)*rng.Float64()} {
			if (x <= thr) != (float32(x) <= v) {
				t.Fatalf("v %v, x %v: x ≤ %v is %v, float32(x) ≤ v is %v", v, x, thr, x <= thr, float32(x) <= v)
			}
		}
	}
}

// TestRoundTripBatchNorm exports networks with batch normalization and
// checks that reading them, with the normalization folded into the
// weights, predicts as the networks do.
func TestRoundTripBatchNorm(t *testing.T) {
	for _, bn := range []nn.BatchNorm{{}, {Inputs: true, RMax: 3, DMax: 5}} {
		net, err := nn.New(nn.Config{Inputs: 3, Hidden: []int{8, 5}, Outputs: 2, HiddenActivation: nn.Tanh, OutputActivation: nn.Sigmoid, BatchNorm: &bn, Rand: rand.New(rand.NewPCG(1, 2))})
		if err != nil {
			t.Fatal(err)
		}
		rng := rand.New(rand.NewPCG(3, 4))
		for range 30 {
			var xs, ys [][]float64
			for range 16 {
				x := []float64{rng.NormFloat64() * 4, rng.NormFloat64() + 2, rng.Float64()}
				xs, ys = append(xs, x), append(ys, []float64{x[2], 1 - x[2]})
			}
			if _, err := net.TrainBatch(xs, ys, 0.5); err != nil {
				t.Fatal(err)
			}
		}
		var b bytes.Buffer
		if err := Network(&b, net); err != nil {
			t.Fatal(err)
		}
		got, err := ReadNetwork(&b)
		if err != nil {
			t.Fatalf("inputs %v: %v", bn.Inputs, err)
		}
		for range 20 {
			x := []float64{rng.NormFloat64() * 4, rng.NormFloat64() + 2, rng.Float64()}
			want, _ := net.Predict(x)
			y, _ := got.Predict(x)
			for o := range want {
				if math.Abs(y[o]-want[o]) > 1e-5 {
					t.Fatalf("inputs %v: %v, want %v", bn.Inputs, y, want)
				}
			}
		}
	}
}
