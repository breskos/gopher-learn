package gbdt

import (
	"encoding/json"
	"math"
	"math/rand/v2"
	"testing"
)

// FuzzReadModel reads broken models: none that Validate accepts may make
// Predict, Contributions or SetCover panic or disagree with the trees.
func FuzzReadModel(f *testing.F) {
	rng := rand.New(rand.NewPCG(1, 1))
	gaps := shops(rng, 600, 8, []float64{1, -1, 2, 0, 3, -2, 1, 0}, false)
	for _, cfg := range []Config{{Trees: 3, MaxDepth: 3}, {Trees: 3, MaxDepth: 3, Categorical: []int{0}}, {Trees: 3, MaxDepth: 2, Monotone: []int{0, 1}}} {
		m, err := Fit(gaps, cfg)
		if err != nil {
			f.Fatal(err)
		}
		b, _ := json.Marshal(m)
		f.Add(b, 2.0, 0.5)
	}
	f.Fuzz(func(t *testing.T, data []byte, a, b float64) {
		var m Model
		if json.Unmarshal(data, &m) != nil || m.Validate() != nil || m.Inputs > 64 {
			return
		}
		x := make([]float64, m.Inputs)
		for i := range x {
			x[i] = []float64{a, b, math.NaN(), -a}[i%4]
		}
		out := make([]float64, m.Outputs)
		if err := m.ScoresInto(out, x); err != nil {
			t.Fatal(err)
		}
		want := append([]float64(nil), m.Base...)
		for i := range m.Trees {
			want[i%m.Outputs] += m.Trees[i].leaf(x)
		}
		for o := range out {
			if out[o] != want[o] && !(math.IsNaN(out[o]) && math.IsNaN(want[o])) {
				t.Fatalf("compiled %v, trees %v", out, want)
			}
		}
		_ = m.SetCover([][]float64{x}, nil)
		_, _, _ = m.Contributions(x, 0)
	})
}
