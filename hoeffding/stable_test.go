package hoeffding

import (
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-learn/nn"
)

// TestForestStable replaces no tree on a stream without drift once the
// trees have grown: the detectors react to a rising error only.
func TestForestStable(t *testing.T) {
	for _, task := range []nn.Task{nn.Classification, nn.Regression} {
		cfg := DefaultForestConfig(task, 5, []string{"a", "b", "c"})
		if task == nn.Regression {
			cfg = DefaultForestConfig(task, 10, nil)
		}
		cfg.Seed = 1
		f, _ := NewForest(cfg)
		rng := rand.New(rand.NewPCG(2, 3))
		var grown int
		for i := range 30000 {
			s := boxes(rng, 0.05)
			if task == nn.Regression {
				s = friedman(rng)
			}
			if err := f.Learn(s); err != nil {
				t.Fatal(err)
			}
			if i == 10000 {
				grown = f.Replaced
			}
		}
		t.Logf("%v: %d replaced while growing, %d after", task, grown, f.Replaced-grown)
		if f.Replaced-grown > 1 {
			t.Errorf("%v: %d trees replaced on a stable stream", task, f.Replaced-grown)
		}
	}
}
