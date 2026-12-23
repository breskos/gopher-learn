package hoeffding

import (
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/nn"
)

func grown(b *testing.B, forest bool) (learner, []*learn.Sample) {
	b.Helper()
	rng := rand.New(rand.NewPCG(1, 2))
	var l learner
	if forest {
		cfg := DefaultForestConfig(nn.Classification, 5, []string{"a", "b", "c"})
		cfg.Seed = 1
		l, _ = NewForest(cfg)
	} else {
		l, _ = New(DefaultConfig(nn.Classification, 5, []string{"a", "b", "c"}))
	}
	for range 20000 {
		if err := l.Learn(boxes(rng, 0.05)); err != nil {
			b.Fatal(err)
		}
	}
	samples := make([]*learn.Sample, 1024)
	for i := range samples {
		samples[i] = boxes(rng, 0.05)
	}
	return l, samples
}

func BenchmarkLearn(b *testing.B) {
	for _, c := range []struct {
		name   string
		forest bool
	}{{"tree", false}, {"forest", true}} {
		b.Run(c.name, func(b *testing.B) {
			l, samples := grown(b, c.forest)
			b.ResetTimer()
			for i := range b.N {
				if err := l.Learn(samples[i%len(samples)]); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkPredict(b *testing.B) {
	for _, c := range []struct {
		name   string
		forest bool
	}{{"tree", false}, {"forest", true}} {
		b.Run(c.name, func(b *testing.B) {
			l, samples := grown(b, c.forest)
			b.ResetTimer()
			for i := range b.N {
				if _, err := l.Predict(samples[i%len(samples)].Vector); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
