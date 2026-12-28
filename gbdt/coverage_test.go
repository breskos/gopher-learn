package gbdt

import (
	"errors"
	"math"
	"math/rand/v2"
	"sync/atomic"
	"testing"

	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/nn"
)

func smallSet(t *testing.T, task nn.Task, classes int) *learn.Set {
	t.Helper()
	rng := rand.New(rand.NewPCG(1, 2))
	s := learn.NewSet(task)
	for c := range classes {
		if err := s.AddClass(string(rune('a' + c))); err != nil {
			t.Fatal(err)
		}
	}
	for i := range 60 {
		x := []float64{rng.Float64(), rng.Float64()}
		var err error
		if task == nn.Regression {
			err = s.Add(learn.NewRegressionSample(x, x[0]+x[1]))
		} else {
			err = s.Add(learn.NewClassificationSample(x, string(rune('a'+i%classes))))
		}
		if err != nil {
			t.Fatal(err)
		}
	}
	return s
}

func smallModel(t *testing.T, set *learn.Set) *Model {
	t.Helper()
	m, err := Fit(set, Config{Trees: 3, MaxDepth: 2})
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func TestParallelChunks(t *testing.T) {
	var sum atomic.Int64
	parallel(10, 3, parallelWork, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			sum.Add(int64(i))
		}
	})
	if sum.Load() != 45 {
		t.Fatalf("sum %d", sum.Load())
	}
}

func TestFitInvalidSets(t *testing.T) {
	bad := smallSet(t, nn.Regression, 0)
	bad.Samples[3].Vector = []float64{1}
	if _, err := Fit(bad, Config{}); err == nil {
		t.Error("fitted a set with a short sample")
	}
	other := smallSet(t, nn.Regression, 0)
	other.Task = nn.Task(9)
	if _, err := Fit(other, Config{}); err == nil {
		t.Error("fitted a set of an invalid task")
	}
}

func TestValidateBrokenTrees(t *testing.T) {
	reg := smallModel(t, smallSet(t, nn.Regression, 0))
	for name, change := range map[string]func(m *Model){
		"monotone":    func(m *Model) { m.Monotone = []int{1} },
		"categorical": func(m *Model) { m.Categorical = []int{5} },
		"categories": func(m *Model) {
			m.Categorical = []int{int(m.Trees[0].Feature[0])}
			m.Trees[0].Categories = make([][]int32, len(m.Trees[0].Feature))
			m.Trees[0].Categories[0] = []int32{300}
		},
		"cover": func(m *Model) {
			m.Trees[0].Cover = make([]float64, len(m.Trees[0].Feature))
			m.Trees[0].Cover[0] = math.NaN()
		},
	} {
		b := *reg
		b.Trees = append([]Tree(nil), reg.Trees...)
		b.Trees[0].Cover = append([]float64(nil), reg.Trees[0].Cover...)
		change(&b)
		if err := b.Validate(); err == nil {
			t.Errorf("%s: a broken model validates", name)
		}
	}
}

func TestPredictionErrors(t *testing.T) {
	reg := smallSet(t, nn.Regression, 0)
	two := smallSet(t, nn.Classification, 2)
	three := smallSet(t, nn.Classification, 3)
	mr, m2, m3 := smallModel(t, reg), smallModel(t, two), smallModel(t, three)
	short := []float64{1}
	if err := mr.ScoresInto(make([]float64, 2), []float64{1, 2}); !errors.Is(err, nn.ErrDimension) {
		t.Errorf("ScoresInto with a long dst: %v", err)
	}
	for _, m := range []*Model{m2, m3} {
		if _, err := m.Probabilities(short); !errors.Is(err, nn.ErrDimension) {
			t.Errorf("Probabilities of a short input: %v", err)
		}
		if _, err := m.Classify(short); !errors.Is(err, nn.ErrDimension) {
			t.Errorf("Classify of a short input: %v", err)
		}
	}
	reg.Samples[0].Vector = short
	if _, err := mr.Evaluate(reg, 0.1); !errors.Is(err, nn.ErrDimension) {
		t.Errorf("Evaluate of a short regression sample: %v", err)
	}
	three.Samples[0].Vector = short
	if _, err := m3.Evaluate(three, 0.1); !errors.Is(err, nn.ErrDimension) {
		t.Errorf("Evaluate of a short sample: %v", err)
	}
}

func TestImportanceTiesAndWeightedCover(t *testing.T) {
	m := &Model{Gain: []float64{0, 0, 1}}
	if imp := m.Importance(); imp[0].Index != 2 || imp[1].Index != 0 || imp[2].Index != 1 {
		t.Errorf("importance %+v", imp)
	}
	reg := smallSet(t, nn.Regression, 0)
	mr := smallModel(t, reg)
	xs := make([][]float64, reg.Len())
	ws := make([]float64, reg.Len())
	for i, s := range reg.Samples {
		xs[i], ws[i] = s.Vector, float64(i%3+1)
	}
	if err := mr.SetCover(xs, ws); err != nil {
		t.Fatal(err)
	}
}
