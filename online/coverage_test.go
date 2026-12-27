package online

import (
	"bytes"
	"context"
	"errors"
	"log/slog"
	"math"
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/nn"
)

func classes(t *testing.T) *learn.Set {
	t.Helper()
	s := learn.NewSet(nn.Classification)
	_ = s.AddClass("a")
	_ = s.AddClass("b")
	return s
}

func TestNewNilData(t *testing.T) {
	if _, err := New(nil, 2, []int{3}, DefaultConfig()); err == nil {
		t.Error("nil data set: no error")
	}
	gaps := classes(t)
	gaps.Missing = true
	if _, err := New(gaps, 2, []int{3}, DefaultConfig()); err == nil {
		t.Error("a data set with missing values: no error")
	}
	if _, err := New(classes(t), 0, []int{3}, DefaultConfig()); err == nil {
		t.Error("no inputs: no error")
	}
}

func TestBadSamples(t *testing.T) {
	o, err := New(classes(t), 2, []int{3}, DefaultConfig())
	if err != nil {
		t.Fatal(err)
	}
	if err := o.Inject(nil, false); err == nil {
		t.Error("Inject nil: no error")
	}
	if err := o.Inject(learn.NewClassificationSample([]float64{1, 2}, "c"), false); err == nil {
		t.Error("Inject an unknown class: no error")
	}
	if _, err := o.Learn(nil); err == nil {
		t.Error("Learn nil: no error")
	}
	if _, err := o.Learn(learn.NewClassificationSample([]float64{1, 2}, "c")); err == nil {
		t.Error("Learn an unknown class: no error")
	}
	if o.Data.Len() != 0 {
		t.Errorf("bad samples changed the data: %d", o.Data.Len())
	}
}

// TestNonFiniteLogged checks that a sample whose gradient is not finite is
// skipped with a warning in the configured logger.
func TestNonFiniteLogged(t *testing.T) {
	var log bytes.Buffer
	cfg := DefaultConfig()
	cfg.Logger = slog.New(slog.NewTextHandler(&log, nil))
	o, err := New(classes(t), 2, []int{3}, cfg)
	if err != nil {
		t.Fatal(err)
	}
	o.Network.Layers[0].Weights[0] = math.NaN()
	if err := o.Inject(learn.NewClassificationSample([]float64{1, 2}, "a"), true); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(log.String(), "non-finite") {
		t.Errorf("no warning in %q", log.String())
	}
}

func TestIterateAndInitCancelled(t *testing.T) {
	o, err := New(classes(t), 2, []int{3}, DefaultConfig())
	if err != nil {
		t.Fatal(err)
	}
	for i := range 40 {
		label := "a"
		if i%2 == 0 {
			label = "b"
		}
		if err := o.Inject(learn.NewClassificationSample([]float64{float64(i), float64(i % 3)}, label), false); err != nil {
			t.Fatal(err)
		}
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := o.Iterate(ctx); err == nil {
		t.Error("a cancelled context: no error")
	}
	if _, err := o.Init(ctx); err == nil {
		t.Error("Init with a cancelled context: no error")
	}
}

// TestLearnWithoutWindow covers learners read from files that predate the
// prequential window.
func TestLearnWithoutWindow(t *testing.T) {
	o, err := New(classes(t), 2, []int{3}, DefaultConfig())
	if err != nil {
		t.Fatal(err)
	}
	o.Config.PrequentialWindow = 0
	if _, err := o.Learn(learn.NewClassificationSample([]float64{1, 2}, "a")); err != nil {
		t.Fatal(err)
	}
	if o.Prequential == nil {
		t.Fatal("no prequential evaluation")
	}
}

// TestIterateBrokenConfig covers a config changed after New.
func TestIterateBrokenConfig(t *testing.T) {
	o, err := New(classes(t), 2, []int{3}, DefaultConfig())
	if err != nil {
		t.Fatal(err)
	}
	for i := range 40 {
		label := []string{"a", "b"}[i%2]
		if err := o.Inject(learn.NewClassificationSample([]float64{float64(i), float64(i % 3)}, label), false); err != nil {
			t.Fatal(err)
		}
	}
	o.Config.TrainingSplit = 2
	if _, err := o.Iterate(context.Background()); err == nil {
		t.Error("a split of 2: no error")
	}
	o.Config.TrainingSplit = 0.8
	o.Network.Layers[0].Weights[0] = math.NaN()
	if score, err := o.Iterate(context.Background()); !errors.Is(err, nn.ErrNonFinite) {
		t.Errorf("a network of NaN: score %v, error %v", score, err)
	}
}

// TestClassAddedAfterNew: a class added to the data set after New has no
// output in the network; Inject reports that instead of training wrongly.
func TestClassAddedAfterNew(t *testing.T) {
	o, err := New(classes(t), 2, []int{3}, DefaultConfig())
	if err != nil {
		t.Fatal(err)
	}
	if err := o.Data.AddClass("c"); err != nil {
		t.Fatal(err)
	}
	if err := o.Inject(learn.NewClassificationSample([]float64{1, 2}, "c"), false); !errors.Is(err, nn.ErrDimension) {
		t.Errorf("want ErrDimension, got %v", err)
	}
}
