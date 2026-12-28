package evaluation

import (
	"errors"
	"testing"

	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/nn"
)

type predictFunc func(x []float64) ([]float64, error)

func (f predictFunc) Predict(x []float64) ([]float64, error) { return f(x) }

func TestEvaluateErrors(t *testing.T) {
	if _, err := Evaluate(nil, &learn.Set{Missing: true}, 0.5); !errors.Is(err, learn.ErrMissing) {
		t.Fatalf("incomplete set: err %v", err)
	}
	set := &learn.Set{Task: nn.Regression, Samples: []*learn.Sample{learn.NewRegressionSample([]float64{1}, 2)}}
	broken := errors.New("broken")
	if _, err := EvaluatePredictor(predictFunc(func([]float64) ([]float64, error) { return nil, broken }), set, 0.5); !errors.Is(err, broken) {
		t.Fatalf("failing predictor: err %v", err)
	}
	if _, err := EvaluatePredictor(predictFunc(func([]float64) ([]float64, error) { return []float64{1, 2}, nil }), set, 0.5); !errors.Is(err, nn.ErrDimension) {
		t.Fatalf("two outputs for one value: err %v", err)
	}
}
