package learn

import (
	"errors"
	"math"
	"strings"
	"testing"
	"testing/iotest"

	"github.com/breskos/gopher-learn/nn"
)

func TestReadSVMReadError(t *testing.T) {
	broken := errors.New("broken")
	s := NewSet(nn.Regression)
	if err := s.ReadSVM(iotest.ErrReader(broken)); !errors.Is(err, broken) {
		t.Fatalf("err %v", err)
	}
}

// TestContainsOfLiteralSet: a set built without Add indexes its samples on
// the first question.
func TestContainsOfLiteralSet(t *testing.T) {
	a := NewRegressionSample([]float64{1, 2}, 3)
	s := &Set{Task: nn.Regression, Samples: []*Sample{a}}
	if !s.Contains(NewRegressionSample([]float64{1, 2}, 0)) || s.Contains(NewRegressionSample([]float64{2, 1}, 0)) {
		t.Fatal("Contains of a literal set")
	}
}

func TestSplitWithoutRand(t *testing.T) {
	s := NewSet(nn.Regression)
	for i := range 10 {
		if err := s.Add(NewRegressionSample([]float64{float64(i)}, 0)); err != nil {
			t.Fatal(err)
		}
	}
	a, b, err := s.Split(0.5, nil)
	if err != nil || a.Len()+b.Len() != 10 {
		t.Fatalf("split %v %v %v", a, b, err)
	}
}

func TestValidateLabelsAndMissing(t *testing.T) {
	s := &Set{Task: nn.Classification, Labels: []string{"a", "b"}}
	if err := s.Validate(0, 3); err == nil || !strings.Contains(err.Error(), "2 labels for 3 outputs") {
		t.Fatalf("labels: err %v", err)
	}
	m := &Set{Task: nn.Regression, Missing: true, Samples: []*Sample{{Vector: []float64{math.NaN(), 1}, Output: []float64{0}}}}
	if err := m.Validate(0, 1); err != nil {
		t.Fatalf("NaN in a set with Missing: %v", err)
	}
	if !errors.Is(m.CheckComplete(), ErrMissing) {
		t.Fatal("CheckComplete of a set with Missing")
	}
	if err := (&Set{}).CheckComplete(); err != nil {
		t.Fatal(err)
	}
	m.Samples[0].Vector[1] = math.Inf(1)
	if err := m.Validate(0, 1); !errors.Is(err, ErrNonFinite) {
		t.Fatalf("Inf in a set with Missing: %v", err)
	}
}
