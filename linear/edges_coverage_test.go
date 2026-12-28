package linear

import (
	"math"
	"testing"
)

func TestSolveSPDFails(t *testing.T) {
	if _, err := solveSPD([]float64{math.NaN()}, []float64{1}, 1); err == nil {
		t.Fatal("solved a system of NaN")
	}
}
