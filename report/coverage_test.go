package report

import (
	"math"
	"strconv"
	"testing"

	"github.com/breskos/gopher-learn/evaluation"
	"github.com/breskos/gopher-learn/nn"
)

func TestManyClassesWithoutMatrix(t *testing.T) {
	labels := make([]string, 31)
	for i := range labels {
		labels[i] = "c" + strconv.Itoa(i)
	}
	if m := matrix(evaluation.New(nn.Classification, labels)); m != nil {
		t.Fatal("a confusion matrix of 31 classes")
	}
}

func TestScatterOfNothingFinite(t *testing.T) {
	if s := scatter([]Point{{math.NaN(), math.Inf(1)}}); s != "" {
		t.Fatalf("scatter of no finite point: %q", s)
	}
	if s := f3(math.NaN()); s != "–" {
		t.Fatalf("NaN printed as %q", s)
	}
}
