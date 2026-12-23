package report

import (
	"bytes"
	"math"
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/nn"
)

// TestWriteHTMLEdges writes pages of empty, single, constant and
// non-finite values: no panic, no NaN or Inf in the page, escaped text.
func TestWriteHTMLEdges(t *testing.T) {
	nan, inf := math.NaN(), math.Inf(1)
	cases := map[string]Report{
		"empty":         {},
		"one epoch":     {History: &nn.History{Epochs: []nn.EpochStats{{TrainLoss: 0.5, ValLoss: 0.6}}}},
		"nan loss":      {History: &nn.History{Epochs: []nn.EpochStats{{TrainLoss: 0.5}, {TrainLoss: nan}, {TrainLoss: inf}}}},
		"zero loss":     {History: &nn.History{Epochs: []nn.EpochStats{{TrainLoss: 0}, {TrainLoss: 0}}}},
		"points nan":    {Points: []Point{{nan, 1}, {inf, 2}, {1, 1}}},
		"one point":     {Points: []Point{{1, 1}}},
		"same points":   {Points: []Point{{2, 2}, {2, 2}}},
		"chart empty":   {Charts: []Chart{{Title: "c"}}},
		"chart one x":   {Charts: []Chart{{Title: "c", X: []float64{1}, Series: []Series{{Name: "a", Values: []float64{1}}}}}},
		"chart nan":     {Charts: []Chart{{Title: "c", X: []float64{1, 2, 3}, Series: []Series{{Name: "a", Values: []float64{nan, nan, nan}}}, Marks: []float64{2, 99}}}},
		"chart const":   {Charts: []Chart{{Title: "c", X: []float64{1, 1}, Series: []Series{{Name: "a", Values: []float64{3, 3}}}}}},
		"chart short":   {Charts: []Chart{{Title: "c", X: []float64{1, 2, 3}, Series: []Series{{Name: "a", Values: []float64{1}}}}}},
		"html in title": {Title: "<script>x</script>", Facts: []Fact{{"<b>", "&"}}},
	}
	for name, r := range cases {
		var b bytes.Buffer
		func() {
			defer func() {
				if p := recover(); p != nil {
					t.Errorf("%s: panic %v", name, p)
				}
			}()
			if err := r.WriteHTML(&b); err != nil {
				t.Logf("%s: error %v", name, err)
				return
			}
		}()
		s := b.String()
		if strings.Contains(s, "NaN") || strings.Contains(s, "Inf") {
			t.Errorf("%s: NaN or Inf in the page", name)
		}
		if strings.Contains(s, "<script>") {
			t.Errorf("%s: unescaped script", name)
		}
	}
}
