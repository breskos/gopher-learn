package synth_test

import (
	"context"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"strconv"
	"testing"

	"github.com/breskos/gopher-learn/anomaly"
	"github.com/breskos/gopher-learn/auto"
	"github.com/breskos/gopher-learn/gbdt"
	"github.com/breskos/gopher-learn/internal/synth"
	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/nn"
)

// rocAUC returns the area under the ROC curve of scores for the labels.
func rocAUC(scores []float64, positive []bool) float64 {
	idx := make([]int, len(scores))
	for i := range idx {
		idx[i] = i
	}
	slices.SortFunc(idx, func(a, b int) int { return cmpFloat(scores[a], scores[b]) })
	var rankSum float64
	var pos int
	for k := 0; k < len(idx); {
		j := k
		for j < len(idx) && scores[idx[j]] == scores[idx[k]] {
			j++
		}
		for _, i := range idx[k:j] {
			if positive[i] {
				rankSum += float64(k+j+1) / 2
				pos++
			}
		}
		k = j
	}
	return (rankSum - float64(pos*(pos+1))/2) / float64(pos*(len(scores)-pos))
}

func cmpFloat(a, b float64) int {
	switch {
	case a < b:
		return -1
	case a > b:
		return 1
	}
	return 0
}

// TestAnomalyStream runs the detector over the pump stream as a service
// would, scoring every reading before it learns it: AUC of 0.9 before the
// drift and again two windows after it.
func TestAnomalyStream(t *testing.T) {
	d, err := synth.ByPath("online/anomaly-stream.csv")
	if err != nil {
		t.Fatal(err)
	}
	set, err := d.Set(d.Rows, 1)
	if err != nil {
		t.Fatal(err)
	}
	det, err := anomaly.New(len(set.Samples[0].Vector), anomaly.Config{})
	if err != nil {
		t.Fatal(err)
	}
	n := set.Len()
	scores, positive := make([]float64, n), make([]bool, n)
	for i, s := range set.Samples {
		scores[i], _ = det.Score(s.Vector)
		positive[i] = s.Label == "1"
		if err := det.Learn(s.Vector); err != nil {
			t.Fatal(err)
		}
	}
	window := det.Config().Window
	before, after := rocAUC(scores[2*window:n/2], positive[2*window:n/2]), rocAUC(scores[n/2+2*window:], positive[n/2+2*window:])
	first := rocAUC(scores[n/2:n/2+2*window], positive[n/2:n/2+2*window])
	t.Logf("AUC before the drift %.3f, in the two windows after it %.3f, then %.3f", before, first, after)
	if before < 0.9 || after < 0.9 {
		t.Errorf("AUC %.3f before and %.3f after the drift", before, after)
	}
}

// TestTransactions scores the card transactions without their labels:
// the anomalies are rare and overlap, the detector still ranks them high.
func TestTransactions(t *testing.T) {
	d, err := synth.ByPath("anomaly/transactions.csv")
	if err != nil {
		t.Fatal(err)
	}
	set, err := d.Set(d.Rows, 1)
	if err != nil {
		t.Fatal(err)
	}
	det, err := anomaly.Fit(set, anomaly.Config{Window: 1024})
	if err != nil {
		t.Fatal(err)
	}
	scores, positive := make([]float64, set.Len()), make([]bool, set.Len())
	anomalies := 0
	for i, s := range set.Samples {
		scores[i], _ = det.Score(s.Vector)
		positive[i] = s.Label == "anomaly"
		if positive[i] {
			anomalies++
		}
	}
	a := rocAUC(scores, positive)
	t.Logf("%d anomalies in %d transactions, AUC %.3f without labels", anomalies, set.Len(), a)
	if share := float64(anomalies) / float64(set.Len()); share < 0.015 || share > 0.025 || a < 0.9 {
		t.Errorf("%.3f anomalies, AUC %.3f", share, a)
	}
}

// TestUnevenNoise trains models with 80 % intervals on the regression with
// known noise: they cover 75 to 85 % of new records, and the width follows
// the true spread in both halves of x1.
func TestUnevenNoise(t *testing.T) {
	if testing.Short() {
		t.Skip("trains models")
	}
	d, err := synth.ByPath("regression/uneven-noise.csv")
	if err != nil {
		t.Fatal(err)
	}
	records, err := d.Records(d.Rows, 1)
	if err != nil {
		t.Fatal(err)
	}
	train, test := records[:6000], records[6000:]
	for _, c := range []struct {
		name string
		cfg  model.Config
	}{
		{"trees", model.Config{Learner: model.Trees, Trees: gbdt.Config{MaxDepth: 3}}},
		{"network", model.Config{HiddenActivation: nn.Tanh, Fit: nn.FitConfig{Epochs: 200}}},
	} {
		cfg := c.cfg
		cfg.Target, cfg.Task, cfg.Ignore, cfg.Intervals = "y", nn.Regression, []string{"noise_sd"}, []float64{0.1, 0.9}
		cfg.Rand = rand.New(rand.NewPCG(2, 2))
		m, _, err := model.Train(context.Background(), train, cfg)
		if err != nil {
			t.Fatal(err)
		}
		inside := 0
		var width, truth [2]float64
		var count [2]int
		for _, r := range test {
			p, err := m.Predict(r)
			if err != nil {
				t.Fatal(err)
			}
			y, _ := strconv.ParseFloat(r["y"], 64)
			x1, _ := strconv.ParseFloat(r["x1"], 64)
			sd, _ := strconv.ParseFloat(r["noise_sd"], 64)
			if p.Interval.Low <= y && y <= p.Interval.High {
				inside++
			}
			h := 0
			if x1 > 1.5 {
				h = 1
			}
			width[h] += p.Interval.High - p.Interval.Low
			truth[h] += 2 * 1.2816 * sd
			count[h]++
		}
		coverage := float64(inside) / float64(len(test))
		summary := fmt.Sprintf("%s: coverage %.3f, mean width for x1 below 1.5 %.2f (true %.2f), above %.2f (true %.2f)", c.name, coverage,
			width[0]/float64(count[0]), truth[0]/float64(count[0]), width[1]/float64(count[1]), truth[1]/float64(count[1]))
		t.Log(summary)
		if coverage < 0.75 || coverage > 0.85 {
			t.Errorf("%s", summary)
		}
		for h := range 2 {
			if ratio := width[h] / truth[h]; math.Abs(ratio-1) > 0.25 {
				t.Errorf("%s: width %.2f of the true one in half %d", c.name, ratio, h)
			}
		}
	}
	// auto reports the coverage on its folds
	_, rep, err := auto.Fit(context.Background(), train[:3000], auto.Config{Target: "y", Ignore: []string{"noise_sd"}, Trials: -1})
	if err != nil {
		t.Fatal(err)
	}
	if iv := rep.Interval; iv == nil || iv.Coverage < 0.75 || iv.Coverage > 0.85 {
		t.Errorf("auto: %+v", rep.Interval)
	} else {
		t.Logf("auto (%s): coverage %.3f on the folds, %s", rep.Results[rep.Winner].Name, iv.Coverage, iv.Status)
	}
}
