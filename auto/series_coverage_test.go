package auto

import (
	"context"
	"math/rand/v2"
	"strconv"
	"testing"

	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/nn"
)

func TestSeriesFeaturesEdges(t *testing.T) {
	recs := func(n int) []model.Record {
		out := make([]model.Record, n)
		for i := range out {
			out[i] = model.Record{"store": "s" + strconv.Itoa(i%2)}
		}
		return out
	}
	hours := func(n int, step float64) []float64 {
		ts := make([]float64, n)
		for i := range ts {
			ts[i] = float64(i/2) * step
		}
		return ts
	}
	for name, c := range map[string]struct {
		records []model.Record
		times   []float64
		numeric bool
		some    bool
	}{
		"one time":            {recs(10), make([]float64, 10), false, false},
		"counter of hours":    {recs(400), hours(400, 1), true, true},
		"counter of two":      {recs(400), hours(400, 2), true, false},
		"too short to lag":    {recs(4), hours(4, 3600), false, false},
		"step of no season":   {recs(400), hours(400, 7), false, false},
		"hours of the stores": {recs(400), hours(400, 3600), false, true},
	} {
		lags, _ := seriesFeatures(c.records, c.times, "store", c.numeric)
		if (lags != nil) != c.some {
			t.Errorf("%s: lags %v", name, lags)
		}
	}
}

func TestHistoryLatencyEdges(t *testing.T) {
	var records []model.Record
	for i := range 60 {
		records = append(records, model.Record{"t": strconv.Itoa(i), "x": strconv.Itoa(i % 7), "y": strconv.Itoa(i % 5)})
	}
	plain, _, err := model.Train(context.Background(), records, model.Config{Target: "y", Task: nn.Regression, Learner: model.Linear, Rand: rand.New(rand.NewPCG(1, 1))})
	if err != nil {
		t.Fatal(err)
	}
	if d := historyLatency(plain, records); d != 0 {
		t.Errorf("latency without series %v", d)
	}
	m, _, err := model.Train(context.Background(), records, model.Config{Target: "y", Task: nn.Regression, Learner: model.Linear, Ignore: []string{"t"}, Series: &model.Series{Time: "t", Lags: map[string][]int{"y": {1}}}})
	if err != nil {
		t.Fatal(err)
	}
	if d := historyLatency(m, []model.Record{{"x": "1"}}); d != 0 {
		t.Errorf("latency of records without time %v", d)
	}
}
