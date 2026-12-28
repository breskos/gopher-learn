package model

import (
	"context"
	"math/rand/v2"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/breskos/gopher-learn/nn"
)

// datedDemand is demand with the hour as a date.
func datedDemand(n int) []Record {
	recs := demand(rand.New(rand.NewPCG(4, 4)), 1, n)
	start := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	for _, r := range recs {
		h, _ := strconv.Atoi(r["t"])
		r["t"] = start.Add(time.Duration(h) * time.Hour).Format("2006-01-02 15:04:05")
	}
	return recs
}

func TestSeriesConfigErrors(t *testing.T) {
	ctx := context.Background()
	numeric := demand(rand.New(rand.NewPCG(4, 4)), 1, 60)
	dated := datedDemand(60)
	for name, c := range map[string]struct {
		records []Record
		series  Series
		ignore  []string
		want    string
	}{
		"entity":          {numeric, Series{Time: "t", Entity: "nope", Lags: map[string][]int{"demand": {1}}}, nil, "entity column"},
		"difference":      {numeric, Series{Time: "t", Differences: map[string][]int{"demand": {0}}}, nil, "differences"},
		"short span":      {dated, Series{Time: "t", Windows: map[string][]Window{"demand": {{Span: time.Millisecond, Stats: []Stat{Mean}}}}}, nil, "below the second"},
		"distance":        {dated, Series{Time: "t", Windows: map[string][]Window{"demand": {{Distance: 3, Stats: []Stat{Mean}}}}}, nil, "needs a numeric time"},
		"feature exists":  {withColumn(numeric, "demand_lag1"), Series{Time: "t", Lags: map[string][]int{"demand": {1}}}, nil, "already a column"},
		"feature ignored": {numeric, Series{Time: "t", Lags: map[string][]int{"demand": {1}}}, []string{"demand_lag1"}, "is in Ignore"},
	} {
		s := c.series
		_, _, err := Train(ctx, c.records, Config{Target: "demand", Task: nn.Regression, Learner: Linear, Ignore: append([]string{"t"}, c.ignore...), Series: &s})
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: err %v, want %q", name, err, c.want)
		}
	}
	// a window by span on a date
	s := Series{Time: "t", Windows: map[string][]Window{"demand": {{Span: 3 * time.Hour, Stats: []Stat{Mean}}}}}
	m, _, err := Train(ctx, dated, Config{Target: "demand", Task: nn.Regression, Learner: Linear, Ignore: []string{"t"}, Impute: true, Series: &s})
	if err != nil {
		t.Fatal(err)
	}
	bad := append([]Record{}, dated[:5]...)
	bad[2] = Record{"t": dated[2]["t"], "hour": "2", "weekday": "0", "store": "s0", "demand": "many"}
	if _, err := m.Series.Features(bad); err == nil || !strings.Contains(err.Error(), "record 2") {
		t.Errorf("invalid source value: err %v", err)
	}
	bad[2] = Record{"t": "someday", "demand": "1"}
	if _, err := m.Series.Features(bad); err == nil || !strings.Contains(err.Error(), "record 2") {
		t.Errorf("invalid time: err %v", err)
	}
}

func withColumn(records []Record, name string) []Record {
	out := make([]Record, len(records))
	for i, r := range records {
		c := Record{name: "1"}
		for k, v := range r {
			c[k] = v
		}
		out[i] = c
	}
	return out
}

func TestTimeSplitKeepsOneForTraining(t *testing.T) {
	train, val := timeSplit([]float64{3, 1, 2}, 1)
	if len(train) != 1 || train[0] != 1 || len(val) != 2 {
		t.Fatalf("train %v, validation %v", train, val)
	}
}
