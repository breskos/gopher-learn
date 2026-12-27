package model

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"strconv"
	"testing"
	"time"

	"github.com/breskos/gopher-learn/nn"
)

func TestSeriesFeatures(t *testing.T) {
	// two shops, out of order; shop b has a gap in its values
	recs := []Record{
		{"day": "3", "shop": "a", "sales": "30"},
		{"day": "1", "shop": "a", "sales": "10"},
		{"day": "1", "shop": "b", "sales": "100"},
		{"day": "2", "shop": "a", "sales": "20"},
		{"day": "4", "shop": "a", "sales": "40"},
		{"day": "2", "shop": "b", "sales": ""},
		{"day": "3", "shop": "b", "sales": "300"},
	}
	s := &Series{Time: "day", Entity: "shop",
		Lags:        map[string][]int{"sales": {1, 2}},
		Differences: map[string][]int{"sales": {1}},
		Windows: map[string][]Window{"sales": {
			{Size: 2, Stats: []Stat{Mean, Max}},
			{Distance: 2, Stats: []Stat{Min, Std}},
		}},
	}
	got, err := s.Features(recs)
	if err != nil {
		t.Fatal(err)
	}
	if names := fmt.Sprint(s.Names()); names != "[sales_lag1 sales_lag2 sales_diff1 sales_mean2 sales_max2 sales_min_2t sales_std_2t]" {
		t.Fatalf("names %s", names)
	}
	want := []map[string]string{
		// day 3 of a: the past is 10, 20
		{"sales_lag1": "20", "sales_lag2": "10", "sales_diff1": "10", "sales_mean2": "15", "sales_max2": "20", "sales_min_2t": "10", "sales_std_2t": strconv.FormatFloat(math.Sqrt(50), 'g', -1, 64)},
		// day 1 of a: no past
		{"sales_lag1": "", "sales_lag2": "", "sales_diff1": "", "sales_mean2": "", "sales_min_2t": ""},
		// day 1 of b: no past, a's values are another entity
		{"sales_lag1": "", "sales_mean2": ""},
		// day 2 of a: one value back; the span of 2 days reaches before day 1
		{"sales_lag1": "10", "sales_lag2": "", "sales_diff1": "", "sales_mean2": "", "sales_min_2t": ""},
		// day 4 of a: 10, 20, 30 before; the span [2, 4) holds 20 and 30
		{"sales_lag1": "30", "sales_lag2": "20", "sales_diff1": "10", "sales_mean2": "25", "sales_max2": "30", "sales_min_2t": "20"},
		// day 2 of b
		{"sales_lag1": "100"},
		// day 3 of b: the missing value of day 2 is a missing lag, and the
		// windows skip it
		{"sales_lag1": "", "sales_lag2": "100", "sales_diff1": "", "sales_mean2": "100", "sales_min_2t": "100", "sales_std_2t": ""},
	}
	for i, w := range want {
		for k, v := range w {
			if got[i][k] != v {
				t.Errorf("record %d (%v): %s = %q, want %q", i, recs[i], k, got[i][k], v)
			}
		}
		if got[i]["sales"] != recs[i]["sales"] {
			t.Errorf("record %d lost its columns", i)
		}
	}
	if _, ok := recs[0]["sales_lag1"]; ok {
		t.Error("Features changed its input")
	}
}

func TestSeriesSpanNames(t *testing.T) {
	s := &Series{Time: "at", Windows: map[string][]Window{"x": {{Span: 7 * 24 * time.Hour}, {Span: 90 * time.Minute, Stats: []Stat{Max}}, {Span: 6 * time.Hour}}}}
	s.TimeColumn = &Column{Name: "at", Kind: Date, Layout: time.DateOnly}
	if got := fmt.Sprint(s.Names()); got != "[x_mean_7d x_max_1h30m x_mean_6h]" {
		t.Fatal(got)
	}
}

func TestSeriesChecks(t *testing.T) {
	recs := []Record{{"t": "1", "y": "2", "c": "red"}, {"t": "2", "y": "3", "c": "blue"}}
	for _, s := range []Series{
		{Lags: map[string][]int{"y": {1}}},
		{Time: "t"},
		{Time: "t", Lags: map[string][]int{"y": {0}}},
		{Time: "t", Lags: map[string][]int{"y": {}}},
		{Time: "t", Windows: map[string][]Window{"y": {{Size: 2, Distance: 2}}}},
		{Time: "t", Windows: map[string][]Window{"y": {{Span: time.Hour}}}},
		{Time: "t", Windows: map[string][]Window{"y": {{}}}},
		{Time: "t", Windows: map[string][]Window{"y": {{Size: 2, Stats: []Stat{7}}}}},
		{Time: "t", Lags: map[string][]int{"c": {1}}},
		{Time: "t", Lags: map[string][]int{"missing": {1}}},
		{Time: "c", Lags: map[string][]int{"y": {1}}},
		{Time: "t", Entity: "t", Lags: map[string][]int{"y": {1}}},
		{Time: "t", Lags: map[string][]int{"y": {1, 1}}},
	} {
		if _, err := s.Features(recs); err == nil {
			t.Errorf("%+v: no error", s)
		}
	}
	if _, err := (&Series{Time: "t", Lags: map[string][]int{"y": {1}}}).Features([]Record{{"t": "1", "y": "1"}, {"t": "", "y": "1"}}); !errors.Is(err, ErrMissing) {
		t.Errorf("missing time: %v", err)
	}
}

// demand returns an hourly demand per store with a daily cycle, a weekly
// dip, a level per store and noise; t counts the hours.
func demand(rng *rand.Rand, stores, hours int) []Record {
	var out []Record
	for s := range stores {
		level := 50 + 20*float64(s)
		for h := range hours {
			v := level + 30*math.Sin(2*math.Pi*float64(h%24)/24)
			if (h/24)%7 >= 5 {
				v -= 15
			}
			v += rng.NormFloat64() * 3
			out = append(out, Record{"t": strconv.Itoa(h), "hour": strconv.Itoa(h % 24), "weekday": strconv.Itoa((h / 24) % 7), "store": fmt.Sprintf("s%d", s), "demand": strconv.FormatFloat(v, 'f', 2, 64)})
		}
	}
	return out
}

func TestSeriesTrainAndHistory(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	recs := demand(rng, 3, 24*7*8)
	train, test := []Record{}, []Record{}
	for _, r := range recs {
		if h, _ := strconv.Atoi(r["t"]); h < 24*7*7 {
			train = append(train, r)
		} else {
			test = append(test, r)
		}
	}
	series := &Series{Time: "t", Entity: "store", Lags: map[string][]int{"demand": {24, 168}}, Windows: map[string][]Window{"demand": {{Size: 24}}}}
	// without the weekday, only the lag of a week knows the weekend
	cfg := Config{Target: "demand", Task: nn.Regression, Learner: Trees, Ignore: []string{"t", "weekday"}, Rand: rand.New(rand.NewPCG(1, 1))}
	plain, _, err := Train(context.Background(), train, cfg)
	if err != nil {
		t.Fatal(err)
	}
	cfg.Series, cfg.Rand = series, rand.New(rand.NewPCG(1, 1))
	m, _, err := Train(context.Background(), train, cfg)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := m.Predict(test[0]); !errors.Is(err, ErrHistory) {
		t.Fatalf("Predict without history: %v", err)
	}
	// the history predicts like the features of all records
	h, err := m.NewHistory()
	if err != nil {
		t.Fatal(err)
	}
	if err := h.Add(train...); err != nil {
		t.Fatal(err)
	}
	if n := h.Len(); n != 3*168 {
		t.Errorf("the history keeps %d records, want 3 × 168", n)
	}
	all, err := m.Series.Features(append(append([]Record{}, train...), test...))
	if err != nil {
		t.Fatal(err)
	}
	sse, sseBase, ssePlain := 0.0, 0.0, 0.0
	for i, r := range test {
		p, err := h.Predict(r)
		if err != nil {
			t.Fatal(err)
		}
		q, err := m.Predict(all[len(train)+i])
		if err != nil {
			t.Fatal(err)
		}
		if p.Value != q.Value {
			t.Fatalf("record %d: history %v, features %v", i, p.Value, q.Value)
		}
		if i < 3 {
			if s, err := m.PredictSeries(append(append([]Record{}, train...), test[:i]...), r); err != nil || s.Value != p.Value {
				t.Fatalf("PredictSeries %v %v, want %v", s.Value, err, p.Value)
			}
		}
		if err := h.Add(r); err != nil {
			t.Fatal(err)
		}
		y, _ := strconv.ParseFloat(r["demand"], 64)
		lag, _ := strconv.ParseFloat(all[len(train)+i]["demand_lag168"], 64)
		pp, _ := plain.Predict(r)
		sse += (p.Value - y) * (p.Value - y)
		sseBase += (lag - y) * (lag - y)
		ssePlain += (pp.Value - y) * (pp.Value - y)
	}
	n := float64(len(test))
	rmse, base, without := math.Sqrt(sse/n), math.Sqrt(sseBase/n), math.Sqrt(ssePlain/n)
	t.Logf("RMSE %.2f with lags, %.2f without, the value of a week before %.2f, noise 3", rmse, without, base)
	if rmse > 0.6*without || rmse > 0.97*base {
		t.Errorf("RMSE %.2f with lags, %.2f without, a week before %.2f", rmse, without, base)
	}

	// JSON keeps the series
	b, err := json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	var back Model
	if err := json.Unmarshal(b, &back); err != nil {
		t.Fatal(err)
	}
	if err := back.Validate(); err != nil {
		t.Fatal(err)
	}
	if p, err := back.PredictSeries(train, test[0]); err != nil {
		t.Fatal(err)
	} else if q, _ := h.m.PredictSeries(train, test[0]); p.Value != q.Value {
		t.Fatalf("read back %v, want %v", p.Value, q.Value)
	}
}

// TestSeriesNoLeakage trains on a target that is noise: the features may
// only know the past, so no model can predict it. A feature that saw the
// record's own target or a later one would predict it almost perfectly.
func TestSeriesNoLeakage(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	var recs []Record
	for i := range 3000 {
		recs = append(recs, Record{"t": strconv.Itoa(i), "y": strconv.FormatFloat(rng.NormFloat64(), 'g', -1, 64)})
	}
	series := &Series{Time: "t", Lags: map[string][]int{"y": {1, 2}}, Differences: map[string][]int{"y": {1}},
		Windows: map[string][]Window{"y": {{Size: 3, Stats: []Stat{Mean, Min, Max, Std}}, {Distance: 5}}}}
	for _, learner := range []Learner{Trees, Linear} {
		m, _, err := Train(context.Background(), recs[:2000], Config{Target: "y", Task: nn.Regression, Learner: learner, Ignore: []string{"t"}, Series: series, Rand: rand.New(rand.NewPCG(1, 1))})
		if err != nil {
			t.Fatal(err)
		}
		h, _ := m.NewHistory()
		_ = h.Add(recs[:2000]...)
		sse, sst := 0.0, 0.0
		for _, r := range recs[2000:] {
			p, err := h.Predict(r)
			if err != nil {
				t.Fatal(err)
			}
			_ = h.Add(r)
			y, _ := strconv.ParseFloat(r["y"], 64)
			sse += (p.Value - y) * (p.Value - y)
			sst += y * y
		}
		if r2 := 1 - sse/sst; r2 > 0.05 {
			t.Errorf("%v: R² %.3f on noise: a feature sees the target", learner, r2)
		}
	}
	// changing a record and the ones after it leaves its features alone
	before, _ := series.Features(recs[:100])
	changed := append([]Record{}, recs[:100]...)
	for i := 50; i < 100; i++ {
		changed[i] = Record{"t": recs[i]["t"], "y": "1000"}
	}
	after, _ := series.Features(changed)
	for _, n := range series.Names() {
		if before[50][n] != after[50][n] {
			t.Errorf("%s of record 50 changes with its own target: %q → %q", n, before[50][n], after[50][n])
		}
	}
}

func TestHistoryForecast(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 6))
	recs := demand(rng, 2, 24*7*6)
	series := &Series{Time: "t", Entity: "store", Lags: map[string][]int{"demand": {1, 24}}}
	m, _, err := Train(context.Background(), recs, Config{Target: "demand", Task: nn.Regression, Learner: Trees, Series: series, Rand: rand.New(rand.NewPCG(1, 1))})
	if err != nil {
		t.Fatal(err)
	}
	h, _ := m.NewHistory()
	_ = h.Add(recs...)
	n := h.Len()
	var future []Record
	for step := range 5 {
		for _, s := range []string{"s1", "s0"} {
			h := 24*7*6 + step
			future = append(future, Record{"t": strconv.Itoa(h), "hour": strconv.Itoa(h % 24), "weekday": strconv.Itoa((h / 24) % 7), "store": s})
		}
	}
	ps, err := h.Forecast(future)
	if err != nil {
		t.Fatal(err)
	}
	if h.Len() != n {
		t.Fatal("Forecast changed the history")
	}
	// by hand: predict a step, add it as known, predict the next
	manual, _ := m.NewHistory()
	_ = manual.Add(recs...)
	for i, r := range future {
		p, err := manual.Predict(r)
		if err != nil {
			t.Fatal(err)
		}
		if p.Value != ps[i].Value {
			t.Fatalf("step %d: %v, by hand %v", i, ps[i].Value, p.Value)
		}
		known := Record{"t": r["t"], "hour": r["hour"], "weekday": r["weekday"], "store": r["store"], "demand": strconv.FormatFloat(p.Value, 'g', -1, 64)}
		_ = manual.Add(known)
	}
	if _, err := (&Model{}).NewHistory(); err == nil {
		t.Error("a History without a series")
	}
}

func TestSeriesWithoutImputeDropsShortPast(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 8))
	recs := demand(rng, 1, 400)
	m, _, err := Train(context.Background(), recs, Config{Target: "demand", Task: nn.Regression, Learner: Linear, Series: &Series{Time: "t", Lags: map[string][]int{"demand": {168}}}})
	if err != nil {
		t.Fatal(err)
	}
	if !m.Series.TimeColumn.HasDate() && m.Series.TimeColumn.Kind != Numeric {
		t.Fatal("time column")
	}
	if _, _, err := Train(context.Background(), recs[:100], Config{Target: "demand", Task: nn.Regression, Learner: Linear, Series: &Series{Time: "t", Lags: map[string][]int{"demand": {168}}}}); err == nil {
		t.Error("no record with a long enough past, but no error")
	}
	m, _, err = Train(context.Background(), recs[:300], Config{Target: "demand", Task: nn.Regression, Learner: Trees, Impute: true, Series: &Series{Time: "t", Lags: map[string][]int{"demand": {168}}}, Rand: rand.New(rand.NewPCG(1, 1))})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := m.PredictSeries(nil, recs[0]); err != nil {
		t.Errorf("Impute predicts without a past: %v", err)
	}
}

// FuzzSeriesModel reads broken series models: none that Validate accepts
// may make History, Forecast or Features panic.
func FuzzSeriesModel(f *testing.F) {
	rng := rand.New(rand.NewPCG(9, 9))
	recs := demand(rng, 2, 400)
	series := &Series{Time: "t", Entity: "store", Lags: map[string][]int{"demand": {1, 24}},
		Windows: map[string][]Window{"demand": {{Size: 3, Stats: []Stat{Std}}, {Distance: 5, Stats: []Stat{Max}}}}, Differences: map[string][]int{"demand": {2}}}
	m, _, err := Train(context.Background(), recs, Config{Target: "demand", Task: nn.Regression, Learner: Linear, Impute: true, Series: series})
	if err != nil {
		f.Fatal(err)
	}
	b, _ := json.Marshal(m)
	f.Add(b, "401", "s1", "12.5")
	f.Fuzz(func(t *testing.T, data []byte, at, store, value string) {
		var m Model
		if json.Unmarshal(data, &m) != nil || m.Validate() != nil || m.Series == nil {
			return
		}
		h, err := m.NewHistory()
		if err != nil {
			t.Fatal(err)
		}
		r := Record{"t": at, "store": store, "demand": value, "hour": "3", "weekday": "1"}
		_ = h.Add(r, Record{"t": "1", "store": store, "demand": "2"})
		_, _ = h.Predict(r)
		_, _ = h.Forecast([]Record{r, {"t": at + "1", "store": store}})
		_, _ = m.Series.Features([]Record{r, r})
		_, _ = m.PredictSeries([]Record{r}, r)
	})
}
