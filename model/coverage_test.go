package model

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"math/rand/v2"
	"slices"
	"strconv"
	"testing"

	"github.com/breskos/gopher-learn/gbdt"
	"github.com/breskos/gopher-learn/nn"
)

// copied returns a deep copy of m through JSON.
func copied(t *testing.T, m *Model) *Model {
	t.Helper()
	b, err := json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	var out Model
	if err := json.Unmarshal(b, &out); err != nil {
		t.Fatal(err)
	}
	return &out
}

func TestBrokenEnsembles(t *testing.T) {
	ctx := context.Background()
	records := mixedRecords(120, rand.New(rand.NewPCG(1, 1)))
	for _, task := range []nn.Task{nn.Classification, nn.Regression} {
		target, ignore := "class", "y"
		if task == nn.Regression {
			target, ignore = "y", "class"
		}
		cfgs := []Config{
			{Target: target, Task: task, Learner: Linear, Ignore: []string{ignore}},
			{Target: target, Task: task, Learner: Trees, Ignore: []string{ignore}, Trees: gbdt.Config{Trees: 10, MaxDepth: 2}, Rand: rand.New(rand.NewPCG(2, 2))},
		}
		vote, err := TrainEnsemble(ctx, records, EnsembleConfig{Members: cfgs})
		if err != nil {
			t.Fatal(err)
		}
		stack, err := TrainEnsemble(ctx, records, EnsembleConfig{Method: Stacking, Members: cfgs, Folds: 3})
		if err != nil {
			t.Fatal(err)
		}
		for name, c := range map[string]struct {
			m      *Model
			change func(e *Ensemble)
		}{
			"method":        {vote, func(e *Ensemble) { e.Method = 7 }},
			"nil member":    {vote, func(e *Ensemble) { e.Members[1] = nil }},
			"broken member": {vote, func(e *Ensemble) { e.Members[1].Columns = nil }},
			"other classes": {vote, func(e *Ensemble) {
				if e.Members[0].Logistic != nil {
					e.Members[0].Logistic.Labels = []string{"x", "y"}
				}
			}},
			"weights":          {vote, func(e *Ensemble) { e.Weights = e.Weights[:1] }},
			"negative weight":  {vote, func(e *Ensemble) { e.Weights = []float64{1.5, -0.5} }},
			"stacking weights": {stack, func(e *Ensemble) { e.Weights = []float64{0.5, 0.5} }},
			"no meta model":    {stack, func(e *Ensemble) { e.Linear, e.Logistic = nil, nil }},
			"meta width": {stack, func(e *Ensemble) {
				if e.Linear != nil {
					e.Linear.Weights = e.Linear.Weights[:1]
				} else {
					e.Logistic.Labels = []string{"x", "y"}
				}
			}},
			"broken meta model": {stack, func(e *Ensemble) {
				if e.Linear != nil {
					e.Linear.Weights = []float64{math.NaN(), 1}
				} else {
					e.Logistic.Weights = nil
				}
			}},
		} {
			m := copied(t, c.m)
			c.change(m.Ensemble)
			if task == nn.Regression && name == "other classes" {
				continue // regression members have no classes
			}
			if err := m.Validate(); err == nil {
				t.Errorf("%v %s: accepted", task, name)
			}
		}
	}
	var method Method
	if err := method.UnmarshalText([]byte("bagging")); err == nil {
		t.Error("an unknown method: no error")
	}
}

func TestTrainEnsembleErrors(t *testing.T) {
	ctx := context.Background()
	records := mixedRecords(60, rand.New(rand.NewPCG(1, 1)))
	lin := Config{Target: "y", Task: nn.Regression, Learner: Linear, Ignore: []string{"class"}}
	if _, err := TrainEnsemble(ctx, records, EnsembleConfig{Members: []Config{lin}}); err == nil {
		t.Error("one member: no error")
	}
	if _, err := TrainEnsemble(ctx, records, EnsembleConfig{Method: 5, Members: []Config{lin, lin}}); err == nil {
		t.Error("an unknown method: no error")
	}
	bad := lin
	bad.Ignore = []string{"class", "a", "b"} // no features left
	if _, err := TrainEnsemble(ctx, records, EnsembleConfig{Members: []Config{lin, bad}}); err == nil {
		t.Error("a member that cannot train: no error")
	}
	if _, err := TrainEnsemble(ctx, records, EnsembleConfig{Method: Stacking, Members: []Config{lin, lin}, Folds: 100}); err == nil {
		t.Error("more folds than records: no error")
	}
	m, _, err := Train(ctx, records, lin)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Stack([]*Model{m}, nil, records, StackConfig{}); err == nil {
		t.Error("Stack with one member: no error")
	}
	if _, err := Stack([]*Model{m, m}, [][]Prediction{{}, {}}, nil, StackConfig{}); err == nil {
		t.Error("Stack without records: no error")
	}
	oof := make([]Prediction, len(records))
	broken := slices.Clone(records)
	broken[3] = Record{"a": "1", "b": "2", "y": "many", "class": "no"}
	if _, err := Stack([]*Model{m, m}, [][]Prediction{oof, oof}, broken, StackConfig{}); !errors.Is(err, ErrInvalid) {
		t.Errorf("Stack with a target that is no number: %v", err)
	}
}

func TestStatText(t *testing.T) {
	if _, err := Stat(9).MarshalText(); err == nil {
		t.Error("an invalid statistic: no error")
	}
	var s Stat
	if err := s.UnmarshalText([]byte("median")); err == nil {
		t.Error("an unknown statistic: no error")
	}
}

func TestSeriesOrderAndFit(t *testing.T) {
	recs := []Record{{"t": "3", "y": "1"}, {"t": "1", "y": "2"}, {"t": "2", "y": "3"}, {"t": "1", "y": "4"}}
	s := &Series{Time: "t", Lags: map[string][]int{"y": {1}}}
	idx, err := s.Order(recs)
	if err != nil || !slices.Equal(idx, []int{1, 3, 2, 0}) {
		t.Fatalf("order %v, %v", idx, err)
	}
	fitted, err := s.Fit(recs)
	if err != nil || fitted.TimeColumn == nil || s.TimeColumn != nil {
		t.Fatalf("Fit: %+v, %v; the original must stay unfitted", fitted, err)
	}
	if idx, err := fitted.Order(recs); err != nil || !slices.Equal(idx, []int{1, 3, 2, 0}) {
		t.Fatalf("fitted order %v, %v", idx, err)
	}
	if _, err := fitted.Order([]Record{{"t": "", "y": "1"}}); !errors.Is(err, ErrMissing) {
		t.Errorf("a record without time: %v", err)
	}
	if _, err := (&Series{Time: "t"}).Order(recs); err == nil {
		t.Error("a series without features: no error")
	}
	if _, err := (&Series{Time: "t", Lags: map[string][]int{"y": {1}}}).Fit(nil); err == nil {
		t.Error("Fit without records: no error")
	}
}

// seriesModel trains a small series model on the demand of two stores.
func seriesModel(t *testing.T, task nn.Task) (*Model, []Record) {
	t.Helper()
	recs := demand(rand.New(rand.NewPCG(4, 4)), 2, 24*7*3)
	target := "demand"
	if task == nn.Classification {
		for _, r := range recs {
			v, _ := strconv.ParseFloat(r["demand"], 64)
			r["busy"] = strconv.FormatBool(v > 60)
		}
		target = "busy"
	}
	cfg := Config{Target: target, Task: task, Learner: Linear, Ignore: []string{"t", "demand"}, Series: &Series{Time: "t", Entity: "store", Lags: map[string][]int{target: {1, 24}}}}
	if task == nn.Regression {
		cfg.Ignore = []string{"t"}
	}
	m, _, err := Train(context.Background(), recs, cfg)
	if err != nil {
		t.Fatal(err)
	}
	return m, recs
}

func TestHistoryErrors(t *testing.T) {
	m, recs := seriesModel(t, nn.Regression)
	h, err := m.NewHistory()
	if err != nil {
		t.Fatal(err)
	}
	if err := h.Add(recs[:100]...); err != nil {
		t.Fatal(err)
	}
	noTime := Record{"store": "s0", "hour": "1", "weekday": "1", "demand": "3"}
	if _, err := h.Predict(noTime); !errors.Is(err, ErrMissing) {
		t.Errorf("Predict without time: %v", err)
	}
	if err := h.Add(noTime); !errors.Is(err, ErrMissing) {
		t.Errorf("Add without time: %v", err)
	}
	if err := h.Add(Record{"t": "soon", "store": "s0", "demand": "1"}); err == nil {
		t.Error("Add with a time that is no number: no error")
	}
	if _, err := h.Forecast([]Record{noTime}); err == nil {
		t.Error("Forecast without time: no error")
	}
	if _, err := h.Forecast([]Record{{"t": "1000", "store": "s0", "hour": "x", "weekday": "1"}}); err == nil {
		t.Error("Forecast with an hour that is no number: no error")
	}
	if _, err := m.PredictSeries([]Record{noTime}, recs[0]); err == nil {
		t.Error("PredictSeries with a broken history: no error")
	}
	plain, _, err := Train(context.Background(), recs, Config{Target: "demand", Task: nn.Regression, Learner: Linear})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := plain.PredictSeries(recs, recs[0]); err == nil {
		t.Error("PredictSeries on a model without series: no error")
	}
}

// TestForecastClasses forecasts a class that is a source of its own lags:
// every prediction becomes the label of the next step.
func TestForecastClasses(t *testing.T) {
	m, recs := seriesModel(t, nn.Classification)
	h, err := m.NewHistory()
	if err != nil {
		t.Fatal(err)
	}
	if err := h.Add(recs[:24*7*2]...); err != nil {
		t.Fatal(err)
	}
	var future []Record
	for _, r := range recs[24*7*2 : 24*7*2+30] {
		f := Record{"t": r["t"], "store": r["store"], "hour": r["hour"], "weekday": r["weekday"]}
		future = append(future, f)
	}
	ps, err := h.Forecast(future)
	if err != nil {
		t.Fatal(err)
	}
	for _, p := range ps {
		if p.Label != "true" && p.Label != "false" {
			t.Fatalf("label %q", p.Label)
		}
	}
}

func TestBrokenSeriesModel(t *testing.T) {
	m, _ := seriesModel(t, nn.Regression)
	for name, change := range map[string]func(s *Series){
		"time column":   func(s *Series) { s.TimeColumn = nil },
		"source column": func(s *Series) { delete(s.Sources, "demand") },
		"empty window":  func(s *Series) { s.Windows = map[string][]Window{"demand": {}} },
		"window":        func(s *Series) { s.Windows = map[string][]Window{"demand": {{Size: -1}}} },
		"lag":           func(s *Series) { s.Lags["demand"] = []int{0} },
	} {
		c := copied(t, m)
		change(c.Series)
		if err := c.Validate(); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	if math.IsNaN(period(&Window{Size: 3})) || period(&Window{Size: 3}) != 0 {
		t.Error("a window by size has no period")
	}
}
