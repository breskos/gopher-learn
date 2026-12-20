package model

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-learn/gbdt"
)

func TestFitIsotonicByHand(t *testing.T) {
	// (0.1, 0) (0.2, 1) (0.3, 0) (0.4, 1): 0.2 and 0.3 violate the order
	// and pool to (0.25, 0.5); 0 and 1 are kept within 1/6 and 5/6
	s := fitIsotonic([]float64{0.3, 0.1, 0.4, 0.2}, []float64{0, 0, 1, 1})
	if fmt.Sprint(s.X) != "[0.1 0.25 0.4]" || fmt.Sprint(s.Y) != fmt.Sprint([]float64{1.0 / 6, 0.5, 5.0 / 6}) {
		t.Fatalf("steps %v %v", s.X, s.Y)
	}
	for x, want := range map[float64]float64{0: 1.0 / 6, 0.1: 1.0 / 6, 0.3: 0.5 + (5.0/6-0.5)*0.05/0.15, 0.4: 5.0 / 6, 0.9: 5.0 / 6} {
		if got := s.at(x); math.Abs(got-want) > 1e-12 {
			t.Errorf("at %v: %v, want %v", x, got, want)
		}
	}
}

func TestFitPlatt(t *testing.T) {
	// scores whose true probability is sigmoid(2·logit(score) - 0.5)
	rng := rand.New(rand.NewPCG(1, 1))
	var xs, ys []float64
	for range 20000 {
		x := rng.Float64()*0.98 + 0.01
		y := 0.0
		if rng.Float64() < sigmoid(2*logit(x)-0.5) {
			y = 1
		}
		xs, ys = append(xs, x), append(ys, y)
	}
	a, b := fitPlatt(xs, ys)
	t.Logf("a %.4f, b %.4f", a, b)
	if math.Abs(a-2) > 0.08 || math.Abs(b+0.5) > 0.08 {
		t.Errorf("a %v, b %v; want 2 and -0.5", a, b)
	}
}

// noisyRecords returns records whose label is "yes" with a probability
// that grows smoothly with x: deep trees fitted on them are much too sure.
func noisyRecords(n int, seed uint64, classes int) []Record {
	rng := rand.New(rand.NewPCG(seed, 5))
	out := make([]Record, n)
	for i := range out {
		x, z := rng.Float64()*4-2, rng.NormFloat64()
		label := "no"
		if rng.Float64() < sigmoid(1.5*x) {
			label = "yes"
		}
		if classes == 3 && rng.Float64() < 0.3 {
			label = "maybe"
		}
		out[i] = Record{"x": fmt.Sprint(x), "z": fmt.Sprint(z), "y": label}
	}
	return out
}

func TestTrainCalibrated(t *testing.T) {
	ctx := context.Background()
	for _, classes := range []int{2, 3} {
		train, test := noisyRecords(1500, 1, classes), noisyRecords(3000, 2, classes)
		// no early stopping: the trees learn the noise and are far too sure
		cfg := Config{Target: "y", Learner: Trees, Trees: gbdt.Config{Trees: 300, MaxDepth: 6, LearningRate: 0.3, MinLeaf: 1}, ValidationRatio: -1, Rand: rand.New(rand.NewPCG(1, 2))}
		raw, _, err := Train(ctx, train, cfg)
		if err != nil {
			t.Fatal(err)
		}
		er, _ := raw.Evaluate(test, 0)
		for _, method := range []CalibrationMethod{Platt, Isotonic} {
			cfg.Rand = rand.New(rand.NewPCG(1, 2))
			m, err := TrainCalibrated(ctx, train, cfg, CalibrationConfig{Method: method})
			if err != nil {
				t.Fatal(err)
			}
			ec, _ := m.Evaluate(test, 0)
			t.Logf("%d classes, %-8v log loss %.4f → %.4f, Brier %.4f → %.4f, calibration error of yes %.4f → %.4f",
				classes, method, er.LogLoss(), ec.LogLoss(), er.Brier(), ec.Brier(), er.CalibrationError("yes", 10), ec.CalibrationError("yes", 10))
			if ec.LogLoss() >= er.LogLoss() || ec.Brier() >= er.Brier() || ec.CalibrationError("yes", 10) >= er.CalibrationError("yes", 10) {
				t.Errorf("%d classes, %v: calibration does not help", classes, method)
			}
			// probabilities sum to 1 and the label is the most probable
			p, err := m.Predict(test[0])
			if err != nil {
				t.Fatal(err)
			}
			var sum, top float64
			for l, v := range p.Scores {
				sum += v
				if v > top {
					top = v
				}
				if v > p.Scores[p.Label] {
					t.Errorf("label %s but %s is more probable", p.Label, l)
				}
			}
			if math.Abs(sum-1) > 1e-9 {
				t.Errorf("scores sum to %v", sum)
			}
			// the calibration survives a round trip through JSON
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
			q, _ := back.Predict(test[0])
			for l := range p.Scores {
				if p.Scores[l] != q.Scores[l] {
					t.Fatalf("after JSON %s: %v, before %v", l, q.Scores[l], p.Scores[l])
				}
			}
		}
	}
}

func TestCalibrationErrors(t *testing.T) {
	ctx := context.Background()
	records := noisyRecords(200, 3, 2)
	m, err := TrainCalibrated(ctx, records, Config{Target: "y", Learner: Linear}, CalibrationConfig{})
	if err != nil {
		t.Fatal(err)
	}
	if m.Calibration.Method != Platt {
		t.Errorf("default method %v", m.Calibration.Method)
	}
	broken := *m.Calibration
	broken.Platt = nil
	bad := *m
	bad.Calibration = &broken
	if bad.Validate() == nil {
		t.Error("Platt without parameters is valid")
	}
	other := *m.Calibration
	other.Labels = []string{"a", "b"}
	bad.Calibration = &other
	if bad.Validate() == nil {
		t.Error("other labels are valid")
	}
	for name, f := range map[string]func() error{
		"regression": func() error {
			_, err := TrainCalibrated(ctx, records, Config{Target: "x", Task: 1}, CalibrationConfig{})
			return err
		},
		"one fold": func() error {
			_, err := TrainCalibrated(ctx, records, Config{Target: "y"}, CalibrationConfig{Folds: 1})
			return err
		},
		"lengths": func() error {
			_, err := FitCalibration(records, nil, "y", []string{"no", "yes"}, Platt)
			return err
		},
		"ensemble": func() error {
			_, err := TrainCalibrated(ctx, records, Config{Target: "y", Learner: Combined}, CalibrationConfig{})
			return err
		},
		"more folds than records": func() error {
			_, err := TrainCalibrated(ctx, records[:3], Config{Target: "y"}, CalibrationConfig{Folds: 4})
			return err
		},
		"one label": func() error {
			_, err := FitCalibration(records[:1], []Prediction{{}}, "y", []string{"no"}, Platt)
			return err
		},
		"no score": func() error {
			_, err := FitCalibration(records[:1], []Prediction{{Scores: map[string]float64{"no": 1}}}, "y", []string{"no", "yes"}, Platt)
			return err
		},
		"method": func() error {
			_, err := FitCalibration(records[:1], []Prediction{{Scores: map[string]float64{"no": 0.4, "yes": 0.6}}}, "y", []string{"no", "yes"}, 7)
			return err
		},
	} {
		if f() == nil {
			t.Errorf("%s accepted", name)
		}
	}
}

// TestCalibrationValidate checks that a broken calibration or threshold,
// as a damaged or edited model file may hold, is rejected.
func TestCalibrationValidate(t *testing.T) {
	ctx := context.Background()
	m, _, err := Train(ctx, noisyRecords(200, 5, 2), Config{Target: "y", Learner: Linear})
	if err != nil {
		t.Fatal(err)
	}
	three, _, err := Train(ctx, noisyRecords(200, 6, 3), Config{Target: "y", Learner: Linear})
	if err != nil {
		t.Fatal(err)
	}
	reg, _, err := Train(ctx, noisyRecords(200, 7, 2), Config{Target: "x", Task: 1, Learner: Linear})
	if err != nil {
		t.Fatal(err)
	}
	labels := []string{"no", "yes"}
	steps := func(x []float64, y ...float64) []Steps { return []Steps{{X: x, Y: y}} }
	iso := func(s []Steps) *Calibration { return &Calibration{Method: Isotonic, Labels: labels, Isotonic: s} }
	nan := math.NaN()
	for name, c := range map[string]struct {
		m   *Model
		cal *Calibration
		th  *Threshold
	}{
		"other labels":        {m, &Calibration{Method: Platt, Labels: []string{"a", "b"}, Platt: [][2]float64{{1, 0}}}, nil},
		"Platt classes":       {m, &Calibration{Method: Platt, Labels: labels, Platt: [][2]float64{{1, 0}, {1, 0}}}, nil},
		"Platt not finite":    {m, &Calibration{Method: Platt, Labels: labels, Platt: [][2]float64{{nan, 0}}}, nil},
		"Platt infinite":      {m, &Calibration{Method: Platt, Labels: labels, Platt: [][2]float64{{1, math.Inf(1)}}}, nil},
		"isotonic classes":    {m, iso(nil), nil},
		"no method":           {m, &Calibration{Labels: labels}, nil},
		"unknown method":      {m, &Calibration{Method: 7, Labels: labels}, nil},
		"no points":           {m, iso(steps(nil)), nil},
		"lengths":             {m, iso(steps([]float64{0.1, 0.2}, 0.5)), nil},
		"x not sorted":        {m, iso(steps([]float64{0.2, 0.1}, 0.1, 0.5)), nil},
		"y not sorted":        {m, iso(steps([]float64{0.1, 0.2}, 0.5, 0.1)), nil},
		"y above 1":           {m, iso(steps([]float64{0.1, 0.2}, 0.5, 1.5)), nil},
		"y NaN":               {m, iso(steps([]float64{0.1}, nan)), nil},
		"x NaN":               {m, iso(steps([]float64{0.1, nan}, 0.1, 0.5)), nil},
		"calibrated numbers":  {reg, &Calibration{Method: Platt, Labels: labels, Platt: [][2]float64{{1, 0}}}, nil},
		"threshold numbers":   {reg, nil, &Threshold{Positive: "yes", Value: 0.5}},
		"threshold 3 classes": {three, nil, &Threshold{Positive: "yes", Value: 0.5}},
		"threshold class":     {m, nil, &Threshold{Positive: "maybe", Value: 0.5}},
		"threshold NaN":       {m, nil, &Threshold{Positive: "yes", Value: nan}},
	} {
		bad := *c.m
		bad.Calibration, bad.Threshold = c.cal, c.th
		if bad.Validate() == nil {
			t.Errorf("%s: valid", name)
		}
		// Predict checks only what it needs not to fail, not the values
		values := map[string]bool{"Platt not finite": true, "Platt infinite": true, "x not sorted": true, "y not sorted": true, "y above 1": true, "y NaN": true, "x NaN": true}
		if _, err := bad.Predict(Record{"x": "1", "z": "0"}); (err == nil) != values[name] {
			t.Errorf("%s: Predict error %v", name, err)
		}
	}
	// the valid ones
	good := *m
	good.Calibration = iso(steps([]float64{0.1, 0.5, 0.5, 0.9}, 0, 0.4, 0.6, 1))
	good.Threshold = &Threshold{Positive: "no", Value: 0.5}
	if err := good.Validate(); err != nil {
		t.Fatal(err)
	}
}

func TestCalibrationApply(t *testing.T) {
	c := &Calibration{Method: Isotonic, Labels: []string{"a", "b", "c"}, Isotonic: []Steps{
		{X: []float64{0, 1}, Y: []float64{0, 1}}, {X: []float64{0, 1}, Y: []float64{0, 1}}, {X: []float64{0.5}, Y: []float64{0}},
	}}
	p := Prediction{Label: "c", Scores: map[string]float64{"a": 0.2, "b": 0.6, "c": 0.2}}
	q := c.Apply(p)
	if p.Label != "c" || p.Scores["b"] != 0.6 {
		t.Fatalf("Apply changed its argument: %+v", p)
	}
	// a and b keep their scores, c becomes 0; scaled to sum to 1
	if q.Label != "b" || math.Abs(q.Scores["a"]-0.25) > 1e-12 || math.Abs(q.Scores["b"]-0.75) > 1e-12 || q.Scores["c"] != 0 {
		t.Fatalf("calibrated %+v", q)
	}
	c.KeepLabels = true
	if q := c.Apply(p); q.Label != "c" {
		t.Errorf("KeepLabels: label %s", q.Label)
	}
	// every class at 0: all equally likely
	zero := &Calibration{Method: Isotonic, Labels: []string{"a", "b", "c"}, Isotonic: []Steps{{X: []float64{0.5}, Y: []float64{0}}, {X: []float64{0.5}, Y: []float64{0}}, {X: []float64{0.5}, Y: []float64{0}}}}
	for l, v := range zero.Apply(p).Scores {
		if math.Abs(v-1.0/3) > 1e-12 {
			t.Errorf("%s: %v", l, v)
		}
	}
	// the function: constant outside its points, linear between them, the
	// left value where two points share a score
	s := Steps{X: []float64{0.2, 0.4, 0.4, 0.8}, Y: []float64{0.1, 0.3, 0.6, 1}}
	for _, c := range [][2]float64{{0, 0.1}, {0.2, 0.1}, {0.3, 0.2}, {0.4, 0.3}, {0.6, 0.8}, {0.8, 1}, {1, 1}} {
		if got := s.at(c[0]); math.Abs(got-c[1]) > 1e-12 {
			t.Errorf("at(%v) = %v, want %v", c[0], got, c[1])
		}
	}
}

func TestCalibrationNames(t *testing.T) {
	for _, m := range []CalibrationMethod{Platt, Isotonic} {
		b, err := m.MarshalText()
		var back CalibrationMethod
		if err != nil || back.UnmarshalText(b) != nil || back != m {
			t.Errorf("%v: %s %v %v", m, b, err, back)
		}
	}
	if _, err := CalibrationMethod(0).MarshalText(); err == nil {
		t.Error("method 0 marshaled")
	}
	var c CalibrationMethod
	if c.UnmarshalText([]byte("sigmoid")) == nil {
		t.Error("unknown method read")
	}
	if s := CalibrationMethod(9).String(); s != "CalibrationMethod(9)" {
		t.Errorf("method 9: %s", s)
	}
	for o := MaxF1; o <= MinCost; o++ {
		if got, err := ParseObjective(o.String()); err != nil || got != o {
			t.Errorf("%v: %v %v", o, got, err)
		}
	}
	if _, err := ParseObjective("max-recall"); err == nil {
		t.Error("unknown objective read")
	}
	if s := Objective(9).String(); s != "Objective(9)" {
		t.Errorf("objective 9: %s", s)
	}
}
