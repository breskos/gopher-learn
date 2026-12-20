package auto

import (
	"context"
	"math"
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/evaluation"
	"github.com/breskos/gopher-learn/model"
)

func TestCalibrateByHand(t *testing.T) {
	ctx := context.Background()
	records := rareRecords(1500, 2)
	cfg, err := Config{Target: "label", Learners: []model.Learner{model.Trees}, Folds: 3, Trials: -1}.withDefaults()
	if err != nil {
		t.Fatal(err)
	}
	p, groups, err := profile(records, cfg)
	if err != nil {
		t.Fatal(err)
	}
	s := newSearch(records, groups, cfg, p, defaultMetric(p))
	rep := &Report{}
	if err := s.run(ctx, ctx, rep); err != nil {
		t.Fatal(err)
	}
	s.choose(rep)
	cal, calibrated := s.calibrate(rep)
	c := rep.Calibration
	t.Logf("winner %s: log loss %.4f, Platt %.4f, isotonic %.4f: %s", s.cands[rep.Winner].name, c.Before, c.Platt, c.Isotonic, c.Status)
	oof, folds := s.oof[rep.Winner], s.oofFolds[rep.Winner]
	labels := []string{"fraud", "ok"}
	logLoss := func(f func(fold, j int) model.Prediction) float64 {
		var sum float64
		n := 0
		for fold, idx := range folds {
			for j, i := range idx {
				q := f(fold, j).Scores[strings.TrimSpace(records[i]["label"])]
				sum -= math.Log(min(max(q, 1e-15), 1))
				n++
			}
		}
		return sum / float64(n)
	}
	if got := logLoss(func(f, j int) model.Prediction { return oof[f][j] }); math.Abs(got-c.Before) > 1e-12 {
		t.Errorf("before %v, by hand %v", c.Before, got)
	}
	// Platt for fold 0 fitted by hand on folds 1 and 2
	var rs []model.Record
	var ps []model.Prediction
	for _, f := range []int{1, 2} {
		for j, i := range folds[f] {
			rs, ps = append(rs, records[i]), append(ps, oof[f][j])
		}
	}
	pl, err := model.FitCalibration(rs, ps, "label", labels, model.Platt)
	if err != nil {
		t.Fatal(err)
	}
	if c.Method == "platt" {
		for j := range folds[0] {
			if a, b := pl.Apply(oof[0][j]).Scores["fraud"], calibrated[0][j].Scores["fraud"]; math.Abs(a-b) > 1e-12 {
				t.Fatalf("record %d of fold 0: %v, by hand %v", j, b, a)
			}
		}
	}
	if (cal != nil) != (c.Method != "") || (cal != nil) != (calibrated != nil) {
		t.Errorf("calibration %v, method %q", cal, c.Method)
	}
	if cal != nil && math.Min(c.Platt, c.Isotonic) >= c.Before*(1-minCalibrationGain) {
		t.Errorf("calibrated without gain")
	}
	// Config.Calibration restricts the methods tried
	for _, choice := range []Calibrate{CalibratePlatt, CalibrateIsotonic} {
		s.cfg.Calibration = choice
		rep.Calibration = nil
		cal, _ := s.calibrate(rep)
		c := rep.Calibration
		if c == nil || (c.Platt > 0) != (choice == CalibratePlatt) || (c.Isotonic > 0) != (choice == CalibrateIsotonic) {
			t.Fatalf("%v: %+v", choice, c)
		}
		if cal != nil && cal.Method.String() != choice.String() {
			t.Errorf("%v: calibrated with %v", choice, cal.Method)
		}
		if !strings.Contains(rep.String(), "calibration: ") || strings.Contains(rep.String(), "Platt") != (choice == CalibratePlatt) {
			t.Errorf("%v: report\n%s", choice, rep)
		}
	}
	s.cfg.Calibration = CalibrateNone
	rep.Calibration = nil
	if cal, _ := s.calibrate(rep); cal != nil || rep.Calibration != nil {
		t.Error("calibrated with CalibrateNone")
	}

	// thresholds: every goal, and the cases where none can be set
	if th := s.threshold(rep, nil); th != nil || rep.Threshold != nil {
		t.Error("threshold without a goal")
	}
	for _, g := range []model.ThresholdGoal{
		{Objective: model.MaxF1}, {Objective: model.MaxBalancedAccuracy}, {Objective: model.MinPrecision, Value: 0.1},
		{Objective: model.MaxFalsePositiveRate, Value: 0.1}, {Objective: model.MinCost, CostFalsePositive: 1, CostFalseNegative: 5},
	} {
		s.cfg.Threshold = &g
		rep.Threshold = nil
		th := s.threshold(rep, nil)
		if th == nil || rep.Threshold.Status != "" || rep.Threshold.Goal == "" || !strings.Contains(rep.String(), "threshold: ") {
			t.Fatalf("%v: %v %+v", g.Objective, th, rep.Threshold)
		}
		t.Logf("%s: %.4f", rep.Threshold.Goal, th.Value)
	}
	notSet := func(name string, want string) {
		t.Helper()
		rep.Threshold = nil
		if th := s.threshold(rep, nil); th != nil || rep.Threshold == nil || !strings.Contains(rep.Threshold.Status, want) {
			t.Errorf("%s: %v %+v", name, th, rep.Threshold)
		}
		if !strings.Contains(rep.String(), want) {
			t.Errorf("%s: report\n%s", name, rep)
		}
	}
	s.cfg.Threshold = &model.ThresholdGoal{Positive: "spam"}
	notSet("unknown class", "not set: ")
	s.cfg.Threshold = &model.ThresholdGoal{}
	w := rep.Winner
	saved := s.oof[w]
	s.oof[w] = nil
	notSet("no predictions", "no out-of-fold predictions")
	s.cfg.Calibration = CalibrateBest
	rep.Calibration = nil
	if cal, _ := s.calibrate(rep); cal != nil || rep.Calibration == nil || !strings.Contains(rep.String(), "calibration: kept: no out-of-fold predictions.") {
		t.Errorf("calibration without predictions: %+v\n%s", rep.Calibration, rep)
	}
	s.oof[w] = saved
	labels2 := s.profile.labels
	s.profile.labels = []string{"fraud", "ok", "unsure"}
	notSet("three classes", "two classes")
	s.profile.labels = labels2
	if indexOf(labels, " ok ") != 1 || indexOf(labels, "spam") != -1 {
		t.Error("indexOf")
	}
}

func TestCalibrateNames(t *testing.T) {
	for _, c := range []Calibrate{CalibrateBest, CalibratePlatt, CalibrateIsotonic, CalibrateNone} {
		got, err := ParseCalibrate(c.String())
		if err != nil || got != c {
			t.Errorf("%v: %v, %v", c, got, err)
		}
	}
	if _, err := ParseCalibrate("sigmoid"); err == nil {
		t.Error("unknown calibration accepted")
	}
	if s := Calibrate(9).String(); s != "Calibrate(9)" {
		t.Errorf("invalid calibration %q", s)
	}
	if _, _, err := Fit(context.Background(), []model.Record{{"x": "1", "y": "a"}}, Config{Target: "y", Calibration: 9}); err == nil || !strings.Contains(err.Error(), "invalid calibration") {
		t.Errorf("invalid calibration: %v", err)
	}
}

func TestFitCalibrationAndThreshold(t *testing.T) {
	records, fresh := rareRecords(2000, 3), rareRecords(4000, 4)
	goal := &model.ThresholdGoal{Objective: model.MaxFalsePositiveRate, Positive: "fraud", Value: 0.05}
	m, rep, err := Fit(context.Background(), records, Config{Target: "label", Learners: []model.Learner{model.Linear, model.Trees}, Folds: 3, Trials: -1, Threshold: goal})
	if err != nil {
		t.Fatal(err)
	}
	c, th := rep.Calibration, rep.Threshold
	if c == nil || th == nil || th.Status != "" {
		t.Fatalf("calibration %+v, threshold %+v", c, th)
	}
	t.Logf("winner %s; calibration %s (%.4f, Platt %.4f, isotonic %.4f); threshold %.4f: precision %.3f, recall %.3f, false positive rate %.3f",
		rep.Results[rep.Winner].Name, c.Status, c.Before, c.Platt, c.Isotonic, th.Value, th.Precision, th.Recall, th.FalsePositiveRate)
	if (m.Calibration != nil) != (c.Method != "") || m.Calibration != nil && !m.Calibration.KeepLabels || m.Threshold == nil || m.Threshold.Value != th.Value {
		t.Fatalf("model calibration %v, threshold %v", m.Calibration, m.Threshold)
	}
	if th.FalsePositiveRate > goal.Value {
		t.Errorf("false positive rate %v above %v", th.FalsePositiveRate, goal.Value)
	}
	// on fresh records the rate is near the goal; the calibrated model
	// without threshold predicts the labels of the uncalibrated one
	e, err := m.Evaluate(fresh, 0)
	if err != nil {
		t.Fatal(err)
	}
	m.Threshold = nil
	plain, _ := m.Evaluate(fresh, 0)
	fpr := func(e *evaluation.Evaluation) float64 { return 1 - e.Recall("ok") }
	t.Logf("fresh: recall of fraud %.3f (without threshold %.3f), false positive rate %.3f (%.3f)", e.Recall("fraud"), plain.Recall("fraud"), fpr(e), fpr(plain))
	if fpr(e) > 2*goal.Value {
		t.Error("the threshold does not work on fresh records")
	}
	m.Calibration = nil
	raw, _ := m.Evaluate(fresh, 0)
	if raw.Recall("fraud") != plain.Recall("fraud") || raw.Recall("ok") != plain.Recall("ok") {
		t.Errorf("calibration changes the labels: recall %v %v, uncalibrated %v %v", plain.Recall("fraud"), plain.Recall("ok"), raw.Recall("fraud"), raw.Recall("ok"))
	}
	if out := rep.String(); !strings.Contains(out, "threshold: fraud if its score is at least") || !strings.Contains(out, "calibration: out-of-fold log loss") {
		t.Errorf("report:\n%s", out)
	}
}
