package auto

import (
	"fmt"
	"math"
	"slices"
	"strings"

	"github.com/breskos/gopher-learn/evaluation"
	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/nn"
)

// labels returns the classes in sorted order, as the models have them.
func (s *search) labels() []string { return s.profile.labels }

// minCalibrationGain is the share by which calibration must lower the log
// loss of the out-of-fold predictions to be adopted.
const minCalibrationGain = 0.01

// Calibrate selects how Fit calibrates the scores of a classifier.
type Calibrate int

const (
	// CalibrateBest tries Platt scaling and isotonic regression and uses
	// the one with the lower log loss. The default.
	CalibrateBest Calibrate = iota
	// CalibratePlatt tries Platt scaling only: two parameters per class,
	// robust on a few hundred records.
	CalibratePlatt
	// CalibrateIsotonic tries isotonic regression only.
	CalibrateIsotonic
	// CalibrateNone keeps the scores as they are.
	CalibrateNone
)

var calibrateNames = [...]string{"best", "platt", "isotonic", "none"}

// String returns "best", "platt", "isotonic" or "none".
func (c Calibrate) String() string {
	if c < 0 || int(c) >= len(calibrateNames) {
		return fmt.Sprintf("Calibrate(%d)", int(c))
	}
	return calibrateNames[c]
}

// ParseCalibrate returns the choice with the given name ("best", "platt",
// "isotonic" or "none").
func ParseCalibrate(name string) (Calibrate, error) {
	i := slices.Index(calibrateNames[:], name)
	if i < 0 {
		return 0, fmt.Errorf("auto: unknown calibration %q", name)
	}
	return Calibrate(i), nil
}

// Calibration reports whether Fit calibrated the scores of the winner, on
// the out-of-fold predictions of the search. Only the scores change: the
// model keeps predicting the labels the search scored (see
// model.Calibration.KeepLabels).
type Calibration struct {
	// Method is "platt", "isotonic" or empty if the scores are kept.
	Method string `json:"method,omitempty"`
	// Before is the log loss of the out-of-fold predictions as they are,
	// Platt and Isotonic with either calibration, each fitted on the other
	// folds of the fold it is scored on (in time order, on the earlier
	// folds; the first fold is then left out of all three). A method that
	// Config.Calibration leaves out is 0.
	Before   float64 `json:"before"`
	Platt    float64 `json:"platt,omitempty"`
	Isotonic float64 `json:"isotonic,omitempty"`
	// Status says what was done and why.
	Status string `json:"status"`
}

// ThresholdReport is the decision threshold Fit chose (Config.Threshold)
// with its precision, recall and the other rates on the out-of-fold
// predictions.
type ThresholdReport struct {
	model.Threshold
	// Goal describes Config.Threshold.
	Goal string `json:"goal"`
	// Status says why no threshold was set, empty if one was.
	Status string `json:"status,omitempty"`
}

// winnerOOF returns the out-of-fold predictions of the winner, fold by
// fold, and the records of every fold.
func (s *search) winnerOOF(w int) ([][]model.Prediction, [][]int) {
	return s.oof[w], s.oofFolds[w]
}

// prior returns the folds a calibration or threshold for fold f may learn
// from: all others, or with folds in time order the earlier ones.
func (s *search) prior(f, folds int) []int {
	var out []int
	for g := range folds {
		if g != f && (s.times == nil || g < f) {
			out = append(out, g)
		}
	}
	return out
}

// calibrate decides whether calibrating the winner's scores lowers the log
// loss of its out-of-fold predictions, and returns the calibration for the
// final model, fitted on all of them, and the cross-fitted calibrated
// out-of-fold predictions (nil if the scores are kept).
func (s *search) calibrate(rep *Report) (*model.Calibration, [][]model.Prediction) {
	if s.profile.Task != nn.Classification || rep.Winner < 0 || s.cfg.Calibration == CalibrateNone {
		return nil, nil
	}
	oof, folds := s.winnerOOF(rep.Winner)
	c := &Calibration{}
	rep.Calibration = c
	if oof == nil {
		c.Status = "kept: no out-of-fold predictions"
		return nil, nil
	}
	labels := s.labels()
	records := func(fs ...int) ([]model.Record, []model.Prediction) {
		var rs []model.Record
		var ps []model.Prediction
		for _, f := range fs {
			for j, i := range folds[f] {
				rs = append(rs, s.records[i])
				ps = append(ps, oof[f][j])
			}
		}
		return rs, ps
	}
	logLoss := func(recs []model.Record, preds []model.Prediction) float64 {
		e := evaluation.New(s.profile.Task, labels)
		for i, p := range preds {
			sc := make([]float64, len(labels))
			for k, l := range labels {
				sc[k] = p.Scores[l]
			}
			if err := e.AddScores(sc, indexOf(labels, recs[i][s.cfg.Target])); err != nil {
				return math.NaN()
			}
		}
		return e.LogLoss()
	}
	// cross-fitted calibrated predictions per method
	crossFit := func(method model.CalibrationMethod) ([][]model.Prediction, []model.Record, []model.Prediction, error) {
		out := make([][]model.Prediction, len(folds))
		var allR []model.Record
		var allP []model.Prediction
		for f := range folds {
			prior := s.prior(f, len(folds))
			if len(prior) == 0 {
				continue
			}
			pr, pp := records(prior...)
			cal, err := model.FitCalibration(pr, pp, s.cfg.Target, labels, method)
			if err != nil {
				return nil, nil, nil, err
			}
			cal.KeepLabels = true
			tr, tp := records(f)
			out[f] = make([]model.Prediction, len(tp))
			for j, p := range tp {
				out[f][j] = cal.Apply(p)
			}
			allR, allP = append(allR, tr...), append(allP, out[f]...)
		}
		return out, allR, allP, nil
	}
	var used []int
	for f := range folds {
		if len(s.prior(f, len(folds))) > 0 {
			used = append(used, f)
		}
	}
	c.Before = logLoss(records(used...))
	var methods []model.CalibrationMethod
	switch s.cfg.Calibration {
	case CalibratePlatt:
		methods = []model.CalibrationMethod{model.Platt}
	case CalibrateIsotonic:
		methods = []model.CalibrationMethod{model.Isotonic}
	default:
		methods = []model.CalibrationMethod{model.Platt, model.Isotonic}
	}
	var method model.CalibrationMethod
	var preds [][]model.Prediction
	best := math.Inf(1)
	for _, m := range methods {
		out, r, p, err := crossFit(m)
		if err != nil {
			c.Status = "kept: " + err.Error()
			return nil, nil
		}
		loss := logLoss(r, p)
		if m == model.Platt {
			c.Platt = loss
		} else {
			c.Isotonic = loss
		}
		if loss < best {
			method, best, preds = m, loss, out
		}
	}
	if !(best < c.Before*(1-minCalibrationGain)) {
		c.Status = fmt.Sprintf("kept: calibration lowers the log loss by less than %g %%", 100*minCalibrationGain)
		return nil, nil
	}
	all := make([]int, len(folds))
	for f := range all {
		all[f] = f
	}
	ar, ap := records(all...)
	cal, err := model.FitCalibration(ar, ap, s.cfg.Target, labels, method)
	if err != nil {
		c.Status = "kept: " + err.Error()
		return nil, nil
	}
	// the labels stay those the search scored
	cal.KeepLabels = true
	c.Method, c.Status = method.String(), "calibrated"
	return cal, preds
}

// threshold chooses the decision threshold of a binary winner on its
// out-of-fold predictions, calibrated if cal is set (cross-fitted).
func (s *search) threshold(rep *Report, calibrated [][]model.Prediction) *model.Threshold {
	if s.cfg.Threshold == nil || rep.Winner < 0 {
		return nil
	}
	g := *s.cfg.Threshold
	t := &ThresholdReport{Goal: goalText(g)}
	rep.Threshold = t
	labels := s.labels()
	if len(labels) != 2 {
		t.Status = "not set: a threshold needs two classes"
		return nil
	}
	oof, folds := s.winnerOOF(rep.Winner)
	if calibrated != nil {
		oof = calibrated
	}
	if oof == nil {
		t.Status = "not set: no out-of-fold predictions"
		return nil
	}
	var recs []model.Record
	var preds []model.Prediction
	for f, idx := range folds {
		if oof[f] == nil {
			continue // the first fold in time order has no calibration
		}
		for j, i := range idx {
			recs = append(recs, s.records[i])
			preds = append(preds, oof[f][j])
		}
	}
	th, err := model.ChooseThreshold(recs, preds, s.cfg.Target, labels, g)
	if err != nil {
		t.Status = "not set: " + err.Error()
		return nil
	}
	t.Threshold = *th
	return th
}

// goalText describes a threshold goal.
func goalText(g model.ThresholdGoal) string {
	switch g.Objective {
	case model.MinPrecision:
		return fmt.Sprintf("the most positives with a precision of at least %g", g.Value)
	case model.MaxFalsePositiveRate:
		return fmt.Sprintf("the most positives with at most %g of the negatives called positive", g.Value)
	case model.MinCost:
		return fmt.Sprintf("the lowest cost, %g per false alarm and %g per missed positive", g.CostFalsePositive, g.CostFalseNegative)
	case model.MaxBalancedAccuracy:
		return "the best balanced accuracy"
	}
	return "the best F1"
}

func indexOf(labels []string, l string) int {
	for i, x := range labels {
		if x == strings.TrimSpace(l) {
			return i
		}
	}
	return -1
}
