package model

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
)

// Objective says what a decision threshold should achieve.
type Objective int

const (
	// MaxF1 maximizes the F1 score of the positive class. The default.
	MaxF1 Objective = iota
	// MaxBalancedAccuracy maximizes the mean of the recall of both classes.
	MaxBalancedAccuracy
	// MinPrecision finds as many positives as possible among the
	// thresholds whose precision is at least ThresholdGoal.Value: "when it
	// says fraud, it is right in 90 % of the cases".
	MinPrecision
	// MaxFalsePositiveRate finds as many positives as possible among the
	// thresholds that call at most ThresholdGoal.Value of the negatives
	// positive: "at most 1 % false alarms".
	MaxFalsePositiveRate
	// MinCost minimizes CostFalsePositive per false alarm plus
	// CostFalseNegative per missed positive.
	MinCost
)

var objectiveNames = [...]string{"max-f1", "max-balanced-accuracy", "min-precision", "max-false-positive-rate", "min-cost"}

// String returns the name of the objective, e.g. "max-f1".
func (o Objective) String() string {
	if o < 0 || int(o) >= len(objectiveNames) {
		return fmt.Sprintf("Objective(%d)", int(o))
	}
	return objectiveNames[o]
}

// ParseObjective returns the objective with the given name.
func ParseObjective(name string) (Objective, error) {
	i := slices.Index(objectiveNames[:], name)
	if i < 0 {
		return 0, fmt.Errorf("model: unknown objective %q", name)
	}
	return Objective(i), nil
}

// ThresholdGoal says how ChooseThreshold chooses a threshold.
type ThresholdGoal struct {
	// Objective is what the threshold should achieve. Default MaxF1.
	Objective Objective
	// Positive is the class the threshold is for, the one to find (fraud,
	// churn). Default: the rarer class of the records, the second label
	// in sorted order if both are as frequent.
	Positive string
	// Value is the least precision (MinPrecision) or the largest false
	// positive rate (MaxFalsePositiveRate), between 0 and 1.
	Value float64
	// CostFalsePositive and CostFalseNegative are the costs of a false
	// alarm and of a missed positive (MinCost).
	CostFalsePositive, CostFalseNegative float64
}

// Threshold is the decision threshold of a binary classifier: a record is
// Positive if its score for Positive is at least Value. Precision, Recall,
// FalsePositiveRate, F1 and BalancedAccuracy describe the threshold on the
// predictions it was chosen on.
type Threshold struct {
	Positive          string  `json:"positive"`
	Value             float64 `json:"value"`
	Precision         float64 `json:"precision"`
	Recall            float64 `json:"recall"`
	FalsePositiveRate float64 `json:"false_positive_rate"`
	F1                float64 `json:"f1"`
	BalancedAccuracy  float64 `json:"balanced_accuracy"`
}

// apply sets the label of a prediction by the threshold.
func (t *Threshold) apply(p *Prediction, labels []string) {
	if p.Scores[t.Positive] >= t.Value {
		p.Label = t.Positive
		return
	}
	for _, l := range labels {
		if l != t.Positive {
			p.Label = l
		}
	}
}

func (t *Threshold) validate(labels []string) error {
	if len(labels) != 2 {
		return errors.New("model: a threshold needs two classes")
	}
	if !slices.Contains(labels, t.Positive) {
		return fmt.Errorf("model: threshold for unknown class %q", t.Positive)
	}
	if math.IsNaN(t.Value) {
		return errors.New("model: threshold is NaN")
	}
	return nil
}

// ChooseThreshold chooses the decision threshold of a binary classifier on
// its predictions of the records, for the goal. The predictions must be
// out of fold (see FitCalibration), and the threshold applies to the scores
// they hold: calibrated ones if the model is calibrated. Set it as
// Model.Threshold.
func ChooseThreshold(records []Record, preds []Prediction, target string, labels []string, goal ThresholdGoal) (*Threshold, error) {
	if len(records) != len(preds) {
		return nil, fmt.Errorf("model: %d records but %d predictions", len(records), len(preds))
	}
	if len(labels) != 2 {
		return nil, fmt.Errorf("model: a threshold needs two classes, got %d", len(labels))
	}
	pos := goal.Positive
	if pos == "" {
		pos = labels[1]
		n := 0
		for _, r := range records {
			if strings.TrimSpace(r[target]) == labels[0] {
				n++
			}
		}
		if 2*n < len(records) {
			pos = labels[0]
		}
	}
	if !slices.Contains(labels, pos) {
		return nil, fmt.Errorf("model: unknown class %q", pos)
	}
	switch goal.Objective {
	case MaxF1, MaxBalancedAccuracy:
	case MinPrecision, MaxFalsePositiveRate:
		if !(goal.Value >= 0 && goal.Value <= 1) {
			return nil, fmt.Errorf("model: %v needs a value between 0 and 1, got %v", goal.Objective, goal.Value)
		}
	case MinCost:
		if !(goal.CostFalsePositive >= 0) || !(goal.CostFalseNegative >= 0) || goal.CostFalsePositive+goal.CostFalseNegative == 0 {
			return nil, errors.New("model: min-cost needs costs of at least 0, not both 0")
		}
	default:
		return nil, fmt.Errorf("model: invalid objective %d", int(goal.Objective))
	}
	type item struct {
		score float64
		yes   bool
	}
	items := make([]item, len(preds))
	var npos, nneg int
	for i, p := range preds {
		s, ok := p.Scores[pos]
		if !ok {
			return nil, fmt.Errorf("model: prediction %d has no score for %q", i, pos)
		}
		if math.IsNaN(s) {
			return nil, fmt.Errorf("model: prediction %d has the score NaN", i)
		}
		items[i] = item{s, strings.TrimSpace(records[i][target]) == pos}
		if items[i].yes {
			npos++
		} else {
			nneg++
		}
	}
	if npos == 0 || nneg == 0 {
		return nil, errors.New("model: a threshold needs records of both classes")
	}
	// from the highest score down: at every distinct score, the records at
	// or above it are positive
	slices.SortFunc(items, func(a, b item) int {
		switch {
		case a.score > b.score:
			return -1
		case a.score < b.score:
			return 1
		}
		return 0
	})
	stats := func(value float64, tp, fp int) Threshold {
		fn, tn := npos-tp, nneg-fp
		t := Threshold{Positive: pos, Value: value, Recall: float64(tp) / float64(npos), FalsePositiveRate: float64(fp) / float64(nneg)}
		if tp+fp > 0 {
			t.Precision = float64(tp) / float64(tp+fp)
		}
		if 2*tp+fp+fn > 0 {
			t.F1 = 2 * float64(tp) / float64(2*tp+fp+fn)
		}
		t.BalancedAccuracy = (t.Recall + float64(tn)/float64(nneg)) / 2
		return t
	}
	// never positive: above every score
	best := stats(math.Inf(1), 0, 0)
	found := goal.Objective != MinPrecision && goal.Objective != MaxFalsePositiveRate
	better := func(t Threshold) bool {
		switch goal.Objective {
		case MaxBalancedAccuracy:
			return t.BalancedAccuracy > best.BalancedAccuracy
		case MinPrecision:
			return t.Precision >= goal.Value && (!found || t.Recall > best.Recall)
		case MaxFalsePositiveRate:
			return t.FalsePositiveRate <= goal.Value && (!found || t.Recall > best.Recall)
		case MinCost:
			cost := func(t Threshold) float64 {
				return goal.CostFalsePositive*t.FalsePositiveRate*float64(nneg) + goal.CostFalseNegative*(1-t.Recall)*float64(npos)
			}
			return cost(t) < cost(best)
		}
		return t.F1 > best.F1
	}
	if goal.Objective == MaxFalsePositiveRate {
		found = true // never positive has no false alarms
	}
	tp, fp := 0, 0
	for i := 0; i < len(items); {
		s := items[i].score
		for ; i < len(items) && items[i].score == s; i++ {
			if items[i].yes {
				tp++
			} else {
				fp++
			}
		}
		if t := stats(s, tp, fp); better(t) {
			best, found = t, true
		}
	}
	if !found {
		return nil, fmt.Errorf("model: no threshold reaches a precision of %v", goal.Value)
	}
	return &best, nil
}
