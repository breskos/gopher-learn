package evaluation

import (
	"math"
	"slices"
)

// MAE returns the mean absolute error of the regression predictions.
func (e *Evaluation) MAE() float64 {
	if e.Count == 0 {
		return 0
	}
	return e.SumAbsError / float64(e.Count)
}

// RMSE returns the root mean squared error of the regression predictions.
func (e *Evaluation) RMSE() float64 {
	if e.Count == 0 {
		return 0
	}
	return math.Sqrt(e.SumSqError / float64(e.Count))
}

// R2 returns the coefficient of determination of the regression predictions:
// 1 is perfect, 0 is as good as always predicting the mean, negative is worse.
// It returns 0 if the actual values do not vary.
func (e *Evaluation) R2() float64 {
	if e.Count == 0 {
		return 0
	}
	n := float64(e.Count)
	total := e.SumActualSq - e.SumActual*e.SumActual/n
	if total <= 0 {
		return 0
	}
	return 1 - e.SumSqError/total
}

// probabilities normalizes network outputs to a probability distribution.
// Softmax outputs pass unchanged; sigmoid outputs are divided by their sum.
func probabilities(scores []float64) []float64 {
	p := make([]float64, len(scores))
	var sum float64
	for i, s := range scores {
		p[i] = max(s, 0)
		sum += p[i]
	}
	if sum == 0 {
		for i := range p {
			p[i] = 1 / float64(len(p))
		}
		return p
	}
	for i := range p {
		p[i] /= sum
	}
	return p
}

// LogLoss returns the mean cross-entropy of the predicted class
// probabilities (lower is better). Outputs that do not sum to one are
// normalized first. It returns 0 without recorded scores.
func (e *Evaluation) LogLoss() float64 {
	if len(e.scores) == 0 {
		return 0
	}
	var sum float64
	for i, s := range e.scores {
		p := probabilities(s)[e.classes[i]]
		sum -= math.Log(min(max(p, 1e-15), 1))
	}
	return sum / float64(len(e.scores))
}

// AUC returns the area under the ROC curve for one class against all
// others: the probability that a random sample of the class gets a higher
// score than a random sample of another class. 0.5 is chance, 1 is perfect.
// It returns 0 if the class is unknown or either group is empty.
func (e *Evaluation) AUC(label string) float64 {
	c := slices.Index(e.Labels, label)
	if c < 0 || len(e.scores) == 0 {
		return 0
	}
	type item struct {
		score    float64
		positive bool
	}
	items := make([]item, len(e.scores))
	pos := 0
	for i, s := range e.scores {
		items[i] = item{probabilities(s)[c], e.classes[i] == c}
		if items[i].positive {
			pos++
		}
	}
	neg := len(items) - pos
	if pos == 0 || neg == 0 {
		return 0
	}
	slices.SortFunc(items, func(a, b item) int {
		switch {
		case a.score < b.score:
			return -1
		case a.score > b.score:
			return 1
		}
		return 0
	})
	// Mann-Whitney U with average ranks for ties.
	var rankSum float64
	for i := 0; i < len(items); {
		j := i
		for j+1 < len(items) && items[j+1].score == items[i].score {
			j++
		}
		rank := float64(i+j)/2 + 1
		for k := i; k <= j; k++ {
			if items[k].positive {
				rankSum += rank
			}
		}
		i = j + 1
	}
	return (rankSum - float64(pos*(pos+1))/2) / float64(pos*neg)
}

// MacroAUC returns the mean one-vs-rest AUC over all classes with samples.
func (e *Evaluation) MacroAUC() float64 {
	var sum float64
	n := 0
	for _, l := range e.Labels {
		if a := e.AUC(l); a > 0 {
			sum += a
			n++
		}
	}
	if n == 0 {
		return 0
	}
	return sum / float64(n)
}

// Brier returns the Brier score: the mean over the predictions of the
// squared differences between the predicted probability of every class and
// 1 for the actual class, 0 for the others (lower is better, 0 is perfect,
// 2 the worst). Unlike accuracy it rewards probabilities that are right,
// not only the right label. Outputs that do not sum to one are normalized
// first. It returns 0 without recorded scores.
func (e *Evaluation) Brier() float64 {
	if len(e.scores) == 0 {
		return 0
	}
	var sum float64
	for i, s := range e.scores {
		for c, p := range probabilities(s) {
			y := 0.0
			if c == e.classes[i] {
				y = 1
			}
			sum += (p - y) * (p - y)
		}
	}
	return sum / float64(len(e.scores))
}

// ReliabilityBin is one row of a reliability table: the predictions whose
// probability for the class lies in [Low, High), their number, their mean
// probability and the share of them that are of the class.
type ReliabilityBin struct {
	Low, High float64
	Count     int
	Predicted float64
	Observed  float64
}

// Reliability returns the reliability table of a class in bins of equal
// width: for well calibrated probabilities, Observed is close to Predicted
// in every bin with enough predictions. Empty bins and scores that are not
// finite are left out. It returns nil if the class is unknown or no scores
// were recorded.
func (e *Evaluation) Reliability(label string, bins int) []ReliabilityBin {
	c := slices.Index(e.Labels, label)
	if c < 0 || bins < 1 || len(e.scores) == 0 {
		return nil
	}
	rows := make([]ReliabilityBin, bins)
	for b := range rows {
		rows[b].Low, rows[b].High = float64(b)/float64(bins), float64(b+1)/float64(bins)
	}
	for i, s := range e.scores {
		p := probabilities(s)[c]
		if !(p >= 0 && p <= 1) {
			continue // NaN or infinite scores
		}
		b := min(int(p*float64(bins)), bins-1)
		rows[b].Count++
		rows[b].Predicted += p
		if e.classes[i] == c {
			rows[b].Observed++
		}
	}
	out := rows[:0]
	for _, r := range rows {
		if r.Count > 0 {
			r.Predicted /= float64(r.Count)
			r.Observed /= float64(r.Count)
			out = append(out, r)
		}
	}
	return out
}

// CalibrationError returns the expected calibration error of a class over
// bins of equal width: the mean distance between predicted and observed
// frequency, weighted by the number of predictions in a bin (0 is
// perfect).
func (e *Evaluation) CalibrationError(label string, bins int) float64 {
	var sum float64
	n := 0
	for _, r := range e.Reliability(label, bins) {
		sum += float64(r.Count) * math.Abs(r.Predicted-r.Observed)
		n += r.Count
	}
	if n == 0 {
		return 0
	}
	return sum / float64(n)
}
