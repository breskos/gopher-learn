package model

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"

	"github.com/breskos/gopher-learn/nn"
)

// CalibrationMethod selects how class scores become probabilities.
type CalibrationMethod int

const (
	// Platt fits a logistic regression on the log odds of every class
	// score: two parameters per class, smooth and robust on a few hundred
	// records.
	Platt CalibrationMethod = iota + 1
	// Isotonic fits a non-decreasing step function to every class score
	// (pool adjacent violators), interpolated linearly between the steps:
	// it corrects any monotone distortion but needs more records.
	Isotonic
)

var calibrationNames = map[CalibrationMethod]string{Platt: "platt", Isotonic: "isotonic"}

// String returns "platt" or "isotonic".
func (c CalibrationMethod) String() string {
	if n, ok := calibrationNames[c]; ok {
		return n
	}
	return fmt.Sprintf("CalibrationMethod(%d)", int(c))
}

// MarshalText implements encoding.TextMarshaler.
func (c CalibrationMethod) MarshalText() ([]byte, error) {
	if _, ok := calibrationNames[c]; !ok {
		return nil, fmt.Errorf("model: invalid calibration method %d", int(c))
	}
	return []byte(c.String()), nil
}

// UnmarshalText implements encoding.TextUnmarshaler.
func (c *CalibrationMethod) UnmarshalText(b []byte) error {
	for m, n := range calibrationNames {
		if n == string(b) {
			*c = m
			return nil
		}
	}
	return fmt.Errorf("model: unknown calibration method %q", b)
}

// Calibration maps the class scores of a model to probabilities that
// match the observed frequencies: of the records it gives 0.8, about 80 %
// are of that class. For two classes only the second label is calibrated
// and the first gets the rest; for more, every class is calibrated against
// the others and the results are scaled to sum to 1.
type Calibration struct {
	// Method is Platt or Isotonic.
	Method CalibrationMethod `json:"method"`
	// Labels are the classes of the model, in its order.
	Labels []string `json:"labels"`
	// Platt holds a and b per calibrated class: the probability is
	// 1 / (1 + exp(-(a·logit(p) + b))).
	Platt [][2]float64 `json:"platt,omitempty"`
	// Isotonic holds the step function per calibrated class: the scores X
	// in increasing order and the probabilities Y at them.
	Isotonic []Steps `json:"isotonic,omitempty"`
	// KeepLabels keeps the label the model predicts before calibration;
	// only the scores change. Without it the label is the most probable
	// class after calibration, which for a model trained with class
	// weights is mostly the frequent class again.
	KeepLabels bool `json:"keep_labels,omitempty"`
}

// Steps is a non-decreasing function given at points X with values Y,
// linear between them and constant outside.
type Steps struct {
	X []float64 `json:"x"`
	Y []float64 `json:"y"`
}

// at returns the value of the function at x.
func (s Steps) at(x float64) float64 {
	n := len(s.X)
	i, _ := slices.BinarySearch(s.X, x)
	switch i {
	case 0:
		return s.Y[0]
	case n:
		return s.Y[n-1]
	}
	// X[i-1] < x <= X[i]
	x0, x1 := s.X[i-1], s.X[i]
	return s.Y[i-1] + (s.Y[i]-s.Y[i-1])*(x-x0)/(x1-x0)
}

// calibrated returns the number of calibrated classes for k labels.
func calibrated(k int) int {
	if k == 2 {
		return 1
	}
	return k
}

// class returns the index of the label that calibrated class c stands for.
func (c *Calibration) class(i int) int {
	if len(c.Labels) == 2 {
		return 1
	}
	return i
}

// Apply returns a prediction with calibrated scores and, unless
// KeepLabels is set, the most probable class as its label; p is not
// changed.
func (c *Calibration) Apply(p Prediction) Prediction {
	q := Prediction{Label: p.Label, Value: p.Value, Scores: make(map[string]float64, len(p.Scores))}
	for l, v := range p.Scores {
		q.Scores[l] = v
	}
	c.apply(&q)
	return q
}

// apply calibrates the scores of a prediction in place and sets its label
// to the most probable class.
func (c *Calibration) apply(p *Prediction) {
	k := len(c.Labels)
	q := make([]float64, k)
	for i := range calibrated(k) {
		x := p.Scores[c.Labels[c.class(i)]]
		if c.Method == Platt {
			q[c.class(i)] = sigmoid(c.Platt[i][0]*logit(x) + c.Platt[i][1])
		} else {
			q[c.class(i)] = c.Isotonic[i].at(x)
		}
	}
	if k == 2 {
		q[0] = 1 - q[1]
	} else {
		var sum float64
		for _, v := range q {
			sum += v
		}
		for i := range q {
			if sum > 0 {
				q[i] /= sum
			} else {
				q[i] = 1 / float64(k)
			}
		}
	}
	for i, l := range c.Labels {
		p.Scores[l] = q[i]
	}
	if !c.KeepLabels {
		p.Label = c.Labels[nn.ArgMax(q)]
	}
}

// check makes sure the calibration fits a model with the labels, so that
// applying it cannot fail; validate also checks its values.
func (c *Calibration) check(labels []string) error {
	n := calibrated(len(labels))
	switch {
	case len(labels) < 2:
		return errors.New("model: calibration needs classification")
	case !slices.Equal(c.Labels, labels):
		return fmt.Errorf("model: calibration labels %v differ from the model's %v", c.Labels, labels)
	case c.Method == Platt && len(c.Platt) != n:
		return fmt.Errorf("model: Platt calibration needs %d classes, has %d", n, len(c.Platt))
	case c.Method == Isotonic && len(c.Isotonic) != n:
		return fmt.Errorf("model: isotonic calibration needs %d classes, has %d", n, len(c.Isotonic))
	case c.Method != Platt && c.Method != Isotonic:
		return fmt.Errorf("model: invalid calibration method %d", int(c.Method))
	}
	for _, s := range c.Isotonic {
		if len(s.X) == 0 || len(s.X) != len(s.Y) {
			return errors.New("model: isotonic calibration needs as many probabilities as scores, at least one")
		}
	}
	return nil
}

func (c *Calibration) validate(labels []string) error {
	if err := c.check(labels); err != nil {
		return err
	}
	for _, ab := range c.Platt {
		if !finite(ab[0]) || !finite(ab[1]) {
			return errors.New("model: Platt calibration is not finite")
		}
	}
	for _, s := range c.Isotonic {
		if !slices.IsSorted(s.X) || !slices.IsSorted(s.Y) {
			return errors.New("model: isotonic calibration needs points in increasing order")
		}
		for i := range s.X {
			if !finite(s.X[i]) || !(s.Y[i] >= 0 && s.Y[i] <= 1) {
				return errors.New("model: isotonic calibration out of range")
			}
		}
	}
	return nil
}

func finite(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }

func sigmoid(z float64) float64 { return 1 / (1 + math.Exp(-z)) }

func logit(p float64) float64 {
	p = min(max(p, 1e-12), 1-1e-12)
	return math.Log(p / (1 - p))
}

// FitCalibration fits a calibration of the given method to predictions of
// a classifier and the records they belong to. The predictions must be
// out of fold, made by models that did not train on the record: a model
// is more confident on its training records than on new ones, and a
// calibration fitted on them would make it more confident still.
func FitCalibration(records []Record, preds []Prediction, target string, labels []string, method CalibrationMethod) (*Calibration, error) {
	if len(records) != len(preds) {
		return nil, fmt.Errorf("model: %d records but %d predictions", len(records), len(preds))
	}
	if len(labels) < 2 {
		return nil, errors.New("model: calibration needs classification")
	}
	c := &Calibration{Method: method, Labels: slices.Clone(labels)}
	k := calibrated(len(labels))
	for i := range k {
		label := labels[c.class(i)]
		xs, ys := make([]float64, len(preds)), make([]float64, len(preds))
		for j, p := range preds {
			s, ok := p.Scores[label]
			if !ok {
				return nil, fmt.Errorf("model: prediction %d has no score for %q", j, label)
			}
			xs[j] = s
			if strings.TrimSpace(records[j][target]) == label {
				ys[j] = 1
			}
		}
		switch method {
		case Platt:
			a, b := fitPlatt(xs, ys)
			c.Platt = append(c.Platt, [2]float64{a, b})
		case Isotonic:
			c.Isotonic = append(c.Isotonic, fitIsotonic(xs, ys))
		default:
			return nil, fmt.Errorf("model: invalid calibration method %d", int(method))
		}
	}
	return c, nil
}

// fitPlatt fits p(y=1) = sigmoid(a·logit(x) + b) by Newton's method on the
// log loss, with the targets smoothed as Platt proposed (from 0 and 1 to
// 1/(n₀+2) and (n₁+1)/(n₁+2)) so that separable data gives finite values.
func fitPlatt(xs, ys []float64) (float64, float64) {
	var n1 float64
	for _, y := range ys {
		n1 += y
	}
	n0 := float64(len(ys)) - n1
	hi, lo := (n1+1)/(n1+2), 1/(n0+2)
	z := make([]float64, len(xs))
	t := make([]float64, len(xs))
	for i := range xs {
		z[i] = logit(xs[i])
		t[i] = lo
		if ys[i] == 1 {
			t[i] = hi
		}
	}
	a, b := 1.0, 0.0
	loss := func(a, b float64) float64 {
		var l float64
		for i := range z {
			p := min(max(sigmoid(a*z[i]+b), 1e-15), 1-1e-15)
			l -= t[i]*math.Log(p) + (1-t[i])*math.Log(1-p)
		}
		return l
	}
	cur := loss(a, b)
	for range 100 {
		var ga, gb, haa, hab, hbb float64
		for i := range z {
			p := sigmoid(a*z[i] + b)
			d, w := p-t[i], max(p*(1-p), 1e-12)
			ga += d * z[i]
			gb += d
			haa += w * z[i] * z[i]
			hab += w * z[i]
			hbb += w
		}
		haa += 1e-12
		hbb += 1e-12
		det := haa*hbb - hab*hab
		if det <= 0 {
			break
		}
		da, db := (hbb*ga-hab*gb)/det, (haa*gb-hab*ga)/det
		// halve the step until the loss falls
		step := 1.0
		for range 30 {
			na, nb := a-step*da, b-step*db
			if l := loss(na, nb); l <= cur {
				a, b, cur = na, nb, l
				break
			}
			step /= 2
		}
		if math.Abs(step*da)+math.Abs(step*db) < 1e-10 {
			break
		}
	}
	return a, b
}

// fitIsotonic fits a non-decreasing function of x to y with the pool
// adjacent violators algorithm and returns it at the mean x of every block.
// The values are kept within 1/(n+2) and (n+1)/(n+2) for n records, as
// Platt smooths his targets, so that no prediction becomes impossible.
func fitIsotonic(xs, ys []float64) Steps {
	idx := make([]int, len(xs))
	for i := range idx {
		idx[i] = i
	}
	slices.SortStableFunc(idx, func(a, b int) int {
		switch {
		case xs[a] < xs[b]:
			return -1
		case xs[a] > xs[b]:
			return 1
		}
		return 0
	})
	type block struct{ sumX, sumY, n float64 }
	var blocks []block
	for _, i := range idx {
		blocks = append(blocks, block{xs[i], ys[i], 1})
		for len(blocks) > 1 {
			a, b := blocks[len(blocks)-2], blocks[len(blocks)-1]
			if a.sumY/a.n < b.sumY/b.n {
				break
			}
			blocks = append(blocks[:len(blocks)-2], block{a.sumX + b.sumX, a.sumY + b.sumY, a.n + b.n})
		}
	}
	s := Steps{X: make([]float64, len(blocks)), Y: make([]float64, len(blocks))}
	n := float64(len(xs))
	lo, hi := 1/(n+2), (n+1)/(n+2)
	for i, b := range blocks {
		s.X[i], s.Y[i] = b.sumX/b.n, min(max(b.sumY/b.n, lo), hi)
	}
	return s
}

// CalibrationConfig configures TrainCalibrated.
type CalibrationConfig struct {
	// Method is Platt (the default) or Isotonic.
	Method CalibrationMethod
	// Folds is the number of folds for the out-of-fold predictions the
	// calibration learns from. Default 5.
	Folds int
}

// TrainCalibrated trains a classifier on all records and calibrates its
// scores on out-of-fold predictions: for every one of Folds stratified
// folds, a model trained on the other folds predicts it. Learner Combined
// is not supported; calibrate an ensemble with FitCalibration on the
// out-of-fold predictions of TrainEnsemble's members combined.
func TrainCalibrated(ctx context.Context, records []Record, cfg Config, cc CalibrationConfig) (*Model, error) {
	if cfg.Task != nn.Classification {
		return nil, errors.New("model: calibration needs classification")
	}
	if cc.Method == 0 {
		cc.Method = Platt
	}
	if cc.Folds == 0 {
		cc.Folds = 5
	}
	if cc.Folds < 2 || cc.Folds > len(records) {
		return nil, fmt.Errorf("model: need between 2 and %d folds, got %d", len(records), cc.Folds)
	}
	folds := stratifiedFolds(records, cfg, cc.Folds)
	oof := make([]Prediction, len(records))
	for f, test := range folds {
		var train []Record
		for g, idx := range folds {
			if g != f {
				for _, i := range idx {
					train = append(train, records[i])
				}
			}
		}
		m, _, err := Train(ctx, train, cfg)
		if err != nil {
			return nil, fmt.Errorf("model: fold %d: %w", f, err)
		}
		for _, i := range test {
			if oof[i], err = m.Predict(records[i]); err != nil {
				return nil, fmt.Errorf("model: record %d: %w", i, err)
			}
		}
	}
	m, _, err := Train(ctx, records, cfg)
	if err != nil {
		return nil, err
	}
	if m.Calibration, err = FitCalibration(records, oof, cfg.Target, m.labels(), cc.Method); err != nil {
		return nil, err
	}
	return m, nil
}
