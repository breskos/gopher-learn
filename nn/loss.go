package nn

import (
	"fmt"
	"math"
)

// Loss measures how far the outputs y of a network are from a target. Loss
// returns the loss of one sample and writes its gradient with respect to y
// into dy, which has the length of y.
//
// [FitConfig.Loss] trains with a Loss; for a single step, turn it into a
// [Gradient] with [Activation.Backward] (see the example of
// [Network.TrainBatchGradient]). A Loss that also implements
// interface{ Validate() error } is checked by Fit before training.
type Loss interface {
	Loss(y, target, dy []float64) float64
}

// SquaredError is half the squared error, ½·(y−t)², summed over the outputs:
// the loss of networks without a softmax output so far. It learns the mean
// of the target.
type SquaredError struct{}

// Loss implements [Loss].
func (SquaredError) Loss(y, target, dy []float64) float64 {
	var l float64
	for o, v := range y {
		diff := v - target[o]
		dy[o] = diff
		l += 0.5 * diff * diff
	}
	return l
}

// AbsoluteError is |y−t|, summed over the outputs. It learns the median of
// the target, which outliers do not move. Its gradient is ±1 (0 at the
// target), so a decaying learning rate helps it settle.
type AbsoluteError struct{}

// Loss implements [Loss].
func (AbsoluteError) Loss(y, target, dy []float64) float64 {
	var l float64
	for o, v := range y {
		diff := v - target[o]
		dy[o] = sign(diff)
		l += math.Abs(diff)
	}
	return l
}

// Huber is squared for errors up to Delta and linear beyond, summed over the
// outputs: ½·e² for |e| ≤ Delta, Delta·(|e| − ½·Delta) otherwise. It learns
// like SquaredError near the target and like AbsoluteError for outliers,
// whose gradient it caps at Delta. Choose Delta about where errors stop
// being noise and start being outliers, in the units of the target (after
// scaling). Zero means 1.
type Huber struct {
	Delta float64
}

// Loss implements [Loss].
func (h Huber) Loss(y, target, dy []float64) float64 {
	delta := h.Delta
	if delta == 0 {
		delta = 1
	}
	var l float64
	for o, v := range y {
		diff := v - target[o]
		if a := math.Abs(diff); a <= delta {
			dy[o] = diff
			l += 0.5 * diff * diff
		} else {
			dy[o] = delta * sign(diff)
			l += delta * (a - 0.5*delta)
		}
	}
	return l
}

// Validate reports a Delta that is negative or not finite.
func (h Huber) Validate() error {
	if !(h.Delta >= 0) || math.IsInf(h.Delta, 0) {
		return fmt.Errorf("nn: Huber delta must be positive, got %v", h.Delta)
	}
	return nil
}

// Quantile is the pinball loss, summed over the outputs: α·(t−y) if the
// output is below the target, (1−α)·(y−t) above. An output trained with it
// learns the quantile α of the target given the inputs: with α = 0.9, nine
// of ten targets lie below it. Levels holds α for every output, so a network
// with two outputs and Levels {0.1, 0.9} learns the bounds of an 80 %
// interval at once; a single level applies to all outputs, and none means
// the median (0.5).
type Quantile struct {
	Levels []float64
}

// Loss implements [Loss].
func (q Quantile) Loss(y, target, dy []float64) float64 {
	var l float64
	for o, v := range y {
		alpha := q.level(o)
		diff := target[o] - v
		if diff > 0 {
			dy[o] = -alpha
			l += alpha * diff
		} else {
			dy[o] = 1 - alpha
			if diff == 0 {
				dy[o] = 0.5 - alpha // between both slopes, 0 for the median
			}
			l -= (1 - alpha) * diff
		}
	}
	return l
}

func (q Quantile) level(o int) float64 {
	switch len(q.Levels) {
	case 0:
		return 0.5
	case 1:
		return q.Levels[0]
	default:
		return q.Levels[o]
	}
}

// Validate reports levels outside (0, 1).
func (q Quantile) Validate() error {
	for i, a := range q.Levels {
		if !(a > 0 && a < 1) {
			return fmt.Errorf("nn: quantile level %d must be in (0, 1), got %v", i, a)
		}
	}
	return nil
}

// validateLoss checks a Loss for the given number of outputs.
func validateLoss(loss Loss, outputs int) error {
	if v, ok := loss.(interface{ Validate() error }); ok {
		if err := v.Validate(); err != nil {
			return err
		}
	}
	if q, ok := loss.(Quantile); ok && len(q.Levels) > 1 && len(q.Levels) != outputs {
		return fmt.Errorf("nn: %d quantile levels for %d outputs", len(q.Levels), outputs)
	}
	return nil
}

func sign(v float64) float64 {
	switch {
	case v > 0:
		return 1
	case v < 0:
		return -1
	default:
		return 0
	}
}

// lossGradient returns the Gradient of loss against targets for a network
// whose output layer has the activation act, with optional weights per
// sample; dy is a buffer of the size of the output.
func lossGradient(loss Loss, act Activation, targets [][]float64, weights []float64, dy []float64) Gradient {
	return func(k int, y, dz []float64) float64 {
		l := loss.Loss(y, targets[k], dy)
		act.Backward(y, dy, dz)
		if weights != nil {
			w := weights[k]
			for o := range dz {
				dz[o] *= w
			}
			l *= w
		}
		return l
	}
}
