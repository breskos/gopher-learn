package model

import (
	"errors"
	"fmt"

	"github.com/breskos/gopher-learn/nn"
)

// Interval is the range in which the target of a record lies with the
// probability of Config.Intervals, in the units of the target.
type Interval struct {
	// Low and High are the predicted quantiles of the levels in
	// Model.Intervals, Low ≤ High.
	Low  float64 `json:"low"`
	High float64 `json:"high"`
}

// checkLoss checks Config.Fit.Loss and Config.Intervals: both train
// networks for regression.
func checkLoss(cfg Config) error {
	loss, levels := cfg.Fit.Loss, cfg.Intervals
	if loss == nil && levels == nil {
		return nil
	}
	if cfg.Task != nn.Regression {
		return errors.New("model: Fit.Loss and Intervals are for regression; classification trains with cross-entropy")
	}
	if cfg.Learner != Network {
		return fmt.Errorf("model: Fit.Loss and Intervals train networks, not the learner %v", cfg.Learner)
	}
	if levels != nil {
		if len(levels) != 2 || !(levels[0] > 0 && levels[0] < levels[1] && levels[1] < 1) {
			return fmt.Errorf("model: Intervals needs two levels with 0 < low < high < 1, got %v", levels)
		}
	}
	if loss == nil {
		return nil
	}
	if v, ok := loss.(interface{ Validate() error }); ok {
		if err := v.Validate(); err != nil {
			return err
		}
	}
	switch l := loss.(type) {
	case nn.Gaussian:
		return errors.New("model: nn.Gaussian needs two outputs per target; use Intervals for a range")
	case nn.Quantile:
		if len(l.Levels) > 1 {
			return errors.New("model: nn.Quantile with several levels needs several outputs; use Intervals for a range")
		}
	}
	return nil
}

// intervalLoss trains the outputs of a regression network with intervals:
// the value with the point loss (half squared error if nil), and the low
// and high quantile with the pinball loss, all against the same target.
type intervalLoss struct {
	point  nn.Loss
	levels []float64
}

// Loss implements nn.Loss; target has one value.
func (l intervalLoss) Loss(y, target, dy []float64) float64 {
	t := target[0]
	var loss float64
	if l.point != nil {
		loss = l.point.Loss(y[:1], target[:1], dy[:1])
	} else {
		diff := y[0] - t
		dy[0] = diff
		loss = 0.5 * diff * diff
	}
	for i, alpha := range l.levels {
		v := y[1+i]
		if diff := t - v; diff > 0 {
			dy[1+i] = -alpha
			loss += alpha * diff
		} else {
			dy[1+i] = 1 - alpha
			loss -= (1 - alpha) * diff
		}
	}
	return loss
}

// TargetSize implements the target size of nn.Loss: one value.
func (intervalLoss) TargetSize(int) int { return 1 }
