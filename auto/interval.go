package auto

import (
	"context"
	"fmt"
	"math"
	"strconv"
	"strings"
	"time"

	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/nn"
)

// intervalLevels are the quantiles of the 80 % interval Fit gives a
// regression model.
var intervalLevels = []float64{0.1, 0.9}

// maxCoverageGap is how far the coverage of the interval on the folds may
// be from 80 % for the final model to get it.
const maxCoverageGap = 0.1

// IntervalReport is the 80 % prediction interval Fit trains for the winner
// of a regression (model.Config.Intervals) and how often it held the target
// on the folds of the search (in time order where the search uses them).
type IntervalReport struct {
	// Low and High are the quantile levels, 0.1 and 0.9.
	Low  float64 `json:"low"`
	High float64 `json:"high"`
	// Coverage is the share of the records of all folds whose target lies
	// in the interval, Scores the share per fold; 0.8 is ideal.
	Coverage float64   `json:"coverage,omitempty"`
	Scores   []float64 `json:"scores,omitempty"`
	// Width is the mean width of the interval, in the units of the target.
	Width float64 `json:"width,omitempty"`
	// Mean is the metric of the point predictions of the models with the
	// interval on the folds: trees learn the interval with two more tree
	// models and predict as before, a network learns it with two more
	// outputs and may change a little.
	Mean float64 `json:"mean,omitempty"`
	// Size and Latency are those of the model with the interval, on the
	// first fold.
	Size    int           `json:"size,omitempty"`
	Latency time.Duration `json:"latency,omitempty"`
	// Adopted reports whether the final model has the interval: only if
	// Coverage is within 10 points of 80 %, the model keeps MaxSize and
	// MaxLatency and a network with the interval predicts not worse by more
	// than one standard deviation of the folds.
	Adopted bool `json:"adopted"`
	// Status says what was done and why.
	Status string `json:"status"`
}

// intervals trains the winner of a regression with an 80 % interval on the
// folds of the search and adopts it for the final model if it held 70 to
// 90 % of the targets there, keeps the limits and, for networks, the point
// predictions do not get worse by more than one standard deviation of the
// folds.
func (s *search) intervals(ctx context.Context, rep *Report) {
	if s.profile.Task != nn.Regression || rep.Winner < 0 {
		return
	}
	w := rep.Winner
	c, r := s.cands[w], s.results[w]
	iv := &IntervalReport{Low: intervalLevels[0], High: intervalLevels[1]}
	rep.Interval = iv
	switch {
	case c.learner != model.Network && c.learner != model.Trees:
		iv.Status = fmt.Sprintf("none: %v models have no interval", c.learner)
		return
	case ctx.Err() != nil:
		iv.Status = "stopped by the budget"
		return
	}
	fs, _ := s.splits(r.Rows)
	out := make([]outcome, len(fs))
	inside, count := make([]int, len(fs)), make([]int, len(fs))
	width := make([]float64, len(fs))
	s.parallel(ctx, len(fs), func(f, workers int) {
		mc := s.config(c, s.seed(32, w, f), workers)
		mc.Intervals = intervalLevels
		out[f] = s.trainConfig(ctx, mc, fs[f], f == 0)
		for j, p := range out[f].preds {
			y, err := strconv.ParseFloat(strings.TrimSpace(s.records[fs[f].test[j]][s.cfg.Target]), 64)
			if err != nil || p.Interval == nil {
				continue
			}
			count[f]++
			width[f] += p.Interval.High - p.Interval.Low
			if p.Interval.Low <= y && y <= p.Interval.High {
				inside[f]++
			}
		}
	})
	if err := firstError(out); err != nil {
		iv.Status = "failed: " + err.Error()
		return
	}
	if !complete(out) || ctx.Err() != nil {
		iv.Status = "stopped by the budget"
		return
	}
	var in, n int
	var wsum float64
	scores := make([]float64, len(fs))
	iv.Scores = make([]float64, len(fs))
	for f := range fs {
		in, n, wsum = in+inside[f], n+count[f], wsum+width[f]
		iv.Scores[f] = float64(inside[f]) / float64(max(count[f], 1))
		scores[f] = out[f].score
	}
	if n == 0 {
		iv.Status = "failed: no interval predicted"
		return
	}
	iv.Coverage, iv.Width = float64(in)/float64(n), wsum/float64(n)
	iv.Mean, _ = meanStd(scores)
	var cnt counter
	if err := writeModel(&cnt, out[0].model); err == nil {
		iv.Size = int(cnt)
	}
	iv.Latency = latency(out[0].model, s.latencySample())
	want := iv.High - iv.Low
	switch {
	case math.Abs(iv.Coverage-want) > maxCoverageGap:
		iv.Status = fmt.Sprintf("left out: it held %s instead of %s of the targets, so it would mislead", formatPercent(iv.Coverage), formatPercent(want))
	case c.learner == model.Network && !s.better(iv.Mean, r.Mean) && math.Abs(iv.Mean-r.Mean) > r.Std:
		iv.Status = fmt.Sprintf("left out: the network with the interval predicts worse (%s %s)", rep.Metric, formatScore(iv.Mean))
	case s.cfg.MaxSize > 0 && iv.Size > s.cfg.MaxSize:
		iv.Status = "left out: larger than MaxSize " + formatBytes(s.cfg.MaxSize)
	case s.cfg.MaxLatency > 0 && iv.Latency > s.cfg.MaxLatency:
		iv.Status = "left out: slower than MaxLatency " + formatDuration(s.cfg.MaxLatency)
	default:
		iv.Adopted, iv.Status = true, "adopted"
	}
}

// writeInterval prints the interval of the winner.
func (r *Report) writeInterval(b *strings.Builder) {
	iv := r.Interval
	level := formatPercent(iv.High - iv.Low)
	if iv.Coverage == 0 {
		fmt.Fprintf(b, "\ninterval: %s.\n", iv.Status)
		return
	}
	fmt.Fprintf(b, "\ninterval: the %s interval held the target on %s of the fold records (per fold", level, formatPercent(iv.Coverage))
	for _, x := range iv.Scores {
		fmt.Fprintf(b, " %s", formatPercent(x))
	}
	fmt.Fprintf(b, "), mean width %s, %s %s: %s.\n", formatScore(iv.Width), r.Metric, formatScore(iv.Mean), iv.Status)
}
