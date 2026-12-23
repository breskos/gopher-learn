package auto

import (
	"context"
	"fmt"
	"maps"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/breskos/gopher-learn/gbdt"
	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/nn"
)

// seasons maps the usual steps of a series to the lags that cover one
// cycle and its season (a day and a week for hours) and the window of the
// mean, by the step in seconds.
var seasons = []struct {
	step   time.Duration
	lags   []int
	window int
}{
	{time.Minute, []int{1, 60, 1440}, 60},
	{15 * time.Minute, []int{1, 4, 96, 672}, 4},
	{time.Hour, []int{1, 24, 168}, 24},
	{24 * time.Hour, []int{1, 7, 364}, 7},
	{7 * 24 * time.Hour, []int{1, 4, 52}, 4},
	{30 * 24 * time.Hour, []int{1, 3, 12}, 3},
}

// seriesFeatures chooses lags and a window of the target from the typical
// step between the records of one series (per entity): the step of the
// time in seconds, or a numeric time taken as hours when its step is 1.
// It returns nil if the step fits no season.
func seriesFeatures(records []model.Record, times []float64, entity string, numeric bool) ([]int, int) {
	series := map[string][]float64{}
	for i, r := range records {
		key := ""
		if entity != "" {
			key = strings.TrimSpace(r[entity])
		}
		series[key] = append(series[key], times[i])
	}
	var steps []float64
	for _, ts := range series {
		slices.Sort(ts)
		for i := 1; i < len(ts); i++ {
			if d := ts[i] - ts[i-1]; d > 0 {
				steps = append(steps, d)
			}
		}
	}
	if len(steps) == 0 {
		return nil, 0
	}
	slices.Sort(steps)
	step := steps[len(steps)/2]
	if numeric {
		step *= 3600 // a counter of 1 is taken as hours
		if step != 3600 {
			return nil, 0
		}
	}
	rows := len(records) / max(1, len(series))
	for _, s := range seasons {
		if d := s.step.Seconds(); step < 0.9*d || step > 1.1*d {
			if !(s.step == 30*24*time.Hour && step >= 28*86400 && step <= 31*86400) {
				continue
			}
		}
		// keep the lags that leave most of a series to learn from
		var lags []int
		for _, k := range s.lags {
			if k <= rows/4 {
				lags = append(lags, k)
			}
		}
		if len(lags) == 0 {
			return nil, 0
		}
		return lags, min(s.window, rows/4)
	}
	return nil, 0
}

// addSeries adds the candidates linear-lags and trees-lags to a regression
// in time order: the linear regression and trees-m with lags and a mean of
// the target as features, computed per entity from the records before
// each one. Trees cannot extrapolate a trend, the linear regression can.
// It returns a warning when the step of the time fits no season.
func (s *search) addSeries(records []model.Record, times []float64) string {
	if times == nil || s.profile.Task != nn.Regression || s.profile.Time == "" {
		return ""
	}
	numeric := false
	if c, err := model.DetectColumn(records, s.profile.Time, model.Config{Kinds: s.cfg.Kinds, Impute: true}); err == nil {
		numeric = !c.HasDate()
	}
	lags, window := seriesFeatures(records, times, s.cfg.Entity, numeric)
	if lags == nil {
		return fmt.Sprintf("the records are in time order by %s, but its step fits no season (minutes, quarter hours, hours, days, weeks, months): no candidate with lags; train one with model.Config.Series", s.profile.Time)
	}
	series := func() *model.Series {
		sr := &model.Series{Time: s.profile.Time, Entity: s.cfg.Entity, Lags: map[string][]int{s.cfg.Target: lags}}
		if window > 1 {
			sr.Windows = map[string][]model.Window{s.cfg.Target: {{Size: window}}}
		}
		return sr
	}
	names := make([]string, len(lags))
	for i, k := range lags {
		names[i] = strconv.Itoa(k)
	}
	what := "lags " + strings.Join(names, ", ")
	if window > 1 {
		what += fmt.Sprintf(" and the mean of %d", window)
	}
	s.add(candidate{name: "linear-lags", desc: "linear regression, " + what + " of the target", learner: model.Linear, rank: 1, series: true,
		apply: func(c *model.Config) { c.Series = series() }})
	s.add(candidate{name: "trees-lags", desc: "up to 200 trees of depth 5, " + what + " of the target", learner: model.Trees, rank: 3, series: true,
		apply: func(c *model.Config) { c.Trees, c.Series = gbdt.Config{Trees: 200, MaxDepth: 5}, series() }})
	return ""
}

// seriesTrain trains a series candidate on the records of a split with
// the features of their past among all records, computed once: in folds
// in time order they only use records before the test part, and a
// subset of a rung keeps the true lags (the value an hour before, not the
// one of the previous record in the subset). The model gets the fitted
// series, so it predicts as one trained with Config.Series.
func (s *search) seriesTrain(ctx context.Context, mc model.Config, sp split) (*model.Model, []model.Record, error) {
	s.seriesOnce.Do(func() {
		fitted, err := mc.Series.Fit(s.records)
		if err != nil {
			s.seriesErr = err
			return
		}
		s.series = fitted
		s.featured, s.seriesErr = fitted.Features(s.records)
	})
	if s.seriesErr != nil {
		return nil, nil, s.seriesErr
	}
	train, test := make([]model.Record, len(sp.train)), make([]model.Record, len(sp.test))
	for j, i := range sp.train {
		train[j] = s.featured[i]
	}
	for j, i := range sp.test {
		test[j] = s.featured[i]
	}
	mc.Series = nil
	mc.Kinds = maps.Clone(mc.Kinds)
	if mc.Kinds == nil {
		mc.Kinds = map[string]model.Kind{}
	}
	for _, n := range s.series.Names() {
		mc.Kinds[n] = model.Numeric
	}
	m, _, err := model.Train(ctx, train, mc)
	if err != nil {
		return nil, nil, err
	}
	m.Series = s.series
	return m, test, nil
}

// historyLatency returns the time per prediction of a series model with a
// History that holds the sample, the computing of the features included.
func historyLatency(m *model.Model, sample []model.Record) time.Duration {
	h, err := m.NewHistory()
	if err != nil {
		return 0
	}
	order, err := m.Series.Order(sample)
	if err != nil {
		return 0
	}
	sorted := make([]model.Record, len(order))
	for i, j := range order {
		sorted[i] = sample[j]
	}
	_ = h.Add(sorted[:len(sorted)/2]...)
	rest := sorted[len(sorted)/2:]
	best := time.Duration(1<<63 - 1)
	for range 3 {
		n := 0
		start := time.Now()
		for n == 0 || time.Since(start) < 5*time.Millisecond {
			for _, r := range rest {
				_, _ = h.Predict(r)
			}
			n += len(rest)
		}
		best = min(best, time.Since(start)/time.Duration(max(n, 1)))
	}
	return best
}
