package auto

import (
	"fmt"
	"slices"
	"strings"

	"github.com/breskos/gopher-learn/model"
)

// timeOrder finds the column that puts the records in time order (see
// Config.TimeColumn), records it in the profile and returns the time of
// every record in seconds, or nil for random folds.
func timeOrder(records []model.Record, p *Profile, cfg Config) ([]float64, error) {
	name := cfg.TimeColumn
	if name == "-" {
		return nil, nil
	}
	explicit := name != ""
	detect := func(n string) (model.Column, error) {
		return model.DetectColumn(records, n, model.Config{Kinds: cfg.Kinds, Levels: cfg.Levels, Impute: true})
	}
	if !explicit {
		var dates []string
		for _, cp := range p.Columns {
			if cp.Kind != model.Date {
				continue
			}
			if c, err := detect(cp.Name); err == nil && c.HasDate() {
				dates = append(dates, cp.Name)
			}
		}
		switch len(dates) {
		case 0:
			return nil, nil
		case 1:
			name = dates[0]
		default:
			p.Warnings = append(p.Warnings, fmt.Sprintf("the folds are random, but the date columns %s may put the records in time order: set Config.TimeColumn to one of them, or to \"-\"", strings.Join(dates, ", ")))
			return nil, nil
		}
	} else if !slices.ContainsFunc(records, func(r model.Record) bool { _, ok := r[name]; return ok }) {
		return nil, fmt.Errorf("auto: time column %q not found", name)
	}
	c, err := detect(name)
	if err != nil {
		return nil, fmt.Errorf("auto: time column: %w", err)
	}
	if !c.HasDate() {
		what := c.Kind.String()
		if c.Kind == model.Date {
			what = "a time of day"
		}
		return nil, fmt.Errorf("auto: time column %q is %s, not a date with a day: every value must be a date in one format, or missing", name, what)
	}
	times := make([]float64, len(records))
	for i, r := range records {
		v := strings.TrimSpace(r[name])
		if v == "" || model.IsMissing(v) {
			if explicit {
				return nil, fmt.Errorf("auto: record %d has no time in %q", i, name)
			}
			p.Warnings = append(p.Warnings, fmt.Sprintf("the folds are random, because the date column %s has gaps: set Config.TimeColumn after filling them, or to \"-\"", name))
			return nil, nil
		}
		if times[i], err = c.Parse(v); err != nil {
			return nil, fmt.Errorf("auto: record %d: %w", i, err)
		}
	}
	p.Time = name
	return times, nil
}

// setTimes puts the search in time order.
func (s *search) setTimes(times []float64) {
	if times == nil {
		return
	}
	s.times = times
	s.order = make([]int, len(times))
	for i := range s.order {
		s.order[i] = i
	}
	slices.SortStableFunc(s.order, func(a, b int) int {
		switch {
		case times[a] < times[b]:
			return -1
		case times[a] > times[b]:
			return 1
		}
		return 0
	})
}
