package model

import (
	"cmp"
	"errors"
	"fmt"
	"maps"
	"math"
	"slices"
	"strconv"
	"strings"
	"time"
)

// ErrHistory is returned when a record of a series model lacks the
// features computed from its past: predict it with a History or
// Model.PredictSeries.
var ErrHistory = errors.New("model: the record needs its history")

// Series turns the records of time series into features from their past:
// earlier values (lags), statistics over the last values or a period
// (windows) and changes (differences) of chosen columns. A feature of a
// record only uses records of the same entity with an earlier time, never
// the record itself or later ones, so the target can be one of the
// columns. Config.Series hands them to Train; Series.Features computes
// them for other uses.
//
// The features are numeric columns named after their source column:
// demand_lag24, demand_mean24 (the last 24 values), demand_max_7d (the
// values of the last 7 days), demand_min_24t (the values of the last 24
// units of a numeric time), demand_diff1. Where the past is too short a
// feature is missing; Config.Impute or Config.Gaps decide what the model
// makes of that.
type Series struct {
	// Time names the column that orders the records: a date with a day or
	// a number, such as an hour counter or Unix seconds. Every record needs
	// a time. The column stays an input unless it is in Config.Ignore.
	Time string `json:"time"`
	// Entity optionally names the column that tells the series apart, such
	// as a store or a sensor: the features of a record only use records
	// with the same value. Empty means one series.
	Entity string `json:"entity,omitempty"`
	// Lags maps a column to steps back: 1 is the value of the previous
	// record of the entity, 24 the one 24 records before.
	Lags map[string][]int `json:"lags,omitempty"`
	// Windows maps a column to windows over its past values.
	Windows map[string][]Window `json:"windows,omitempty"`
	// Differences maps a column to steps: k gives the value of the previous
	// record minus the value k records before it.
	Differences map[string][]int `json:"differences,omitempty"`

	// TimeColumn and Sources say how the time and the source columns are
	// read; Train sets them from the training records.
	TimeColumn *Column           `json:"time_column,omitempty"`
	Sources    map[string]Column `json:"sources,omitempty"`

	names []string // the feature names, set by fit and validate
}

// Window is a statistic over the past values of a column: over the last
// Size values, or over the values of a period before the record, Span for
// a date as time and Distance for a numeric time. Exactly one of the three
// is set.
type Window struct {
	// Size is the number of values, the previous Size records of the
	// entity.
	Size int `json:"size,omitempty"`
	// Span is the period before the record for a time that is a date: the
	// records at times in [t-Span, t).
	Span time.Duration `json:"span,omitempty"`
	// Distance is the period before the record in the units of a numeric
	// time: 24 for the last 24 hours of an hour counter.
	Distance float64 `json:"distance,omitempty"`
	// Stats are the statistics; nil means Mean.
	Stats []Stat `json:"stats,omitempty"`
}

// Stat is a statistic of a window.
type Stat int

// The statistics of a window. A window with no value is missing, the
// standard deviation needs two.
const (
	Mean Stat = iota
	Min
	Max
	Std
)

var statNames = []string{"mean", "min", "max", "std"}

func (s Stat) String() string {
	if s < 0 || int(s) >= len(statNames) {
		return fmt.Sprintf("Stat(%d)", int(s))
	}
	return statNames[s]
}

// MarshalText implements encoding.TextMarshaler.
func (s Stat) MarshalText() ([]byte, error) {
	if s < 0 || int(s) >= len(statNames) {
		return nil, fmt.Errorf("model: invalid %v", s)
	}
	return []byte(s.String()), nil
}

// UnmarshalText implements encoding.TextUnmarshaler.
func (s *Stat) UnmarshalText(b []byte) error {
	i := slices.Index(statNames, string(b))
	if i < 0 {
		return fmt.Errorf("model: unknown window statistic %q (mean, min, max or std)", b)
	}
	*s = Stat(i)
	return nil
}

// maxSteps bounds lags, differences and window sizes.
const maxSteps = 100_000

// feature is one feature of a series.
type feature struct {
	name   string
	source string
	lag    int // lag k, or difference k with diff
	diff   bool
	window *Window
	stat   Stat
}

// features lists the features in a fixed order: by source column, then
// lags, differences and windows as configured.
func (s *Series) features() []feature {
	sources := map[string]bool{}
	for c := range s.Lags {
		sources[c] = true
	}
	for c := range s.Windows {
		sources[c] = true
	}
	for c := range s.Differences {
		sources[c] = true
	}
	var out []feature
	for _, c := range slices.Sorted(maps.Keys(sources)) {
		for _, k := range s.Lags[c] {
			out = append(out, feature{name: fmt.Sprintf("%s_lag%d", c, k), source: c, lag: k})
		}
		for _, k := range s.Differences[c] {
			out = append(out, feature{name: fmt.Sprintf("%s_diff%d", c, k), source: c, lag: k, diff: true})
		}
		for i := range s.Windows[c] {
			w := &s.Windows[c][i]
			stats := w.Stats
			if len(stats) == 0 {
				stats = []Stat{Mean}
			}
			for _, st := range stats {
				var name string
				switch {
				case w.Span > 0:
					name = fmt.Sprintf("%s_%v_%s", c, st, spanName(w.Span))
				case w.Distance > 0:
					name = fmt.Sprintf("%s_%v_%st", c, st, strconv.FormatFloat(w.Distance, 'g', -1, 64))
				default:
					name = fmt.Sprintf("%s_%v%d", c, st, w.Size)
				}
				out = append(out, feature{name: name, source: c, window: w, stat: st})
			}
		}
	}
	return out
}

// spanName writes a span short: 7d, 24h, 1h30m, 90s.
func spanName(d time.Duration) string {
	if d%(24*time.Hour) == 0 {
		return fmt.Sprintf("%dd", d/(24*time.Hour))
	}
	out := d.String() // 1h30m0s
	if strings.HasSuffix(out, "m0s") {
		out = strings.TrimSuffix(out, "0s")
	}
	if strings.HasSuffix(out, "h0m") {
		out = strings.TrimSuffix(out, "0m")
	}
	return out
}

// Names returns the names of the feature columns, in a fixed order.
func (s *Series) Names() []string {
	if s.names != nil {
		return slices.Clone(s.names)
	}
	return s.featureNames()
}

func (s *Series) featureNames() []string {
	var out []string
	for _, f := range s.features() {
		out = append(out, f.name)
	}
	return out
}

// check validates the configuration.
func (s *Series) check() error {
	if s.Time == "" {
		return errors.New("model: Series needs a time column")
	}
	if s.Entity == s.Time {
		return errors.New("model: Series: the entity column is the time column")
	}
	if len(s.Lags)+len(s.Windows)+len(s.Differences) == 0 {
		return errors.New("model: Series has no lags, windows or differences")
	}
	steps := func(what string, m map[string][]int) error {
		for c, ks := range m {
			if len(ks) == 0 {
				return fmt.Errorf("model: Series %s of %q are empty", what, c)
			}
			for _, k := range ks {
				if k < 1 || k > maxSteps {
					return fmt.Errorf("model: Series %s of %q: %d is not between 1 and %d", what, c, k, maxSteps)
				}
			}
		}
		return nil
	}
	if err := steps("lags", s.Lags); err != nil {
		return err
	}
	if err := steps("differences", s.Differences); err != nil {
		return err
	}
	for c, ws := range s.Windows {
		if len(ws) == 0 {
			return fmt.Errorf("model: Series windows of %q are empty", c)
		}
		for _, w := range ws {
			set := 0
			for _, on := range []bool{w.Size != 0, w.Span != 0, w.Distance != 0} {
				if on {
					set++
				}
			}
			switch {
			case set != 1:
				return fmt.Errorf("model: Series window of %q needs one of a size, a span or a distance", c)
			case w.Size < 0 || w.Size > maxSteps || w.Span < 0 || !(w.Distance >= 0 && w.Distance <= math.MaxFloat64):
				return fmt.Errorf("model: Series window of %q: size %d, span %v or distance %v out of range", c, w.Size, w.Span, w.Distance)
			}
			for _, st := range w.Stats {
				if st < Mean || st > Std {
					return fmt.Errorf("model: Series window of %q: invalid %v", c, st)
				}
			}
		}
	}
	names := map[string]bool{}
	for _, f := range s.features() {
		if names[f.name] {
			return fmt.Errorf("model: Series computes the feature %q twice", f.name)
		}
		names[f.name] = true
	}
	return nil
}

// fit returns a copy of s with the time and source columns read from the
// records.
func (s *Series) fit(records []Record, cfg Config) (*Series, error) {
	if err := s.check(); err != nil {
		return nil, err
	}
	out := *s
	present := func(name string) bool {
		return slices.ContainsFunc(records, func(r Record) bool { _, ok := r[name]; return ok })
	}
	detect := func(name string) (Column, error) {
		if !present(name) {
			return Column{}, fmt.Errorf("model: Series column %q not found", name)
		}
		return DetectColumn(records, name, Config{Kinds: cfg.Kinds, Levels: cfg.Levels, Impute: true})
	}
	tc, err := detect(s.Time)
	if err != nil {
		return nil, err
	}
	if !tc.HasDate() && tc.Kind != Numeric {
		return nil, fmt.Errorf("model: Series time column %q is %v: it needs a date with a day or a number", s.Time, tc.Kind)
	}
	out.TimeColumn = &tc
	if s.Entity != "" && !present(s.Entity) {
		return nil, fmt.Errorf("model: Series entity column %q not found", s.Entity)
	}
	out.Sources = map[string]Column{}
	for _, f := range out.features() {
		if _, ok := out.Sources[f.source]; ok {
			continue
		}
		c, err := detect(f.source)
		if err != nil {
			return nil, err
		}
		switch c.Kind {
		case Numeric, Duration, Boolean, Ordinal:
		default:
			return nil, fmt.Errorf("model: Series column %q is %v: lags, windows and differences need numbers", f.source, c.Kind)
		}
		out.Sources[f.source] = c
		if w := f.window; w != nil {
			switch {
			case w.Span > 0 && !tc.HasDate():
				return nil, fmt.Errorf("model: Series window of %q: a span needs a date as time; use Distance for the numeric time %q", f.source, s.Time)
			case w.Span > 0 && w.Span < time.Second:
				return nil, fmt.Errorf("model: Series window of %q: a span of %v is below the second of a date", f.source, w.Span)
			case w.Distance > 0 && tc.HasDate():
				return nil, fmt.Errorf("model: Series window of %q: a distance needs a numeric time; use Span for the date %q", f.source, s.Time)
			}
		}
	}
	for _, f := range out.features() {
		if present(f.name) {
			return nil, fmt.Errorf("model: Series feature %q is already a column", f.name)
		}
	}
	out.names = out.featureNames()
	return &out, nil
}

// validate checks a series read from a file.
func (s *Series) validate() error {
	if err := s.check(); err != nil {
		return err
	}
	if s.TimeColumn == nil || s.TimeColumn.Name != s.Time {
		return errors.New("model: Series without its time column")
	}
	for _, f := range s.features() {
		if c, ok := s.Sources[f.source]; !ok || c.Name != f.source {
			return fmt.Errorf("model: Series without its source column %q", f.source)
		}
	}
	s.names = s.featureNames()
	return nil
}

// period returns the period of a window in the units of the time
// column: seconds for a date, the distance for a numeric time; 0 for a
// window by size.
func period(w *Window) float64 {
	if w.Span > 0 {
		return w.Span.Seconds()
	}
	return w.Distance
}

// Features returns copies of the records with the feature columns added,
// in the order of the records, which need not be in time order. A feature
// is empty where the past of the record's entity is too short. A Series
// that Train has not fitted reads its columns from these records.
func (s *Series) Features(records []Record) ([]Record, error) {
	if s.TimeColumn == nil {
		fitted, err := s.fit(records, Config{})
		if err != nil {
			return nil, err
		}
		s = fitted
	}
	sorted, times, err := s.order(records)
	if err != nil {
		return nil, err
	}
	feats := s.features()
	values := map[string][]float64{}
	for src, c := range s.Sources {
		v := make([]float64, len(records))
		for i, r := range records {
			v[i] = math.NaN()
			if raw := strings.TrimSpace(r[src]); raw != "" && !IsMissing(raw) {
				if v[i], err = c.Parse(raw); err != nil {
					return nil, fmt.Errorf("model: record %d: %w", i, err)
				}
			}
		}
		values[src] = v
	}
	out := make([]Record, len(records))
	for _, idx := range sorted {
		q := 0 // idx[:q] are the records with an earlier time
		for _, i := range idx {
			for times[idx[q]] < times[i] {
				q++
			}
			r := make(Record, len(records[i])+len(feats))
			maps.Copy(r, records[i])
			for _, f := range feats {
				v := s.value(f, idx[:q], times, values[f.source], times[i])
				r[f.name] = ""
				if !math.IsNaN(v) {
					r[f.name] = strconv.FormatFloat(v, 'g', -1, 64)
				}
			}
			out[i] = r
		}
	}
	return out, nil
}

// order groups the records by entity and sorts every group by time,
// stable; it returns the groups and the time of every record.
func (s *Series) order(records []Record) ([][]int, []float64, error) {
	times := make([]float64, len(records))
	groups := map[string][]int{}
	var keys []string
	for i, r := range records {
		raw := strings.TrimSpace(r[s.Time])
		if raw == "" || IsMissing(raw) {
			return nil, nil, fmt.Errorf("model: record %d: %w: Series time %q", i, ErrMissing, s.Time)
		}
		t, err := s.TimeColumn.Parse(raw)
		if err != nil {
			return nil, nil, fmt.Errorf("model: record %d: %w", i, err)
		}
		times[i] = t
		key := ""
		if s.Entity != "" {
			key = strings.TrimSpace(r[s.Entity])
		}
		if _, ok := groups[key]; !ok {
			keys = append(keys, key)
		}
		groups[key] = append(groups[key], i)
	}
	out := make([][]int, 0, len(keys))
	for _, k := range keys {
		idx := groups[k]
		slices.SortStableFunc(idx, func(a, b int) int { return cmp.Compare(times[a], times[b]) })
		out = append(out, idx)
	}
	return out, times, nil
}

// value computes feature f from the past records past (in time order) of
// a record at time t; NaN if the past is too short or has no value.
func (s *Series) value(f feature, past []int, times, v []float64, t float64) float64 {
	n := len(past)
	switch {
	case f.diff:
		if n < f.lag+1 {
			return math.NaN()
		}
		return v[past[n-1]] - v[past[n-1-f.lag]]
	case f.window == nil:
		if n < f.lag {
			return math.NaN()
		}
		return v[past[n-f.lag]]
	}
	var from int
	if w := f.window; w.Size > 0 {
		if n < w.Size {
			return math.NaN()
		}
		from = n - w.Size
	} else {
		start := t - period(w)
		if n == 0 || times[past[0]] > start {
			return math.NaN() // the past does not reach back the whole span
		}
		from = n
		for from > 0 && times[past[from-1]] >= start {
			from--
		}
	}
	return stat(f.stat, past[from:], v)
}

// stat returns a statistic of the values v[i] for i in idx that are not
// NaN.
func stat(st Stat, idx []int, v []float64) float64 {
	count, sum := 0, 0.0
	lo, hi := math.Inf(1), math.Inf(-1)
	for _, i := range idx {
		x := v[i]
		if math.IsNaN(x) {
			continue
		}
		count++
		sum += x
		lo, hi = min(lo, x), max(hi, x)
	}
	switch {
	case count == 0, st == Std && count < 2:
		return math.NaN()
	case st == Min:
		return lo
	case st == Max:
		return hi
	case st == Mean:
		return sum / float64(count)
	}
	mean, ss := sum/float64(count), 0.0
	for _, i := range idx {
		if x := v[i]; !math.IsNaN(x) {
			ss += (x - mean) * (x - mean)
		}
	}
	return math.Sqrt(ss / float64(count-1))
}

// seriesRecords fits the series of cfg, adds its features to the records
// and returns them with their times and the config that reads the
// features as numbers. Without Impute, records with a missing feature are
// left out.
func (m *Model) seriesRecords(records []Record, cfg Config) ([]Record, []float64, Config, error) {
	s, err := cfg.Series.fit(records, cfg)
	if err != nil {
		return nil, nil, cfg, err
	}
	if records, err = s.Features(records); err != nil {
		return nil, nil, cfg, err
	}
	names := s.Names()
	if !cfg.Impute {
		kept := records[:0:0]
		for _, r := range records {
			if !slices.ContainsFunc(names, func(n string) bool { return r[n] == "" }) {
				kept = append(kept, r)
			}
		}
		if len(kept) == 0 {
			return nil, nil, cfg, errors.New("model: no record has a past long enough for the Series features; set Impute to keep them")
		}
		records = kept
	}
	cfg.Kinds = maps.Clone(cfg.Kinds)
	if cfg.Kinds == nil {
		cfg.Kinds = map[string]Kind{}
	}
	for _, n := range names {
		if slices.Contains(cfg.Ignore, n) {
			return nil, nil, cfg, fmt.Errorf("model: Series feature %q is in Ignore", n)
		}
		cfg.Kinds[n] = Numeric
	}
	_, times, err := s.order(records)
	if err != nil {
		return nil, nil, cfg, err
	}
	m.Series = s
	return records, times, cfg, nil
}

// timeSplit holds out the latest share ratio of the records, by time.
func timeSplit(times []float64, ratio float64) (train, val []int) {
	idx := make([]int, len(times))
	for i := range idx {
		idx[i] = i
	}
	slices.SortStableFunc(idx, func(a, b int) int { return cmp.Compare(times[a], times[b]) })
	n := int(math.Round(float64(len(idx)) * ratio))
	if n >= len(idx) {
		n = len(idx) - 1
	}
	train, val = idx[:len(idx)-n], idx[len(idx)-n:]
	slices.Sort(train)
	slices.Sort(val)
	return train, val
}

// Order returns the indices of the records in time order, stable for
// records of the same time. A Series that Train has not fitted reads its
// time column from these records.
func (s *Series) Order(records []Record) ([]int, error) {
	if s.TimeColumn == nil {
		fitted, err := s.fit(records, Config{})
		if err != nil {
			return nil, err
		}
		s = fitted
	}
	_, times, err := s.order(records)
	if err != nil {
		return nil, err
	}
	idx := make([]int, len(records))
	for i := range idx {
		idx[i] = i
	}
	slices.SortStableFunc(idx, func(a, b int) int { return cmp.Compare(times[a], times[b]) })
	return idx, nil
}

// Fit returns a copy of the series that reads its time and source columns
// as in the records, as Train does; Features, Order and a model's History
// then read every record the same way.
func (s *Series) Fit(records []Record) (*Series, error) { return s.fit(records, Config{}) }
