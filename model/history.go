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
	"sync"

	"github.com/breskos/gopher-learn/nn"
)

// History keeps the latest records of every entity of a series model and
// predicts new records with the features of their past (see Series). A
// service adds every record once its target is known and predicts the
// next ones. It keeps as many records per entity as the longest lag,
// difference or window needs, and the records of the longest span. Its
// methods are safe for concurrent use.
type History struct {
	m      *Model
	mu     sync.Mutex
	times  map[string][]float64            // per entity, in order
	values map[string]map[string][]float64 // per entity and source column, parsed
	keep   int                             // records to keep per entity
	span   float64                         // and the records of this period before the latest
	idx    []int                           // 0, 1, 2, …: the positions of the past for Series.value
}

// NewHistory returns an empty history for a series model.
func (m *Model) NewHistory() (*History, error) {
	if m.Series == nil {
		return nil, errors.New("model: a History needs a series model (Config.Series)")
	}
	h := &History{m: m, times: map[string][]float64{}, values: map[string]map[string][]float64{}}
	for _, f := range m.Series.features() {
		switch {
		case f.diff:
			h.keep = max(h.keep, f.lag+1)
		case f.window == nil:
			h.keep = max(h.keep, f.lag)
		case f.window.Size > 0:
			h.keep = max(h.keep, f.window.Size)
		default:
			h.span = max(h.span, period(f.window))
		}
	}
	return h, nil
}

// entity returns the entity of a record and its time.
func (s *Series) entityTime(r Record) (string, float64, error) {
	raw := strings.TrimSpace(r[s.Time])
	if raw == "" || IsMissing(raw) {
		return "", 0, fmt.Errorf("%w: Series time %q", ErrMissing, s.Time)
	}
	t, err := s.TimeColumn.Parse(raw)
	if err != nil {
		return "", 0, err
	}
	key := ""
	if s.Entity != "" {
		key = strings.TrimSpace(r[s.Entity])
	}
	return key, t, nil
}

// Add records records whose values are known, the target among them, in
// any order. Records older than what the history keeps are dropped.
func (h *History) Add(records ...Record) error {
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.add(records...)
}

func (h *History) add(records ...Record) error {
	for _, r := range records {
		key, t, err := h.m.Series.entityTime(r)
		if err != nil {
			return err
		}
		parsed, err := h.m.Series.sourceValues(r)
		if err != nil {
			return err
		}
		ts, vs := h.times[key], h.values[key]
		if vs == nil {
			vs = map[string][]float64{}
		}
		at, _ := slices.BinarySearchFunc(ts, t, func(a, b float64) int {
			if a <= b {
				return -1 // after records of the same time
			}
			return 1
		})
		ts = slices.Insert(ts, at, t)
		for src, v := range parsed {
			vs[src] = slices.Insert(vs[src], at, v)
		}
		// keep the last h.keep records and those within the span
		drop := len(ts) - h.keep
		for drop > 0 && ts[drop-1] >= ts[len(ts)-1]-h.span {
			drop--
		}
		if drop > 0 {
			ts = slices.Delete(ts, 0, drop)
			for src := range vs {
				vs[src] = slices.Delete(vs[src], 0, drop)
			}
		}
		h.times[key], h.values[key] = ts, vs
	}
	return nil
}

// Len returns the number of records the history keeps.
func (h *History) Len() int {
	h.mu.Lock()
	defer h.mu.Unlock()
	n := 0
	for _, ts := range h.times {
		n += len(ts)
	}
	return n
}

// Features returns a copy of r with the features of its past in the
// history.
func (h *History) Features(r Record) (Record, error) {
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.features(r)
}

func (h *History) features(r Record) (Record, error) {
	s := h.m.Series
	key, t, err := s.entityTime(r)
	if err != nil {
		return nil, err
	}
	ts := h.times[key]
	n, _ := slices.BinarySearch(ts, t) // the records before t
	if cap(h.idx) < n {
		h.idx = make([]int, n)
		for i := range h.idx {
			h.idx[i] = i
		}
	}
	vs := h.values[key]
	feats := s.features()
	out := make(Record, len(r)+len(feats))
	maps.Copy(out, r)
	for _, f := range feats {
		out[f.name] = ""
		if v := s.value(f, h.idx[:n], ts, vs[f.source], t); !math.IsNaN(v) {
			out[f.name] = strconv.FormatFloat(v, 'g', -1, 64)
		}
	}
	return out, nil
}

// sourceValues parses the values of the source columns of a record; a
// missing value is NaN.
func (s *Series) sourceValues(r Record) (map[string]float64, error) {
	out := make(map[string]float64, len(s.Sources))
	for src, c := range s.Sources {
		out[src] = math.NaN()
		if raw := strings.TrimSpace(r[src]); raw != "" && !IsMissing(raw) {
			x, err := c.Parse(raw)
			if err != nil {
				return nil, fmt.Errorf("model: history: %w", err)
			}
			out[src] = x
		}
	}
	return out, nil
}

// Predict predicts r with the features of its past in the history; r
// itself is not added.
func (h *History) Predict(r Record) (Prediction, error) {
	x, err := h.Features(r)
	if err != nil {
		return Prediction{}, err
	}
	return h.m.Predict(x)
}

// Forecast predicts records of the future in time order: the prediction
// of a record becomes its target (the value, or the label for
// classification) for the records after it, which forecasts several steps
// ahead when the target is a source of the features. The records hold the
// inputs and the time; the history itself does not change.
func (h *History) Forecast(future []Record) ([]Prediction, error) {
	h.mu.Lock()
	tmp := &History{m: h.m, times: map[string][]float64{}, values: map[string]map[string][]float64{}, keep: h.keep, span: h.span}
	for k := range h.times {
		tmp.times[k] = slices.Clone(h.times[k])
		tmp.values[k] = map[string][]float64{}
		for src, v := range h.values[k] {
			tmp.values[k][src] = slices.Clone(v)
		}
	}
	h.mu.Unlock()
	s := h.m.Series
	times := make([]float64, len(future))
	for i, r := range future {
		var err error
		if _, times[i], err = s.entityTime(r); err != nil {
			return nil, fmt.Errorf("model: future record %d: %w", i, err)
		}
	}
	order := make([]int, len(future))
	for i := range order {
		order[i] = i
	}
	slices.SortStableFunc(order, func(a, b int) int { return cmp.Compare(times[a], times[b]) })
	out := make([]Prediction, len(future))
	for _, i := range order {
		x, err := tmp.features(future[i])
		if err != nil {
			return nil, fmt.Errorf("model: future record %d: %w", i, err)
		}
		p, err := h.m.Predict(x)
		if err != nil {
			return nil, fmt.Errorf("model: future record %d: %w", i, err)
		}
		out[i] = p
		known := maps.Clone(future[i])
		if h.m.Task == nn.Regression {
			known[h.m.Target] = strconv.FormatFloat(p.Value, 'g', -1, 64)
		} else {
			known[h.m.Target] = p.Label
		}
		if err := tmp.add(known); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// PredictSeries predicts r with the features of its past among the
// records of history, which need not be in order; records at the time of
// r or later are not used.
func (m *Model) PredictSeries(history []Record, r Record) (Prediction, error) {
	h, err := m.NewHistory()
	if err != nil {
		return Prediction{}, err
	}
	h.keep, h.span = math.MaxInt, math.Inf(1)
	if err := h.Add(history...); err != nil {
		return Prediction{}, err
	}
	return h.Predict(r)
}
