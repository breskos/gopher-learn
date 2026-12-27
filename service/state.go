package service

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"slices"
	"time"

	"github.com/breskos/gopher-learn/learn"
)

// stateFormat is the version of the JSON format of State.
const stateFormat = 1

// State is what a service holds besides its networks: the predictions that
// wait for their feedback, the labeled samples of the replay buffer and of
// the holdout set, the counter of the event IDs and the range of values the
// outlier filter learned. A service restarted with Config.State (and the
// live network, saved with SnapshotDir or OnPublish) accepts the feedback
// for events of before the restart, replays what it learned and keeps its
// holdout set for the guardrail. Inputs are stored as the network sees them
// (scaled), values in network units.
//
// The versions, the drift detectors, the prequential evaluation and Stats
// start anew.
type State struct {
	// Format is the version of the format; a state of another version is
	// refused.
	Format int `json:"format"`
	// Task, Inputs and Labels describe the network the state belongs to;
	// a service with another network refuses the state.
	Task   string   `json:"task"`
	Inputs int      `json:"inputs"`
	Labels []string `json:"labels,omitempty"`
	// Prefix and Counter make the event IDs: Prefix followed by the
	// counter in base 36, so IDs stay unique across restarts.
	Prefix  string `json:"prefix"`
	Counter uint64 `json:"counter"`
	// Pending holds the predictions that wait for feedback, Replay the
	// replay buffer and Holdout the rolling holdout set.
	Pending []PendingEvent `json:"pending"`
	Replay  []StoredSample `json:"replay"`
	Holdout []StoredSample `json:"holdout"`
	// Values is what the outlier filter learned about the regression
	// values.
	Values ValueStats `json:"values"`
}

// PendingEvent is a prediction that waits for its feedback.
type PendingEvent struct {
	// ID is the event ID Predict returned.
	ID string `json:"id"`
	// Input is the scaled input and Output the output of the live network
	// at the time of the prediction.
	Input  []float64 `json:"input"`
	Output []float64 `json:"output"`
	// Expires is when the event is dropped without feedback (Config.PendingTTL).
	Expires time.Time `json:"expires"`
}

// StoredSample is a labeled sample of the replay buffer or the holdout set.
type StoredSample struct {
	// ID is the event ID of the sample, so a correction can replace it.
	ID string `json:"id"`
	// Input is the scaled input; Label the class (classification) or
	// Value the target in network units (regression).
	Input []float64 `json:"input"`
	Label string    `json:"label,omitempty"`
	Value float64   `json:"value,omitempty"`
}

// ValueStats are the robust statistics of the regression values that the
// outlier filter compares new values with.
type ValueStats struct {
	// N is the number of values seen, Mean their running mean and Dev
	// their mean absolute deviation, both over about the last 200 values.
	N    int     `json:"n"`
	Mean float64 `json:"mean"`
	Dev  float64 `json:"dev"`
}

// State returns the current state, oldest entries first. It waits for a
// running update; predictions go on.
func (s *Service) State() *State {
	s.tmu.Lock()
	defer s.tmu.Unlock()
	st := &State{Format: stateFormat, Task: s.task.String(), Inputs: s.shadowInputs(), Labels: slices.Clone(s.labels),
		Values: ValueStats{N: s.values.n, Mean: s.values.mean, Dev: s.values.dev}}
	st.Replay, st.Holdout = s.replay.stored(), s.holdout.stored()
	s.pmu.Lock()
	defer s.pmu.Unlock()
	s.expire(s.now())
	st.Prefix, st.Counter = s.prefix, s.counter
	for _, q := range s.queue[s.head:] {
		if p, ok := s.pending[q.id]; ok && p.expires.Equal(q.expires) {
			st.Pending = append(st.Pending, PendingEvent{ID: q.id, Input: slices.Clone(p.x), Output: slices.Clone(p.out), Expires: p.expires})
		}
	}
	return st
}

// stored returns the entries oldest first.
func (r *replay) stored() []StoredSample {
	out := make([]StoredSample, 0, len(r.entries))
	for k := range len(r.entries) {
		e := r.entries[(r.next+k)%len(r.entries)]
		out = append(out, StoredSample{ID: e.id, Input: slices.Clone(e.sample.Vector), Label: e.sample.Label, Value: e.sample.Value})
	}
	return out
}

// WriteState writes the current state as JSON.
func (s *Service) WriteState(w io.Writer) error {
	return json.NewEncoder(w).Encode(s.State())
}

// ReadState reads a state written by WriteState.
func ReadState(r io.Reader) (*State, error) {
	var st State
	if err := json.NewDecoder(r).Decode(&st); err != nil {
		return nil, fmt.Errorf("service: state: %w", err)
	}
	if st.Format != stateFormat {
		return nil, fmt.Errorf("service: state format %d, want %d", st.Format, stateFormat)
	}
	return &st, nil
}

// restore loads a state into a new service. Expired events are dropped;
// buffers smaller than the state keep its newest entries.
func (s *Service) restore(st *State, inputs, outputs int) error {
	if st.Format != stateFormat {
		return fmt.Errorf("service: state format %d, want %d", st.Format, stateFormat)
	}
	if st.Task != s.task.String() {
		return fmt.Errorf("service: the state is of a %s service, this one is %s", st.Task, s.task)
	}

	if st.Inputs != inputs {
		return fmt.Errorf("service: the state has %d inputs, the network %d", st.Inputs, inputs)
	}
	if !slices.Equal(st.Labels, s.labels) {
		return fmt.Errorf("service: the state has the classes %v, the network %v", st.Labels, s.labels)
	}
	finite := func(v []float64) bool {
		return !slices.ContainsFunc(v, func(x float64) bool { return math.IsNaN(x) || math.IsInf(x, 0) })
	}
	seen := map[string]bool{}
	sample := func(e StoredSample) (*learn.Sample, error) {
		if e.ID == "" || seen[e.ID] {
			return nil, fmt.Errorf("service: state: the sample ID %q is empty or used twice", e.ID)
		}
		seen[e.ID] = true
		if len(e.Input) != inputs || !finite(e.Input) || math.IsNaN(e.Value) || math.IsInf(e.Value, 0) {
			return nil, fmt.Errorf("service: state: sample %q has %d inputs or values that are not finite", e.ID, len(e.Input))
		}
		smp := &learn.Sample{Vector: slices.Clone(e.Input), Label: e.Label, Value: e.Value}
		if err := s.set.Prepare(smp); err != nil {
			return nil, fmt.Errorf("service: state: sample %q: %w", e.ID, err)
		}
		return smp, nil
	}
	for _, list := range []struct {
		from []StoredSample
		to   *replay
	}{{st.Replay, &s.replay}, {st.Holdout, &s.holdout}} {
		for _, e := range list.from {
			smp, err := sample(e)
			if err != nil {
				return err
			}
			list.to.add(e.ID, smp)
		}
	}
	if st.Values.N < 0 || math.IsNaN(st.Values.Mean) || math.IsInf(st.Values.Mean, 0) || !(st.Values.Dev >= 0) || math.IsInf(st.Values.Dev, 0) {
		return errors.New("service: state: invalid value statistics")
	}
	s.values = robust{n: st.Values.N, mean: st.Values.Mean, dev: st.Values.Dev}

	s.pmu.Lock()
	defer s.pmu.Unlock()
	if st.Prefix != "" {
		s.prefix, s.counter = st.Prefix, st.Counter
	}
	events := slices.Clone(st.Pending)
	slices.SortStableFunc(events, func(a, b PendingEvent) int { return a.Expires.Compare(b.Expires) })
	now := s.now()
	for _, p := range events {
		if p.ID == "" || s.pending[p.ID] != nil || seen[p.ID] {
			return fmt.Errorf("service: state: the event ID %q is empty or used twice", p.ID)
		}
		if len(p.Input) != inputs || len(p.Output) != outputs || !finite(p.Input) || !finite(p.Output) {
			return fmt.Errorf("service: state: event %q has %d inputs and %d outputs", p.ID, len(p.Input), len(p.Output))
		}
		if !now.Before(p.Expires) {
			s.expired++
			continue
		}
		for len(s.pending) >= s.cfg.PendingSize {
			s.evictOldest()
		}
		s.pending[p.ID] = &pending{x: slices.Clone(p.Input), out: slices.Clone(p.Output), expires: p.Expires}
		s.queue = append(s.queue, queued{p.ID, p.Expires})
	}
	return nil
}
