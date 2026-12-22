package model

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"

	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/linear"
	"github.com/breskos/gopher-learn/nn"
)

// Method says how an Ensemble combines the predictions of its members.
type Method int

const (
	// Voting averages the class probabilities or values of the members,
	// weighted by Ensemble.Weights.
	Voting Method = iota
	// Stacking feeds the class probabilities or values of the members to a
	// meta model, logistic regression for classification and linear
	// regression for regression, which learned from out-of-fold
	// predictions how far to trust each member.
	Stacking
)

var methodNames = [...]string{"voting", "stacking"}

// String returns the name of the method.
func (m Method) String() string {
	if m < 0 || int(m) >= len(methodNames) {
		return fmt.Sprintf("Method(%d)", int(m))
	}
	return methodNames[m]
}

// MarshalText implements encoding.TextMarshaler.
func (m Method) MarshalText() ([]byte, error) {
	if m < 0 || int(m) >= len(methodNames) {
		return nil, fmt.Errorf("model: invalid method %d", int(m))
	}
	return []byte(methodNames[m]), nil
}

// UnmarshalText implements encoding.TextUnmarshaler.
func (m *Method) UnmarshalText(b []byte) error {
	i := slices.Index(methodNames[:], string(b))
	if i < 0 {
		return fmt.Errorf("model: unknown method %q", b)
	}
	*m = Method(i)
	return nil
}

// Ensemble combines models trained on the same data for the same target.
// It is the learner of a Model whose Learner is Combined; the members are
// complete models with their own columns and encoders.
type Ensemble struct {
	// Method is Voting or Stacking.
	Method Method `json:"method"`
	// Members are the combined models, none of them an ensemble.
	Members []*Model `json:"members"`
	// Weights holds the voting weight of every member, summing to 1
	// (Voting only).
	Weights []float64 `json:"weights,omitempty"`
	// Logistic is the meta model of a stacked classification: its inputs
	// are the class probabilities of every member, member after member,
	// in the order of the labels.
	Logistic *linear.Logistic `json:"logistic,omitempty"`
	// Linear is the meta model of a stacked regression: its inputs are
	// the values of the members.
	Linear *linear.Regression `json:"linear,omitempty"`
}

// outputs returns the predictions of a member as numbers: the class
// probabilities in the order of labels, or the value.
func outputs(p Prediction, labels []string) []float64 {
	if labels == nil {
		return []float64{p.Value}
	}
	out := make([]float64, len(labels))
	for i, l := range labels {
		out[i] = p.Scores[l]
	}
	return out
}

// predict combines the predictions of the members for one record.
func (e *Ensemble) predict(r Record) (Prediction, error) {
	preds := make([]Prediction, len(e.Members))
	for k, m := range e.Members {
		var err error
		if preds[k], err = m.Predict(r); err != nil {
			return Prediction{}, err
		}
	}
	return e.Combine(preds)
}

// Combine returns the prediction of the ensemble from the predictions of
// its members for one record, one per member in their order. With the
// out-of-fold predictions of models configured like the members, it scores
// the ensemble without training it again.
func (e *Ensemble) Combine(preds []Prediction) (Prediction, error) {
	if len(preds) != len(e.Members) || len(e.Members) == 0 {
		return Prediction{}, fmt.Errorf("model: %d predictions for %d members", len(preds), len(e.Members))
	}
	task, labels := e.Members[0].Task, e.Members[0].labels()
	x := make([]float64, 0, len(e.Members)*max(len(labels), 1))
	var sum []float64
	if e.Method == Voting {
		sum = make([]float64, max(len(labels), 1))
	}
	for k, p := range preds {
		out := outputs(p, labels)
		if e.Method == Voting {
			for i, v := range out {
				sum[i] += e.Weights[k] * v
			}
			continue
		}
		x = append(x, out...)
	}
	switch {
	case e.Method == Voting && task == nn.Regression:
		return Prediction{Value: sum[0]}, nil
	case e.Method == Voting:
		return scores(labels, sum), nil
	case task == nn.Regression:
		v, err := e.Linear.Predict(x)
		return Prediction{Value: v}, err
	}
	p, err := e.Logistic.Probabilities(x)
	if err != nil {
		return Prediction{}, err
	}
	return scores(labels, p), nil
}

// validate checks the ensemble of a model with the given task, target and
// columns.
func (e *Ensemble) validate(task nn.Task, target string, columns []Column) error {
	if e.Method != Voting && e.Method != Stacking {
		return fmt.Errorf("model: invalid ensemble method %d", int(e.Method))
	}
	if len(e.Members) < 2 {
		return errors.New("model: an ensemble needs at least two members")
	}
	labels := e.Members[0].labels()
	names := map[string]bool{}
	for k, m := range e.Members {
		switch {
		case m == nil:
			return fmt.Errorf("model: ensemble member %d is nil", k)
		case m.Ensemble != nil:
			return fmt.Errorf("model: ensemble member %d is an ensemble", k)
		case m.Task != task || m.Target != target:
			return fmt.Errorf("model: ensemble member %d has another task or target", k)
		case m.Intervals != nil:
			return fmt.Errorf("model: ensemble member %d has intervals, which an ensemble cannot combine yet", k)
		}
		if err := m.Validate(); err != nil {
			return fmt.Errorf("model: ensemble member %d: %w", k, err)
		}
		if !slices.Equal(m.labels(), labels) {
			return fmt.Errorf("model: ensemble member %d has other classes", k)
		}
		for _, c := range m.Columns {
			names[c.Name] = true
		}
	}
	if len(names) != len(columns) || slices.ContainsFunc(columns, func(c Column) bool { return !names[c.Name] }) {
		return errors.New("model: the columns of an ensemble are not those of its members")
	}
	width := len(e.Members) * max(len(labels), 1)
	switch e.Method {
	case Voting:
		if len(e.Weights) != len(e.Members) || e.Logistic != nil || e.Linear != nil {
			return errors.New("model: a voting ensemble needs one weight per member and no meta model")
		}
		sum := 0.0
		for _, w := range e.Weights {
			if !(w >= 0) || math.IsInf(w, 0) {
				return fmt.Errorf("model: invalid ensemble weight %v", w)
			}
			sum += w
		}
		if math.Abs(sum-1) > 1e-9 {
			return fmt.Errorf("model: ensemble weights sum to %v, not 1", sum)
		}
	case Stacking:
		if e.Weights != nil {
			return errors.New("model: a stacking ensemble has no weights")
		}
		if task == nn.Regression {
			if e.Linear == nil || e.Logistic != nil {
				return errors.New("model: a stacked regression needs a linear meta model")
			}
			if err := e.Linear.Validate(); err != nil {
				return err
			}
			if len(e.Linear.Weights) != width {
				return fmt.Errorf("%w: meta model expects %d inputs, the members give %d", nn.ErrDimension, len(e.Linear.Weights), width)
			}
			break
		}
		if e.Logistic == nil || e.Linear != nil {
			return errors.New("model: a stacked classification needs a logistic meta model")
		}
		if err := e.Logistic.Validate(); err != nil {
			return err
		}
		if !slices.Equal(e.Logistic.Labels, labels) || len(e.Logistic.Weights[0]) != width {
			return fmt.Errorf("%w: meta model does not fit the members", nn.ErrDimension)
		}
	}
	return nil
}

// combined returns the model that holds an ensemble of members.
func combined(e *Ensemble) *Model {
	first := e.Members[0]
	names := map[string]Column{}
	for _, m := range e.Members {
		for _, c := range m.Columns {
			if _, ok := names[c.Name]; !ok {
				names[c.Name] = c
			}
		}
	}
	cols := make([]Column, 0, len(names))
	for _, c := range names {
		cols = append(cols, c)
	}
	slices.SortFunc(cols, func(a, b Column) int { return strings.Compare(a.Name, b.Name) })
	return &Model{Task: first.Task, Target: first.Target, Columns: cols, Ensemble: e}
}

// Vote returns a model that averages the predictions of members trained on
// the same data, weighted by weights (one per member, at least 0; nil
// weighs them equally). The weights are normalized to sum to 1.
func Vote(members []*Model, weights []float64) (*Model, error) {
	if weights == nil {
		weights = make([]float64, len(members))
		for i := range weights {
			weights[i] = 1
		}
	}
	if len(weights) != len(members) {
		return nil, fmt.Errorf("model: %d weights for %d members", len(weights), len(members))
	}
	sum := 0.0
	for _, w := range weights {
		if !(w >= 0) || math.IsInf(w, 0) {
			return nil, fmt.Errorf("model: invalid weight %v", w)
		}
		sum += w
	}
	if sum == 0 {
		return nil, errors.New("model: the weights sum to 0")
	}
	norm := make([]float64, len(weights))
	for i, w := range weights {
		norm[i] = w / sum
	}
	m := combined(&Ensemble{Method: Voting, Members: slices.Clone(members), Weights: norm})
	return m, m.Validate()
}

// Stack returns a model that feeds the predictions of members to a meta
// model. oof holds, per member, out-of-fold predictions of records: each
// made by a model of the same configuration that was not trained on that
// record (see TrainEnsemble). The meta model learns from them and the
// targets of the records. cfg configures the meta model; its zero value
// uses an L2 penalty of 0.01.
func Stack(members []*Model, oof [][]Prediction, records []Record, cfg StackConfig) (*Model, error) {
	if len(members) < 2 || len(oof) != len(members) {
		return nil, fmt.Errorf("model: %d members with %d sets of out-of-fold predictions", len(members), len(oof))
	}
	for _, p := range oof {
		if len(p) != len(records) {
			return nil, fmt.Errorf("model: %d out-of-fold predictions for %d records", len(p), len(records))
		}
	}
	if len(records) == 0 {
		return nil, errors.New("model: no records")
	}
	first := members[0]
	labels := first.labels()
	set := learn.NewSet(first.Task)
	for _, l := range labels {
		if err := set.AddClass(l); err != nil {
			return nil, err
		}
	}
	for i, r := range records {
		x := make([]float64, 0, len(members)*max(len(labels), 1))
		for k := range members {
			x = append(x, outputs(oof[k][i], labels)...)
		}
		actual := strings.TrimSpace(r[first.Target])
		if first.Task == nn.Regression {
			y, ok := parseNumber(actual)
			if !ok {
				return nil, fmt.Errorf("model: record %d: %w: target %q is not a number", i, ErrInvalid, actual)
			}
			if err := set.Add(learn.NewRegressionSample(x, y)); err != nil {
				return nil, err
			}
			continue
		}
		if !slices.Contains(labels, actual) {
			return nil, fmt.Errorf("model: record %d: %w: unknown class %q", i, ErrInvalid, actual)
		}
		if err := set.Add(learn.NewClassificationSample(x, actual)); err != nil {
			return nil, err
		}
	}
	e := &Ensemble{Method: Stacking, Members: slices.Clone(members)}
	var err error
	if first.Task == nn.Regression {
		rc := cfg.Linear
		if rc.L2 == 0 {
			rc.L2 = 0.01
		}
		e.Linear, err = linear.FitRegression(set, rc)
	} else {
		lc := cfg.Logistic
		if lc.L2 == 0 {
			lc.L2 = 0.01
		}
		e.Logistic, err = linear.FitLogistic(set, lc)
	}
	if err != nil {
		return nil, fmt.Errorf("model: meta model: %w", err)
	}
	m := combined(e)
	return m, m.Validate()
}

// StackConfig configures the meta model of Stack.
type StackConfig struct {
	// Logistic configures the meta model of a classification, Linear that
	// of a regression. An L2 of zero uses 0.01.
	Logistic linear.LogisticConfig
	Linear   linear.RegressionConfig
}

// EnsembleConfig configures TrainEnsemble.
type EnsembleConfig struct {
	// Method is Voting (the default) or Stacking.
	Method Method
	// Members configures every member; they need the same Target and
	// Task, and at least two.
	Members []Config
	// Weights weighs the members of Voting; nil weighs them equally.
	Weights []float64
	// Folds is the number of folds of the out-of-fold predictions of
	// Stacking. Default 5.
	Folds int
	// Stack configures the meta model of Stacking.
	Stack StackConfig
}

// TrainEnsemble trains the members on all records and combines them. For
// Stacking, it first trains every member Folds times, each time on all
// folds but one, and predicts the records of the left-out fold: the meta
// model learns from these out-of-fold predictions, which members trained
// on the records themselves would make too optimistic. The folds are
// stratified by class and do not depend on Rand.
func TrainEnsemble(ctx context.Context, records []Record, cfg EnsembleConfig) (*Model, error) {
	if len(cfg.Members) < 2 {
		return nil, errors.New("model: an ensemble needs at least two members")
	}
	for _, c := range cfg.Members[1:] {
		if c.Target != cfg.Members[0].Target || c.Task != cfg.Members[0].Task {
			return nil, errors.New("model: the members of an ensemble need the same target and task")
		}
	}
	if cfg.Method != Voting && cfg.Method != Stacking {
		return nil, fmt.Errorf("model: invalid method %v", cfg.Method)
	}
	members := make([]*Model, len(cfg.Members))
	for k, c := range cfg.Members {
		if c.Intervals != nil {
			return nil, fmt.Errorf("model: ensemble member %d has intervals, which an ensemble cannot combine yet", k)
		}
		m, _, err := Train(ctx, records, c)
		if err != nil {
			return nil, fmt.Errorf("model: member %d: %w", k, err)
		}
		members[k] = m
	}
	if cfg.Method == Voting {
		return Vote(members, cfg.Weights)
	}
	folds := cfg.Folds
	if folds == 0 {
		folds = 5
	}
	if folds < 2 || folds > len(records) {
		return nil, fmt.Errorf("model: %d folds for %d records", folds, len(records))
	}
	fs := stratifiedFolds(records, cfg.Members[0], folds)
	oof := make([][]Prediction, len(members))
	for k, c := range cfg.Members {
		oof[k] = make([]Prediction, len(records))
		for f, test := range fs {
			var train []Record
			for g, idx := range fs {
				if g == f {
					continue
				}
				for _, i := range idx {
					train = append(train, records[i])
				}
			}
			m, _, err := Train(ctx, train, c)
			if err != nil {
				return nil, fmt.Errorf("model: member %d, fold %d: %w", k, f, err)
			}
			for _, i := range test {
				if oof[k][i], err = m.Predict(records[i]); err != nil {
					return nil, fmt.Errorf("model: member %d, record %d: %w", k, i, err)
				}
			}
		}
	}
	return Stack(members, oof, records, cfg.Stack)
}

// stratifiedFolds deals the records of every class in turn to the folds
// (all records form one class for regression).
func stratifiedFolds(records []Record, cfg Config, k int) [][]int {
	groups := map[string][]int{}
	var keys []string
	for i, r := range records {
		c := ""
		if cfg.Task == nn.Classification {
			c = strings.TrimSpace(r[cfg.Target])
		}
		if _, ok := groups[c]; !ok {
			keys = append(keys, c)
		}
		groups[c] = append(groups[c], i)
	}
	slices.Sort(keys)
	out := make([][]int, k)
	f := 0
	for _, key := range keys {
		for _, i := range groups[key] {
			out[f] = append(out[f], i)
			f = (f + 1) % k
		}
	}
	return out
}
