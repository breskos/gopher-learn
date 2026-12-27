package model

import (
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/nn"
)

// ErrNoStream is returned by Learn for a model whose learner cannot learn
// from a stream.
var ErrNoStream = errors.New("model: only the learner forest learns record by record")

// Learn trains a model with the learner Forest on one more record of a
// stream, test then train: it returns the prediction for the record made
// before learning it, so a stream evaluates the model honestly. The record
// needs the target column; it is encoded with the columns, formats and
// encoders fitted by Train, so raw records work in a stream as in a batch.
// A class that Train did not see is an error. Calibration and threshold
// apply to the returned prediction, not to what the forest learns.
func (m *Model) Learn(r Record) (Prediction, error) {
	if m.Forest == nil {
		return Prediction{}, fmt.Errorf("%w; this is a %v model", ErrNoStream, m.Learner())
	}
	s, ok := r[m.Target]
	s = strings.TrimSpace(s)
	if !ok || s == "" {
		return Prediction{}, fmt.Errorf("%w: target %q", ErrMissing, m.Target)
	}
	x, err := m.Encode(r)
	if err != nil {
		return Prediction{}, err
	}
	sample := learn.NewClassificationSample(x, s)
	if m.Task == nn.Regression {
		v, ok := parseNumber(s)
		if !ok {
			return Prediction{}, fmt.Errorf("%w: target %q is not a number", ErrInvalid, s)
		}
		sample = learn.NewRegressionSample(x, v)
	} else if !slices.Contains(m.labels(), s) {
		return Prediction{}, fmt.Errorf("%w: class %q was not in the training data", ErrInvalid, s)
	}
	res, err := m.Forest.LearnResult(sample)
	if err != nil {
		return Prediction{}, err
	}
	p := Prediction{Value: res.Output[0]}
	if m.Task == nn.Classification {
		p = scores(m.labels(), res.Output)
	}
	if p, err = m.finish(p); err != nil {
		return p, err
	}
	p.Replaced = res.Replaced
	return p, nil
}
