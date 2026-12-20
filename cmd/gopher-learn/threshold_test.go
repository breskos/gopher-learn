package main

import (
	"testing"

	"github.com/breskos/gopher-learn/model"
)

func TestParseThreshold(t *testing.T) {
	for in, want := range map[string]model.ThresholdGoal{
		"max-f1":                       {Objective: model.MaxF1},
		"max-balanced-accuracy":        {Objective: model.MaxBalancedAccuracy},
		"min-precision=0.9":            {Objective: model.MinPrecision, Value: 0.9},
		"max-false-positive-rate=0.01": {Objective: model.MaxFalsePositiveRate, Value: 0.01},
		"min-cost=1:5":                 {Objective: model.MinCost, CostFalsePositive: 1, CostFalseNegative: 5},
	} {
		if got, err := parseThreshold(in); err != nil || got != want {
			t.Errorf("%s: %+v %v", in, got, err)
		}
	}
	for _, in := range []string{"best", "min-precision", "min-precision=x", "min-cost=1", "min-cost=a:2", "max-f1=1"} {
		if _, err := parseThreshold(in); err == nil {
			t.Errorf("%s accepted", in)
		}
	}
}
