package engine

import (
	"context"
	"testing"

	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/nn"
)

func TestNewRefusesIncompleteData(t *testing.T) {
	gaps := blobs(t, 10)
	gaps.Missing = true
	if _, err := New(gaps, []int{2}, DefaultConfig()); err == nil {
		t.Error("a set with missing values: no error")
	}
	noClasses := &learn.Set{Task: nn.Classification, Samples: blobs(t, 10).Samples}
	if _, err := New(noClasses, []int{2}, DefaultConfig()); err == nil {
		t.Error("a classification set without classes: no error")
	}
}

// TestRunBrokenSplit covers a configuration changed after New.
func TestRunBrokenSplit(t *testing.T) {
	e, err := New(blobs(t, 10), []int{2}, DefaultConfig())
	if err != nil {
		t.Fatal(err)
	}
	e.cfg.TrainingSplit = 2
	if err := e.Run(context.Background(), Distance); err == nil {
		t.Error("a split of 2: no error")
	}
}
