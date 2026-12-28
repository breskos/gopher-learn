package pca

import (
	"errors"
	"testing"

	"github.com/breskos/gopher-learn/learn"
)

func TestTransformIncompleteSet(t *testing.T) {
	p, err := Fit([][]float64{{1, 2}, {2, 1}, {3, 5}}, Config{})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := p.TransformSet(&learn.Set{Missing: true}); !errors.Is(err, learn.ErrMissing) {
		t.Fatalf("err %v", err)
	}
}
