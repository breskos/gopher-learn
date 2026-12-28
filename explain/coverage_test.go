package explain

import (
	"errors"
	"testing"

	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/nn"
)

func TestPermutationIncompleteSet(t *testing.T) {
	n, err := nn.New(nn.Config{Inputs: 1, Outputs: 1})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Permutation(n, &learn.Set{Missing: true}, Config{}); !errors.Is(err, learn.ErrMissing) {
		t.Fatalf("err %v", err)
	}
}
