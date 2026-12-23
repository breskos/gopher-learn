package hoeffding

import (
	"testing"

	"github.com/breskos/gopher-learn/nn"
)

// TestDocumentedBound checks the memory bound the package documentation
// states for the defaults with ten features and three classes.
func TestDocumentedBound(t *testing.T) {
	b := bound(DefaultConfig(nn.Classification, 10, []string{"a", "b", "c"}))
	if b < 1_200_000 || b > 1_400_000 {
		t.Fatalf("bound %d, documented about 1.3 million", b)
	}
}
