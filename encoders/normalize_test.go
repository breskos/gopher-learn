package encoders

import (
	"strings"
	"testing"
)

// FuzzNormalize checks that the fast path of normalize gives what tokenize
// and join give.
func FuzzNormalize(f *testing.F) {
	for _, s := range []string{"Berlin", "new york", "A1", "", "ÄÖÜ", "İstanbul", "x-y", "  two  words "} {
		f.Add(s)
	}
	f.Fuzz(func(t *testing.T, s string) {
		if got, want := normalize(s), strings.Join(tokenize(s), " "); got != want {
			t.Fatalf("%q: %q, want %q", s, got, want)
		}
	})
}
