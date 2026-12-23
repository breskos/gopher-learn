package model

import (
	"math"
	"strconv"
	"strings"
	"testing"
	"time"
	"unicode"
)

// parseDurationReference is parseDuration as it was before it stopped
// allocating; FuzzParseDuration checks that both read every text alike.
func parseDurationReference(s string) (float64, bool) {
	s = strings.TrimSpace(s)
	if v, ok := parseClock(s); ok {
		return v, true
	}
	if v, ok := parseISODuration(s); ok {
		return v, true
	}
	if d, err := time.ParseDuration(s); err == nil {
		return d.Seconds(), true
	}
	fields := strings.FieldsFunc(strings.ToLower(s), func(r rune) bool { return r == ' ' || r == '\u00a0' })
	var tokens []string
	for _, f := range fields {
		i := strings.IndexFunc(f, unicode.IsLetter)
		if i > 0 {
			tokens = append(tokens, f[:i], f[i:])
		} else {
			tokens = append(tokens, f)
		}
	}
	if len(tokens) == 0 || len(tokens)%2 != 0 {
		return 0, false
	}
	total := 0.0
	for i := 0; i < len(tokens); i += 2 {
		v, err := strconv.ParseFloat(strings.Replace(tokens[i], ",", ".", 1), 64)
		factor, ok := durationUnits[strings.TrimSuffix(tokens[i+1], ".")]
		if err != nil || !ok || math.IsInf(v, 0) || math.IsNaN(v) {
			return 0, false
		}
		total += v * factor
	}
	return total, true
}

func FuzzParseDuration(f *testing.F) {
	for _, s := range []string{"35 min", "1:30:00", "PT1H30M", "1h30m", "2 days", "1,5 h", "45min", "2 Std. 10 Min.", "1.5µs", "-3s", "12", "min", "1 h 2", "3 h\u00a030 min", "1e3s", "+5m", "0x1p-2s", "7 Tage"} {
		f.Add(s)
	}
	f.Fuzz(func(t *testing.T, s string) {
		v, ok := parseDuration(s)
		w, wok := parseDurationReference(s)
		if ok != wok || ok && v != w && !(math.IsNaN(v) && math.IsNaN(w)) {
			t.Fatalf("%q: %v %v, before %v %v", s, v, ok, w, wok)
		}
	})
}
