package model

import (
	"strings"
	"testing"
)

// TestParseEdges feeds the parsers of numbers and parts the values that
// fail late, after the first checks passed.
func TestParseEdges(t *testing.T) {
	huge := strings.Repeat("9", 400)
	for _, s := range []string{",.5", "1,,000", huge} {
		if v, ok := parseDecimal(s, '.'); ok {
			t.Errorf("parseDecimal(%q) = %v", s, v)
		}
	}
	if goDuration("") {
		t.Error("an empty duration")
	}
	if _, ok := parseUnix(huge, unixSeconds); ok {
		t.Error("parsed a time beyond float64")
	}
	for _, s := range []string{"-a.example", "a_b.example"} {
		if hostName(s) {
			t.Errorf("host name %q", s)
		}
	}
	if _, ok := parseURL("http://[::1"); ok {
		t.Error("parsed a broken address")
	}
	if p, ok := parsePhone("5551234567", true); !ok || p.country != "0" {
		t.Errorf("national number without 0: %+v %v", p, ok)
	}
	if _, ok := parsePhone("+1", true); ok {
		t.Error("parsed a country code alone")
	}
	if _, _, ok := (Column{Kind: Numeric}).splitValue("1"); ok {
		t.Error("split a number into parts")
	}
}
