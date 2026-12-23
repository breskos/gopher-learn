package model

import (
	"math"
	"slices"
	"strconv"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"
)

// layouts are the date and time formats Train recognizes, in the order they
// are tried. Day-first layouts come before month-first ones, so 03/04/2026
// is the 3rd of April unless a value such as 12/31/2026 rules that out.
var layouts = []string{
	time.RFC3339,
	"2006-01-02T15:04:05",
	"2006-01-02T15:04",
	"2006-01-02 15:04:05Z07:00",
	"2006-01-02 15:04:05",
	"2006-01-02 15:04",
	"2006-1-2",
	"2006/1/2",
	"2006/1/2 15:04:05",
	"2006/1/2 15:04",
	"2006-01",
	"2.1.2006",
	"2.1.2006 15:04:05",
	"2.1.2006 15:04",
	"2.1.06",
	"2/1/2006",
	"2/1/2006 15:04:05",
	"2/1/2006 15:04",
	"1/2/2006",
	"1/2/2006 15:04:05",
	"1/2/2006 15:04",
	"1/2/2006 3:04 PM",
	"2/1/06",
	"1/2/06",
	"2 Jan 2006",
	"2 January 2006",
	"Jan 2, 2006",
	"January 2, 2006",
	"2-Jan-2006",
	time.RFC1123,
	time.RFC1123Z,
	// time of day
	"15:04",
	"15:04:05",
	"3:04 PM",
	"3:04PM",
	"3:04:05 PM",
}

// hasDate and hasTime report whether a layout holds a date and a time of day.
func hasDate(layout string) bool { return isUnixLayout(layout) || strings.Contains(layout, "06") }
func hasTime(layout string) bool {
	return isUnixLayout(layout) || strings.Contains(layout, "15") || strings.Contains(layout, "3:04")
}

// Bool values, compared without case.
var (
	trueWords  = []string{"true", "yes", "y", "t", "ja", "j", "on", "wahr"}
	falseWords = []string{"false", "no", "n", "f", "nein", "off", "falsch"}
)

// units are the units of measure a formatted number may carry, as a prefix
// or suffix, compared without case. Only these are recognized, so codes such
// as A12 or ID-7 stay text.
var units = []string{
	"%", "‰",
	"€", "$", "£", "¥", "₹", "eur", "usd", "gbp", "chf", "jpy", "cny", "sek", "nok", "dkk", "pln", "us$",
	"mm", "cm", "m", "km", "in", "ft", "mi", "m²", "m2", "km²", "qm", "m³", "m3",
	"mg", "g", "kg", "t", "lb", "lbs", "oz",
	"ml", "cl", "l",
	"kb", "mb", "gb", "tb", "kib", "mib", "gib", "tib",
	"km/h", "mph", "m/s",
	"°", "°c", "°f",
	"w", "kw", "mw", "wh", "kwh", "mwh", "v", "mv", "kv", "a", "ma", "mah",
	"hz", "khz", "mhz", "ghz", "hpa", "bar", "psi", "pa",
	"db", "lux", "ppm", "pcs", "stk", "x",
}

// currencies are the units that may come before a number.
var currencies = []string{"€", "$", "£", "¥", "₹", "eur", "usd", "gbp", "chf", "jpy", "cny", "sek", "nok", "dkk", "pln", "us$"}

// durationUnits maps unit words of durations to seconds.
var durationUnits = map[string]float64{
	"ms": 0.001, "msec": 0.001, "millisecond": 0.001, "milliseconds": 0.001,
	"s": 1, "sec": 1, "secs": 1, "second": 1, "seconds": 1, "sek": 1, "sekunde": 1, "sekunden": 1,
	"min": 60, "mins": 60, "minute": 60, "minutes": 60, "minuten": 60,
	"h": 3600, "hr": 3600, "hrs": 3600, "hour": 3600, "hours": 3600, "std": 3600, "stunde": 3600, "stunden": 3600,
	"d": 86400, "day": 86400, "days": 86400, "tag": 86400, "tage": 86400, "tagen": 86400,
	"w": 604800, "wk": 604800, "week": 604800, "weeks": 604800, "woche": 604800, "wochen": 604800,
}

// durationNames are parts of column names that make a clock value such as
// 1:30:00 a duration instead of a time of day.
var durationNames = []string{"duration", "dauer", "elapsed", "spent", "length", "laenge", "länge", "runtime", "laufzeit"}

// cleanMinus replaces typographic minus signs with '-'.
func cleanMinus(s string) string {
	s = strings.TrimSpace(s)
	if !strings.ContainsAny(s, "−–") {
		return s // the common case, without allocating
	}
	return minusReplacer.Replace(s)
}

// minusReplacer turns the minus sign and the en dash into a hyphen-minus;
// built once, as building it costs more than using it.
var minusReplacer = strings.NewReplacer("−", "-", "–", "-")

// splitUnit returns the number part of s and its unit (prefix or suffix,
// lower case); ok is false if s has no digits, a unit on both sides, or a
// prefix that is not a currency, so codes such as A12 stay text.
func splitUnit(s string) (num, unit string, ok bool) {
	s = cleanMinus(s)
	if strings.HasPrefix(s, "(") && strings.HasSuffix(s, ")") {
		num, unit, ok = splitUnit(s[1 : len(s)-1])
		return "(" + num + ")", unit, ok && !strings.HasPrefix(unit, "+")
	}
	start := strings.IndexFunc(s, func(r rune) bool {
		return unicode.IsDigit(r) || r == '-' || r == '+' || r == '(' || r == '.' || r == ','
	})
	end := strings.LastIndexFunc(s, func(r rune) bool { return unicode.IsDigit(r) || r == ')' })
	if start < 0 || end < start {
		return "", "", false
	}
	_, size := utf8.DecodeRuneInString(s[end:])
	prefix, suffix := strings.TrimSpace(s[:start]), strings.TrimSpace(s[end+size:])
	if prefix != "" && (suffix != "" || !slices.Contains(currencies, strings.ToLower(prefix))) {
		return "", "", false
	}
	return s[start : end+size], strings.ToLower(prefix + suffix), true
}

// isGroupSep reports whether r separates groups of thousands besides the
// separator of the convention: spaces and the apostrophe (1'234.50).
func isGroupSep(r rune) bool { return r == ' ' || r == ' ' || r == ' ' || r == '\'' }

// parseDecimal parses a number written with dec ('.' or ',') as decimal
// separator and the other one, spaces or apostrophes between groups of three
// digits. A number in parentheses is negative.
func parseDecimal(s string, dec byte) (float64, bool) {
	s = strings.TrimSpace(s)
	neg := false
	if strings.HasPrefix(s, "(") && strings.HasSuffix(s, ")") {
		neg, s = true, strings.TrimSpace(s[1:len(s)-1])
	}
	if s != "" && (s[0] == '-' || s[0] == '+') {
		neg = neg != (s[0] == '-')
		s = strings.TrimSpace(s[1:])
	}
	thousands := byte(',')
	if dec == ',' {
		thousands = '.'
	}
	intPart, frac, hasFrac := strings.Cut(s, string(dec))
	if strings.IndexByte(frac, dec) >= 0 || hasFrac && (frac == "" || !digits(frac)) || intPart == "" && !hasFrac {
		return 0, false
	}
	groups := strings.FieldsFunc(intPart, func(r rune) bool { return r == rune(thousands) || isGroupSep(r) })
	if len(groups) == 0 {
		groups = []string{"0"}
		if intPart != "" {
			return 0, false
		}
	}
	// every separator must sit between groups: count them
	seps := strings.Count(intPart, string(thousands))
	for _, r := range intPart {
		if isGroupSep(r) {
			seps++
		}
	}
	if seps != len(groups)-1 {
		return 0, false
	}
	for i, g := range groups {
		grouped := len(groups) > 1
		if !digits(g) || i == 0 && grouped && (len(g) > 3 || g[0] == '0') || i > 0 && len(g) != 3 {
			return 0, false
		}
	}
	f, err := strconv.ParseFloat(strings.Join(groups, "")+"."+frac+"0", 64)
	if err != nil || math.IsInf(f, 0) {
		return 0, false
	}
	if neg {
		f = -f
	}
	return f, true
}

func digits(s string) bool {
	for _, r := range s {
		if r < '0' || r > '9' {
			return false
		}
	}
	return s != ""
}

// parseClock parses h:mm or h:mm:ss with any number of hours into seconds.
func parseClock(s string) (float64, bool) {
	parts := strings.Split(s, ":")
	if len(parts) < 2 || len(parts) > 3 || !digits(parts[0]) {
		return 0, false
	}
	h, _ := strconv.Atoi(parts[0])
	sec := float64(h) * 3600
	for i, p := range parts[1:] {
		whole, frac, _ := strings.Cut(p, ".")
		if len(whole) != 2 || !digits(whole) || i == 0 && frac != "" || frac != "" && !digits(frac) {
			return 0, false
		}
		v, _ := strconv.ParseFloat(whole+"."+frac+"0", 64)
		if v >= 60 {
			return 0, false
		}
		sec += v * []float64{60, 1}[i]
	}
	return sec, true
}

// parseISODuration parses durations such as P3DT4H30M or PT1.5S. Years
// count 365 days and months 30.
func parseISODuration(s string) (float64, bool) {
	s = strings.ToUpper(s)
	if len(s) < 3 || s[0] != 'P' {
		return 0, false
	}
	dayUnits := map[byte]float64{'Y': 365 * 86400, 'M': 30 * 86400, 'W': 604800, 'D': 86400}
	timeUnits := map[byte]float64{'H': 3600, 'M': 60, 'S': 1}
	total, num, inTime, found := 0.0, "", false, false
	for i := 1; i < len(s); i++ {
		c := s[i]
		switch {
		case c == 'T' && !inTime && num == "":
			inTime = true
		case c >= '0' && c <= '9' || c == '.' || c == ',':
			num += string(c)
		default:
			factor, ok := dayUnits[c]
			if inTime {
				factor, ok = timeUnits[c]
			}
			v, err := strconv.ParseFloat(strings.ReplaceAll(num, ",", "."), 64)
			if !ok || num == "" || err != nil {
				return 0, false
			}
			total, num, found = total+v*factor, "", true
		}
	}
	return total, found && num == ""
}

// parseDuration parses a duration into seconds: a clock value (1:30:00),
// ISO 8601 (PT1H30M), Go (1h30m) or numbers with unit words (2 days 3 hours,
// 45 min, 1,5 Stunden).
func parseDuration(s string) (float64, bool) {
	s = strings.TrimSpace(s)
	if v, ok := parseClock(s); ok {
		return v, true
	}
	if v, ok := parseISODuration(s); ok {
		return v, true
	}
	if goDuration(s) {
		if d, err := time.ParseDuration(s); err == nil {
			return d.Seconds(), true
		}
	}
	// numbers followed by unit words: the fields split by spaces, a field
	// such as 45min into 45 and min; then number, unit, number, unit
	total, count, expectNumber, num := 0.0, 0, true, 0.0
	for f := range strings.FieldsFuncSeq(strings.ToLower(s), func(r rune) bool { return r == ' ' || r == '\u00a0' }) {
		parts := [2]string{f}
		n := 1
		if i := strings.IndexFunc(f, unicode.IsLetter); i > 0 {
			parts, n = [2]string{f[:i], f[i:]}, 2
		}
		for _, p := range parts[:n] {
			count++
			if expectNumber {
				p = strings.Replace(p, ",", ".", 1) // no copy without a comma
				v, err := strconv.ParseFloat(p, 64)
				if err != nil || math.IsInf(v, 0) || math.IsNaN(v) {
					return 0, false
				}
				num, expectNumber = v, false
				continue
			}
			factor, ok := durationUnits[strings.TrimSuffix(p, ".")]
			if !ok {
				return 0, false
			}
			total, expectNumber = total+num*factor, true
		}
	}
	if count == 0 || !expectNumber {
		return 0, false
	}
	return total, true
}

// goDuration reports whether s can be a Go duration such as 1h30m or
// 2.5s: digits, signs, points and the letters of its units only. It spares
// time.ParseDuration, whose error allocates, the values that are not.
func goDuration(s string) bool {
	if s == "" {
		return false
	}
	for _, r := range s {
		if (r < '0' || r > '9') && r != '.' && r != '+' && r != '-' && !strings.ContainsRune("nsuµμmh", r) {
			return false
		}
	}
	return true
}

// parseBool returns 1 for a true and 0 for a false word.
func parseBool(s string) (float64, bool) {
	s = strings.ToLower(strings.TrimSpace(s))
	switch {
	case slices.Contains(trueWords, s):
		return 1, true
	case slices.Contains(falseWords, s):
		return 0, true
	}
	return 0, false
}

// parseTime parses a value with the column's layout. For a layout without a
