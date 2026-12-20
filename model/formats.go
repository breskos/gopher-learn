package model

import (
	"fmt"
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
	return strings.NewReplacer("−", "-", "–", "-").Replace(strings.TrimSpace(s))
}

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
	if d, err := time.ParseDuration(s); err == nil {
		return d.Seconds(), true
	}
	// numbers followed by unit words
	fields := strings.FieldsFunc(strings.ToLower(s), func(r rune) bool { return r == ' ' || r == ' ' })
	var tokens []string
	for _, f := range fields {
		// split 45min into 45 and min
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
// date, the value is the second of the day.
func (c Column) parseTime(s string) (time.Time, float64, bool) {
	if isUnixLayout(c.Layout) {
		v, ok := parseUnix(s, c.Layout)
		if !ok {
			return time.Time{}, 0, false
		}
		return unixTime(s, c.Layout), v, true
	}
	t, err := time.Parse(c.Layout, strings.TrimSpace(s))
	if err != nil {
		return time.Time{}, 0, false
	}
	if !hasDate(c.Layout) {
		return t, float64(t.Hour()*3600 + t.Minute()*60 + t.Second()), true
	}
	return t, float64(t.UnixNano()) / 1e9, true
}

// Parse returns the value of a raw value of a column that is neither
// categorical nor a vector: the number (Numeric), the seconds since 1970
// or, for a time of day, since midnight (Date), the seconds (Duration), 1
// and 0 (Boolean) or the position among the levels (Ordinal). It fails with ErrInvalid for values that do not fit the
// column's format.
func (c Column) Parse(s string) (float64, error) {
	var (
		v  float64
		ok bool
	)
	switch c.Kind {
	case Numeric:
		v, ok = c.parseNumber(s)
	case Date:
		_, v, ok = c.parseTime(s)
	case Duration:
		v, ok = parseDuration(s)
	case Boolean:
		v, ok = parseBool(s)
	case Ordinal:
		var i int
		i = slices.Index(c.Levels, level(s))
		v, ok = float64(i), i >= 0
	default:
		return 0, fmt.Errorf("%w: column %q is %v, not a single number", ErrInvalid, c.Name, c.Kind)
	}
	if !ok {
		return 0, fmt.Errorf("%w: column %q: %q is not %s", ErrInvalid, c.Name, s, c.describe())
	}
	return v, nil
}

func (c Column) describe() string {
	switch c.Kind {
	case Date:
		return "a date in the format " + readableLayout(c.Layout)
	case Duration:
		return "a duration"
	case Boolean:
		return "yes or no"
	case Ordinal:
		return "one of " + strings.Join(c.Levels, ", ")
	case Vector:
		return fmt.Sprintf("a list of %d numbers", c.Size)
	case Coordinates:
		return "a latitude and a longitude"
	case Email:
		return "an e-mail address"
	case URL:
		return "a web address"
	case IP:
		return "an IP address"
	case Phone:
		return "a phone number"
	case PostalCode:
		return "a postal code"
	}
	if c.Family != "" {
		return fmt.Sprintf("a number with decimal separator %q and a unit of %s", c.decimal(), c.Family)
	}
	if c.Unit != "" || c.Decimal != "" {
		return fmt.Sprintf("a number with decimal separator %q and unit %q", c.decimal(), c.Unit)
	}
	return "a number"
}

func (c Column) decimal() byte {
	if c.Decimal == "," {
		return ','
	}
	return '.'
}

// parseNumber parses a number in the column's format.
func (c Column) parseNumber(s string) (float64, bool) {
	if c.Unit == "" && c.Decimal == "" {
		return parseNumber(s)
	}
	num, unit, ok := splitUnit(s)
	if c.Family != "" {
		f := familyOf(c.Family)
		factor, known := 0.0, false
		if f >= 0 {
			factor, known = unitFamilies[f].factors[unit]
		}
		if !ok || !known {
			return 0, false
		}
		v, ok := parseDecimal(num, c.decimal())
		return v * factor, ok
	}
	if !ok || unit != "" && unit != c.Unit {
		return 0, false
	}
	return parseDecimal(num, c.decimal())
}

// HasDate reports whether the column is a Date with a calendar date, not
// only a time of day, so that its values put the records in time order.
func (c Column) HasDate() bool { return c.Kind == Date && hasDate(c.Layout) }

// Width returns the number of number features of a column, its
// missing-value indicator included; categorical columns and the text parts
// of e-mail addresses, URLs and the other kinds with parts get theirs from
// the encoder (see Model.Features).
func (c Column) Width() int { return c.width() }

// Features returns the number of features the model encodes a column to,
// its number features and its encodings, or 0 for a column it does not
// have.
func (m *Model) Features(column string) int {
	for _, c := range m.Columns {
		if c.Name != column {
			continue
		}
		n := 0
		if c.Kind != Categorical {
			n = c.width()
		}
		for _, key := range c.encoded() {
			if m.Encoder == nil {
				continue
			}
			if d, ok := m.Encoder.Dimensions[key]; ok && d.Model != nil {
				n += d.Model.Dimensions()
			}
		}
		return n
	}
	return 0
}

// width returns the number of features of a column that is not categorical.
func (c Column) width() int {
	n := 1
	switch {
	case c.Kind == Vector:
		n = c.Size
	case c.Kind == Coordinates:
		n = coordinatesFeatures
	case splitKind(c.Kind):
		return len(numberParts(c.Kind))
	}
	if c.Kind == Date {
		n = 0
		if hasDate(c.Layout) {
			n += dateFeatures
		}
		if hasTime(c.Layout) {
			n += timeFeatures
		}
	}
	if c.Indicator {
		n++
	}
	return n
}

const (
	// dateFeatures: days since the earliest training date, month, day of
	// the month, weekday (Monday 0), weekend, and month and weekday as
	// points on a circle (sine and cosine), so December is close to January.
	dateFeatures = 9
	// timeFeatures: the hour of the day as a fraction and on a circle.
	timeFeatures = 3
)

// appendFeatures appends the features of a value v of the column (from
// Parse); t is the parsed time of a date, or the zero time to derive it
// from v.
func (c Column) appendFeatures(out []float64, v float64, t time.Time) []float64 {
	if c.Kind != Date {
		return append(out, v)
	}
	if t.IsZero() {
		if hasDate(c.Layout) {
			t = time.Unix(0, int64(v*1e9)).UTC()
		} else {
			t = time.Date(0, 1, 1, 0, 0, 0, 0, time.UTC).Add(time.Duration(v * 1e9))
		}
	}
	circle := func(x, period float64) (float64, float64) {
		a := 2 * math.Pi * x / period
		return math.Sin(a), math.Cos(a)
	}
	if hasDate(c.Layout) {
		days := (float64(t.UnixNano())/1e9 - c.Origin) / 86400
		month := float64(t.Month())
		weekday := float64((int(t.Weekday()) + 6) % 7)
		weekend := 0.0
		if weekday >= 5 {
			weekend = 1
		}
		ms, mc := circle(month-1, 12)
		ws, wc := circle(weekday, 7)
		out = append(out, days, month, float64(t.Day()), weekday, weekend, ms, mc, ws, wc)
	}
	if hasTime(c.Layout) {
		hour := float64(t.Hour()) + float64(t.Minute())/60 + float64(t.Second())/3600
		hs, hc := circle(hour, 24)
		out = append(out, hour, hs, hc)
	}
	return out
}

// value parses a raw value of a column that is not categorical; missing
// reports a missing value (filled with Fill), t the parsed time of a date.
func (c Column) value(s string) (v float64, t time.Time, missing bool, err error) {
	if strings.TrimSpace(s) == "" || c.Fill != nil && IsMissing(s) {
		if c.Fill == nil {
			return 0, t, true, fmt.Errorf("%w: column %q", ErrMissing, c.Name)
		}
		return *c.Fill, t, true, nil
	}
	if c.Kind == Date {
		var ok bool
		if t, v, ok = c.parseTime(s); !ok {
			return 0, t, false, fmt.Errorf("%w: column %q: %q is not %s", ErrInvalid, c.Name, s, c.describe())
		}
		return v, t, false, nil
	}
	v, err = c.Parse(s)
	return v, t, false, err
}

// features appends the features of a raw value of a column that is not
// categorical, followed by its missing-value indicator if it has one.
func (c Column) features(out []float64, s string) ([]float64, error) {
	var missing bool
	if splitKind(c.Kind) {
		nums, _, ok := c.splitValue(s)
		if !ok {
			return nil, fmt.Errorf("%w: column %q: %q is not %s", ErrInvalid, c.Name, s, c.describe())
		}
		return append(out, nums...), nil
	}
	switch c.Kind {
	case Coordinates:
		missing = strings.TrimSpace(s) == "" || c.Fills != nil && IsMissing(s)
		var lat, lon float64
		switch {
		case missing && c.Fills == nil:
			return nil, fmt.Errorf("%w: column %q", ErrMissing, c.Name)
		case missing:
			lat, lon = c.Fills[0], c.Fills[1]
		default:
			var ok bool
			if lat, lon, _, ok = parseCoordinates(s); !ok {
				return nil, fmt.Errorf("%w: column %q: %q is not %s", ErrInvalid, c.Name, s, c.describe())
			}
		}
		x, y, z := sphere(lat, lon)
		out = append(out, lat, lon, x, y, z)
	case Vector:
		missing = strings.TrimSpace(s) == "" || c.Fills != nil && IsMissing(s)
		v := c.Fills
		switch {
		case missing && c.Fills == nil:
			return nil, fmt.Errorf("%w: column %q", ErrMissing, c.Name)
		case !missing:
			var ok bool
			if v, ok = parseVector(s); !ok || len(v) != c.Size {
				return nil, fmt.Errorf("%w: column %q: %q is not %s", ErrInvalid, c.Name, s, c.describe())
			}
		}
		out = append(out, v...)
	default:
		v, t, m, err := c.value(s)
		if err != nil {
			return nil, err
		}
		out, missing = c.appendFeatures(out, v, t), m
	}
	if c.Indicator {
		ind := 0.0
		if missing {
			ind = 1
		}
		out = append(out, ind)
	}
	return out, nil
}

// scales are the orders Train recognizes in Ordinal columns, from lowest to
// highest; the first that holds every value of a column is taken.
var scales = [][]string{
	{"very low", "low", "medium", "high", "very high"},
	{"very low", "low", "moderate", "high", "very high"},
	{"low", "mid", "high"},
	{"low", "medium", "high", "critical"},
	{"trivial", "minor", "major", "critical", "blocker"},
	{"xxs", "xs", "s", "m", "l", "xl", "xxl", "xxxl"},
	{"extra small", "small", "medium", "large", "extra large"},
	{"very poor", "poor", "fair", "good", "very good", "excellent"},
	{"very bad", "bad", "neutral", "good", "very good"},
	{"never", "rarely", "sometimes", "often", "always"},
	{"never", "seldom", "sometimes", "usually", "always"},
	{"strongly disagree", "disagree", "neutral", "agree", "strongly agree"},
	{"strongly disagree", "disagree", "neither agree nor disagree", "agree", "strongly agree"},
	{"very dissatisfied", "dissatisfied", "neutral", "satisfied", "very satisfied"},
	{"very unlikely", "unlikely", "neutral", "likely", "very likely"},
	{"beginner", "intermediate", "advanced", "expert"},
	{"first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"},
	{"sehr niedrig", "niedrig", "mittel", "hoch", "sehr hoch"},
	{"sehr gering", "gering", "mittel", "hoch", "sehr hoch"},
	{"klein", "mittel", "groß"},
	{"sehr schlecht", "schlecht", "mittel", "gut", "sehr gut"},
	{"ungenügend", "mangelhaft", "ausreichend", "befriedigend", "gut", "sehr gut"},
	{"nie", "selten", "manchmal", "oft", "immer"},
	{"trifft gar nicht zu", "trifft eher nicht zu", "teils teils", "trifft eher zu", "trifft voll zu"},
	{"anfänger", "fortgeschritten", "experte"},
}

// level normalizes a level: lower case, runs of other characters than
// letters and digits collapsed to one space, as in Column.Levels.
func level(s string) string {
	return strings.Join(strings.FieldsFunc(strings.ToLower(s), func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsDigit(r)
	}), " ")
}

// levelsOf returns the first scale that holds every value, for at least two
// different values.
func levelsOf(values []string) []string {
	seen := map[string]bool{}
	for _, v := range values {
		seen[level(v)] = true
	}
	if len(seen) < 2 {
		return nil
	}
	for _, sc := range scales {
		if all := func() bool {
			for l := range seen {
				if !slices.Contains(sc, l) {
					return false
				}
			}
			return true
		}(); all {
			return slices.Clone(sc)
		}
	}
	return nil
}

// parseVector parses a list of at least two plain numbers, separated by
// commas, semicolons or bars, optionally in brackets ([1, 2] or (1, 2));
// inside brackets spaces separate too ([1 2 3]).
func parseVector(s string) ([]float64, bool) {
	s = strings.TrimSpace(s)
	brackets := len(s) >= 2 && (s[0] == '[' && s[len(s)-1] == ']' || s[0] == '(' && s[len(s)-1] == ')')
	if brackets {
		s = s[1 : len(s)-1]
	}
	sep := func(r rune) bool { return r == ',' || r == ';' || r == '|' }
	var fields []string
	if brackets && !strings.ContainsFunc(s, sep) {
		fields = strings.Fields(s)
	} else {
		fields = strings.FieldsFunc(s, sep)
	}
	if len(fields) < 2 {
		return nil, false
	}
	out := make([]float64, len(fields))
	for i, f := range fields {
		v, ok := parseNumber(f)
		if !ok {
			return nil, false
		}
		out[i] = v
	}
	return out, true
}

// vectorSize returns the size every value has as a vector, or 0.
func vectorSize(values []string) int {
	size := 0
	for _, s := range values {
		v, ok := parseVector(s)
		if !ok || size != 0 && len(v) != size {
			return 0
		}
		size = len(v)
	}
	return size
}

// detectColumn returns the column name with its kind and format: Boolean,
// Numeric (plain or formatted), Date, Duration or Categorical, the first
// that fits every value that is not missing (blank, or with impute
// IsMissing).
func detectColumn(records []Record, name string, impute bool) Column {
	var values []string
	seen := map[string]bool{}
	gaps := false
	for _, r := range records {
		s := strings.TrimSpace(r[name])
		if s == "" || impute && IsMissing(s) {
			gaps = true
			continue
		}
		if seen[s] {
			continue
		}
		seen[s] = true
		values = append(values, s)
	}
	c := Column{Name: name, Kind: Categorical}
	if len(values) == 0 {
		return c
	}
	all := func(f func(string) bool) bool {
		for _, v := range values {
			if !f(v) {
				return false
			}
		}
		return true
	}
	present := slices.DeleteFunc(slices.Clone(values), IsMissing)
	allPresent := func(f func(string) bool) bool {
		return len(present) > 0 && !slices.ContainsFunc(present, func(s string) bool { return !f(s) })
	}
	switch {
	case all(func(s string) bool { _, ok := parseNumber(s); return ok }):
		// numbers that are times, postal codes or phone numbers by name
		switch {
		case unixName(name) && unixLayout(values) != "":
			return Column{Name: name, Kind: Date, Layout: unixLayout(values)}
		case postalName(name) && plainPostalCodes(values):
			return Column{Name: name, Kind: PostalCode}
		case phoneName(name) && all(func(s string) bool { _, ok := parsePhone(s, true); return ok && digits(s) && len(s) >= 6 }):
			return Column{Name: name, Kind: Phone}
		}
		// whole numbers written with a leading zero (01067, 00042,
		// 0301234567) are codes, not amounts: as numbers they would lose
		// the zero and get an order they do not have
		if slices.ContainsFunc(values, leadingZero) {
			return c
		}
		c.Kind = Numeric
	// text formats that allow missing values like text does
	case allPresent(func(s string) bool { _, ok := parseEmail(s); return ok }):
		return Column{Name: name, Kind: Email}
	case allPresent(func(s string) bool { _, ok := parseURL(s); return ok }):
		return Column{Name: name, Kind: URL}
	case allPresent(func(s string) bool { _, ok := parseIP(s); return ok }):
		return Column{Name: name, Kind: IP}
	case allPresent(func(s string) bool { _, ok := parsePhone(s, phoneName(name)); return ok }):
		return Column{Name: name, Kind: Phone}
	case allPresent(func(s string) bool { _, ok := parsePostalCode(s, postalName(name)); return ok }):
		return Column{Name: name, Kind: PostalCode}
	case gaps && !impute:
		// without imputation a gap would make the column unusable: keep
		// the column as text, as it was before formats were recognized
	case all(func(s string) bool { _, ok := parseBool(s); return ok }):
		c.Kind = Boolean
	default:
		for _, kind := range []Kind{Date, Duration, Numeric} {
			if f, ok := formatOf(values, name, kind); ok {
				return f
			}
		}
		if coordinatesOf(values, name) {
			return Column{Name: name, Kind: Coordinates}
		}
		if n := vectorSize(values); n > 0 {
			return Column{Name: name, Kind: Vector, Size: n}
		}
		if l := levelsOf(values); l != nil {
			return Column{Name: name, Kind: Ordinal, Levels: l}
		}
	}
	return c
}

// formatOf finds the format of kind Date, Duration or Numeric that fits
// all values.
func formatOf(values []string, name string, kind Kind) (Column, bool) {
	c := Column{Name: name, Kind: kind}
	all := func(f func(string) bool) bool {
		for _, v := range values {
			if !f(v) {
				return false
			}
		}
		return true
	}
	switch kind {
	case Date:
		lower := strings.ToLower(name)
		durationName := slices.ContainsFunc(durationNames, func(n string) bool { return strings.Contains(lower, n) })
		for _, l := range layouts {
			c.Layout = l
			if durationName && !hasDate(l) {
				break
			}
			if all(func(s string) bool { _, _, ok := c.parseTime(s); return ok }) {
				return c, true
			}
		}
		if l := unixLayout(values); l != "" {
			c.Layout = l
			return c, true
		}
	case Duration:
		// at least one value with a unit, so plain numbers stay numbers
		if all(func(s string) bool { _, ok := parseDuration(s); return ok }) {
			return c, true
		}
	case Numeric:
		unit, mixed := "", []string{}
		for _, v := range values {
			_, u, ok := splitUnit(v)
			switch {
			case !ok || u != "" && !slices.Contains(units, u):
				return c, false
			case u != "" && unit != "" && u != unit:
				if !slices.Contains(mixed, u) {
					mixed = append(mixed, u)
				}
			case u != "":
				unit = u
			}
		}
		c.Unit = unit
		if len(mixed) > 0 {
			// different units of one quantity, every value with its unit
			f := unitFamily(append(mixed, unit))
			if f < 0 || slices.ContainsFunc(values, func(s string) bool { _, u, _ := splitUnit(s); return u == "" }) {
				return c, false
			}
			c.Unit, c.Family = unitFamilies[f].base, unitFamilies[f].name
		}
		fits := map[string]bool{}
		for _, dec := range []string{".", ","} {
			c.Decimal = dec
			fits[dec] = all(func(s string) bool { _, ok := c.parseNumber(s); return ok })
		}
		switch {
		case fits["."] && fits[","]:
			// every comma is followed by three digits: 1,234 is 1234 unless
			// numbers of 1000 or more appear without separator elsewhere, or
			// the unit is a share
			c.Decimal = "."
			if unit == "%" || unit == "‰" || slices.ContainsFunc(values, func(s string) bool {
				num, _, _ := splitUnit(s)
				f, ok := parseDecimal(num, '.')
				return ok && !strings.ContainsAny(num, ",.") && math.Abs(f) >= 1000
			}) {
				c.Decimal = ","
			}
			return c, true
		case fits["."]:
			c.Decimal = "."
			return c, true
		case fits[","]:
			c.Decimal = ","
			return c, true
		}
	}
	return c, false
}

// fitFormat returns the column with the format of its kind detected from
// the records, for a kind set in Config.Kinds. A numeric column without a
// fitting format reads plain numbers; a date column without one is an error.
func fitFormat(records []Record, name string, kind Kind, impute bool) (Column, error) {
	c := Column{Name: name, Kind: kind}
	if kind == Categorical || kind == Boolean {
		return c, nil
	}
	if splitKind(kind) || kind == Coordinates {
		return c, checkValues(records, c)
	}
	var values []string
	seen := map[string]bool{}
	for _, r := range records {
		s := strings.TrimSpace(r[name])
		if s != "" && (!impute || !IsMissing(s)) && !seen[s] {
			seen[s] = true
			values = append(values, s)
		}
	}
	if len(values) == 0 {
		if kind == Vector || kind == Ordinal {
			return c, fmt.Errorf("model: column %q has no values to find its %v format", name, kind)
		}
		return c, nil
	}
	if kind == Numeric {
		for _, v := range values {
			if _, ok := parseNumber(v); !ok {
				if f, ok := formatOf(values, name, Numeric); ok {
					return f, nil
				}
				return c, nil
			}
		}
		return c, nil
	}
	if f, ok := formatOf(values, name, kind); ok {
		return f, nil
	}
	switch kind {
	case Date:
		return c, fmt.Errorf("model: column %q: no date format fits all values", name)
	case Vector:
		if c.Size = vectorSize(values); c.Size == 0 {
			return c, fmt.Errorf("model: column %q: not every value is a list of numbers of the same length", name)
		}
	case Ordinal:
		if c.Levels = levelsOf(values); c.Levels == nil {
			return c, fmt.Errorf("model: column %q: no known order fits all values; set Config.Levels", name)
		}
	}
	return c, nil
}

// readableLayout writes a time layout in the letters people know from
// spreadsheets: "02.01.2006 15:04" becomes "DD.MM.YYYY hh:mm".
func readableLayout(layout string) string {
	switch layout {
	case unixSeconds:
		return "Unix seconds"
	case unixMillis:
		return "Unix milliseconds"
	}
	return strings.NewReplacer(
		"January", "Month", "Monday", "Weekday", "Jan", "Mmm", "Mon", "Ddd",
		"2006", "YYYY", "Z07:00", "Z", "-0700", "±hhmm", "MST", "zone",
		"15", "hh", "03", "hh", "01", "MM", "02", "DD", "04", "mm", "05", "ss",
		"06", "YY", "PM", "AM/PM", "1", "M", "2", "D", "3", "h",
	).Replace(layout)
}

// Format describes the format of a column for people: the date layout
// ("DD.MM.YYYY hh:mm"), the decimal separator and the unit of a number
// ("decimal comma, unit €"), "" for plain numbers and text.
func (c Column) Format() string {
	switch {
	case c.Layout != "":
		return readableLayout(c.Layout)
	case c.Kind == Ordinal:
		return strings.Join(c.Levels, " < ")
	case c.Kind == Vector:
		return fmt.Sprintf("%d numbers", c.Size)
	case splitKind(c.Kind):
		names := make([]string, len(kindParts[c.Kind]))
		for i, p := range kindParts[c.Kind] {
			names[i] = p.name
		}
		return strings.Join(names, ", ")
	case c.Kind == Coordinates:
		return "latitude, longitude"
	}
	var parts []string
	switch c.Decimal {
	case ",":
		parts = append(parts, "decimal comma")
	case ".":
		parts = append(parts, "decimal point")
	}
	switch {
	case c.Family != "":
		parts = append(parts, c.Family+" in "+c.Unit)
	case c.Unit != "":
		parts = append(parts, "unit "+c.Unit)
	}
	return strings.Join(parts, ", ")
}

// coordinatesOf reports whether every value is a latitude and longitude, for
// a column whose name says so or whose values carry ° or N, S, E, W.
func coordinatesOf(values []string, name string) bool {
	marked := false
	for _, v := range values {
		_, _, m, ok := parseCoordinates(v)
		if !ok {
			return false
		}
		marked = marked || m
	}
	return marked || coordinatesName(name)
}

// checkValues checks that every value of a column set in Config.Kinds to a
// kind with parts or to Coordinates fits it; such columns need no name
// that says so.
func checkValues(records []Record, c Column) error {
	for _, r := range records {
		s := strings.TrimSpace(r[c.Name])
		if s == "" || IsMissing(s) {
			continue
		}
		var ok bool
		switch c.Kind {
		case Coordinates:
			_, _, _, ok = parseCoordinates(s)
		default:
			_, _, ok = c.splitValue(s)
		}
		if !ok {
			return fmt.Errorf("model: column %q: %q is not %s", c.Name, s, c.describe())
		}
	}
	return nil
}
