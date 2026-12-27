package model

import (
	"fmt"
	"math"
	"slices"
	"strings"
	"unicode"
)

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
	return layoutReplacer.Replace(layout)
}

var layoutReplacer = strings.NewReplacer(
	"January", "Month", "Monday", "Weekday", "Jan", "Mmm", "Mon", "Ddd",
	"2006", "YYYY", "Z07:00", "Z", "-0700", "±hhmm", "MST", "zone",
	"15", "hh", "03", "hh", "01", "MM", "02", "DD", "04", "mm", "05", "ss",
	"06", "YY", "PM", "AM/PM", "1", "M", "2", "D", "3", "h",
)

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
