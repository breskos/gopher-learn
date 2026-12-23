package model

import (
	"fmt"
	"math"
	"slices"
	"strings"
	"time"
)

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
	if c.Gaps && IsMissing(s) {
		for range c.width() {
			out = append(out, math.NaN())
		}
		return out, nil
	}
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
