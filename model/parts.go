package model

import (
	"math"
	"net/netip"
	"net/url"
	"slices"
	"strconv"
	"strings"
	"time"
	"unicode"
)

// This file reads the formats that are split into parts: e-mail addresses,
// URLs, IP addresses, phone numbers and postal codes (text parts are encoded
// by the encoder, number parts become features), and coordinates.

// part is a piece of a value of a column that is split into parts.
type part struct {
	name string
	// text parts are encoded by the encoder under the key Column.Name +
	// "#" + name; the others are numbers.
	text bool
}

// kindParts lists the parts of the kinds that are split, numbers first.
var kindParts = map[Kind][]part{
	Email:      {{"freemail", false}, {"domain", true}, {"tld", true}},
	URL:        {{"depth", false}, {"https", false}, {"host", true}, {"tld", true}, {"path", true}},
	IP:         {{"v6", false}, {"private", false}, {"network", true}},
	Phone:      {{"country", true}, {"prefix", true}},
	PostalCode: {{"code", true}, {"region", true}, {"area", true}},
}

// splitKind reports whether the values of a kind are split into parts.
func splitKind(k Kind) bool {
	_, ok := kindParts[k]
	return ok
}

// numberParts and textParts return the parts of a kind of each sort.
func numberParts(k Kind) []part {
	return slices.DeleteFunc(slices.Clone(kindParts[k]), func(p part) bool { return p.text })
}

func textParts(k Kind) []part {
	return slices.DeleteFunc(slices.Clone(kindParts[k]), func(p part) bool { return !p.text })
}

// partKey is the name under which the encoder encodes a text part.
func partKey(column, part string) string { return column + "#" + part }

// splitValue splits a value of a column of a kind with parts into its
// number and text parts, in the order of kindParts. A missing value (blank
// or IsMissing) gives zeros and empty texts; ok is false for a value that
// does not fit.
func (c Column) splitValue(s string) (nums []float64, texts []string, ok bool) {
	if strings.TrimSpace(s) == "" || IsMissing(s) {
		return make([]float64, len(numberParts(c.Kind))), make([]string, len(textParts(c.Kind))), true
	}
	switch c.Kind {
	case Email:
		e, ok := parseEmail(s)
		return []float64{bit(e.freemail)}, []string{e.domain, e.tld}, ok
	case URL:
		u, ok := parseURL(s)
		return []float64{float64(u.depth), bit(u.https)}, []string{u.host, u.tld, u.path}, ok
	case IP:
		a, ok := parseIP(s)
		return []float64{bit(a.v6), bit(a.private)}, []string{a.network}, ok
	case Phone:
		p, ok := parsePhone(s, true)
		return nil, []string{p.country, p.prefix}, ok
	case PostalCode:
		p, ok := parsePostalCode(s, true)
		return nil, []string{p.code, p.region, p.area}, ok
	}
	return nil, nil, false
}

func bit(b bool) float64 {
	if b {
		return 1
	}
	return 0
}

// nameTokens splits a column name into lower-case words: created_at,
// CreatedAt and created-at all give created and at.
func nameTokens(name string) []string {
	var words []string
	var cur []rune
	runes := []rune(name)
	for i, r := range runes {
		boundary := !unicode.IsLetter(r) && !unicode.IsDigit(r)
		upper := unicode.IsUpper(r) && i > 0 && unicode.IsLower(runes[i-1])
		if boundary || upper {
			if len(cur) > 0 {
				words = append(words, strings.ToLower(string(cur)))
			}
			cur = nil
			if boundary {
				continue
			}
		}
		cur = append(cur, r)
	}
	if len(cur) > 0 {
		words = append(words, strings.ToLower(string(cur)))
	}
	return words
}

// nameHints reports whether a column name contains one of words as a word
// or one of parts anywhere.
func nameHints(name string, words, parts []string) bool {
	for _, t := range nameTokens(name) {
		if slices.Contains(words, t) {
			return true
		}
	}
	lower := strings.ToLower(name)
	return slices.ContainsFunc(parts, func(p string) bool { return strings.Contains(lower, p) })
}

// Name hints of the formats that plain numbers or lists could be mistaken
// for: without one, 10115 stays a number and [52.5, 13.4] a vector.
func unixName(name string) bool {
	return nameHints(name, []string{"time", "ts", "date", "created", "updated", "modified", "deleted", "at", "on", "when", "zeit", "datum", "seen", "login", "signup"},
		[]string{"timestamp", "epoch", "unix", "zeitstempel", "datetime"})
}

func postalName(name string) bool {
	return nameHints(name, []string{"plz", "zip", "postal", "postcode", "zipcode", "cap", "npa"},
		[]string{"postleitzahl", "postalcode", "postcode", "zipcode", "postal_code", "post_code"})
}

func phoneName(name string) bool {
	return nameHints(name, []string{"tel", "fax", "cell", "handy", "mobile", "mobil", "phone"},
		[]string{"phone", "telefon", "telephone", "rufnummer", "mobilnummer", "handynummer"})
}

func coordinatesName(name string) bool {
	return nameHints(name, []string{"lat", "lon", "lng", "latlon", "latlng", "coord", "coords", "geo", "gps", "location", "position", "pos", "standort", "ort", "place"},
		[]string{"coordinate", "koordinat", "latitude", "longitude", "geolocation"})
}

// Unix time: seconds or milliseconds since 1970 between the years 2000
// and 2100, so other large numbers are not taken for times.
const (
	unixMin = 946684800  // 2000-01-01
	unixMax = 4102444800 // 2100-01-01
)

// Layouts of Date columns that hold Unix time.
const (
	unixSeconds = "unix"
	unixMillis  = "unixms"
)

func isUnixLayout(l string) bool { return l == unixSeconds || l == unixMillis }

// unixTime returns the time of a value parseUnix accepts, exact to the
// nanosecond.
func unixTime(s string, layout string) time.Time {
	whole, frac, _ := strings.Cut(strings.TrimSpace(s), ".")
	n, _ := strconv.ParseInt(whole, 10, 64)
	if layout == unixMillis {
		return time.UnixMilli(n).UTC()
	}
	frac = (frac + "000000000")[:9]
	ns, _ := strconv.ParseInt(frac, 10, 64)
	return time.Unix(n, ns).UTC()
}

// parseUnix parses seconds (whole or with a fraction) or whole milliseconds
// since 1970 into seconds.
func parseUnix(s string, layout string) (float64, bool) {
	s = strings.TrimSpace(s)
	whole, frac, hasFrac := strings.Cut(s, ".")
	if !digits(whole) || hasFrac && (layout == unixMillis || !digits(frac)) {
		return 0, false
	}
	v, err := strconv.ParseFloat(s, 64)
	if err != nil {
		return 0, false
	}
	if layout == unixMillis {
		v /= 1000
	}
	return v, v >= unixMin && v < unixMax
}

// unixLayout returns the Unix layout every value fits, or "".
func unixLayout(values []string) string {
	for _, l := range []string{unixSeconds, unixMillis} {
		if !slices.ContainsFunc(values, func(s string) bool { _, ok := parseUnix(s, l); return !ok }) {
			return l
		}
	}
	return ""
}

// freemail lists the domains of free e-mail providers.
var freemail = []string{
	"gmail.com", "googlemail.com", "yahoo.com", "yahoo.de", "yahoo.co.uk", "yahoo.fr", "ymail.com",
	"outlook.com", "outlook.de", "hotmail.com", "hotmail.de", "hotmail.co.uk", "hotmail.fr", "live.com", "live.de", "msn.com",
	"icloud.com", "me.com", "mac.com", "aol.com", "aol.de", "mail.com", "gmx.de", "gmx.net", "gmx.at", "gmx.ch", "gmx.com",
	"web.de", "t-online.de", "freenet.de", "posteo.de", "mailbox.org", "proton.me", "protonmail.com", "tutanota.com",
	"zoho.com", "yandex.com", "yandex.ru", "mail.ru", "orange.fr", "free.fr", "libero.it", "seznam.cz", "wp.pl", "o2.pl",
}

type email struct {
	domain, tld string
	freemail    bool
}

// parseEmail parses an address such as max@firma.de.
func parseEmail(s string) (email, bool) {
	s = strings.ToLower(strings.TrimSpace(s))
	local, domain, ok := strings.Cut(s, "@")
	if !ok || local == "" || strings.ContainsAny(local, " \t<>,;\"") || !hostName(domain) {
		return email{}, false
	}
	return email{domain: domain, tld: domain[strings.LastIndexByte(domain, '.')+1:], freemail: slices.Contains(freemail, domain)}, true
}

// hostName reports whether s is a domain name with a top-level domain of
// letters, such as shop.example.de.
func hostName(s string) bool {
	labels := strings.Split(s, ".")
	if len(labels) < 2 {
		return false
	}
	for _, l := range labels {
		if l == "" || len(l) > 63 || l[0] == '-' || l[len(l)-1] == '-' {
			return false
		}
		for _, r := range l {
			if !hostRune(r) {
				return false
			}
		}
	}
	tld := labels[len(labels)-1]
	return len(tld) >= 2 && !strings.ContainsFunc(tld, func(r rune) bool { return !unicode.IsLetter(r) })
}

// hostRune reports whether r may appear in a label of a lower-case domain
// name: a letter, a digit or a dash.
func hostRune(r rune) bool {
	return r >= 'a' && r <= 'z' || r >= '0' && r <= '9' || r == '-' || r > unicode.MaxASCII && unicode.IsLetter(r)
}

// postalRune reports whether r may appear in an upper-case postal code.
func postalRune(r rune) bool {
	return r >= '0' && r <= '9' || r >= 'A' && r <= 'Z' || r == ' ' || r == '-'
}

type webAddress struct {
	host, tld, path string
	depth           int
	https           bool
}

// parseURL parses a web address with http:// or https://, or starting with
// www.; the query and fragment are ignored.
func parseURL(s string) (webAddress, bool) {
	s = strings.TrimSpace(s)
	lower := strings.ToLower(s)
	switch {
	case strings.HasPrefix(lower, "http://"), strings.HasPrefix(lower, "https://"):
	case strings.HasPrefix(lower, "www."):
		s = "http://" + s
	default:
		return webAddress{}, false
	}
	if strings.ContainsAny(s, " \t") {
		return webAddress{}, false
	}
	u, err := url.Parse(s)
	if err != nil {
		return webAddress{}, false
	}
	host := strings.TrimPrefix(strings.ToLower(u.Hostname()), "www.")
	w := webAddress{host: host, https: strings.EqualFold(u.Scheme, "https")}
	if _, err := netip.ParseAddr(host); err != nil {
		if !hostName(host) && host != "localhost" {
			return webAddress{}, false
		}
		if i := strings.LastIndexByte(host, '.'); i >= 0 {
			w.tld = host[i+1:]
		}
	}
	for _, seg := range strings.Split(u.Path, "/") {
		if seg == "" {
			continue
		}
		if w.depth == 0 {
			w.path = strings.ToLower(seg)
		}
		w.depth++
	}
	return w, true
}

type ipAddress struct {
	network     string
	v6, private bool
}

// parseIP parses an IPv4 or IPv6 address; the network is the /24 for IPv4
// and the /48 for IPv6.
func parseIP(s string) (ipAddress, bool) {
	a, err := netip.ParseAddr(strings.TrimSpace(s))
	if err != nil || a.Zone() != "" {
		return ipAddress{}, false
	}
	a = a.Unmap()
	bits := 24
	if a.Is6() {
		bits = 48
	}
	p, _ := a.Prefix(bits)
	return ipAddress{
		network: p.String(),
		v6:      a.Is6(),
		private: a.IsPrivate() || a.IsLoopback() || a.IsLinkLocalUnicast() || a.IsUnspecified(),
	}, true
}

type phoneNumber struct{ country, prefix string }

// twoDigitCodes are the country calling codes of two digits; 1 and 7 have
// one digit and all others three.
var twoDigitCodes = []string{
	"20", "27", "30", "31", "32", "33", "34", "36", "39", "40", "41", "43", "44", "45", "46", "47", "48", "49",
	"51", "52", "53", "54", "55", "56", "57", "58", "60", "61", "62", "63", "64", "65", "66",
	"81", "82", "84", "86", "90", "91", "92", "93", "94", "95", "98",
}

// parsePhone parses a phone number: international (+49 30 1234567 or 0049…)
// with its country code, or national (030 1234567) with the country "0".
// The prefix is the first three digits after the country code or the
// leading 0: roughly the area or the mobile network. Without plain, a
// number needs a + or 00 in front, so other codes are not taken for phone
// numbers.
func parsePhone(s string, plain bool) (phoneNumber, bool) {
	s = strings.TrimSpace(s)
	s = strings.Replace(s, "(0)", "", 1)
	var b strings.Builder
	for i, r := range s {
		switch {
		case r >= '0' && r <= '9':
			b.WriteRune(r)
		case r == '+' && i == 0:
			b.WriteRune(r)
		case strings.ContainsRune(" -/.()", r):
		default:
			return phoneNumber{}, false
		}
	}
	n := b.String()
	var p phoneNumber
	switch {
	case strings.HasPrefix(n, "+"):
		n = n[1:]
	case strings.HasPrefix(n, "00"):
		n = n[2:]
	case !plain:
		return phoneNumber{}, false
	case strings.HasPrefix(n, "0"):
		p.country, n = "0", n[1:]
	default:
		p.country = "0"
	}
	if p.country == "" {
		size := 3
		switch {
		case n != "" && (n[0] == '1' || n[0] == '7'):
			size = 1
		case len(n) >= 2 && slices.Contains(twoDigitCodes, n[:2]):
			size = 2
		}
		if len(n) <= size {
			return phoneNumber{}, false
		}
		p.country, n = n[:size], strings.TrimPrefix(n[size:], "0")
	}
	digits := len(n) + len(p.country)
	if digits < 6 || digits > 16 {
		return phoneNumber{}, false
	}
	p.prefix = n[:min(3, len(n))]
	return p, true
}

type postalCode struct{ code, region, area string }

// postalCountries are the country prefixes written before postal codes
// (D-10115, A-1010, CH-8001), the old European vehicle codes.
var postalCountries = []string{"D", "DE", "A", "AT", "CH", "F", "FR", "I", "IT", "NL", "B", "BE", "L", "LU", "DK", "S", "SE", "N", "NO", "FI", "FIN", "PL", "CZ", "SK", "H", "HU", "E", "ES", "P", "PT", "SLO", "HR", "LT", "LV", "EST", "FL", "LI"}

// parsePostalCode parses a postal code: digits with a country prefix
// (D-10115, A-1010, CH-8001) and, with plain, also without one (10115,
// 01067) and with letters (SW1A 1AA, 1012 AB, K1A 0B1). The region is the
// first character of the code and the area the first two.
func parsePostalCode(s string, plain bool) (postalCode, bool) {
	s = strings.ToUpper(strings.TrimSpace(s))
	code := s
	if country, rest, ok := strings.Cut(s, "-"); ok && slices.Contains(postalCountries, country) {
		if !digits(rest) || len(rest) < 4 || len(rest) > 5 {
			return postalCode{}, false
		}
		code = rest
	} else if !plain || ok && !strings.ContainsFunc(country, unicode.IsDigit) {
		// no prefix allowed, or letters before a dash that are no country
		return postalCode{}, false
	}
	if len(code) < 3 || len(code) > 10 || !strings.ContainsFunc(code, unicode.IsDigit) {
		return postalCode{}, false
	}
	for _, r := range code {
		if !postalRune(r) {
			return postalCode{}, false
		}
	}
	return postalCode{code: code, region: code[:1], area: code[:2]}, true
}

// leadingZero reports whether s is a whole number of several digits that
// starts with 0, such as 01067: a code rather than an amount.
func leadingZero(s string) bool {
	return len(s) > 1 && s[0] == '0' && digits(s)
}

// plainPostalCodes reports whether numbers look like postal codes: whole
// numbers written with four or five digits, all of the same length.
func plainPostalCodes(values []string) bool {
	size := 0
	for _, v := range values {
		if !digits(v) || len(v) < 4 || len(v) > 5 || size != 0 && len(v) != size {
			return false
		}
		size = len(v)
	}
	return size > 0
}

// coordinatesFeatures is the number of features of a coordinates column:
// latitude and longitude in degrees, and the point on the unit sphere
// (x, y, z), on which near places are near even across the date line.
const coordinatesFeatures = 5

// parseCoordinates parses a latitude and a longitude in decimal degrees:
// 52.52, 13.405 or 52.52;13.405 or (52.52 13.405), optionally with ° and
// N, S, E, W (52.52° N, 13.405° E or N 52.52 E 13.405). With a semicolon
// between them, the numbers may use a decimal comma. marked reports
// whether the value had a degree sign or a hemisphere.
func parseCoordinates(s string) (lat, lon float64, marked, ok bool) {
	s = strings.TrimSpace(s)
	if len(s) >= 2 && (s[0] == '(' && s[len(s)-1] == ')' || s[0] == '[' && s[len(s)-1] == ']') {
		s = s[1 : len(s)-1]
	}
	var fields []string
	switch {
	case strings.Contains(s, ";"):
		fields = strings.Split(s, ";")
	case strings.Count(s, ",") == 1:
		fields = strings.Split(s, ",")
	default:
		fields = strings.Fields(s)
		if len(fields) == 4 { // N 52.52 E 13.4
			fields = []string{fields[0] + fields[1], fields[2] + fields[3]}
		}
	}
	if len(fields) != 2 {
		return 0, 0, false, false
	}
	var v [2]float64
	for i, f := range fields {
		f = strings.ToUpper(strings.TrimSpace(f))
		sign := 1.0
		hemis := "NS"
		if i == 1 {
			hemis = "EWO" // O: Ost
		}
		f = strings.TrimSpace(strings.ReplaceAll(f, "°", " "))
		if f != "" && strings.ContainsRune(hemis, rune(f[0])) {
			marked, sign = true, hemisphereSign(f[0])
			f = strings.TrimSpace(f[1:])
		} else if f != "" && strings.ContainsRune(hemis, rune(f[len(f)-1])) {
			marked, sign = true, hemisphereSign(f[len(f)-1])
			f = strings.TrimSpace(f[:len(f)-1])
		}
		if strings.Contains(s, "°") {
			marked = true
		}
		f = strings.ReplaceAll(f, " ", "")
		if strings.Contains(s, ";") {
			f = strings.Replace(f, ",", ".", 1)
		}
		x, ok := parseNumber(f)
		if !ok {
			return 0, 0, false, false
		}
		if sign < 0 && x < 0 {
			return 0, 0, false, false
		}
		v[i] = sign * x
	}
	lat, lon = v[0], v[1]
	return lat, lon, marked, lat >= -90 && lat <= 90 && lon >= -180 && lon <= 180
}

func hemisphereSign(b byte) float64 {
	if b == 'S' || b == 'W' {
		return -1
	}
	return 1
}

// sphere returns the point of a latitude and longitude on the unit sphere.
func sphere(lat, lon float64) (x, y, z float64) {
	la, lo := lat*math.Pi/180, lon*math.Pi/180
	return math.Cos(la) * math.Cos(lo), math.Cos(la) * math.Sin(lo), math.Sin(la)
}

// unitFamilies maps the units of one quantity to their factor to the first
// unit listed, the base unit. mw is megawatt and mv millivolt: both are
// written in lower case, where milliwatt and megavolt would collide.
type unitSet struct {
	name    string
	base    string
	factors map[string]float64
}

var unitFamilies = []unitSet{
	{"mass", "g", map[string]float64{"mg": 0.001, "g": 1, "kg": 1000, "t": 1e6, "lb": 453.59237, "lbs": 453.59237, "oz": 28.349523125}},
	{"length", "m", map[string]float64{"mm": 0.001, "cm": 0.01, "m": 1, "km": 1000, "in": 0.0254, "ft": 0.3048, "mi": 1609.344}},
	{"volume", "l", map[string]float64{"ml": 0.001, "cl": 0.01, "l": 1}},
	{"data", "b", map[string]float64{"kb": 1e3, "mb": 1e6, "gb": 1e9, "tb": 1e12, "kib": 1 << 10, "mib": 1 << 20, "gib": 1 << 30, "tib": 1 << 40}},
	{"power", "w", map[string]float64{"w": 1, "kw": 1e3, "mw": 1e6}},
	{"energy", "wh", map[string]float64{"wh": 1, "kwh": 1e3, "mwh": 1e6}},
	{"voltage", "v", map[string]float64{"mv": 0.001, "v": 1, "kv": 1e3}},
	{"current", "a", map[string]float64{"ma": 0.001, "a": 1}},
	{"frequency", "hz", map[string]float64{"hz": 1, "khz": 1e3, "mhz": 1e6, "ghz": 1e9}},
	{"speed", "m/s", map[string]float64{"m/s": 1, "km/h": 1 / 3.6, "mph": 0.44704}},
}

// unitFamily returns the index of the family that holds all units, or -1.
func unitFamily(units []string) int {
	for i, f := range unitFamilies {
		if !slices.ContainsFunc(units, func(u string) bool { _, ok := f.factors[u]; return !ok }) {
			return i
		}
	}
	return -1
}

// familyOf returns the family with the given name, or -1.
func familyOf(name string) int {
	return slices.IndexFunc(unitFamilies, func(f unitSet) bool { return f.name == name })
}
