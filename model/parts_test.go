package model

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"
	"time"

	"github.com/breskos/gopher-learn/nn"
)

func TestSplitValue(t *testing.T) {
	for _, c := range []struct {
		kind  Kind
		value string
		nums  []float64
		texts []string
	}{
		{Email, "Max.Muster@Firma.de", []float64{0}, []string{"firma.de", "de"}},
		{Email, "anna@gmail.com", []float64{1}, []string{"gmail.com", "com"}},
		{Email, " info@shop.example.co.uk ", []float64{0}, []string{"shop.example.co.uk", "uk"}},
		{Email, "NA", []float64{0}, []string{"", ""}},
		{URL, "https://www.Shop.example.de/Produkte/schuhe/42?farbe=rot#top", []float64{3, 1}, []string{"shop.example.de", "de", "produkte"}},
		{URL, "http://example.com", []float64{0, 0}, []string{"example.com", "com", ""}},
		{URL, "www.test.org/kontakt/", []float64{1, 0}, []string{"test.org", "org", "kontakt"}},
		{URL, "http://192.168.0.10:8080/admin", []float64{1, 0}, []string{"192.168.0.10", "", "admin"}},
		{IP, "192.168.17.42", []float64{0, 1}, []string{"192.168.17.0/24"}},
		{IP, "8.8.8.8", []float64{0, 0}, []string{"8.8.8.0/24"}},
		{IP, "::ffff:8.8.4.4", []float64{0, 0}, []string{"8.8.4.0/24"}},
		{IP, "2001:db8:abcd:12::1", []float64{1, 0}, []string{"2001:db8:abcd::/48"}},
		{IP, "fd00::1", []float64{1, 1}, []string{"fd00::/48"}},
		{IP, "127.0.0.1", []float64{0, 1}, []string{"127.0.0.0/24"}},
		{Phone, "+49 30 1234567", nil, []string{"49", "301"}},
		{Phone, "0049 (0)171 2345678", nil, []string{"49", "171"}},
		{Phone, "+1 (555) 010-0199", nil, []string{"1", "555"}},
		{Phone, "+353 1 234 5678", nil, []string{"353", "123"}},
		{Phone, "+7 495 123-45-67", nil, []string{"7", "495"}},
		{Phone, "030/1234567", nil, []string{"0", "301"}},
		{Phone, "", nil, []string{"", ""}},
		{PostalCode, "10115", nil, []string{"10115", "1", "10"}},
		{PostalCode, "D-01067", nil, []string{"01067", "0", "01"}},
		{PostalCode, "ch-8001", nil, []string{"8001", "8", "80"}},
		{PostalCode, "SW1A 1AA", nil, []string{"SW1A 1AA", "S", "SW"}},
	} {
		col := Column{Name: "x", Kind: c.kind}
		nums, texts, ok := col.splitValue(c.value)
		if !ok || !slices.Equal(nums, c.nums) && len(c.nums)+len(nums) > 0 || !slices.Equal(texts, c.texts) {
			t.Errorf("%v %q: %v %q %v, want %v %q", c.kind, c.value, nums, texts, ok, c.nums, c.texts)
		}
	}
	for _, c := range []struct {
		kind  Kind
		value string
	}{
		{Email, "max@"}, {Email, "@firma.de"}, {Email, "max@firma"}, {Email, "max@firma.d3"}, {Email, "max mu@firma.de"},
		{URL, "example.com"}, {URL, "ftp://example.com"}, {URL, "https://exa mple.com"}, {URL, "https://"},
		{IP, "256.1.1.1"}, {IP, "1.2.3"}, {IP, "fe80::1%eth0"},
		{Phone, "+49 30 12x4567"}, {Phone, "+49 1"}, {Phone, "+49 1234 5678 9012 3456"},
		{PostalCode, "ID-1001"}, {PostalCode, "D-123"}, {PostalCode, "ABCDE"}, {PostalCode, "10115!"},
	} {
		col := Column{Name: "x", Kind: c.kind}
		if _, _, ok := col.splitValue(c.value); ok {
			t.Errorf("%v %q: accepted", c.kind, c.value)
		}
	}
}

func TestParseCoordinates(t *testing.T) {
	for _, c := range []struct {
		value    string
		lat, lon float64
		marked   bool
	}{
		{"52.52, 13.405", 52.52, 13.405, false},
		{"(52.52 13.405)", 52.52, 13.405, false},
		{"[-33.8688, 151.2093]", -33.8688, 151.2093, false},
		{"52,52; 13,405", 52.52, 13.405, false},
		{"52.52° N, 13.405° E", 52.52, 13.405, true},
		{"33.87°S, 151.21°E", -33.87, 151.21, true},
		{"40.71 N, 74.01 W", 40.71, -74.01, true},
		{"N 52.52 E 13.405", 52.52, 13.405, true},
		{"S 33.87 W 70.65", -33.87, -70.65, true},
		{"52.52° N, 13.405° O", 52.52, 13.405, true},
	} {
		lat, lon, marked, ok := parseCoordinates(c.value)
		if !ok || math.Abs(lat-c.lat) > 1e-12 || math.Abs(lon-c.lon) > 1e-12 || marked != c.marked {
			t.Errorf("%q: %v %v %v %v", c.value, lat, lon, marked, ok)
		}
	}
	for _, v := range []string{"91, 13", "52, 181", "52.5", "1, 2, 3", "-52 S, 13 E", "a, b"} {
		if _, _, _, ok := parseCoordinates(v); ok {
			t.Errorf("%q: accepted", v)
		}
	}
}

func TestCoordinatesFeatures(t *testing.T) {
	near := func(a, b float64) bool { return math.Abs(a-b) < 1e-12 }
	c := Column{Name: "geo", Kind: Coordinates}
	// the north pole, the equator at 0° and at 90° east
	for _, k := range []struct {
		value   string
		x, y, z float64
	}{
		{"90, 0", 0, 0, 1},
		{"0, 0", 1, 0, 0},
		{"0, 90", 0, 1, 0},
		{"0, -180", -1, 0, 0},
	} {
		f, err := c.features(nil, k.value)
		if err != nil || len(f) != coordinatesFeatures || !near(f[2], k.x) || !near(f[3], k.y) || !near(f[4], k.z) {
			t.Errorf("%q: %v %v", k.value, f, err)
		}
	}
	// two places on both sides of the date line are near on the sphere
	a, _ := c.features(nil, "0, 179.9")
	b, _ := c.features(nil, "0, -179.9")
	if d := math.Hypot(a[2]-b[2], a[3]-b[3]); math.Abs(a[1]-b[1]) < 359 || d > 0.004 {
		t.Errorf("date line: lon %v vs %v, sphere distance %v", a[1], b[1], d)
	}
	// Berlin: cos and sin by hand
	f, _ := c.features(nil, "52.52, 13.405")
	la, lo := 52.52*math.Pi/180, 13.405*math.Pi/180
	if !near(f[0], 52.52) || !near(f[1], 13.405) || !near(f[2], math.Cos(la)*math.Cos(lo)) || !near(f[3], math.Cos(la)*math.Sin(lo)) || !near(f[4], math.Sin(la)) {
		t.Errorf("Berlin: %v", f)
	}
	if _, err := c.features(nil, ""); !errors.Is(err, ErrMissing) {
		t.Errorf("missing without fills: %v", err)
	}
	c.Fills, c.Indicator = []float64{48, 11}, true
	f, err := c.features(nil, "NA")
	if err != nil || len(f) != coordinatesFeatures+1 || f[0] != 48 || f[1] != 11 || f[5] != 1 {
		t.Errorf("filled: %v %v", f, err)
	}
	if f, _ := c.features(nil, "1, 2"); f[5] != 0 {
		t.Errorf("indicator: %v", f)
	}
}

func TestUnitFamilies(t *testing.T) {
	col := column("x", "500 g", "1,2 kg", "0,8 t", "250000 mg")
	if col.Kind != Numeric || col.Family != "mass" || col.Unit != "g" || col.Decimal != "," {
		t.Fatalf("%+v", col)
	}
	for v, want := range map[string]float64{"500 g": 500, "1,2 kg": 1200, "0,8 t": 800000, "250000 mg": 250, "2 lb": 907.18474} {
		got, err := col.Parse(v)
		if err != nil || math.Abs(got-want) > 1e-9 {
			t.Errorf("%q: %v %v, want %v", v, got, err, want)
		}
	}
	if _, err := col.Parse("3"); err == nil {
		t.Error("a value without unit was accepted")
	}
	if _, err := col.Parse("3 m"); err == nil {
		t.Error("a length was accepted as a mass")
	}
	for _, c := range []struct {
		values []string
		family string
		value  string
		want   float64
	}{
		{[]string{"5 cm", "1.5 m", "2 km"}, "length", "2 km", 2000},
		{[]string{"5 cm", "12 in"}, "length", "12 in", 0.3048},
		{[]string{"250 ml", "1,5 l", "33 cl"}, "volume", "33 cl", 0.33},
		{[]string{"512 MB", "2 GB"}, "data", "2 GB", 2e9},
		{[]string{"512 MiB", "2 GiB"}, "data", "512 MiB", 512 << 20},
		{[]string{"800 W", "1,5 kW"}, "power", "1,5 kW", 1500},
		{[]string{"900 Wh", "2 kWh"}, "energy", "2 kWh", 2000},
		{[]string{"3 GHz", "800 MHz"}, "frequency", "800 MHz", 8e8},
		{[]string{"50 km/h", "10 m/s"}, "speed", "50 km/h", 50 / 3.6},
	} {
		col := column("x", c.values...)
		got, err := col.Parse(c.value)
		if col.Family != c.family || err != nil || math.Abs(got-c.want) > 1e-9*math.Max(1, c.want) {
			t.Errorf("%v: %+v, %q = %v %v, want %v", c.values, col, c.value, got, err, c.want)
		}
	}
	// a single unit keeps its unit and no family
	if col := column("x", "5 kg", "2 kg"); col.Family != "" || col.Unit != "kg" {
		t.Errorf("single unit: %+v", col)
	}
	// units of different quantities stay text
	if col := column("x", "5 kg", "3 m", "2 l"); col.Kind != Categorical {
		t.Errorf("mixed quantities: %+v", col)
	}
}

func TestUnixTime(t *testing.T) {
	// 1773480000 is 2026-03-14 09:20:00 UTC, a Saturday
	col := column("created_at", "1773480000", "1773566400", "NA")
	if col.Kind != Date || col.Layout != "unix" || col.Format() != "Unix seconds" {
		t.Fatalf("%+v %q", col, col.Format())
	}
	tm, v, ok := col.parseTime("1773480000")
	if !ok || v != 1773480000 || !tm.Equal(time.Date(2026, 3, 14, 9, 20, 0, 0, time.UTC)) || tm.Weekday() != time.Saturday {
		t.Errorf("%v %v %v", tm, v, ok)
	}
	ms := Column{Name: "ts", Kind: Date, Layout: "unixms"}
	tm, v, ok = ms.parseTime("1773480000250")
	if !ok || v != 1773480000.25 || tm.Nanosecond() != 250e6 {
		t.Errorf("ms: %v %v %v", tm, v, ok)
	}
	// the date features are those of the same date written as text
	text := Column{Name: "x", Kind: Date, Layout: time.RFC3339}
	a, err := col.features(nil, "1773480000")
	if err != nil {
		t.Fatal(err)
	}
	b, err := text.features(nil, "2026-03-14T09:20:00Z")
	if err != nil || !slices.Equal(a, b) {
		t.Errorf("unix %v vs text %v (%v)", a, b, err)
	}
	for _, v := range []string{"946684799", "4102444800", "1773480000.5x", "-1773480000", "1e9"} {
		if _, ok := parseUnix(v, unixSeconds); ok {
			t.Errorf("%q accepted", v)
		}
	}
	if _, ok := parseUnix("1773480000.5", unixMillis); ok {
		t.Error("fraction of a millisecond accepted")
	}
	// a set kind reads Unix time without a name
	cfg := Config{Kinds: map[string]Kind{"x": Date}}
	c, err := DetectColumn([]Record{{"x": "1773480000"}, {"x": "1773566400"}}, "x", cfg)
	if err != nil || c.Layout != "unix" {
		t.Errorf("kind: %+v %v", c, err)
	}
}

func TestNameTokens(t *testing.T) {
	for name, want := range map[string][]string{
		"created_at": {"created", "at"},
		"CreatedAt":  {"created", "at"},
		"kunden-PLZ": {"kunden", "plz"},
		"geo.lat":    {"geo", "lat"},
		"Telefon 2":  {"telefon", "2"},
	} {
		if got := nameTokens(name); !slices.Equal(got, want) {
			t.Errorf("%q: %q", name, got)
		}
	}
	for _, c := range []struct {
		name string
		f    func(string) bool
		want bool
	}{
		{"created_at", unixName, true}, {"timestamp_ms", unixName, true}, {"Zeitstempel", unixName, true},
		{"amount", unixName, false}, {"format", unixName, false}, {"category", unixName, false},
		{"plz", postalName, true}, {"Postleitzahl", postalName, true}, {"zip_code", postalName, true},
		{"zipper", postalName, false}, {"capacity", postalName, false},
		{"telefon", phoneName, true}, {"mobile_number", phoneName, true}, {"telemetry", phoneName, false},
		{"location", coordinatesName, true}, {"lat_lon", coordinatesName, true}, {"latency", coordinatesName, false},
		{"Standort", coordinatesName, true}, {"position", coordinatesName, true}, {"posts", coordinatesName, false},
	} {
		if got := c.f(c.name); got != c.want {
			t.Errorf("%q: %v", c.name, got)
		}
	}
}

// partsRecords returns records whose class depends only on the parts the
// new formats extract: the mail domain, the network, the phone country, the
// postal region, the hemisphere and the weight in grams.
func partsRecords(n int, rng *rand.Rand) []Record {
	domains := []string{"firma.de", "gmail.com", "shop.example.com"}
	records := make([]Record, n)
	for i := range records {
		d := rng.IntN(3)
		late := d == 2 || rng.Float64() < 0.1
		region := 1 + rng.IntN(4)
		if late {
			region = 8
		}
		lat := 30 + 20*rng.Float64()
		if late {
			lat = -lat
		}
		grams := 100 + rng.Float64()*400
		weight := fmt.Sprintf("%.0f g", grams)
		if late {
			weight = fmt.Sprintf("%.1f kg", 2+rng.Float64())
		}
		ip := fmt.Sprintf("10.0.%d.%d", rng.IntN(3), rng.IntN(250))
		if late {
			ip = fmt.Sprintf("8.8.%d.%d", 8+rng.IntN(2), rng.IntN(250))
		}
		country := "+49 30"
		if late {
			country = "+1 555"
		}
		class := "on time"
		if late {
			class = "late"
		}
		records[i] = Record{
			"mail":    fmt.Sprintf("kunde%d@%s", i, domains[d]),
			"web":     fmt.Sprintf("https://www.%s/p/%d?ref=%d", domains[d], i%7, i),
			"ip":      ip,
			"phone":   fmt.Sprintf("%s %07d", country, rng.IntN(1e7)),
			"plz":     fmt.Sprintf("%d%04d", region, rng.IntN(1e4)),
			"geo":     fmt.Sprintf("%.4f, %.4f", lat, 10*rng.Float64()),
			"weight":  weight,
			"created": fmt.Sprint(1773480000 + rng.IntN(1e6)),
			"class":   class,
		}
	}
	return records
}

func TestTrainParts(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	records := partsRecords(400, rng)
	records[5]["geo"], records[6]["mail"], records[7]["ip"] = "NA", "", "NA"
	want := map[string]Kind{"mail": Email, "web": URL, "ip": IP, "phone": Phone, "plz": PostalCode, "geo": Coordinates, "weight": Numeric, "created": Date}
	for _, learner := range []Learner{Trees, Linear, Network} {
		cfg := Config{Target: "class", Task: nn.Classification, Learner: learner, Impute: true, Rand: rand.New(rand.NewPCG(1, 2))}
		cfg.Fit.Epochs = 30
		m, _, err := Train(context.Background(), records, cfg)
		if err != nil {
			t.Fatalf("%v: %v", learner, err)
		}
		for _, c := range m.Columns {
			if c.Kind != want[c.Name] {
				t.Errorf("%v: %s is %v (%q)", learner, c.Name, c.Kind, c.Format())
			}
		}
		// the model reads the parts again after a round trip through JSON
		var buf bytes.Buffer
		if err := json.NewEncoder(&buf).Encode(m); err != nil {
			t.Fatal(err)
		}
		var back Model
		if err := json.Unmarshal(buf.Bytes(), &back); err != nil {
			t.Fatal(err)
		}
		if err := back.Validate(); err != nil {
			t.Fatalf("%v: %v", learner, err)
		}
		test := partsRecords(200, rand.New(rand.NewPCG(9, 9)))
		right := 0
		for _, r := range test {
			p, err := back.Predict(r)
			if err != nil {
				t.Fatalf("%v: %v", learner, err)
			}
			q, _ := m.Predict(r)
			if p.Label != q.Label {
				t.Fatalf("%v: prediction changed after the round trip", learner)
			}
			if p.Label == r["class"] {
				right++
			}
		}
		if acc := float64(right) / float64(len(test)); acc < 0.95 {
			t.Errorf("%v: accuracy %.3f", learner, acc)
		}
		if _, err := back.Predict(Record{"mail": "kein mail", "web": "https://a.de", "ip": "1.1.1.1", "phone": "+49 30 1", "plz": "10115", "geo": "1, 2", "weight": "1 g", "created": "1773480000"}); !errors.Is(err, ErrInvalid) {
			t.Errorf("%v: invalid mail: %v", learner, err)
		}
	}
}

func TestValidateParts(t *testing.T) {
	trained, _, err := Train(context.Background(), []Record{{"a": "1", "y": "1"}, {"a": "2", "y": "3"}, {"a": "3", "y": "4"}}, Config{Target: "y", Task: nn.Regression, Learner: Linear})
	if err != nil {
		t.Fatal(err)
	}
	base := *trained
	for _, c := range []Column{
		{Name: "a", Kind: Email, Indicator: true},
		{Name: "a", Kind: IP, Fill: new(float64)},
		{Name: "a", Kind: Coordinates, Fills: []float64{1}},
		{Name: "a", Kind: Coordinates, Fill: new(float64)},
		{Name: "a", Kind: URL, Fills: []float64{1, 2}},
		{Name: "a", Kind: Numeric, Family: "mass", Unit: "kg"},
		{Name: "a", Kind: Numeric, Family: "weight", Unit: "g"},
		{Name: "a", Kind: Date, Family: "mass", Unit: "g"},
		{Name: "a", Kind: Kind(13)},
	} {
		m := base
		m.Columns = []Column{c}
		if err := m.Validate(); err == nil || errors.Is(err, nn.ErrDimension) {
			t.Errorf("%+v: %v", c, err)
		}
	}
}

func TestFeaturesAndFormat(t *testing.T) {
	records := partsRecords(100, rand.New(rand.NewPCG(5, 5)))
	m, _, err := Train(context.Background(), records, Config{Target: "class", Learner: Linear})
	if err != nil {
		t.Fatal(err)
	}
	total := 0
	for _, c := range m.Columns {
		n := m.Features(c.Name)
		want := c.Width()
		for _, key := range c.encoded() {
			want += m.Encoder.Dimensions[key].Model.Dimensions()
		}
		if n != want || n == 0 {
			t.Errorf("%s: %d features, want %d", c.Name, n, want)
		}
		total += n
	}
	if w, _ := m.width(); total != w {
		t.Errorf("columns have %d features, the model %d", total, w)
	}
	if m.Features("nope") != 0 {
		t.Error("unknown column has features")
	}
	for _, c := range []struct {
		col    Column
		format string
	}{
		{Column{Kind: Email}, "freemail, domain, tld"},
		{Column{Kind: URL}, "depth, https, host, tld, path"},
		{Column{Kind: IP}, "v6, private, network"},
		{Column{Kind: Phone}, "country, prefix"},
		{Column{Kind: PostalCode}, "code, region, area"},
		{Column{Kind: Coordinates}, "latitude, longitude"},
		{Column{Kind: Date, Layout: "unixms"}, "Unix milliseconds"},
		{Column{Kind: Numeric, Decimal: ",", Unit: "g", Family: "mass"}, "decimal comma, mass in g"},
	} {
		if got := c.col.Format(); got != c.format {
			t.Errorf("%v: %q, want %q", c.col.Kind, got, c.format)
		}
	}
	// a set kind checks every value
	for kind, bad := range map[Kind]string{Email: "no mail", URL: "ftp://x.de", IP: "1.2.3", Phone: "+49 x", PostalCode: "ID-1001", Coordinates: "95, 10"} {
		_, err := DetectColumn([]Record{{"x": bad}}, "x", Config{Kinds: map[string]Kind{"x": kind}})
		if err == nil {
			t.Errorf("%v accepted %q", kind, bad)
		}
	}
	c, err := DetectColumn([]Record{{"x": "030 1234567"}, {"x": "NA"}}, "x", Config{Kinds: map[string]Kind{"x": Phone}, Impute: true})
	if err != nil || c.Kind != Phone {
		t.Errorf("phone without a name: %+v %v", c, err)
	}
}
