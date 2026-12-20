package model

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
	"time"
)

func column(name string, values ...string) Column {
	records := make([]Record, len(values))
	for i, v := range values {
		records[i] = Record{name: v}
	}
	return detectColumn(records, name, true)
}

func TestDetectColumn(t *testing.T) {
	for _, c := range []struct {
		name   string
		values []string
		kind   Kind
		format string // layout, or decimal and unit
	}{
		{"x", []string{"1.5", "2", "-3e2", "NA"}, Numeric, ""},
		{"x", []string{"2026-03-14", "2026-12-01"}, Date, "2006-1-2"},
		{"x", []string{"14.03.2026", "1.12.2026"}, Date, "2.1.2006"},
		{"x", []string{"03/04/2026", "31/12/2026"}, Date, "2/1/2006"},
		{"x", []string{"03/04/2026", "12/31/2026"}, Date, "1/2/2006"},
		{"x", []string{"2026-03-14T08:30:00Z", "2026-03-14T23:00:00+01:00"}, Date, time.RFC3339},
		{"x", []string{"2026-03-14 08:30", "2026-03-15 17:45"}, Date, "2006-01-02 15:04"},
		{"x", []string{"Sat, 14 Mar 2026 08:30:00 GMT"}, Date, time.RFC1123},
		{"x", []string{"Mar 14, 2026", "Dec 1, 2026"}, Date, "Jan 2, 2006"},
		{"x", []string{"08:30", "17:45"}, Date, "15:04"},
		{"x", []string{"8:30 PM", "11:05 AM"}, Date, "3:04 PM"},
		{"x", []string{"26:30:00", "1:15:00"}, Duration, ""},
		{"x", []string{"1:15:00", "0:45:00"}, Date, "15:04:05"},
		{"call_duration", []string{"1:15:00", "0:45:00"}, Duration, ""},
		{"x", []string{"PT1H30M", "P2D", "PT0.5S"}, Duration, ""},
		{"x", []string{"2 days", "36 hours", "45min", "1,5 Stunden", "2 h 30 min"}, Duration, ""},
		{"x", []string{"1h30m", "45s"}, Duration, ""},
		{"x", []string{"yes", "No", "Y"}, Boolean, ""},
		{"x", []string{"ja", "nein"}, Boolean, ""},
		{"x", []string{"1.234,56", "12,5", "-3,25"}, Numeric, ", "},
		{"x", []string{"1,200", "3,400,000.5", "17"}, Numeric, ". "},
		{"x", []string{"1,200", "2,500"}, Numeric, ". "},
		{"x", []string{"1,200", "2,500", "1500"}, Numeric, ", "},
		{"x", []string{"12,345 %", "7,120 %"}, Numeric, ", %"},
		{"x", []string{"0,500", "7,120"}, Numeric, ", "},
		{"x", []string{"1 234,5", "12'345.50"}, Categorical, ""},
		{"x", []string{"12'345.50", "1'000"}, Numeric, ". "},
		{"x", []string{"12 %", "7%", "-0,5 %"}, Numeric, ", %"},
		{"x", []string{"€ 1.234,50", "€ 9,99", "12 €"}, Numeric, ", €"},
		{"x", []string{"$1,200.00", "(50.00)", "US$ 3"}, Categorical, ""},
		{"x", []string{"$1,200.00", "(50.00)", "$3"}, Numeric, ". $"},
		{"x", []string{"5 kg", "2,5 kg", "0,75 KG"}, Numeric, ", kg"},
		{"x", []string{"5 kg", "3 m"}, Categorical, ""},
		{"x", []string{"A12", "A13"}, Categorical, ""},
		{"x", []string{"ID-1001", "ID-1002"}, Categorical, ""},
		{"x", []string{"1.2.3", "1.10.0"}, Categorical, ""},
		{"x", []string{"192.168.0.1", "10.0.0.7"}, IP, ""},
		{"x", []string{"192.168.0.1", "2001:db8::1", "NA"}, IP, ""},
		{"x", []string{"192.168.0.1", "host-a"}, Categorical, ""},
		{"x", []string{"+49 30 1234567", "+1 555 0100"}, Phone, ""},
		{"x", []string{"0049 (0)30 1234567", "+43 1 5123456", ""}, Phone, ""},
		{"x", []string{"030 1234567", "0171 2345678"}, Categorical, ""},
		{"telefon", []string{"030 1234567", "0171 2345678"}, Phone, ""},
		{"phone", []string{"0301234567", "01712345678"}, Phone, ""},
		{"x", []string{"0301234567", "01712345678"}, Categorical, ""},
		{"x", []string{"max@firma.de", "Anna.B@gmail.com", "NA"}, Email, ""},
		{"x", []string{"max@firma.de", "max at firma"}, Categorical, ""},
		{"x", []string{"https://shop.example.de/a/b?x=1", "http://www.example.com", "www.test.org/kontakt"}, URL, ""},
		{"x", []string{"https://shop.example.de", "ftp://example.de"}, Categorical, ""},
		{"x", []string{"D-10115", "D-01067", "A-1010"}, PostalCode, ""},
		{"x", []string{"10115", "01067", "80331"}, Categorical, ""},
		{"x", []string{"10115", "80331"}, Numeric, ""},
		{"kundennr", []string{"00042", "00317", "01234"}, Categorical, ""},
		{"x", []string{"0", "10", "250"}, Numeric, ""},
		{"x", []string{"0.5", "0.75", "12"}, Numeric, ""},
		{"x", []string{"-0", "-012"}, Numeric, ""},
		{"plz", []string{"01067", "01069"}, PostalCode, ""},
		{"plz", []string{"01067", "1010"}, Categorical, ""},
		{"plz", []string{"10115", "01067", "80331"}, PostalCode, ""},
		{"zip_code", []string{"10115", "1067"}, Numeric, ""},
		{"zip", []string{"SW1A 1AA", "EC1A 1BB", "NA"}, PostalCode, ""},
		{"x", []string{"SW1A 1AA", "EC1A 1BB"}, Categorical, ""},
		{"x", []string{"52.52° N, 13.405° E", "48.137° N, 11.575° E"}, Coordinates, ""},
		{"x", []string{"N 52.52 E 13.405", "S 33.87 E 151.21"}, Coordinates, ""},
		{"location", []string{"52.52, 13.405", "48.137, 11.575"}, Coordinates, ""},
		{"location", []string{"[52.52, 13.405]", "(48.137, 11.575)"}, Coordinates, ""},
		{"location", []string{"52,52; 13,405", "48,137; 11,575"}, Coordinates, ""},
		{"x", []string{"[52.52, 13.405]", "[48.137, 11.575]"}, Vector, ""},
		{"location", []string{"[152.52, 13.405]", "[48.137, 11.575]"}, Vector, ""},
		{"created_at", []string{"1773480000", "1773566400"}, Date, "unix"},
		{"ts", []string{"1773480000123", "1773566400000"}, Date, "unixms"},
		{"updatedAt", []string{"1773480000.5", "1773566400"}, Date, "unix"},
		{"x", []string{"1773480000", "1773566400"}, Numeric, ""},
		{"created_at", []string{"1773480000", "12"}, Numeric, ""},
		{"x", []string{"500 g", "1,2 kg", "0,8 t"}, Numeric, ", g mass"},
		{"x", []string{"250 ml", "1,5 l"}, Numeric, ", l volume"},
		{"x", []string{"500 g", "1,2 kg", "3"}, Categorical, ""},
		{"x", []string{"512 MB", "2 GB", "1.5 TB"}, Numeric, ". b data"},
		{"x", []string{"5k", "10k"}, Categorical, ""},
		{"x", []string{"hello world", "12 abc"}, Categorical, ""},
		{"x", []string{"", "NA"}, Categorical, ""},
	} {
		got := column(c.name, c.values...)
		format := got.Layout
		if got.Kind == Numeric && got.Decimal != "" {
			format = got.Decimal + " " + got.Unit
		}
		if got.Family != "" {
			format += " " + got.Family
		}
		if got.Kind != c.kind || format != c.format {
			t.Errorf("%v: %v %q, want %v %q", c.values, got.Kind, format, c.kind, c.format)
		}
		if got.Kind == Categorical || got.Kind == Vector || got.Kind == Coordinates || splitKind(got.Kind) {
			continue
		}
		for _, v := range c.values {
			if IsMissing(v) {
				continue
			}
			if _, err := got.Parse(v); err != nil {
				t.Errorf("%v: parse %q: %v", c.values, v, err)
			}
		}
	}
}

func TestParseValues(t *testing.T) {
	near := func(a, b float64) bool { return math.Abs(a-b) < 1e-9 }
	for _, c := range []struct {
		col   Column
		value string
		want  float64
	}{
		{Column{Kind: Numeric, Decimal: ",", Unit: "€"}, "€ 1.234,50", 1234.5},
		{Column{Kind: Numeric, Decimal: ",", Unit: "€"}, "-1.234", -1234},
		{Column{Kind: Numeric, Decimal: ".", Unit: "$"}, "($1,200.25)", -1200.25},
		{Column{Kind: Numeric, Decimal: ",", Unit: "%"}, "−12,5 %", -12.5},
		{Column{Kind: Numeric, Decimal: "."}, ".5", 0.5},
		{Column{Kind: Numeric, Decimal: ".", Unit: "kg"}, "1 000.5kg", 1000.5},
		{Column{Kind: Duration}, "1:30:00", 5400},
		{Column{Kind: Duration}, "PT1H30M", 5400},
		{Column{Kind: Duration}, "P1W", 604800},
		{Column{Kind: Duration}, "1h30m", 5400},
		{Column{Kind: Duration}, "1,5 Stunden", 5400},
		{Column{Kind: Duration}, "2 d 1 h", 176400},
		{Column{Kind: Boolean}, "Ja", 1},
		{Column{Kind: Boolean}, "off", 0},
		{Column{Kind: Date, Layout: "15:04"}, "01:30", 5400},
		{Column{Kind: Date, Layout: "2006-1-2"}, "1970-01-02", 86400},
	} {
		got, err := c.col.Parse(c.value)
		if err != nil || !near(got, c.want) {
			t.Errorf("%+v %q: %v %v, want %v", c.col, c.value, got, err, c.want)
		}
	}
	for _, c := range []struct {
		col   Column
		value string
	}{
		{Column{Kind: Numeric, Decimal: ","}, "1,2,3"},
		{Column{Kind: Numeric, Decimal: ","}, "12.34"},
		{Column{Kind: Numeric, Decimal: "."}, "1,23"},
		{Column{Kind: Numeric, Decimal: "."}, "1.5.2"},
		{Column{Kind: Numeric, Decimal: "."}, "1."},
		{Column{Kind: Numeric, Decimal: "."}, "-"},
		{Column{Kind: Numeric, Decimal: "."}, "0,500"},
		{Column{Kind: Numeric, Decimal: ".", Unit: "kg"}, "5 g"},
		{Column{Kind: Numeric, Decimal: ".", Unit: "kg"}, "$5 kg"},
		{Column{Kind: Duration}, "PT"},
		{Column{Kind: Duration}, "P1X"},
		{Column{Kind: Duration}, "1:60"},
		{Column{Kind: Duration}, "1:5"},
		{Column{Kind: Duration}, "3 parsecs"},
		{Column{Kind: Duration}, "3 days 4"},
		{Column{Kind: Boolean}, "maybe"},
		{Column{Kind: Date, Layout: "2006-1-2"}, "14.03.2026"},
		{Column{Kind: Categorical}, "x"},
	} {
		if _, err := c.col.Parse(c.value); !errors.Is(err, ErrInvalid) {
			t.Errorf("%+v %q: %v", c.col, c.value, err)
		}
	}
}

func TestDateFeatures(t *testing.T) {
	c := Column{Name: "d", Kind: Date, Layout: "2006-01-02 15:04"}
	origin, _ := c.Parse("2026-03-01 00:00")
	c.Origin = origin
	v, tm, _, err := c.value("2026-03-14 18:00") // a Saturday
	if err != nil {
		t.Fatal(err)
	}
	f := c.appendFeatures(nil, v, tm)
	if len(f) != c.width() || c.width() != dateFeatures+timeFeatures {
		t.Fatalf("%d features, width %d", len(f), c.width())
	}
	want := []float64{13.75, 3, 14, 5, 1}
	for i, w := range want {
		if math.Abs(f[i]-w) > 1e-9 {
			t.Fatalf("feature %d: %v, want %v (%v)", i, f[i], w, f)
		}
	}
	if math.Abs(f[9]-18) > 1e-9 || math.Abs(f[10]+1) > 1e-9 {
		t.Fatalf("hour %v sin %v", f[9], f[10])
	}
	// the same features from the value alone, as for a fill value
	g := c.appendFeatures(nil, v, time.Time{})
	if fmt.Sprint(g) != fmt.Sprint(f) {
		t.Fatalf("from value %v, from time %v", g, f)
	}
	only := Column{Kind: Date, Layout: "15:04"}
	v, _ = only.Parse("06:00")
	if g := only.appendFeatures(nil, v, time.Time{}); len(g) != timeFeatures || g[0] != 6 || math.Abs(g[1]-1) > 1e-9 {
		t.Fatalf("time of day %v", g)
	}
}

// orders returns orders with a date, a duration, a price with decimal
// comma, a discount in percent, a yes/no flag and a weight with unit. An
// order is late on weekends, at night, when it is heavy or not express.
func orders(n int, seed uint64) []Record {
	rng := rand.New(rand.NewPCG(seed, seed))
	start := time.Date(2026, 1, 5, 0, 0, 0, 0, time.UTC)
	out := make([]Record, n)
	for i := range out {
		at := start.Add(time.Duration(rng.IntN(90*24*60)) * time.Minute)
		weight := 0.5 + rng.Float64()*20
		express := rng.IntN(2) == 0
		late := at.Weekday() == time.Saturday || at.Weekday() == time.Sunday || at.Hour() < 6 || weight > 15 && !express
		flag := map[bool]string{true: "ja", false: "nein"}
		out[i] = Record{
			"ordered":  at.Format("02.01.2006 15:04"),
			"packing":  fmt.Sprintf("%d min", 5+rng.IntN(55)),
			"price":    strings.Replace(fmt.Sprintf("%.2f €", 5+rng.Float64()*200), ".", ",", 1),
			"discount": fmt.Sprintf("%d %%", rng.IntN(30)),
			"express":  flag[express],
			"weight":   strings.Replace(fmt.Sprintf("%.1f kg", weight), ".", ",", 1),
			"late":     map[bool]string{true: "late", false: "on time"}[late],
		}
		if i%17 == 0 {
			out[i]["weight"] = "n/a"
		}
	}
	return out
}

func TestTrainFormats(t *testing.T) {
	records := orders(3000, 1)
	m, _, err := Train(context.Background(), records[:2400], Config{Target: "late", Learner: Trees, Impute: true, Rand: rand.New(rand.NewPCG(1, 2))})
	if err != nil {
		t.Fatal(err)
	}
	kinds := map[string]string{}
	for _, c := range m.Columns {
		kinds[c.Name] = c.Kind.String() + " " + c.Layout + c.Decimal + c.Unit
	}
	want := map[string]string{"discount": "numeric ,%", "express": "boolean ", "ordered": "date 2.1.2006 15:04", "packing": "duration ", "price": "numeric ,€", "weight": "numeric ,kg"}
	if fmt.Sprint(kinds) != fmt.Sprint(want) {
		t.Fatalf("kinds %v\nwant  %v", kinds, want)
	}
	if m.inputs() != 1+1+dateFeatures+timeFeatures+1+1+2 { // weight has an indicator
		t.Fatalf("%d inputs", m.inputs())
	}
	e, err := m.Evaluate(records[2400:], 0)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("accuracy %.3f", e.CorrectRatio())
	if e.CorrectRatio() < 0.95 {
		t.Fatalf("accuracy %.3f", e.CorrectRatio())
	}
	// as text, the date and the weight say much less
	text, _, err := Train(context.Background(), records[:2400], Config{Target: "late", Learner: Trees, Rand: rand.New(rand.NewPCG(1, 2)),
		Kinds: map[string]Kind{"ordered": Categorical, "weight": Categorical, "express": Categorical}})
	if err != nil {
		t.Fatal(err)
	}
	if et, _ := text.Evaluate(records[2400:], 0); et.CorrectRatio() > e.CorrectRatio()-0.1 {
		t.Fatalf("as text %.3f, with formats %.3f", et.CorrectRatio(), e.CorrectRatio())
	}

	// the saved model reads the same formats
	b, _ := json.Marshal(m)
	var back Model
	if err := json.Unmarshal(b, &back); err != nil || back.Validate() != nil {
		t.Fatalf("round trip: %v %v", err, back.Validate())
	}
	r := Record{"ordered": "14.03.2026 03:10", "packing": "PT20M", "price": "19,99 €", "discount": "", "express": "nein", "weight": "18 kg"}
	p1, err1 := m.Predict(r)
	p2, err2 := back.Predict(r)
	if err1 != nil || err2 != nil || p1.Label != "late" || p2.Label != p1.Label {
		t.Fatalf("predict: %v %v %v %v", p1, err1, p2, err2)
	}
	if _, err := m.Predict(Record{"ordered": "2026-03-14", "packing": "5 min", "price": "1 €", "discount": "1 %", "express": "ja", "weight": "1 kg"}); !errors.Is(err, ErrInvalid) {
		t.Fatalf("date in another format: %v", err)
	}

	// kinds set in the config keep their format
	m, _, err = Train(context.Background(), records[:300], Config{Target: "late", Learner: Linear, Impute: true,
		Kinds: map[string]Kind{"price": Numeric, "ordered": Date, "express": Boolean, "packing": Duration}})
	if err != nil || m.Columns[4].Unit != "€" || m.Columns[2].Layout == "" {
		t.Fatalf("kinds: %+v %v", m.Columns, err)
	}
	if _, _, err := Train(context.Background(), records[:300], Config{Target: "late", Kinds: map[string]Kind{"price": Date}}); err == nil {
		t.Fatal("price as date accepted")
	}
	if _, _, err := Train(context.Background(), records[:300], Config{Target: "late", Kinds: map[string]Kind{"price": Kind(9)}}); err == nil {
		t.Fatal("invalid kind accepted")
	}
	if _, _, err := Train(context.Background(), []Record{{"a": "x", "y": "p"}, {"a": "z", "y": "q"}}, Config{Target: "y", Learner: Linear, Kinds: map[string]Kind{"a": Numeric}}); !errors.Is(err, ErrInvalid) {
		t.Fatalf("text as plain numbers: %v", err)
	}
}

func TestValidateFormats(t *testing.T) {
	m, _, err := Train(context.Background(), orders(300, 3), Config{Target: "late", Learner: Linear, Impute: true})
	if err != nil {
		t.Fatal(err)
	}
	for i, change := range []func(c []Column){
		func(c []Column) { c[2].Layout = "" },        // ordered
		func(c []Column) { c[0].Layout = "15:04" },   // discount
		func(c []Column) { c[0].Decimal = ";" },      // discount
		func(c []Column) { c[1].Unit = "kg" },        // express
		func(c []Column) { c[1].Kind = Kind(7) },     // express
		func(c []Column) { c[1].Kind = Categorical }, // a fill on text
	} {
		bad := *m
		bad.Columns = append([]Column(nil), m.Columns...)
		change(bad.Columns)
		if err := bad.Validate(); err == nil {
			t.Errorf("change %d accepted: %+v", i, bad.Columns)
		}
	}
	for _, k := range []Kind{Date, Duration, Boolean} {
		var back Kind
		b, _ := k.MarshalText()
		if back.UnmarshalText(b) != nil || back != k {
			t.Fatalf("kind %v", k)
		}
	}
}

// TestFormatGaps checks that without imputation a column with gaps keeps
// being text, as before formats were recognized, so training still works.
func TestFormatGaps(t *testing.T) {
	var records []Record
	for i := range 30 {
		records = append(records, Record{"d": fmt.Sprintf("2026-03-%02d", 1+i%28), "b": []string{"ja", "nein"}[i%2], "n": fmt.Sprint(i), "y": []string{"a", "b"}[i%2]})
	}
	records[4]["d"], records[5]["b"] = "", " "
	for _, impute := range []bool{false, true} {
		want := map[string]Kind{"d": Categorical, "b": Categorical, "n": Numeric}
		if impute {
			want["d"], want["b"] = Date, Boolean
		}
		for name, kind := range want {
			if c := detectColumn(records, name, impute); c.Kind != kind {
				t.Errorf("impute %v: %s is %v, want %v", impute, name, c.Kind, kind)
			}
		}
		if _, _, err := Train(context.Background(), records, Config{Target: "y", Learner: Linear, Impute: impute}); err != nil {
			t.Errorf("impute %v: %v", impute, err)
		}
	}
}

func TestColumnFormat(t *testing.T) {
	for _, c := range []struct {
		col  Column
		want string
	}{
		{Column{Kind: Date, Layout: "02.01.2006 15:04"}, "DD.MM.YYYY hh:mm"},
		{Column{Kind: Date, Layout: "2006-01-02T15:04:05Z07:00"}, "YYYY-MM-DDThh:mm:ssZ"},
		{Column{Kind: Date, Layout: "Mon, 02 Jan 2006 15:04:05 -0700"}, "Ddd, DD Mmm YYYY hh:mm:ss ±hhmm"},
		{Column{Kind: Date, Layout: "January 2, 2006"}, "Month D, YYYY"},
		{Column{Kind: Date, Layout: "3:04 PM"}, "h:mm AM/PM"},
		{Column{Kind: Numeric, Decimal: ",", Unit: "€"}, "decimal comma, unit €"},
		{Column{Kind: Numeric, Decimal: "."}, "decimal point"},
		{Column{Kind: Numeric, Unit: "kg"}, "unit kg"},
		{Column{Kind: Numeric}, ""},
		{Column{Kind: Duration}, ""},
	} {
		if got := c.col.Format(); got != c.want {
			t.Errorf("%+v: %q, want %q", c.col, got, c.want)
		}
	}
}

func TestDetectOrdinalVector(t *testing.T) {
	for _, c := range []struct {
		values []string
		kind   Kind
		format string
	}{
		{[]string{"low", "High", "medium"}, Ordinal, "very low < low < medium < high < very high"},
		{[]string{"Low", "critical"}, Ordinal, "low < medium < high < critical"},
		{[]string{"S", "M", "XL"}, Ordinal, "xxs < xs < s < m < l < xl < xxl < xxxl"},
		{[]string{"nie", "oft", "manchmal"}, Ordinal, "nie < selten < manchmal < oft < immer"},
		{[]string{"strongly agree", "Disagree", "neutral"}, Ordinal, "strongly disagree < disagree < neutral < agree < strongly agree"},
		{[]string{"sehr gut", "befriedigend"}, Ordinal, "ungenügend < mangelhaft < ausreichend < befriedigend < gut < sehr gut"},
		{[]string{"[0.1, -2, 3e-1]", "[1, 2, 3]"}, Vector, "3 numbers"},
		{[]string{"[0.1 -2 3]", "[1 2 3]"}, Vector, "3 numbers"},
		{[]string{"0.1;0.2", "1;2"}, Vector, "2 numbers"},
		{[]string{"52.52,13.40", "48.13,11.57"}, Vector, "2 numbers"},
		{[]string{"(1|2|3|4)", "(5|6|7|8)"}, Vector, "4 numbers"},
		// traps: no order, mixed orders, a single level, uneven lists,
		// phone numbers, versions, decimal commas, words
		{[]string{"red", "low"}, Categorical, ""},
		{[]string{"low", "small"}, Categorical, ""},
		{[]string{"high"}, Categorical, ""},
		{[]string{"m", "f"}, Categorical, ""},
		{[]string{"[1, 2]", "[1, 2, 3]"}, Categorical, ""},
		{[]string{"030 1234567", "089 765432"}, Categorical, ""},
		{[]string{"1.2.3", "2.0.1"}, Categorical, ""},
		{[]string{"[a, b]", "[1, 2]"}, Categorical, ""},
		{[]string{"[1]", "[2]"}, Categorical, ""},
		{[]string{"1,5", "2,25"}, Numeric, ""},
	} {
		recs := make([]Record, len(c.values))
		for i, v := range c.values {
			recs[i] = Record{"x": v}
		}
		got := detectColumn(recs, "x", false)
		if got.Kind != c.kind || got.Format() != c.format && c.kind != Numeric {
			t.Errorf("%q: %v %q, want %v %q", c.values, got.Kind, got.Format(), c.kind, c.format)
		}
	}
}

func TestOrdinalVectorValues(t *testing.T) {
	o := Column{Name: "o", Kind: Ordinal, Levels: []string{"low", "medium", "high"}}
	for s, want := range map[string]float64{"low": 0, " High ": 2, "MEDIUM": 1} {
		if v, err := o.Parse(s); err != nil || v != want {
			t.Errorf("%q: %v %v", s, v, err)
		}
	}
	if _, err := o.Parse("huge"); !errors.Is(err, ErrInvalid) || !strings.Contains(err.Error(), "one of low, medium, high") {
		t.Errorf("unknown level: %v", err)
	}
	v := Column{Name: "v", Kind: Vector, Size: 2}
	if f, err := v.features(nil, "[1, 2]"); err != nil || fmt.Sprint(f) != "[1 2]" {
		t.Errorf("vector: %v %v", f, err)
	}
	for _, s := range []string{"[1, 2, 3]", "[1, x]", "1"} {
		if _, err := v.features(nil, s); !errors.Is(err, ErrInvalid) {
			t.Errorf("%q: %v", s, err)
		}
	}
	if _, err := v.features(nil, ""); !errors.Is(err, ErrMissing) {
		t.Errorf("missing vector: %v", err)
	}
	if _, err := v.Parse("[1, 2]"); !errors.Is(err, ErrInvalid) {
		t.Errorf("Parse of a vector: %v", err)
	}
	v.Fills, v.Indicator = []float64{7, 8}, true
	if f, err := v.features(nil, "NA"); err != nil || fmt.Sprint(f) != "[7 8 1]" || v.Width() != 3 {
		t.Errorf("filled vector: %v %v", f, err)
	}
}

// TestTrainOrdinalVector trains on an ordinal, a vector with gaps and a
// custom order, and checks the stored columns and the errors.
func TestTrainOrdinalVector(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 3))
	levels := []string{"low", "medium", "high"}
	tiers := []string{"bronze", "silver", "gold"}
	var records []Record
	for i := range 300 {
		l, tier := rng.IntN(3), rng.IntN(3)
		a, b := rng.Float64(), rng.Float64()
		y := "no"
		if l+tier+int(2*a) >= 3 {
			y = "yes"
		}
		r := Record{"level": levels[l], "tier": tier2(tiers, tier), "emb": fmt.Sprintf("[%.3f, %.3f]", a, b), "y": y}
		if i%25 == 0 {
			r["emb"] = "NA"
		}
		records = append(records, r)
	}
	cfg := Config{Target: "y", Learner: Linear, Impute: true, Levels: map[string][]string{"tier": tiers}}
	m, _, err := Train(context.Background(), records, cfg)
	if err != nil {
		t.Fatal(err)
	}
	got := map[string]string{}
	for _, c := range m.Columns {
		got[c.Name] = c.Kind.String() + " " + c.Format()
	}
	want := map[string]string{"emb": "vector 2 numbers", "level": "ordinal very low < low < medium < high < very high", "tier": "ordinal bronze < silver < gold"}
	if fmt.Sprint(got) != fmt.Sprint(want) {
		t.Fatalf("columns %v", got)
	}
	if emb := m.Columns[0]; len(emb.Fills) != 2 || !emb.Indicator {
		t.Fatalf("vector fills %+v", emb)
	}
	e, err := m.Evaluate(records, 0)
	if err != nil || e.CorrectRatio() < 0.9 {
		t.Fatalf("accuracy %v, %v", e.CorrectRatio(), err)
	}
	// errors: unknown level, levels on a missing column, levels and another
	// kind, bad levels, no known order, uneven vectors
	bad := slices.Clone(records)
	bad[1] = Record{"level": "low", "tier": "platinum", "emb": "[1, 2]", "y": "no"}
	for name, c := range map[string]struct {
		recs []Record
		cfg  Config
	}{
		"unknown level":   {bad, cfg},
		"missing column":  {records, Config{Target: "y", Levels: map[string][]string{"nope": tiers}}},
		"kind and levels": {records, Config{Target: "y", Impute: true, Levels: cfg.Levels, Kinds: map[string]Kind{"tier": Categorical}}},
		"one level":       {records, Config{Target: "y", Impute: true, Levels: map[string][]string{"tier": {"gold"}}}},
		"repeated level":  {records, Config{Target: "y", Impute: true, Levels: map[string][]string{"tier": {"gold", "Gold"}}}},
		"no known order":  {records, Config{Target: "y", Impute: true, Kinds: map[string]Kind{"tier": Ordinal}}},
		"not a vector":    {records, Config{Target: "y", Impute: true, Levels: cfg.Levels, Kinds: map[string]Kind{"level": Vector}}},
		"invalid kind":    {records, Config{Target: "y", Impute: true, Levels: cfg.Levels, Kinds: map[string]Kind{"level": Kind(9)}}},
	} {
		if _, _, err := Train(context.Background(), c.recs, c.cfg); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	// forced kinds find their format
	m2, _, err := Train(context.Background(), records, Config{Target: "y", Learner: Linear, Impute: true, Levels: cfg.Levels,
		Kinds: map[string]Kind{"level": Ordinal, "emb": Vector}})
	if err != nil || m2.Columns[0].Size != 2 || len(m2.Columns[1].Levels) != 5 {
		t.Fatalf("forced kinds: %v", err)
	}
	if _, err := fitFormat([]Record{{"x": ""}}, "x", Vector, false); err == nil {
		t.Error("vector without values")
	}
}

func tier2(tiers []string, i int) string { return strings.ToUpper(tiers[i][:1]) + tiers[i][1:] }

func TestValidateOrdinalVector(t *testing.T) {
	base := func() *Model {
		m, _, err := Train(context.Background(), []Record{
			{"o": "low", "v": "[1, 2]", "y": "a"}, {"o": "high", "v": "[2, 1]", "y": "b"},
			{"o": "medium", "v": "[1, 1]", "y": "a"}, {"o": "low", "v": "[2, 2]", "y": "b"},
		}, Config{Target: "y", Learner: Linear, ValidationRatio: -1})
		if err != nil {
			t.Fatal(err)
		}
		return m
	}
	if err := base().Validate(); err != nil {
		t.Fatal(err)
	}
	for name, change := range map[string]func(*Model){
		"one level":      func(m *Model) { m.Columns[0].Levels = []string{"low"} },
		"repeated level": func(m *Model) { m.Columns[0].Levels[0] = "high" },
		"levels on vec":  func(m *Model) { m.Columns[1].Levels = []string{"a", "b"} },
		"no size":        func(m *Model) { m.Columns[1].Size = 0 },
		"size on ord":    func(m *Model) { m.Columns[0].Size = 2 },
		"fills length":   func(m *Model) { m.Columns[1].Fills = []float64{1} },
		"fill on vec":    func(m *Model) { f := 1.0; m.Columns[1].Fill = &f },
		"nan fills":      func(m *Model) { m.Columns[1].Fills = []float64{math.NaN(), 1} },
	} {
		m := base()
		change(m)
		if err := m.Validate(); err == nil {
			t.Errorf("%s: valid", name)
		}
	}
}

func TestHasDate(t *testing.T) {
	for _, c := range []struct {
		col  Column
		want bool
	}{
		{Column{Kind: Date, Layout: "2006-01-02"}, true},
		{Column{Kind: Date, Layout: "02.01.2006 15:04"}, true},
		{Column{Kind: Date, Layout: "15:04"}, false},
		{Column{Kind: Numeric}, false},
	} {
		if got := c.col.HasDate(); got != c.want {
			t.Errorf("%v %q: %v", c.col.Kind, c.col.Layout, got)
		}
	}
}
