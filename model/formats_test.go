package model

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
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
		{"x", []string{"192.168.0.1", "10.0.0.7"}, Categorical, ""},
		{"x", []string{"+49 30 1234567", "+1 555 0100"}, Categorical, ""},
		{"x", []string{"5k", "10k"}, Categorical, ""},
		{"x", []string{"hello world", "12 abc"}, Categorical, ""},
		{"x", []string{"", "NA"}, Categorical, ""},
	} {
		got := column(c.name, c.values...)
		format := got.Layout
		if got.Kind == Numeric && got.Decimal != "" {
			format = got.Decimal + " " + got.Unit
		}
		if got.Kind != c.kind || format != c.format {
			t.Errorf("%v: %v %q, want %v %q", c.values, got.Kind, format, c.kind, c.format)
		}
		if got.Kind == Categorical {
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
