package auto

import (
	"context"
	"fmt"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/model"
)

// formatRecords returns customers whose class is set by parts of formatted
// values: a free mail address, the postal region 8 and the southern
// hemisphere each make "risk" likely. The other format columns are noise.
func formatRecords(n int, rng *rand.Rand) []model.Record {
	business := []string{"firma.de", "example.com", "shop.de", "werk.de"}
	free := []string{"gmail.com", "web.de", "gmx.de"}
	records := make([]model.Record, n)
	for i := range records {
		score := 0
		domain := business[rng.IntN(len(business))]
		if rng.IntN(2) == 0 {
			domain, score = free[rng.IntN(len(free))], score+1
		}
		region := 1 + rng.IntN(7)
		if rng.IntN(3) == 0 {
			region, score = 8, score+1
		}
		lat := 30 + 20*rng.Float64()
		if rng.IntN(3) == 0 {
			lat, score = -lat, score+1
		}
		class := "ok"
		if score >= 2 || score == 1 && rng.Float64() < 0.15 {
			class = "risk"
		}
		records[i] = model.Record{
			"email":      fmt.Sprintf("kunde%d@%s", i, domain),
			"plz":        fmt.Sprintf("%d%04d", region, rng.IntN(1e4)),
			"location":   fmt.Sprintf("%.4f, %.4f", lat, 20*rng.Float64()),
			"created_at": fmt.Sprint(1773480000 + rng.IntN(3e7)),
			"weight":     []string{fmt.Sprintf("%d g", 100+rng.IntN(900)), fmt.Sprintf("%.1f kg", 1+2*rng.Float64())}[rng.IntN(2)],
			"homepage":   fmt.Sprintf("https://www.%s/%s", domain, []string{"", "shop", "about"}[rng.IntN(3)]),
			"ip":         fmt.Sprintf("10.%d.%d.%d", rng.IntN(4), rng.IntN(256), rng.IntN(256)),
			"phone":      fmt.Sprintf("+49 %d %07d", 30+rng.IntN(60), rng.IntN(1e7)),
			"class":      class,
		}
	}
	return records
}

func TestFitFormats(t *testing.T) {
	records := formatRecords(600, rand.New(rand.NewPCG(5, 6)))
	records[3]["email"], records[4]["location"], records[5]["plz"] = "NA", "NA", ""
	m, rep, err := Fit(context.Background(), records, Config{Target: "class", Learners: quick, Folds: 3, Goal: Accuracy})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("\n%s", rep)
	p := rep.Profile
	if p.Emails != 1 || p.URLs != 1 || p.IPs != 1 || p.Phones != 1 || p.PostalCodes != 1 || p.Coordinates != 1 || p.Dates != 1 || p.Numeric != 1 || p.Categorical != 0 {
		t.Fatalf("profile %+v", p)
	}
	if len(p.Ignored) != 0 {
		t.Fatalf("ignored %v", p.Ignored)
	}
	// missing e-mail and postal codes are encoded as empty, a missing place
	// is filled
	if p.Missing != 3 || p.MissingNumbers != 1 {
		t.Errorf("missing %d, of numbers %d", p.Missing, p.MissingNumbers)
	}
	for _, c := range p.Columns {
		if c.Name == "weight" && c.Format != ". , mass in g" && !strings.Contains(c.Format, "mass in g") {
			t.Errorf("weight format %q", c.Format)
		}
	}
	if !strings.Contains(rep.String(), "1 e-mail") || !strings.Contains(rep.String(), "1 postal-code") {
		t.Errorf("report kinds:\n%s", rep)
	}
	// every format that has another reading was compared with it
	want := map[string][]string{
		"email":      {"email", "string-hashing"},
		"plz":        {"postal-code", "numeric", "string-hashing"},
		"location":   {"coordinates", "vector"},
		"created_at": {"date", "numeric"},
		"phone":      {"phone", "string-hashing"},
	}
	for _, ce := range rep.Encodings {
		names := make([]string, len(ce.Trials))
		for i, tr := range ce.Trials {
			names[i] = tr.Encoding
			if tr.Status != "" && tr.Status != "chosen" {
				t.Errorf("%s %s: %s", ce.Column, tr.Encoding, tr.Status)
			}
		}
		if w, ok := want[ce.Column]; ok && !slices.Equal(names, w) {
			t.Errorf("%s: trials %v, want %v", ce.Column, names, w)
		}
		delete(want, ce.Column)
	}
	if len(want) > 0 {
		t.Errorf("not compared: %v", want)
	}
	// the e-mail parts set the class, the whole address does not; every
	// choice keeps the rule of FR-07: the fewest features within one
	// standard deviation of the best
	kinds := map[string]model.Kind{}
	for _, c := range m.Columns {
		kinds[c.Name] = c.Kind
	}
	if kinds["email"] != model.Email {
		t.Errorf("chosen kinds %v", kinds)
	}
	for _, ce := range rep.Encodings {
		best := ce.Trials[0]
		for _, tr := range ce.Trials {
			if tr.Mean > best.Mean {
				best = tr
			}
		}
		c := ce.Trials[ce.Chosen]
		if best.Mean-c.Mean > best.Std+1e-12 || c.Dimensions > best.Dimensions {
			t.Errorf("%s: chose %+v over %+v", ce.Column, c, best)
		}
	}
	// no part takes more features than the dictionary allows
	for _, c := range m.Columns {
		if n := m.Features(c.Name); n > 3*50+2 {
			t.Errorf("%s: %d features", c.Name, n)
		}
	}
	w, _ := rep.Chosen()
	if w.Mean < 0.9 {
		t.Errorf("winner %s scores %.3f", w.Name, w.Mean)
	}
}

// TestLeadingZeros checks that whole numbers with a leading zero are codes:
// a zero-padded customer number is left out as an ID, and postal codes
// without a postal name keep their zero as text.
func TestLeadingZeros(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	var records []model.Record
	for i := range 400 {
		x := rng.Float64()
		codes := []string{"01067", "04109", "10115", "80331"}
		records = append(records, model.Record{
			"kundennr": fmt.Sprintf("%06d", rng.IntN(900000)+i),
			"ort":      codes[rng.IntN(len(codes))],
			"x":        fmt.Sprint(x),
			"y":        fmt.Sprint(x > 0.5),
		})
	}
	_, rep, err := Fit(context.Background(), records, Config{Target: "y", Trials: -1, Learners: []model.Learner{model.Linear}})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.ContainsFunc(rep.Profile.Ignored, func(c IgnoredColumn) bool { return c.Name == "kundennr" }) {
		t.Errorf("kundennr not ignored: %+v", rep.Profile.Ignored)
	}
	for _, c := range rep.Profile.Columns {
		if c.Name == "ort" && c.Kind != model.Categorical {
			t.Errorf("ort read as %v", c.Kind)
		}
	}
	if !strings.Contains(rep.String(), "kundennr") {
		t.Error("the report does not name kundennr")
	}
}
