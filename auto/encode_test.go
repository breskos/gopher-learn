package auto

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/breskos/gopher-learn/encoders"
	"github.com/breskos/gopher-learn/evaluation"
	"github.com/breskos/gopher-learn/model"
)

func names(opts []option) []string {
	var out []string
	for _, o := range opts {
		out = append(out, o.name)
	}
	return out
}

func TestOptions(t *testing.T) {
	for _, c := range []struct {
		col  ColumnProfile
		want string
	}{
		{ColumnProfile{Kind: model.Numeric, Distinct: 1000}, ""},
		{ColumnProfile{Kind: model.Numeric, Integers: true, Distinct: 2}, ""},
		{ColumnProfile{Kind: model.Numeric, Integers: true, Distinct: 7}, "numeric categories"},
		{ColumnProfile{Kind: model.Numeric, Integers: true, Distinct: 31}, ""},
		{ColumnProfile{Kind: model.Categorical, Distinct: 5, MaxTokens: 1, Tokens: 5}, "string-dictionary string-ngrams"},
		{ColumnProfile{Kind: model.Categorical, Distinct: 5000, MaxTokens: 1, Tokens: 5000}, "string-hashing string-ngrams"},
		{ColumnProfile{Kind: model.Categorical, Distinct: 50, MaxTokens: 3, Tokens: 60}, "string-dictionary string-split-dictionary string-tfidf string-hashing string-ngrams"},
		{ColumnProfile{Kind: model.Categorical, Distinct: 9000, MaxTokens: 40, Tokens: 30000}, "string-tfidf string-hashing string-ngrams"},
	} {
		if got := strings.Join(names(options(c.col)), " "); got != c.want {
			t.Errorf("%+v: %q, want %q", c.col, got, c.want)
		}
	}
}

// reviews returns texts of 6–15 random words, mostly filler and one or two
// that tell the class, plus a number that shifts it: words separate the
// classes, character n-grams of random words barely do.
func reviews(n int, seed uint64) []model.Record {
	rng := rand.New(rand.NewPCG(seed, 9))
	words := func(k int) []string {
		out := make([]string, k)
		for i := range out {
			b := make([]byte, 5+rng.IntN(4))
			for j := range b {
				b[j] = byte('a' + rng.IntN(26))
			}
			out[i] = string(b)
		}
		return out
	}
	pos, neg, filler := words(20), words(20), words(300)
	out := make([]model.Record, n)
	for i := range out {
		var toks []string
		for range 6 + rng.IntN(10) {
			toks = append(toks, filler[rng.IntN(len(filler))])
		}
		s := 0.0
		for range 1 + rng.IntN(2) {
			if rng.IntN(2) == 0 {
				toks, s = append(toks, pos[rng.IntN(len(pos))]), s+1
			} else {
				toks, s = append(toks, neg[rng.IntN(len(neg))]), s-1
			}
		}
		rng.Shuffle(len(toks), func(a, b int) { toks[a], toks[b] = toks[b], toks[a] })
		price := rng.Float64()
		label := "bad"
		if s+price-0.5+0.3*rng.NormFloat64() > 0 {
			label = "good"
		}
		out[i] = model.Record{"text": strings.Join(toks, " "), "price": fmt.Sprint(price), "label": label}
	}
	return out
}

func TestEncode(t *testing.T) {
	ctx := context.Background()
	records := reviews(900, 1)
	var seen []string
	cfg := Config{Target: "label", Folds: 3, Learners: quick, OnEncoding: func(col string, tr EncodingTrial) { seen = append(seen, col+" "+tr.String()) }}
	m, rep, err := Fit(ctx, records, cfg)
	if err != nil {
		t.Fatal(err)
	}
	t.Log(rep)
	if len(rep.Encodings) != 1 || rep.Encodings[0].Column != "text" || len(seen) != len(rep.Encodings[0].Trials) {
		t.Fatalf("encodings %+v, seen %v", rep.Encodings, seen)
	}
	ce := rep.Encodings[0]
	chosen := ce.Trials[ce.Chosen]
	if chosen.Status != "chosen" || (chosen.Encoding != "string-tfidf" && chosen.Encoding != "string-split-dictionary") {
		t.Fatalf("chose %+v", chosen)
	}
	var ngrams EncodingTrial
	for _, tr := range ce.Trials {
		if tr.Encoding == "string-ngrams" {
			ngrams = tr
		}
	}
	if !(chosen.Mean > ngrams.Mean+0.05) {
		t.Fatalf("words %.3f should separate much better than n-grams %.3f", chosen.Mean, ngrams.Mean)
	}
	if got := m.Encoder.Dimensions["text"].Type.String(); got != chosen.Encoding {
		t.Fatalf("final model uses %s, chose %s", got, chosen.Encoding)
	}
	s := rep.String()
	if !strings.Contains(s, "encode: compared with linear and trees-s") || !strings.Contains(s, "string-hashing") {
		t.Fatal(s)
	}

	// a fixed encoder is not searched; Automatic uses the heuristic
	for _, typ := range []encoders.Type{encoders.StringHashing, encoders.Automatic} {
		fixed := cfg
		fixed.OnEncoding = nil
		fixed.Encodings = map[string]encoders.Type{"text": typ}
		m, rep, err := Fit(ctx, records, fixed)
		if err != nil || len(rep.Encodings) != 0 {
			t.Fatalf("%v: %v %+v", typ, err, rep.Encodings)
		}
		want := typ
		if typ == encoders.Automatic {
			want = encoders.StringNGrams
		}
		if got := m.Encoder.Dimensions["text"].Type; got != want {
			t.Fatalf("fixed %v: model uses %v", typ, got)
		}
	}

	// the budget can end the search before the encodings
	stopped := cfg
	stopped.Budget = time.Nanosecond
	_, rep, err = Fit(ctx, records, stopped)
	if !errors.Is(err, ErrNoModel) || len(rep.Encodings) != 1 || rep.Encodings[0].Chosen != -1 || !strings.Contains(rep.String(), "stopped by the budget") {
		t.Fatalf("budget: %v %+v", err, rep.Encodings)
	}
}

func TestEncodeCodes(t *testing.T) {
	// y depends on a code with irregular effects: a linear model needs it
	// as categories
	rng := rand.New(rand.NewPCG(3, 4))
	effect := []float64{0, 3, -2, 4, -3, 1, 5, -1}
	var records []model.Record
	for range 600 {
		c := rng.IntN(len(effect))
		x := rng.Float64()
		records = append(records, model.Record{"code": fmt.Sprint(c + 1), "x": fmt.Sprint(x), "y": fmt.Sprint(effect[c] + x + 0.1*rng.NormFloat64())})
	}
	m, rep, err := Fit(context.Background(), records, Config{Target: "y", Folds: 3, Learners: []model.Learner{model.Linear}})
	if err != nil {
		t.Fatal(err)
	}
	if len(rep.Encodings) != 1 || rep.Encodings[0].Column != "code" || rep.Encodings[0].Trials[rep.Encodings[0].Chosen].Encoding != Categories {
		t.Fatalf("%v", rep)
	}
	if m.Columns[0].Name != "code" || m.Columns[0].Kind != model.Categorical || rep.Results[0].Mean > 0.2 {
		t.Fatalf("model %+v, rmse %v", m.Columns, rep.Results[0].Mean)
	}
	// a kind set in the Config is kept
	_, rep, err = Fit(context.Background(), records, Config{Target: "y", Folds: 3, Learners: []model.Learner{model.Linear}, Kinds: map[string]model.Kind{"code": model.Numeric}})
	if err != nil || len(rep.Encodings) != 0 {
		t.Fatalf("fixed kind: %v %+v", err, rep.Encodings)
	}
}

func TestEncodeConfigErrors(t *testing.T) {
	for _, cfg := range []Config{
		{Target: "y", Encodings: map[string]encoders.Type{"a": encoders.Type(99)}},
		{Target: "y", Encodings: map[string]encoders.Type{"a": encoders.FloatExact}, Kinds: map[string]model.Kind{"a": model.Numeric}},
	} {
		if _, err := cfg.withDefaults(); err == nil {
			t.Errorf("%+v accepted", cfg)
		}
	}
}

func TestChooseEncoding(t *testing.T) {
	s := &search{metric: evaluation.Accuracy}
	trials := []EncodingTrial{
		{Encoding: "a", Dimensions: 100, Mean: 0.80, Std: 0.02},
		{Encoding: "b", Dimensions: 600, Mean: 0.81, Std: 0.02},
		{Encoding: "c", Dimensions: 50, Mean: 0.70, Std: 0.02},
		{Encoding: "d", Dimensions: 10, Mean: math.NaN(), Status: "failed: x"},
	}
	if got := s.chooseEncoding(trials); got != 0 {
		t.Fatalf("chose %d, want the smaller one within one std", got)
	}
	trials[1].Std = 0.001
	if got := s.chooseEncoding(trials); got != 1 {
		t.Fatalf("chose %d, want the best", got)
	}
	if got := s.chooseEncoding(trials[3:]); got != -1 {
		t.Fatalf("chose %d without scores", got)
	}
	if dimensions(nil, "x") != 0 || !slices.Contains(names(options(ColumnProfile{Kind: model.Numeric, Integers: true, Distinct: 4})), Categories) {
		t.Fatal("helpers")
	}
	ind := &model.Model{Columns: []model.Column{{Name: "x", Indicator: true}, {Name: "z"}}}
	if dimensions(ind, "x") != 2 || dimensions(ind, "z") != 1 {
		t.Fatal("dimensions of numeric columns")
	}
	if !strings.Contains(EncodingTrial{Encoding: "a", Status: "failed: x"}.String(), "failed") {
		t.Fatal("trial string")
	}
}

func TestProfileMissing(t *testing.T) {
	var records []model.Record
	for i := range 20 {
		r := model.Record{"x": fmt.Sprint(i), "job": []string{"none", "employed", ""}[i%3], "y": []string{"a", "b"}[i%2]}
		if i%4 == 0 {
			r["x"] = "NA"
		}
		records = append(records, r)
	}
	cfg, _ := Config{Target: "y"}.withDefaults()
	p, _, err := profile(records, cfg)
	if err != nil {
		t.Fatal(err)
	}
	// "none" is a job, only the blank job is missing; NA is a missing number
	if p.Numeric != 1 || p.Categorical != 1 || p.MissingNumbers != 5 || p.Missing != 5+6 {
		t.Fatalf("%+v", p)
	}
	rep := &Report{Profile: p}
	if !strings.Contains(rep.String(), "5 missing values outside text columns are filled") {
		t.Fatal(rep.String())
	}
}

func TestIgnoredAndFormats(t *testing.T) {
	var records []model.Record
	rng := rand.New(rand.NewPCG(5, 5))
	for i := range 200 {
		x := rng.Float64()
		y := "a"
		if x > 0.5 {
			y = "b"
		}
		records = append(records, model.Record{
			"uid": fmt.Sprintf("u-%x", 4096+i*7), "nr": fmt.Sprint(1000 + i), "const": "same", "empty": "",
			"day": fmt.Sprintf("2026-03-%02d", 1+i%28), "flag": []string{"yes", "no"}[i%2], "wait": fmt.Sprintf("%d min", i%9),
			"x": strings.Replace(fmt.Sprintf("%.3f %%", 100*x), ".", ",", 1), "y": y,
		})
	}
	_, rep, err := Fit(context.Background(), records, Config{Target: "y", Folds: 3, Learners: quick})
	if err != nil {
		t.Fatal(err)
	}
	p := rep.Profile
	if fmt.Sprint(p.Ignored) != "[{const a single value} {empty no values} {nr a running number, like an ID} {uid every value is different, like an ID}]" {
		t.Fatalf("ignored %v", p.Ignored)
	}
	if p.Numeric != 1 || p.Dates != 1 || p.Durations != 1 || p.Booleans != 1 || p.Categorical != 0 {
		t.Fatalf("profile %+v", p)
	}
	s := rep.String()
	for _, want := range []string{"1 numeric, 1 date, 1 duration and 1 boolean columns", "day (date, YYYY-M-D)", "x (numeric, decimal comma, unit %)", "left out: const (a single value)"} {
		if !strings.Contains(s, want) {
			t.Fatalf("missing %q in\n%s", want, s)
		}
	}
	if w, _ := rep.Chosen(); w.Mean < 0.95 {
		t.Fatalf("accuracy %v", w.Mean)
	}
	// a kind or an encoding keeps a column
	_, rep, err = Fit(context.Background(), records, Config{Target: "y", Folds: 3, Learners: quick,
		Kinds: map[string]model.Kind{"nr": model.Numeric}, Encodings: map[string]encoders.Type{"uid": encoders.StringNGrams}})
	if err != nil || len(rep.Profile.Ignored) != 2 {
		t.Fatalf("kept: %v %v", err, rep.Profile.Ignored)
	}
	// nothing left
	only := make([]model.Record, len(records))
	for i, r := range records {
		only[i] = model.Record{"uid": r["uid"], "y": r["y"]}
	}
	if _, _, err := Fit(context.Background(), only, Config{Target: "y"}); err == nil || !strings.Contains(err.Error(), "no input columns left") {
		t.Fatalf("only an ID: %v", err)
	}
	if _, _, err := Fit(context.Background(), records, Config{Target: "y", Kinds: map[string]model.Kind{"flag": model.Date}}); err == nil {
		t.Fatal("yes/no as a date accepted")
	}
	if got := (Profile{Numeric: 2}).kinds(); got != "2 numeric" {
		t.Fatal(got)
	}
	if got := (Profile{Categorical: 2}).kinds(); got != "2 categorical" {
		t.Fatal(got)
	}
}

func TestOrdinalTagsVectors(t *testing.T) {
	rng := rand.New(rand.NewPCG(9, 9))
	tags := []string{"go", "ml", "web", "api"}
	var records []model.Record
	for i := range 300 {
		p := rng.IntN(3)
		a := rng.Float64()
		tg := tags[rng.IntN(4)] + "; " + tags[rng.IntN(4)]
		y := "no"
		if float64(p)+2*a+map[bool]float64{true: 1}[strings.Contains(tg, "ml")] > 2 {
			y = "yes"
		}
		records = append(records, model.Record{"prio": []string{"low", "medium", "high"}[p], "v": fmt.Sprintf("[%.3f, %.3f]", a, rng.Float64()),
			"tags": tg, "tier": []string{"bronze", "silver", "gold"}[i%3], "y": y})
	}
	m, rep, err := Fit(context.Background(), records, Config{Target: "y", Folds: 3, Learners: quick, Levels: map[string][]string{"tier": {"bronze", "silver", "gold"}}})
	if err != nil {
		t.Fatal(err)
	}
	p := rep.Profile
	if p.Ordinals != 2 || p.Vectors != 1 || p.Categorical != 1 {
		t.Fatalf("profile %+v", p)
	}
	s := rep.String()
	for _, want := range []string{"2 ordinal, 1 vector and 1 categorical columns", "prio (ordinal, very low < low < medium < high < very high)", "tier (ordinal, bronze < silver < gold)", "v (vector, 2 numbers)", "string-tags"} {
		if !strings.Contains(s, want) {
			t.Fatalf("missing %q in\n%s", want, s)
		}
	}
	for _, ce := range rep.Encodings {
		if ce.Column == "tier" || ce.Column == "v" {
			t.Fatalf("searched %s", ce.Column)
		}
	}
	if got := dimensions(m, "v"); got != 2 {
		t.Fatalf("vector dimensions %d", got)
	}
	if got := dimensions(m, "nope"); got != 0 {
		t.Fatalf("unknown column dimensions %d", got)
	}
	// a fixed ordinal kind is not tried as categories
	_, rep, err = Fit(context.Background(), records, Config{Target: "y", Folds: 3, Learners: quick, Ignore: []string{"tier"}, Kinds: map[string]model.Kind{"prio": model.Ordinal}})
	if err != nil {
		t.Fatal(err)
	}
	for _, ce := range rep.Encodings {
		if ce.Column == "prio" {
			t.Fatal("searched a fixed ordinal column")
		}
	}
	if opts := options(ColumnProfile{Kind: model.Vector}); opts != nil {
		t.Fatalf("vector options %v", opts)
	}
}
