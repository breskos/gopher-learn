package synth_test

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/auto"
	"github.com/breskos/gopher-learn/encoders"
	"github.com/breskos/gopher-learn/internal/synth"
	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/nn"
)

func catalog(t *testing.T, path string, n int) []model.Record {
	t.Helper()
	d, err := synth.ByPath(path)
	if err != nil {
		t.Fatal(err)
	}
	rs, err := d.Records(n, 1)
	if err != nil {
		t.Fatal(err)
	}
	return rs
}

// TestAutoChoice checks that auto.Fit chooses a different kind of model for
// differently structured data, so the decision logic cannot change
// silently.
func TestAutoChoice(t *testing.T) {
	if testing.Short() {
		t.Skip("quality tests train real models")
	}
	cases := []struct {
		name    string
		records []model.Record
		cfg     auto.Config
		want    string // candidate name, or a learner prefix ending in "-"
		metric  string
	}{
		// a linear relation: nothing beats the linear model
		{"linear", synth.LinearRecords(3000, 1), auto.Config{Target: "y"}, "linear", "rmse"},
		// rules on numbers and categories: small trees are as good as large ones
		{"rules", synth.RulesRecords(3000, 1), auto.Config{Target: "decision"}, "trees-", "accuracy"},
		// smooth spirals: a network is clearly the best
		{"spirals", catalog(t, "classification/spirals.csv", 3000), auto.Config{Target: "label"}, "network-l", "accuracy"},
		// separable clusters with the goal Size: the smallest model within 1 %
		{"blobs size", catalog(t, "classification/blobs.csv", 3000), auto.Config{Target: "label", Goal: auto.Size}, "linear", "accuracy"},
		// a rare class: balanced accuracy instead of accuracy
		{"imbalanced", catalog(t, "classification/imbalanced.csv", 3000), auto.Config{Target: "label", Ignore: []string{"id"}}, "", "balanced-accuracy"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			m, rep, err := auto.Fit(context.Background(), c.records, c.cfg)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("\n%s", rep)
			w, ok := rep.Chosen()
			if !ok || m == nil {
				t.Fatal("no winner")
			}
			if rep.Metric != c.metric {
				t.Fatalf("metric %s, want %s", rep.Metric, c.metric)
			}
			switch {
			case c.want == "":
			case c.want[len(c.want)-1] == '-':
				if len(w.Name) < len(c.want) || w.Name[:len(c.want)] != c.want {
					t.Fatalf("chose %s, want %s…", w.Name, c.want)
				}
			case w.Name != c.want:
				t.Fatalf("chose %s, want %s", w.Name, c.want)
			}
			if m.Learner().String() != w.Learner {
				t.Fatalf("model learner %v, report %s", m.Learner(), w.Learner)
			}
			if c.name == "linear" && m.Task != nn.Regression {
				t.Fatal("regression not detected")
			}
		})
	}
}

// TestAutoEncoding checks that auto.Fit finds a good encoding on its own:
// whole words for free text and the median for missing numbers.
func TestAutoEncoding(t *testing.T) {
	if testing.Short() {
		t.Skip("quality tests train real models")
	}
	t.Run("reviews", func(t *testing.T) {
		records := synth.ReviewsRecords(5000, 1)
		train, test := records[:4000], records[4000:]
		m, rep, err := auto.Fit(context.Background(), train, auto.Config{Target: "label"})
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("\n%s", rep)
		enc := m.Encoder.Dimensions["text"].Type.String()
		if enc != "string-tfidf" && enc != "string-split-dictionary" {
			t.Fatalf("text encoded with %s", enc)
		}
		e, err := m.Evaluate(test, 0)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("held-out accuracy %.3f", e.CorrectRatio())
		// with the heuristic of the encoders package (character n-grams) about 0.69
		if e.CorrectRatio() < 0.82 {
			t.Fatalf("held-out accuracy %.3f", e.CorrectRatio())
		}
	})
	t.Run("missing values", func(t *testing.T) {
		records := catalog(t, "loading/missing-values.csv", 1000)
		m, rep, err := auto.Fit(context.Background(), records, auto.Config{Target: "label"})
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("\n%s", rep)
		w, _ := rep.Chosen()
		if rep.Profile.Missing == 0 || w.Mean < 0.9 {
			t.Fatalf("%d missing, accuracy %.3f", rep.Profile.Missing, w.Mean)
		}
		if _, err := m.Predict(model.Record{"x1": "", "x2": "2", "x3": "NA", "x4": "1.5"}); err != nil {
			t.Fatal(err)
		}
	})
}

// TestAutoFormats checks that auto.Fit reads numbers, dates, durations and
// flags hidden in text and leaves out IDs and constant columns.
func TestAutoFormats(t *testing.T) {
	if testing.Short() {
		t.Skip("quality tests train real models")
	}
	records := synth.OrdersRecords(5000, 1)
	train, test := records[:4000], records[4000:]
	m, rep, err := auto.Fit(context.Background(), train, auto.Config{Target: "late"})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("\n%s", rep)
	kinds := map[string]string{}
	for _, c := range m.Columns {
		kinds[c.Name] = c.Kind.String()
	}
	want := map[string]string{"discount": "numeric", "express": "boolean", "ordered": "date", "packing": "duration", "price": "numeric", "weight": "numeric"}
	if fmt.Sprint(kinds) != fmt.Sprint(want) {
		t.Fatalf("columns %v, want %v", kinds, want)
	}
	if len(rep.Profile.Ignored) != 3 {
		t.Fatalf("ignored %v", rep.Profile.Ignored)
	}
	e, err := m.Evaluate(test, 0)
	if err != nil {
		t.Fatal(err)
	}
	// read as text, as before, the same data reaches much less
	text := map[string]model.Kind{}
	for _, c := range []string{"ordered", "packing", "price", "discount", "express", "weight"} {
		text[c] = model.Categorical
	}
	mt, _, err := auto.Fit(context.Background(), train, auto.Config{Target: "late", Kinds: text, Ignore: []string{"order", "nr", "shop"}})
	if err != nil {
		t.Fatal(err)
	}
	et, err := mt.Evaluate(test, 0)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("held-out accuracy %.3f, read as text %.3f", e.CorrectRatio(), et.CorrectRatio())
	if e.CorrectRatio() < 0.93 || e.CorrectRatio() < et.CorrectRatio()+0.05 {
		t.Fatalf("held-out accuracy %.3f, as text %.3f", e.CorrectRatio(), et.CorrectRatio())
	}
}

// TestAutoOrdersTagsVectors checks that auto.Fit reads ordered levels, tag
// lists and vectors in text.
func TestAutoOrdersTagsVectors(t *testing.T) {
	if testing.Short() {
		t.Skip("quality tests train real models")
	}
	records := synth.TicketsRecords(5000, 1)
	train, test := records[:4000], records[4000:]
	levels := map[string][]string{"tier": {"bronze", "silver", "gold"}}
	m, rep, err := auto.Fit(context.Background(), train, auto.Config{Target: "status", Levels: levels})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("\n%s", rep)
	kinds := map[string]string{}
	for _, c := range m.Columns {
		kinds[c.Name] = c.Kind.String()
	}
	if kinds["embedding"] != "vector" || kinds["tier"] != "ordinal" || kinds["tags"] != "categorical" {
		t.Fatalf("columns %v", kinds)
	}
	if d := m.Encoder.Dimensions["tags"]; d.Type.String() != "string-tags" || d.Model.Dimensions() != 8 {
		t.Fatalf("tags encoded as %v", d.Type)
	}
	e, err := m.Evaluate(test, 0)
	if err != nil {
		t.Fatal(err)
	}
	// read as text, as before, the same data reaches much less
	text := map[string]model.Kind{}
	for _, c := range []string{"priority", "size", "experience", "tier", "embedding"} {
		text[c] = model.Categorical
	}
	mt, _, err := auto.Fit(context.Background(), train, auto.Config{Target: "status", Kinds: text,
		Encodings: map[string]encoders.Type{"tags": encoders.StringSplitDictionary}})
	if err != nil {
		t.Fatal(err)
	}
	et, err := mt.Evaluate(test, 0)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("held-out accuracy %.3f, read as text %.3f", e.CorrectRatio(), et.CorrectRatio())
	if e.CorrectRatio() < 0.9 || e.CorrectRatio() < et.CorrectRatio()+0.05 {
		t.Fatalf("held-out accuracy %.3f, as text %.3f", e.CorrectRatio(), et.CorrectRatio())
	}
}

// TestAutoCatalogFiles checks that the auto data sets of the catalog keep
// their formats when they go through a CSV file, as with gopher-learn auto,
// and that the files in ../gopher-learn-data match the generators.
func TestAutoCatalogFiles(t *testing.T) {
	levels := map[string][]string{"tier": {"bronze", "silver", "gold"}}
	want := map[string]map[string]string{
		"auto/linear.csv":  {"a": "numeric", "b": "numeric", "c": "numeric"},
		"auto/loans.csv":   {"age": "numeric", "income": "numeric", "city": "categorical", "job": "categorical"},
		"auto/reviews.csv": {"text": "categorical", "price": "numeric", "days": "numeric"},
		"auto/orders.csv": {"order": "categorical", "nr": "numeric", "shop": "categorical", "ordered": "date", "packing": "duration",
			"price": "numeric", "discount": "numeric", "express": "boolean", "weight": "numeric"},
		"auto/tickets.csv": {"priority": "ordinal", "size": "ordinal", "experience": "ordinal", "tier": "ordinal",
			"tags": "categorical", "embedding": "vector"},
		"auto/demand.csv": {"date": "date", "price": "numeric", "promo": "boolean", "temperature": "numeric"},
		"auto/payments.csv": {"amount": "numeric", "hour": "numeric", "country": "categorical", "new_device": "boolean",
			"attempts": "numeric", "account_days": "numeric"},
	}
	for _, d := range synth.All() {
		if d.Folder() != "auto" {
			continue
		}
		t.Run(d.Path, func(t *testing.T) {
			records := catalog(t, d.Path, 1000)
			got := map[string]string{}
			for _, name := range d.Header {
				if name == d.Target {
					continue
				}
				c, err := model.DetectColumn(records, name, model.Config{Levels: levels, Impute: true})
				if err != nil {
					t.Fatalf("%s: %v", name, err)
				}
				got[name] = c.Kind.String()
			}
			if fmt.Sprint(got) != fmt.Sprint(want[d.Path]) {
				t.Fatalf("columns %v, want %v", got, want[d.Path])
			}
			file := filepath.Join("..", "..", "..", "gopher-learn-data", "synthetic", filepath.FromSlash(d.Path))
			if _, err := os.Stat(file); err != nil {
				t.Skipf("%s not checked out", file)
			}
			fromFile, err := model.LoadRecords(file)
			if err != nil {
				t.Fatal(err)
			}
			full, err := d.Records(d.Rows, 1)
			if err != nil {
				t.Fatal(err)
			}
			if len(fromFile) != len(full) || fmt.Sprint(fromFile[:20]) != fmt.Sprint(full[:20]) {
				t.Fatalf("%s differs from the generator; run gendata", file)
			}
		})
	}
}

// TestAutoTimeAndRareFiles checks the data sets of v0.14 as auto.Fit sees
// them: on auto/demand.csv the folds in time order report a far higher
// error than random folds, and on auto/payments.csv only the models with
// balanced class weights find fraud, their scores are calibrated, and the
// threshold for at most 5 % false alarms holds on fresh payments.
func TestAutoTimeAndRareFiles(t *testing.T) {
	if testing.Short() {
		t.Skip("quality tests train real models")
	}
	ctx := context.Background()
	demand := catalog(t, "auto/demand.csv", 1460)
	_, ordered, err := auto.Fit(ctx, demand, auto.Config{Target: "units"})
	if err != nil {
		t.Fatal(err)
	}
	_, random, err := auto.Fit(ctx, demand, auto.Config{Target: "units", TimeColumn: "-"})
	if err != nil {
		t.Fatal(err)
	}
	o, r := ordered.Results[ordered.Best].Mean, random.Results[random.Best].Mean
	t.Logf("demand: best RMSE in time order %.2f, on random folds %.2f", o, r)
	if ordered.Profile.Time != "date" || o < 3*r {
		t.Errorf("time %q: RMSE in time order %.2f, random %.2f", ordered.Profile.Time, o, r)
	}

	payments := catalog(t, "auto/payments.csv", 20000)
	m, rep, err := auto.Fit(ctx, payments, auto.Config{Target: "label",
		Threshold: &model.ThresholdGoal{Objective: model.MaxFalsePositiveRate, Value: 0.05}})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("\n%s", rep)
	w, _ := rep.Chosen()
	c, th := rep.Calibration, rep.Threshold
	if !strings.HasSuffix(w.Name, "+w") && w.Name != "voting" {
		t.Errorf("winner %s without class weights", w.Name)
	}
	if c == nil || c.Method == "" || th == nil || th.Positive != "fraud" || th.FalsePositiveRate > 0.05 {
		t.Fatalf("calibration %+v, threshold %+v", c, th)
	}
	d, _ := synth.ByPath("auto/payments.csv")
	fresh, err := d.Records(20000, 2)
	if err != nil {
		t.Fatal(err)
	}
	e, err := m.Evaluate(fresh, 0)
	if err != nil {
		t.Fatal(err)
	}
	fpr := 1 - e.Recall("ok")
	t.Logf("payments, fresh: false positive rate %.3f, recall of fraud %.3f, log loss %.3f", fpr, e.Recall("fraud"), e.LogLoss())
	if fpr > 0.07 || e.Recall("fraud") < 0.2 || e.LogLoss() > 0.15 {
		t.Errorf("fresh payments: false positive rate %.3f, recall %.3f, log loss %.3f", fpr, e.Recall("fraud"), e.LogLoss())
	}
}
