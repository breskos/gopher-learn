package report

import (
	"bytes"
	"math"
	"strings"
	"testing"
	"time"

	"github.com/breskos/gopher-learn/evaluation"
	"github.com/breskos/gopher-learn/nn"
)

func write(t *testing.T, r Report) string {
	t.Helper()
	var b bytes.Buffer
	if err := r.WriteHTML(&b); err != nil {
		t.Fatal(err)
	}
	return b.String()
}

func contains(t *testing.T, html string, want ...string) {
	t.Helper()
	for _, w := range want {
		if !strings.Contains(html, w) {
			t.Errorf("no %q", w)
		}
	}
}

func TestClassification(t *testing.T) {
	e := evaluation.New(nn.Classification, []string{"late", "on time"})
	for range 40 {
		e.Add("late", "late")
	}
	for range 5 {
		e.Add("late", "on time")
	}
	for range 50 {
		e.Add("on time", "on time")
	}
	n, _ := nn.New(nn.Config{Inputs: 3, Hidden: []int{4}, Outputs: 2, Labels: []string{"late", "on time"}, OutputActivation: nn.Softmax})
	h := &nn.History{BestEpoch: 1, Stop: nn.StopPatience}
	for i, l := range []float64{0.6, 0.3, 0.35, math.NaN()} {
		h.Epochs = append(h.Epochs, nn.EpochStats{Epoch: i, TrainLoss: l, ValLoss: l + 0.1, HasVal: true})
	}
	html := write(t, Report{
		Title: "orders <b>", Facts: []Fact{{"rows", "95"}}, Evaluation: e, History: h, Network: n,
		Findings:  []nn.Finding{{Check: "imbalanced", Problem: "class x is rare", Hint: "weight the classes"}},
		Diagnosed: true, Created: time.Date(2026, 12, 24, 18, 0, 0, 0, time.UTC),
	})
	contains(t, html, "<title>orders &lt;b&gt; – gopher-learn report</title>", "accuracy", "0.9474",
		"<th>late</th>", ">40</td>", ">5</td>", "Classes", "<polyline", "best epoch", "4 epochs, the best was epoch 2",
		"<b>imbalanced</b> Class x is rare.<br>Weight the classes.", "layer  inputs", "2026-12-24 18:00")
	if strings.Contains(html, "orders <b>") || strings.Contains(html, "<script") || strings.Contains(html, "NaN") {
		t.Error("unescaped title, a script or NaN in the page")
	}
}

func TestRegression(t *testing.T) {
	e := evaluation.New(nn.Regression, nil)
	var pts []Point
	for i := range 5000 {
		a := float64(i) / 100
		e.AddRegression(a, a+0.5)
		pts = append(pts, Point{a, a + 0.5})
	}
	html := write(t, Report{Evaluation: e, Points: pts})
	contains(t, html, "<h1>Training report</h1>", "R²", "RMSE", "predicted against actual")
	if n := strings.Count(html, "<circle"); n > maxPoints || n < maxPoints/2 {
		t.Errorf("%d points drawn, want at most %d", n, maxPoints)
	}
	if strings.Contains(html, "Training doctor") || strings.Contains(html, "Confusion") {
		t.Error("sections without data")
	}
}

func TestEmptyAndDegenerate(t *testing.T) {
	html := write(t, Report{})
	contains(t, html, "<h1>Training report</h1>", "</html>")
	html = write(t, Report{Diagnosed: true, Points: []Point{{1, 1}, {math.NaN(), 2}},
		History: &nn.History{Epochs: []nn.EpochStats{{TrainLoss: math.Inf(1)}}}})
	contains(t, html, "No typical mistakes found.", "<circle")
	if strings.Contains(html, "<polyline") {
		t.Error("a loss curve without finite losses")
	}
}

func TestCharts(t *testing.T) {
	x := []float64{1000, 2000, 3000, 4000}
	html := write(t, Report{Charts: []Chart{
		{Title: "Accuracy over the stream", Text: "per 1000 rows", XLabel: "row", X: x, Marks: []float64{2500, 99999}, MarkLabel: "concept <changes>",
			Series: []Series{{"static", []float64{0.9, 0.9, 0.5, 0.5}}, {"forest", []float64{0.8, math.NaN(), 0.85, 0.9}}}},
		{Title: "flat", X: x, Series: []Series{{"one", []float64{1, 1, 1, 1}}}},
		{Title: "one point", X: x[:1], Series: []Series{{"a", []float64{1}}}},
		{Title: "backwards", X: []float64{2, 1}, Series: []Series{{"a", []float64{1, 2}}}},
		{Title: "no values", X: x, Series: []Series{{"a", []float64{math.NaN(), math.NaN(), math.NaN(), math.NaN()}}}},
	}})
	contains(t, html, "<h2>Accuracy over the stream</h2>", "<p>per 1000 rows</p>", "● static", "● forest", "concept &lt;changes&gt;", ">1000<", ">4000<")
	if n := strings.Count(html, "<polyline"); n != 3 {
		t.Errorf("%d lines, want 3 (two series and the flat one)", n)
	}
	if n := strings.Count(html, `stroke="#6b7280" stroke-dasharray`); n != 1 {
		t.Errorf("%d marks, want 1 inside the chart", n)
	}
	for _, title := range []string{"one point", "backwards", "no values"} {
		if !strings.Contains(html, "<h2>"+title+"</h2>") {
			t.Errorf("no heading %q", title)
		}
	}
	if label(2.5) != "2.5" || label(3.0) != "3" || label(7) != "7" {
		t.Error("axis labels")
	}
}
