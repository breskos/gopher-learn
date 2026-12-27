// Package report writes the result of a training run as one HTML file:
// the quality on test data (metrics, a confusion matrix and the metrics of
// every class, or a plot of predicted against actual values), the loss
// curves, the layers of the network, the findings of the training doctor
// and line charts of your own ([Chart]), such as the accuracy over a
// stream. The file has no scripts and no external resources: the plots
// are inline SVG, so it opens anywhere and can be attached to a ticket.
//
//	r := report.Report{Title: "orders", Evaluation: e, History: h, Network: m.Network}
//	err := r.WriteHTML(f)
package report

import (
	"fmt"
	"html/template"
	"io"
	"math"
	"slices"
	"strconv"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/breskos/gopher-learn/evaluation"
	"github.com/breskos/gopher-learn/nn"
)

// Report holds what a report shows; every part is optional.
type Report struct {
	// Title is the heading, for example the name of the data.
	Title string
	// Facts are lines shown under the title, such as "trained on 4000
	// rows" or the inputs, in this order.
	Facts []Fact
	// Evaluation is the quality on test data.
	Evaluation *evaluation.Evaluation
	// Points are pairs of actual and predicted values of a regression,
	// plotted against each other; at most 2000 are drawn.
	Points []Point
	// History is the course of a network's training.
	History *nn.History
	// Network is the trained network.
	Network *nn.Network
	// Findings are the findings of the training doctor (nn.Diagnose).
	Findings []nn.Finding
	// Diagnosed reports that the doctor ran, so that no findings show as
	// "no typical mistakes found".
	Diagnosed bool
	// Charts are more line charts, for example the accuracy of a stream
	// over time, shown after the quality.
	Charts []Chart
	// Created is the time shown in the footer; zero means now.
	Created time.Time
}

// Chart is a line chart of one or more series over a common x axis.
type Chart struct {
	// Title is the heading of the chart, Text a paragraph under it.
	Title, Text string
	// XLabel names the x axis.
	XLabel string
	// X holds the x value of every point.
	X []float64
	// Series are the lines; every one has a value per x.
	Series []Series
	// Marks are x values marked by a vertical line, such as the rows where
	// the data changed; MarkLabel names them in the legend.
	Marks     []float64
	MarkLabel string
}

// Series is a named line of a chart.
type Series struct {
	Name   string
	Values []float64
}

// Fact is a named line of a report.
type Fact struct{ Name, Value string }

// Point is an actual value and its prediction.
type Point struct{ Actual, Predicted float64 }

// maxPoints is the most points a scatter plot draws.
const maxPoints = 2000

// WriteHTML writes the report as a self-contained HTML page.
func (r Report) WriteHTML(w io.Writer) error {
	created := r.Created
	if created.IsZero() {
		created = time.Now()
	}
	p := page{Report: r, Created: created.Format("2006-01-02 15:04")}
	if e := r.Evaluation; e != nil {
		if e.Task == nn.Regression {
			p.Metrics = []Fact{{"R²", f4(e.R2())}, {"RMSE", g4(e.RMSE())}, {"MAE", g4(e.MAE())}, {"rows", strconv.Itoa(e.Count)}}
		} else {
			p.Metrics = []Fact{
				{"accuracy", f4(e.CorrectRatio())}, {"balanced accuracy", f4(e.OverallBalancedAccuracy())},
				{"macro F1", f4(e.OverallFMeasure())}, {"macro AUC", f4(e.MacroAUC())}, {"log loss", f4(e.LogLoss())},
				{"rows", strconv.Itoa(e.Correct + e.Wrong)},
			}
			p.Matrix = matrix(e)
			for _, c := range e.Classes() {
				p.Classes = append(p.Classes, classRow{c, f3(e.Precision(c)), f3(e.Recall(c)), f3(e.FMeasure(c)), f3(e.AUC(c)), e.Positives(c)})
			}
		}
	}
	if len(r.Points) > 0 {
		p.Scatter = scatter(r.Points)
	}
	if h := r.History; h != nil && len(h.Epochs) > 0 {
		p.Loss = lossPlot(h)
		p.Stop = fmt.Sprintf("%d epochs, the best was epoch %d: %s", len(h.Epochs), h.BestEpoch+1, h.Stop)
	}
	if r.Network != nil {
		p.Summary = r.Network.Summary()
	}
	for _, c := range r.Charts {
		p.Lines = append(p.Lines, chartPage{c.Title, c.Text, lineChart(c)})
	}
	return tmpl.Execute(w, p)
}

type page struct {
	Report
	Created string
	Metrics []Fact
	Matrix  *confusion
	Classes []classRow
	Scatter template.HTML
	Loss    template.HTML
	Stop    string
	Summary string
	Lines   []chartPage
}

type chartPage struct {
	Title, Text string
	SVG         template.HTML
}

// palette colors the series of a chart.
var palette = []string{"#2563eb", "#ea580c", "#16a34a", "#9333ea", "#0891b2", "#be123c"}

func lineChart(c Chart) template.HTML {
	if len(c.X) < 2 {
		return ""
	}
	lo, hi := math.Inf(1), math.Inf(-1)
	for _, s := range c.Series {
		for _, v := range s.Values {
			if !math.IsNaN(v) && !math.IsInf(v, 0) {
				lo, hi = min(lo, v), max(hi, v)
			}
		}
	}
	if lo > hi {
		return ""
	}
	if pad := (hi - lo) * 0.05; pad > 0 {
		lo, hi = lo-pad, hi+pad
	} else {
		lo, hi = lo-1, hi+1
	}
	x0, x1 := c.X[0], c.X[len(c.X)-1]
	if x1 <= x0 {
		return ""
	}
	x := func(v float64) float64 { return left + (v-x0)/(x1-x0)*(width-left-right) }
	y := func(v float64) float64 { return top + (1-(v-lo)/(hi-lo))*(height-top-bottom) }
	var b strings.Builder
	b.WriteString(svgOpen(c.Title))
	axes(&b, lo, hi, false, c.XLabel, x0, x1)
	var legend []string
	for _, m := range c.Marks {
		if m >= x0 && m <= x1 {
			fmt.Fprintf(&b, `<line x1="%.1f" x2="%.1f" y1="%d" y2="%d" stroke="#6b7280" stroke-dasharray="4 3"/>`, x(m), x(m), top, height-bottom)
		}
	}
	for i, s := range c.Series {
		color := palette[i%len(palette)]
		var pts []string
		for j, v := range s.Values {
			if j < len(c.X) && !math.IsNaN(v) && !math.IsInf(v, 0) {
				pts = append(pts, fmt.Sprintf("%.1f,%.1f", x(c.X[j]), y(v)))
			}
		}
		fmt.Fprintf(&b, `<polyline fill="none" stroke="%s" stroke-width="2" points="%s"/>`, color, strings.Join(pts, " "))
		legend = append(legend, fmt.Sprintf(`<tspan fill="%s">● %s</tspan>`, color, template.HTMLEscapeString(s.Name)))
	}
	if len(c.Marks) > 0 && c.MarkLabel != "" {
		legend = append(legend, `<tspan fill="#6b7280">┆ `+template.HTMLEscapeString(c.MarkLabel)+`</tspan>`)
	}
	fmt.Fprintf(&b, `<text x="%d" y="%d" font-size="12">%s</text></svg>`, left, top-10, strings.Join(legend, " "))
	return template.HTML(b.String())
}

type classRow struct {
	Label, Precision, Recall, F1, AUC string
	Support                           int
}

type confusion struct {
	Labels []string
	Rows   []confusionRow
}

type confusionRow struct {
	Label string
	Cells []cell
}

type cell struct {
	Count int
	Style template.CSS
}

func matrix(e *evaluation.Evaluation) *confusion {
	labels := e.Classes()
	if len(labels) == 0 || len(labels) > 30 {
		return nil
	}
	m := &confusion{Labels: labels}
	for _, a := range labels {
		row := confusionRow{Label: a}
		total := 0
		for _, n := range e.Confusion[a] {
			total += n
		}
		for _, p := range labels {
			n := e.Confusion[a][p]
			share := 0.0
			if total > 0 {
				share = float64(n) / float64(total)
			}
			// the share of the actual class: blue on the diagonal, red off it
			color := "37, 99, 235"
			if a != p {
				color = "220, 38, 38"
			}
			row.Cells = append(row.Cells, cell{n, template.CSS(fmt.Sprintf("background: rgba(%s, %.2f)", color, 0.08+0.6*share))})
		}
		m.Rows = append(m.Rows, row)
	}
	return m
}

// plot geometry of both charts
const (
	width, height    = 560, 312
	left, right, top = 56, 16, 28
	bottom           = 36
)

func lossPlot(h *nn.History) template.HTML {
	var train, val []float64
	for _, e := range h.Epochs {
		train = append(train, e.TrainLoss)
		if e.HasVal {
			val = append(val, e.ValLoss)
		}
	}
	finite := func(v []float64) []float64 {
		return slices.DeleteFunc(slices.Clone(v), func(x float64) bool { return math.IsNaN(x) || math.IsInf(x, 0) })
	}
	all := append(finite(train), finite(val)...)
	if len(all) == 0 {
		return ""
	}
	// a logarithmic scale if every loss is positive: the first epochs
	// would squeeze the rest into a flat line
	lo, hi := slices.Min(all), slices.Max(all)
	logScale := lo > 0 && hi > lo
	scale := func(v float64) float64 { return v }
	if logScale {
		scale = math.Log10
	} else {
		lo = min(lo, 0)
	}
	if hi <= lo {
		hi = lo + 1
	}
	slo, shi := scale(lo), scale(hi)
	n := max(len(train)-1, 1)
	x := func(i int) float64 { return left + float64(i)/float64(n)*(width-left-right) }
	y := func(v float64) float64 { return top + (1-(scale(v)-slo)/(shi-slo))*(height-top-bottom) }
	var b strings.Builder
	b.WriteString(svgOpen("loss per epoch"))
	axes(&b, lo, hi, logScale, "epoch", 1, len(train))
	line := func(v []float64, color string) {
		var pts []string
		for i, l := range v {
			if math.IsNaN(l) || math.IsInf(l, 0) {
				continue
			}
			pts = append(pts, fmt.Sprintf("%.1f,%.1f", x(i), y(l)))
		}
		fmt.Fprintf(&b, `<polyline fill="none" stroke="%s" stroke-width="2" points="%s"/>`, color, strings.Join(pts, " "))
	}
	line(train, "#2563eb")
	legend := `<tspan fill="#2563eb">● training</tspan>`
	if len(val) > 0 {
		line(val, "#ea580c")
		legend += ` <tspan fill="#ea580c">● validation</tspan>`
	}
	if b0 := h.BestEpoch; b0 >= 0 && b0 < len(h.Epochs) {
		fmt.Fprintf(&b, `<line x1="%.1f" x2="%.1f" y1="%d" y2="%d" stroke="#16a34a" stroke-dasharray="4 3"/>`, x(b0), x(b0), top, height-bottom)
		legend += ` <tspan fill="#16a34a">┆ best epoch</tspan>`
	}
	fmt.Fprintf(&b, `<text x="%d" y="%d" font-size="12">%s</text></svg>`, left, top-10, legend)
	return template.HTML(b.String())
}

func scatter(points []Point) template.HTML {
	step := max(1, (len(points)+maxPoints-1)/maxPoints)
	lo, hi := math.Inf(1), math.Inf(-1)
	for _, p := range points {
		for _, v := range []float64{p.Actual, p.Predicted} {
			if !math.IsNaN(v) && !math.IsInf(v, 0) {
				lo, hi = min(lo, v), max(hi, v)
			}
		}
	}
	if lo > hi {
		return ""
	}
	if hi == lo {
		lo, hi = lo-1, hi+1
	}
	x := func(v float64) float64 { return left + (v-lo)/(hi-lo)*(width-left-right) }
	y := func(v float64) float64 { return top + (1-(v-lo)/(hi-lo))*(height-top-bottom) }
	var b strings.Builder
	b.WriteString(svgOpen("predicted against actual"))
	axes(&b, lo, hi, false, "actual", lo, hi)
	fmt.Fprintf(&b, `<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#9ca3af" stroke-dasharray="4 3"/>`, x(lo), y(lo), x(hi), y(hi))
	for i := 0; i < len(points); i += step {
		p := points[i]
		if math.IsNaN(p.Actual+p.Predicted) || math.IsInf(p.Actual+p.Predicted, 0) {
			continue
		}
		fmt.Fprintf(&b, `<circle cx="%.1f" cy="%.1f" r="2" fill="#2563eb" fill-opacity="0.45"/>`, x(p.Actual), y(p.Predicted))
	}
	fmt.Fprintf(&b, `<text x="%d" y="%d" font-size="12" fill="#6b7280">predicted ↑, on the dashed line when right</text></svg>`, left, top-10)
	return template.HTML(b.String())
}

func svgOpen(label string) string {
	return fmt.Sprintf(`<svg viewBox="0 0 %d %d" width="%d" height="%d" role="img" aria-label="%s" font-family="system-ui, sans-serif">`, width, height, width, height, template.HTMLEscapeString(label))
}

// axes draws the frame, three labels on the y axis from lo to hi (in the
// middle the geometric mean on a logarithmic axis) and the x axis from x0
// to x1.
func axes(b *strings.Builder, lo, hi float64, logScale bool, xname string, x0, x1 any) {
	fmt.Fprintf(b, `<rect x="%d" y="%d" width="%d" height="%d" fill="none" stroke="#d1d5db"/>`, left, top, width-left-right, height-top-bottom)
	for i := range 3 {
		v := lo + float64(i)/2*(hi-lo)
		if logScale {
			v = math.Pow(10, math.Log10(lo)+float64(i)/2*(math.Log10(hi)-math.Log10(lo)))
		}
		yy := top + (1-float64(i)/2)*(height-top-bottom)
		fmt.Fprintf(b, `<text x="%d" y="%.1f" font-size="11" text-anchor="end" fill="#6b7280">%s</text>`, left-6, yy+4, g3(v))
	}
	fmt.Fprintf(b, `<text x="%d" y="%d" font-size="11" fill="#6b7280">%v</text>`, left, height-bottom+16, label(x0))
	fmt.Fprintf(b, `<text x="%d" y="%d" font-size="11" text-anchor="end" fill="#6b7280">%v</text>`, width-right, height-bottom+16, label(x1))
	fmt.Fprintf(b, `<text x="%d" y="%d" font-size="11" text-anchor="middle" fill="#6b7280">%s</text>`, (width+left)/2, height-6, xname)
}

func label(v any) string {
	if f, ok := v.(float64); ok {
		if f == math.Trunc(f) && math.Abs(f) < 1e12 {
			return strconv.FormatFloat(f, 'f', 0, 64)
		}
		return g3(f)
	}
	return fmt.Sprint(v)
}

func f3(v float64) string { return num(v, 'f', 3) }
func f4(v float64) string { return num(v, 'f', 4) }
func g3(v float64) string { return num(v, 'g', 3) }
func g4(v float64) string { return num(v, 'g', 4) }

func num(v float64, format byte, prec int) string {
	if math.IsNaN(v) {
		return "–"
	}
	return strconv.FormatFloat(v, format, prec, 64)
}

// capital starts a sentence with a capital letter.
func capital(s string) string {
	r, n := utf8.DecodeRuneInString(s)
	return string(unicode.ToUpper(r)) + s[n:]
}

var tmpl = template.Must(template.New("report").Funcs(template.FuncMap{"capital": capital}).Parse(`<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{if .Title}}{{.Title}} – {{end}}gopher-learn report</title>
<style>
body { font-family: system-ui, -apple-system, sans-serif; color: #111827; max-width: 960px; margin: 2rem auto; padding: 0 1rem; line-height: 1.45; }
h1 { font-size: 1.6rem; margin-bottom: .25rem; }
h2 { font-size: 1.15rem; margin-top: 2rem; border-bottom: 1px solid #e5e7eb; padding-bottom: .25rem; }
table { border-collapse: collapse; font-variant-numeric: tabular-nums; }
th, td { padding: .3rem .6rem; text-align: right; border-bottom: 1px solid #f3f4f6; }
th:first-child, td:first-child { text-align: left; }
.facts td { text-align: left; }
.facts td:first-child { color: #6b7280; padding-left: 0; }
.metrics { display: flex; flex-wrap: wrap; gap: .75rem; }
.metric { border: 1px solid #e5e7eb; border-radius: 8px; padding: .5rem .9rem; min-width: 7rem; }
.metric div:first-child { color: #6b7280; font-size: .85rem; }
.metric div:last-child { font-size: 1.3rem; font-variant-numeric: tabular-nums; }
.matrix td { min-width: 3rem; }
.finding { border-left: 4px solid #f59e0b; background: #fffbeb; padding: .5rem .8rem; margin: .5rem 0; }
.finding b { font-family: ui-monospace, monospace; font-size: .85rem; }
.ok { color: #15803d; }
pre { background: #f9fafb; padding: .75rem; overflow-x: auto; font-size: .85rem; }
footer { margin-top: 3rem; color: #9ca3af; font-size: .8rem; }
</style>
</head>
<body>
<h1>{{if .Title}}{{.Title}}{{else}}Training report{{end}}</h1>
{{with .Facts}}<table class="facts">{{range .}}<tr><td>{{.Name}}</td><td>{{.Value}}</td></tr>{{end}}</table>{{end}}
{{with .Metrics}}
<h2>Quality on the test data</h2>
<div class="metrics">{{range .}}<div class="metric"><div>{{.Name}}</div><div>{{.Value}}</div></div>{{end}}</div>
{{end}}
{{with .Scatter}}<p>{{.}}</p>{{end}}
{{range .Lines}}
<h2>{{.Title}}</h2>
{{with .Text}}<p>{{.}}</p>{{end}}
<p>{{.SVG}}</p>
{{end}}
{{with .Matrix}}
<h2>Confusion matrix</h2>
<p>Rows are the actual classes, columns the predicted ones; the color is the share of the actual class.</p>
<table class="matrix"><tr><th>actual \ predicted</th>{{range .Labels}}<th>{{.}}</th>{{end}}</tr>
{{range .Rows}}<tr><th>{{.Label}}</th>{{range .Cells}}<td style="{{.Style}}">{{.Count}}</td>{{end}}</tr>
{{end}}</table>
{{end}}
{{with .Classes}}
<h2>Classes</h2>
<table><tr><th>class</th><th>precision</th><th>recall</th><th>F1</th><th>AUC</th><th>rows</th></tr>
{{range .}}<tr><td>{{.Label}}</td><td>{{.Precision}}</td><td>{{.Recall}}</td><td>{{.F1}}</td><td>{{.AUC}}</td><td>{{.Support}}</td></tr>
{{end}}</table>
{{end}}
{{with .Loss}}
<h2>Training</h2>
<p>{{$.Stop}}</p>
<p>{{.}}</p>
{{end}}
{{if or .Findings .Diagnosed}}
<h2>Training doctor</h2>
{{range .Findings}}<div class="finding"><b>{{.Check}}</b> {{capital .Problem}}.<br>{{capital .Hint}}.</div>
{{else}}<p class="ok">No typical mistakes found.</p>{{end}}
{{end}}
{{with .Summary}}
<h2>Network</h2>
<pre>{{.}}</pre>
{{end}}
<footer>gopher-learn · {{.Created}}</footer>
</body>
</html>
`))
