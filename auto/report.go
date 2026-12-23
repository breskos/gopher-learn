package auto

import (
	"fmt"
	"math"
	"strings"
	"text/tabwriter"
	"time"

	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/nn"
)

// Result describes one candidate.
type Result struct {
	// Name identifies the candidate, e.g. "trees-m"; Description says what
	// it is and Learner which model.Learner trains it.
	Name        string `json:"name"`
	Description string `json:"description"`
	Learner     string `json:"learner"`
	// Rank orders the candidates from simple (0) to complex.
	Rank int `json:"rank"`
	// Rows is the number of records of the last cross-validation the
	// candidate finished; Scores holds its metric per fold, Mean and Std
	// (sample standard deviation) summarize them.
	Rows   int       `json:"rows,omitempty"`
	Scores []float64 `json:"scores,omitempty"`
	Mean   float64   `json:"mean"`
	Std    float64   `json:"std"`
	// Size is the size of the saved model in bytes and Latency the time per
	// prediction of a raw record, both measured on the model of the first
	// fold. TrainTime estimates the time to train on all records.
	Size      int           `json:"size,omitempty"`
	Latency   time.Duration `json:"latency,omitempty"`
	TrainTime time.Duration `json:"train_time,omitempty"`
	// Pareto marks a candidate that no other beats in score, size and
	// latency at once.
	Pareto bool `json:"pareto,omitempty"`
	// Status is "chosen" for the winner, empty for a candidate that was
	// compared but not chosen and otherwise tells why it was left out.
	Status string `json:"status,omitempty"`
}

// Rung describes one round of successive halving.
type Rung struct {
	// Rows is the number of records of the round.
	Rows int `json:"rows"`
	// Candidates is the number of candidates that started the round.
	Candidates int `json:"candidates"`
	// Finished is the number that completed it within the budget.
	Finished int `json:"finished"`
}

// EncodingTrial is one encoding tried for a column.
type EncodingTrial struct {
	// Encoding is Numeric, Categories or the name of a string encoder of
	// the encoders package, e.g. "string-tfidf".
	Encoding string `json:"encoding"`
	// Dimensions is the number of features the column is encoded to.
	Dimensions int `json:"dimensions"`
	// Mean and Std summarize the score over the folds of the probe (see
	// Probe) that did better with this encoding.
	Mean  float64 `json:"mean"`
	Std   float64 `json:"std"`
	Probe string  `json:"probe,omitempty"`
	// Status is "chosen", empty or tells why the trial has no score.
	Status string `json:"status,omitempty"`
}

// ColumnEncoding describes how the encoding of a column was chosen.
type ColumnEncoding struct {
	// Column is the name of the column.
	Column string `json:"column"`
	// Rows is the number of records the encodings were compared on.
	Rows int `json:"rows"`
	// Trials lists every encoding that was tried, in the order tried.
	Trials []EncodingTrial `json:"trials"`
	// Chosen is the index of the chosen trial, -1 if none could be chosen
	// (Status tells why) and the default encoding is used.
	Chosen int    `json:"chosen"`
	Status string `json:"status,omitempty"`
}

// Report is the outcome of Fit.
type Report struct {
	// Profile describes the data and what was read from it.
	Profile Profile `json:"profile"`
	// Metric names the score the candidates were compared by, e.g.
	// "balanced-accuracy"; Higher reports whether larger is better.
	Metric string `json:"metric"`
	Higher bool   `json:"higher"`
	// Goal is the goal the winner was chosen by.
	Goal Goal `json:"goal"`
	// Folds is the number of cross-validation folds.
	Folds int `json:"folds"`
	// Encodings lists the columns with more than one possible encoding and
	// how it was chosen; the other columns use their only encoding.
	Encodings []ColumnEncoding `json:"encodings,omitempty"`
	// Rungs describes the rounds of successive halving.
	Rungs []Rung `json:"rungs"`
	// Stopped reports that the budget ended the search early.
	Stopped bool `json:"stopped,omitempty"`
	// Results lists every candidate from simple to complex.
	Results []Result `json:"results"`
	// Winner and Best are indices into Results: the chosen candidate and
	// the one with the best score (-1 without a winner).
	Winner int `json:"winner"`
	Best   int `json:"best"`
	// Reason explains the choice in one sentence.
	Reason string `json:"reason"`
	// Tuning describes the second phase, which tunes the winner; nil if
	// it was turned off or there is no winner.
	Tuning *Tuning `json:"tuning,omitempty"`
	// Calibration says whether the scores of the winner were calibrated;
	// nil for regression or with CalibrateNone.
	Calibration *Calibration `json:"calibration,omitempty"`
	// Threshold is the decision threshold chosen for Config.Threshold.
	Threshold *ThresholdReport `json:"threshold,omitempty"`
	// Interval is the 80 % prediction interval of a regression winner and
	// its coverage on the folds; nil for classification.
	Interval *IntervalReport `json:"interval,omitempty"`
	// Duration is the time of the whole of Fit, the final training included.
	Duration time.Duration `json:"duration"`
}

// Chosen returns the result of the winner; ok is false without one.
func (r *Report) Chosen() (Result, bool) {
	if r.Winner < 0 || r.Winner >= len(r.Results) {
		return Result{}, false
	}
	return r.Results[r.Winner], true
}

// String prints the profile, a table of all candidates and the reason.
func (r *Report) String() string {
	var b strings.Builder
	p := r.Profile
	task := "regression"
	if p.HasOutliers() {
		task = fmt.Sprintf("regression (%.1f %% outliers in the target)", 100*p.Outliers)
	}
	if p.Task == nn.Classification {
		balance := "balanced"
		if p.Imbalanced() {
			balance = fmt.Sprintf("imbalanced, rarest class at %.0f %% of an even share", 100*p.Balance)
		}
		task = fmt.Sprintf("classification with %d classes (%s)", p.Classes, balance)
	}
	fmt.Fprintf(&b, "data:   %d rows, %s columns, %d missing values, %s\n", p.Rows, p.kinds(), p.Missing, task)
	var formats []string
	for _, c := range p.Columns {
		if c.Kind != model.Numeric && c.Kind != model.Categorical || c.Format != "" {
			f := c.Kind.String()
			if c.Format != "" {
				f += ", " + c.Format
			}
			formats = append(formats, fmt.Sprintf("%s (%s)", c.Name, f))
		}
	}
	if len(formats) > 0 {
		fmt.Fprintf(&b, "        read as: %s\n", strings.Join(formats, ", "))
	}
	if len(p.Ignored) > 0 {
		ignored := make([]string, len(p.Ignored))
		for i, c := range p.Ignored {
			ignored[i] = fmt.Sprintf("%s (%s)", c.Name, c.Reason)
		}
		fmt.Fprintf(&b, "        left out: %s\n", strings.Join(ignored, ", "))
	}
	if p.MissingNumbers > 0 {
		fmt.Fprintf(&b, "        %d missing values outside text columns are filled with the median of their column, plus an indicator feature\n", p.MissingNumbers)
	}
	for _, w := range p.Warnings {
		fmt.Fprintf(&b, "        warning: %s\n", w)
	}
	if len(r.Encodings) > 0 {
		r.writeEncodings(&b)
	}
	rows := make([]string, len(r.Rungs))
	for i, g := range r.Rungs {
		rows[i] = fmt.Sprint(g.Rows)
	}
	folds := fmt.Sprintf("%d folds", r.Folds)
	if p.Time != "" {
		folds += " in time order by " + p.Time
	}
	fmt.Fprintf(&b, "search: metric %s, goal %v, %s, rows per round %s, %v", r.Metric, r.Goal, folds, strings.Join(rows, " → "), r.Duration.Round(time.Millisecond))
	if r.Stopped {
		b.WriteString(", stopped by the budget")
	}
	b.WriteString("\n\n")
	tw := tabwriter.NewWriter(&b, 0, 0, 2, ' ', 0)
	_, _ = fmt.Fprintf(tw, "\tcandidate\tmodel\t%s\tsize\tlatency\ttraining\tpareto\tstatus\n", r.Metric)
	for i, x := range r.Results {
		mark := " "
		if i == r.Winner {
			mark = "*"
		}
		score, size, lat, train, pareto := "-", "-", "-", "-", ""
		if x.Rows > 0 {
			score = fmt.Sprintf("%s ± %.2g", formatScore(x.Mean), x.Std)
			train = formatDuration(x.TrainTime)
			if x.Rows < p.Rows {
				score += fmt.Sprintf(" (%d rows)", x.Rows)
			}
		}
		if x.Size > 0 {
			size, lat = formatBytes(x.Size), formatDuration(x.Latency)
		}
		if x.Pareto {
			pareto = "yes"
		}
		_, _ = fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n", mark, x.Name, x.Description, score, size, lat, train, pareto, x.Status)
	}
	_ = tw.Flush()
	b.WriteString("\n" + r.Reason + "\n")
	if r.Tuning != nil {
		r.writeTuning(&b)
	}
	if c := r.Calibration; c != nil {
		if c.Before > 0 {
			fmt.Fprintf(&b, "\ncalibration: out-of-fold log loss %.4f", c.Before)
			if c.Platt > 0 {
				fmt.Fprintf(&b, ", with Platt scaling %.4f", c.Platt)
			}
			if c.Isotonic > 0 {
				fmt.Fprintf(&b, ", isotonic %.4f", c.Isotonic)
			}
			fmt.Fprintf(&b, ": %s", c.Status)
			if c.Method != "" {
				fmt.Fprintf(&b, " (%s)", c.Method)
			}
			b.WriteString(".\n")
		} else {
			fmt.Fprintf(&b, "\ncalibration: %s.\n", c.Status)
		}
	}
	if r.Interval != nil {
		r.writeInterval(&b)
	}
	if t := r.Threshold; t != nil {
		if t.Status != "" {
			fmt.Fprintf(&b, "\nthreshold: for %s, %s.\n", t.Goal, t.Status)
		} else {
			fmt.Fprintf(&b, "\nthreshold: %s if its score is at least %.4g, for %s; out of fold precision %.3f, recall %.3f, false positive rate %.3f, F1 %.3f.\n",
				t.Positive, t.Value, t.Goal, t.Precision, t.Recall, t.FalsePositiveRate, t.F1)
		}
	}
	return b.String()
}

// writeTuning prints the tuning of the winner.
func (r *Report) writeTuning(b *strings.Builder) {
	t := r.Tuning
	fmt.Fprintf(b, "\ntune:   %s, %d configurations\n", t.Candidate, len(t.Trials))
	if len(t.Trials) > 0 {
		b.WriteString("\n")
		tw := tabwriter.NewWriter(b, 0, 0, 2, ' ', 0)
		_, _ = fmt.Fprintf(tw, "\tparams\t%s\tsize\tlatency\tstatus\n", r.Metric)
		row := func(mark string, x TuneTrial) {
			score, size, lat := "-", "-", "-"
			if x.Rows > 0 {
				score = fmt.Sprintf("%s ± %.2g", formatScore(x.Mean), x.Std)
				if x.Rows < r.Profile.Rows {
					score += fmt.Sprintf(" (%d rows)", x.Rows)
				}
			}
			if x.Size > 0 {
				size, lat = formatBytes(x.Size), formatDuration(x.Latency)
			}
			_, _ = fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\t%s\n", mark, x.Params, score, size, lat, x.Status)
		}
		row(" ", t.Before)
		for _, x := range t.Trials {
			mark := " "
			if t.Accepted && x.Status == "best" {
				mark = "*"
			}
			row(mark, x)
		}
		_ = tw.Flush()
	}
	before, after := t.Before, t.After
	fmt.Fprintf(b, "\nBefore %s %s ± %.2g, after %s ± %.2g (%s): %s.\n", r.Metric, formatScore(before.Mean), before.Std, formatScore(after.Mean), after.Std, after.Params, t.Status)
}

// kinds lists the number of columns per kind, e.g. "2 numeric, 1 date and
// 1 categorical".
func (p Profile) kinds() string {
	var parts []string
	for _, k := range []struct {
		n    int
		name string
	}{{p.Numeric, "numeric"}, {p.Dates, "date"}, {p.Durations, "duration"}, {p.Booleans, "boolean"}, {p.Ordinals, "ordinal"}, {p.Vectors, "vector"}, {p.Coordinates, "coordinates"}, {p.Emails, "e-mail"}, {p.URLs, "url"}, {p.IPs, "ip"}, {p.Phones, "phone"}, {p.PostalCodes, "postal-code"}, {p.Categorical, "categorical"}} {
		if k.n > 0 || k.name == "numeric" && p.Categorical == 0 && len(parts) == 0 {
			parts = append(parts, fmt.Sprintf("%d %s", k.n, k.name))
		}
	}
	if len(parts) == 1 {
		return parts[0]
	}
	return strings.Join(parts[:len(parts)-1], ", ") + " and " + parts[len(parts)-1]
}

// writeEncodings prints a table of the encodings tried per column.
func (r *Report) writeEncodings(b *strings.Builder) {
	fmt.Fprintf(b, "encode: compared with linear and trees-s on %d rows\n\n", r.Encodings[0].Rows)
	tw := tabwriter.NewWriter(b, 0, 0, 2, ' ', 0)
	_, _ = fmt.Fprintf(tw, "\tcolumn\tencoding\tfeatures\t%s\tprobe\tstatus\n", r.Metric)
	for _, ce := range r.Encodings {
		if len(ce.Trials) == 0 {
			_, _ = fmt.Fprintf(tw, " \t%s\t-\t-\t-\t-\t%s\n", ce.Column, ce.Status)
		}
		for i, t := range ce.Trials {
			mark, score, dims := " ", "-", "-"
			if i == ce.Chosen {
				mark = "*"
			}
			if t.Probe != "" {
				score = fmt.Sprintf("%s ± %.2g", formatScore(t.Mean), t.Std)
			}
			if t.Dimensions > 0 {
				dims = fmt.Sprint(t.Dimensions)
			}
			status := t.Status
			if i == len(ce.Trials)-1 && ce.Status != "" {
				status = ce.Status
			}
			_, _ = fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\t%s\t%s\n", mark, ce.Column, t.Encoding, dims, score, t.Probe, status)
		}
	}
	_ = tw.Flush()
	b.WriteString("\n")
}

func formatScore(x float64) string {
	if math.IsNaN(x) {
		return "NaN"
	}
	return fmt.Sprintf("%.4g", x)
}

func formatPercent(x float64) string {
	if x < 0.001 {
		return fmt.Sprintf("%.2f %%", 100*x)
	}
	return fmt.Sprintf("%.2g %%", 100*x)
}

func formatBytes(n int) string {
	switch {
	case n >= 1<<20:
		return fmt.Sprintf("%.1f MB", float64(n)/(1<<20))
	case n >= 1<<10:
		return fmt.Sprintf("%.1f KB", float64(n)/(1<<10))
	}
	return fmt.Sprintf("%d B", n)
}

func formatDuration(d time.Duration) string {
	switch {
	case d >= time.Second:
		return d.Round(10 * time.Millisecond).String()
	case d >= time.Millisecond:
		return d.Round(10 * time.Microsecond).String()
	case d >= time.Microsecond:
		return d.Round(10 * time.Nanosecond).String()
	}
	return d.String()
}
