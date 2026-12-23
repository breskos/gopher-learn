package auto

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"strconv"
	"strings"
	"unicode"

	"github.com/breskos/gopher-learn/encoders"
	"github.com/breskos/gopher-learn/evaluation"
	"github.com/breskos/gopher-learn/gbdt"
	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/nn"
)

// Profile describes the data.
type Profile struct {
	// Rows is the number of records.
	Rows int `json:"rows"`
	// Numeric, Categorical, Dates, Durations, Booleans, Ordinals,
	// Vectors, Coordinates, Emails, URLs, IPs, Phones and PostalCodes count
	// the input columns by kind (see model.Kind).
	Numeric     int `json:"numeric"`
	Categorical int `json:"categorical"`
	Dates       int `json:"dates,omitempty"`
	Durations   int `json:"durations,omitempty"`
	Booleans    int `json:"booleans,omitempty"`
	Ordinals    int `json:"ordinals,omitempty"`
	Vectors     int `json:"vectors,omitempty"`
	Coordinates int `json:"coordinates,omitempty"`
	Emails      int `json:"emails,omitempty"`
	URLs        int `json:"urls,omitempty"`
	IPs         int `json:"ips,omitempty"`
	Phones      int `json:"phones,omitempty"`
	PostalCodes int `json:"postal_codes,omitempty"`
	Missing     int `json:"missing"` // missing values in the input columns
	// MissingNumbers is the number of missing values in the columns that
	// are numbers, which are filled with the median of the column; missing
	// text, and missing parts of e-mail addresses and the like, are
	// encoded as empty.
	MissingNumbers int `json:"missing_numbers,omitempty"`
	// Task is the task detected from the target, or the one set in Config.
	Task nn.Task `json:"task"`
	// Classes is the number of classes (classification only).
	Classes int `json:"classes,omitempty"`
	// Balance is the share of the rarest class divided by the share every
	// class would have if all were equally frequent: 1 for balanced
	// classes, close to 0 for a rare class. Below 0.5 the classes count as
	// imbalanced.
	Balance float64 `json:"balance,omitempty"`
	// Columns describes every input column, in name order.
	Columns []ColumnProfile `json:"columns"`
	// Ignored lists the columns left out because they cannot help: IDs and
	// columns with a single value.
	Ignored []IgnoredColumn `json:"ignored,omitempty"`
	// Time is the date column that puts the records in time order for the
	// folds (see Config.TimeColumn), empty for random folds.
	Time string `json:"time,omitempty"`
	// Warnings says what may make the scores too optimistic, for example
	// date columns while the folds are random.
	Warnings []string `json:"warnings,omitempty"`
	// Outliers is the share of regression targets more than 4.5 robust
	// standard deviations (1.4826 times the median absolute deviation) from
	// the median; from 1 % on and with the metric MAE, networks also
	// compete with the Huber loss.
	Outliers float64  `json:"outliers,omitempty"`
	labels   []string // the classes, sorted
	// huber is the delta of the Huber loss in the units of the standardized
	// target: 1.345 robust standard deviations
	huber float64
}

// IgnoredColumn is a column Fit leaves out, and why.
type IgnoredColumn struct {
	// Name is the column name.
	Name string `json:"name"`
	// Reason says why it was left out, e.g. "a single value".
	Reason string `json:"reason"`
}

// ColumnProfile describes one input column.
type ColumnProfile struct {
	// Name is the column name.
	Name string `json:"name"`
	// Kind is what the values were read as.
	Kind model.Kind `json:"kind"`
	// Format is the detected format, as model.Column.Format writes it:
	// the layout of a date ("DD.MM.YYYY hh:mm"), or the decimal separator
	// and unit of a formatted number ("decimal comma, unit €").
	Format string `json:"format,omitempty"`
	// Missing is the number of missing values: for numeric columns the
	// values model.IsMissing reports, for text the blank ones.
	Missing int `json:"missing"`
	// Distinct is the number of distinct values (after normalization for
	// text: lower case, runs of other characters than letters and digits
	// collapsed to one space).
	Distinct int `json:"distinct"`
	// Integers reports whether every value of a numeric column is a whole
	// number.
	Integers bool `json:"integers,omitempty"`
	// MaxTokens is the largest number of words in a value and Tokens the
	// number of distinct words (text only).
	MaxTokens int `json:"max_tokens,omitempty"`
	Tokens    int `json:"tokens,omitempty"`
	// spaces reports whether a text value contains white space; min and max
	// are the smallest and largest value of a numeric column.
	// tags reports whether a text column looks like lists of tags.
	spaces, tags bool
	alt          map[model.Kind]bool // other kinds the values can be read as
	min, max     float64
}

// describe profiles one input column, with the kind and format model.Train
// gives it.
func describe(records []model.Record, name string, cfg Config) (ColumnProfile, error) {
	c, err := model.DetectColumn(records, name, model.Config{Kinds: cfg.Kinds, Levels: cfg.Levels, Impute: true})
	if err != nil {
		return ColumnProfile{}, fmt.Errorf("auto: %w", err)
	}
	cp := ColumnProfile{Name: name, Kind: c.Kind, Format: c.Format(), min: math.Inf(1), max: math.Inf(-1)}
	if alternative(c) {
		// the other readings of the values, which auto compares
		cp.alt = map[model.Kind]bool{}
		for _, k := range []model.Kind{model.Numeric, model.Vector} {
			a, err := model.DetectColumn(records, name, model.Config{Kinds: map[string]model.Kind{name: k}, Impute: true})
			cp.alt[k] = err == nil && (k != model.Numeric || !slices.ContainsFunc(records, func(r model.Record) bool {
				_, err := a.Parse(r[name])
				return err != nil && !model.IsMissing(r[name])
			}))
		}
	}
	values, tokens := map[string]bool{}, map[string]bool{}
	cp.Integers = c.Kind == model.Numeric
	for _, r := range records {
		v := r[name]
		if c.Kind != model.Categorical {
			if model.IsMissing(v) {
				cp.Missing++
				continue
			}
			values[strings.TrimSpace(v)] = true
			f, err := c.Parse(v)
			if err != nil {
				continue
			}
			cp.min, cp.max = min(cp.min, f), max(cp.max, f)
			if f != math.Trunc(f) {
				cp.Integers = false
			}
			continue
		}
		// only blank text is missing: NA or None may be a category
		if strings.TrimSpace(v) == "" {
			cp.Missing++
		}
		words := strings.FieldsFunc(strings.ToLower(v), func(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsDigit(r) })
		values[strings.Join(words, " ")] = true
		cp.MaxTokens = max(cp.MaxTokens, len(words))
		cp.spaces = cp.spaces || strings.ContainsFunc(strings.TrimSpace(v), unicode.IsSpace)
		for _, w := range words {
			tokens[w] = true
		}
	}
	delete(values, "")
	cp.Distinct, cp.Tokens = len(values), len(tokens)
	if c.Kind == model.Categorical {
		raw := make([]string, len(records))
		for i, r := range records {
			raw[i] = r[name]
		}
		cp.tags = encoders.LooksLikeTags(raw)
	}
	return cp, nil
}

// minIDRows is the number of values from which a column whose values are
// all different counts as an ID.
const minIDRows = 20

// useless returns why a column cannot help a model, or "": it has a single
// value, or it is an ID (text without spaces, almost every value
// different) or a running number.
func useless(c ColumnProfile, rows int) string {
	n := rows - c.Missing
	switch {
	case c.Distinct == 0:
		return "no values"
	case c.Distinct == 1:
		return "a single value"
	case n < minIDRows:
		return ""
	case c.Kind == model.Categorical && !c.spaces && float64(c.Distinct) >= 0.99*float64(n):
		return "every value is different, like an ID"
	case c.Kind == model.Numeric && c.Integers && c.Distinct == n && c.max-c.min+1 <= 1.1*float64(n):
		return "a running number, like an ID"
	}
	return ""
}

// Imbalanced reports whether the rarest class has less than half the share
// it would have with balanced classes.
func (p Profile) Imbalanced() bool { return p.Task == nn.Classification && p.Balance < 0.5 }

// HasOutliers reports whether at least 1 % of the targets of a regression
// are outliers (see Outliers).
func (p Profile) HasOutliers() bool { return p.Task == nn.Regression && p.Outliers >= 0.01 }

// outliers sets Outliers and the Huber delta from the regression targets.
func (p *Profile) outliers(records []model.Record, target string) {
	ys := make([]float64, len(records))
	var mean float64
	for i, r := range records {
		ys[i], _ = strconv.ParseFloat(strings.TrimSpace(r[target]), 64)
		mean += ys[i] / float64(len(ys))
	}
	var variance float64
	for _, y := range ys {
		variance += (y - mean) * (y - mean) / float64(len(ys))
	}
	sorted := slices.Clone(ys)
	slices.Sort(sorted)
	median := quantile(sorted, 0.5)
	dev := make([]float64, len(ys))
	for i, y := range ys {
		dev[i] = math.Abs(y - median)
	}
	slices.Sort(dev)
	robust := 1.4826 * quantile(dev, 0.5)
	if robust == 0 || variance == 0 {
		return // most targets are equal: no scale to measure outliers on
	}
	far := 0
	for _, d := range dev {
		if d > 4.5*robust {
			far++
		}
	}
	p.Outliers = float64(far) / float64(len(ys))
	p.huber = 1.345 * robust / math.Sqrt(variance)
}

// quantile returns the quantile q of sorted values, interpolated.
func quantile(sorted []float64, q float64) float64 {
	pos := q * float64(len(sorted)-1)
	lo := int(pos)
	if lo+1 >= len(sorted) {
		return sorted[len(sorted)-1]
	}
	return sorted[lo] + (pos-float64(lo))*(sorted[lo+1]-sorted[lo])
}

func parseNumber(s string) bool {
	f, err := strconv.ParseFloat(strings.TrimSpace(s), 64)
	return err == nil && !math.IsNaN(f) && !math.IsInf(f, 0)
}

// profile describes the records and returns the record indices grouped by
// class (one group for regression), every group shuffled with the seed.
func profile(records []model.Record, cfg Config) (Profile, [][]int, error) {
	p := Profile{Rows: len(records)}
	if len(records) < 2*cfg.Folds {
		return p, nil, fmt.Errorf("auto: %d records are too few for %d folds", len(records), cfg.Folds)
	}
	names := map[string]bool{}
	distinct := map[string]bool{}
	numericTarget := true
	for i, r := range records {
		for k := range r {
			names[k] = true
		}
		v, ok := r[cfg.Target]
		v = strings.TrimSpace(v)
		if !ok || v == "" {
			return p, nil, fmt.Errorf("auto: record %d has no target %q", i, cfg.Target)
		}
		distinct[v] = true
		numericTarget = numericTarget && parseNumber(v)
	}
	switch cfg.Task {
	case Classification:
		p.Task = nn.Classification
	case Regression:
		p.Task = nn.Regression
		if !numericTarget {
			return p, nil, fmt.Errorf("auto: regression needs a numeric target %q", cfg.Target)
		}
	default:
		p.Task = nn.Classification
		if numericTarget && len(distinct) > 20 {
			p.Task = nn.Regression
		}
	}

	// input columns: numeric if every non-missing value is a number
	var cols []string
	for n := range names {
		if n != cfg.Target && !slices.Contains(cfg.Ignore, n) {
			cols = append(cols, n)
		}
	}
	slices.Sort(cols)
	if len(cols) == 0 {
		return p, nil, errors.New("auto: no input columns")
	}
	for _, c := range cols {
		cp, err := describe(records, c, cfg)
		if err != nil {
			return p, nil, err
		}
		_, kept := cfg.Kinds[c]
		_, ordered := cfg.Levels[c]
		if _, ok := cfg.Encodings[c]; !kept && !ordered && !ok {
			if why := useless(cp, len(records)); why != "" {
				p.Ignored = append(p.Ignored, IgnoredColumn{c, why})
				continue
			}
		}
		p.Missing += cp.Missing
		if !text(cp.Kind) {
			p.MissingNumbers += cp.Missing
		}
		switch cp.Kind {
		case model.Numeric:
			p.Numeric++
		case model.Date:
			p.Dates++
		case model.Duration:
			p.Durations++
		case model.Boolean:
			p.Booleans++
		case model.Ordinal:
			p.Ordinals++
		case model.Vector:
			p.Vectors++
		case model.Coordinates:
			p.Coordinates++
		case model.Email:
			p.Emails++
		case model.URL:
			p.URLs++
		case model.IP:
			p.IPs++
		case model.Phone:
			p.Phones++
		case model.PostalCode:
			p.PostalCodes++
		default:
			p.Categorical++
		}
		p.Columns = append(p.Columns, cp)
	}
	if len(p.Columns) == 0 {
		return p, nil, errors.New("auto: no input columns left: " + fmt.Sprint(p.Ignored))
	}

	// groups by class, shuffled
	rng := rand.New(rand.NewPCG(cfg.Seed, cfg.Seed^0xa070))
	if p.Task == nn.Regression {
		p.outliers(records, cfg.Target)
		g := rng.Perm(len(records))
		return p, [][]int{g}, nil
	}
	index := map[string]int{}
	var labels []string
	for v := range distinct {
		labels = append(labels, v)
	}
	slices.Sort(labels)
	for i, l := range labels {
		index[l] = i
	}
	groups := make([][]int, len(labels))
	for i, r := range records {
		c := index[strings.TrimSpace(r[cfg.Target])]
		groups[c] = append(groups[c], i)
	}
	p.Classes, p.labels = len(labels), labels
	if p.Classes < 2 {
		return p, nil, fmt.Errorf("auto: classification needs at least two classes, got %d", p.Classes)
	}
	rarest := len(records)
	for c, g := range groups {
		if len(g) < 2 {
			return p, nil, fmt.Errorf("auto: class %q has only one record; every class needs at least two", labels[c])
		}
		rarest = min(rarest, len(g))
		rng.Shuffle(len(g), func(i, j int) { g[i], g[j] = g[j], g[i] })
	}
	p.Balance = float64(rarest) / float64(len(records)) * float64(p.Classes)
	return p, groups, nil
}

// defaultMetric picks the metric for the profile.
func defaultMetric(p Profile) evaluation.Metric {
	switch {
	case p.Task == nn.Regression:
		return evaluation.RMSE
	case p.Imbalanced():
		return evaluation.BalancedAccuracy
	}
	return evaluation.Accuracy
}

// candidate is one kind and size of model.
type candidate struct {
	name, desc string
	learner    model.Learner
	// rank orders the candidates from simple to complex.
	rank  int
	apply func(*model.Config)
	// minRows is the number of records below which it cannot win.
	minRows int
	// method, members and weights describe an ensemble (learner
	// model.Combined): members are indices of candidates.
	method  model.Method
	members []int
	weights []float64
	// tuned, if set, applies the configuration the tuning adopted.
	tuned func(*model.Config)
	// oof and oofFolds pass the out-of-fold predictions of an ensemble
	// from scoreEnsemble to the search.
	oof      [][]model.Prediction
	oofFolds [][]int
	// series marks a candidate with features from the past of a record
	// (model.Config.Series); it is no member of an ensemble.
	series bool
}

// candidates returns the models that compete, from simple to complex.
func candidates(task nn.Task) []candidate {
	lin := "logistic regression"
	if task == nn.Regression {
		lin = "linear regression"
	}
	network := func(hidden ...int) func(*model.Config) {
		return func(c *model.Config) {
			c.Hidden, c.HiddenActivation = hidden, nn.Tanh
			c.Fit = nn.FitConfig{Epochs: 200}
		}
	}
	trees := func(cfg gbdt.Config) func(*model.Config) {
		return func(c *model.Config) { c.Trees = cfg }
	}
	return []candidate{
		{name: "linear", desc: lin, learner: model.Linear, rank: 0, apply: func(*model.Config) {}},
		{name: "trees-s", desc: "up to 50 trees of depth 3", learner: model.Trees, rank: 1, apply: trees(gbdt.Config{Trees: 50, MaxDepth: 3})},
		{name: "trees-m", desc: "up to 200 trees of depth 5", learner: model.Trees, rank: 2, apply: trees(gbdt.Config{Trees: 200, MaxDepth: 5})},
		{name: "network-s", desc: "network, hidden layer of 16", learner: model.Network, rank: 3, apply: network(16)},
		{name: "network-l", desc: "network, hidden layers of 64 and 32", learner: model.Network, rank: 4, apply: network(64, 32), minRows: 1000},
		{name: "trees-l", desc: "up to 800 trees of depth 8", learner: model.Trees, rank: 5,
			apply: trees(gbdt.Config{Trees: 800, MaxDepth: 8, LearningRate: 0.05}), minRows: 300},
	}
}

// gapsCandidate is trees-m with the missing values of numbers handed to the
// trees instead of the median and an indicator; it competes only if numbers
// have missing values.
func gapsCandidate() candidate {
	return candidate{name: "trees-gaps", desc: "up to 200 trees of depth 5, missing values in the trees", learner: model.Trees, rank: 2,
		apply: func(c *model.Config) { c.Trees, c.Gaps = gbdt.Config{Trees: 200, MaxDepth: 5}, model.TreeGaps }}
}

// manyCategories is the number of distinct values above which a text column
// lets the candidate trees-cats compete; with fewer, the encoders give one
// feature per value, which trees split as well.
const manyCategories = 10

// categoriesCandidate is trees-m with every text column as one code that
// the trees split by sets of categories; it competes only if a categorical
// column has more than manyCategories values. A column whose encoding Config.Encodings sets keeps
// it.
func categoriesCandidate() candidate {
	return candidate{name: "trees-cats", desc: "up to 200 trees of depth 5, categories split as sets", learner: model.Trees, rank: 2,
		apply: func(c *model.Config) {
			c.Trees, c.Categories = gbdt.Config{Trees: 200, MaxDepth: 5}, model.TreeCategories
		}}
}

// text reports whether the values of a kind are read as text, entirely or
// in parts: their missing values are not filled.
func text(k model.Kind) bool {
	switch k {
	case model.Categorical, model.Email, model.URL, model.IP, model.Phone, model.PostalCode:
		return true
	}
	return false
}

// alternative reports whether a column has a format that plain numbers or
// a list could also be read as: Unix time, postal codes, phone numbers and
// coordinates.
func alternative(c model.Column) bool {
	switch c.Kind {
	case model.PostalCode, model.Phone, model.Coordinates:
		return true
	case model.Date:
		return strings.HasPrefix(c.Format(), "Unix")
	}
	return false
}
