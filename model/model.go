package model

import (
	"errors"
	"fmt"
	"maps"
	"math"
	"slices"
	"strconv"
	"strings"

	"github.com/breskos/gopher-learn/encoders"
	"github.com/breskos/gopher-learn/evaluation"
	"github.com/breskos/gopher-learn/explain"
	"github.com/breskos/gopher-learn/gbdt"
	"github.com/breskos/gopher-learn/hoeffding"
	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/linear"
	"github.com/breskos/gopher-learn/nn"
)

var (
	// ErrMissing is returned when a record lacks the value of a numeric column.
	ErrMissing = errors.New("model: missing value")
	// ErrInvalid is returned when a record holds a value that cannot be used,
	// such as text in a numeric column.
	ErrInvalid = errors.New("model: invalid value")
)

// Record is one raw input row: column name to value. Columns the model does
// not use, including the target, are ignored.
type Record map[string]string

// Kind tells how a column is turned into features.
type Kind int

const (
	// Numeric columns hold numbers. They are scaled and fed to the network.
	Numeric Kind = iota
	// Categorical columns hold text such as categories, tags or short
	// phrases. They are encoded by the encoders package; unknown values are
	// allowed and encode to zeros.
	Categorical
	// Date columns hold dates, times of day or both, in the format
	// Column.Layout. A date becomes the days since the earliest training
	// date, the month, day, weekday and weekend, with month and weekday
	// also as points on a circle; a time of day becomes the hour, also on a
	// circle.
	Date
	// Duration columns hold durations such as 1:30:00, PT1H30M, 1h30m or
	// 2 days; they become seconds.
	Duration
	// Boolean columns hold yes or no in words such as true/false, yes/no,
	// y/n or ja/nein; they become 1 or 0.
	Boolean
	// Ordinal columns hold levels of an order, such as low/medium/high,
	// S/M/L/XL or never/sometimes/always, listed in Column.Levels; a level
	// becomes its position in the order.
	Ordinal
	// Vector columns hold lists of Column.Size numbers, such as embeddings
	// ([0.12, -0.5, 0.33] or 0.12;-0.5;0.33); every number becomes a
	// feature.
	Vector
	// Coordinates columns hold a latitude and a longitude in decimal
	// degrees (52.52, 13.405 or 52.52° N, 13.405° E); they become both
	// numbers and the point on the unit sphere, on which near places are
	// near.
	Coordinates
	// Email columns hold e-mail addresses; they become the domain and the
	// top-level domain (encoded) and whether the domain is a free mail
	// provider. The rest of the address is dropped.
	Email
	// URL columns hold web addresses (https://… or www.…); they become the
	// host, the top-level domain and the first segment of the path
	// (encoded), the depth of the path and whether it is https. The query
	// is dropped.
	URL
	// IP columns hold IPv4 or IPv6 addresses; they become the network (the
	// /24 or /48, encoded), whether it is IPv6 and whether it is a private
	// address.
	IP
	// Phone columns hold phone numbers; they become the country calling
	// code (0 for national numbers) and the first three digits after it
	// (encoded), roughly the area or mobile network. The rest is dropped.
	Phone
	// PostalCode columns hold postal codes; they become the code, its first
	// character (the region) and its first two characters (encoded), so a
	// code is never taken for an amount.
	PostalCode
)

// lastKind is the highest valid Kind.
const lastKind = PostalCode

var kindNames = [...]string{"numeric", "categorical", "date", "duration", "boolean", "ordinal", "vector", "coordinates", "email", "url", "ip", "phone", "postal-code"}

// String returns the name of the kind.
func (k Kind) String() string {
	if k < 0 || int(k) >= len(kindNames) {
		return fmt.Sprintf("Kind(%d)", int(k))
	}
	return kindNames[k]
}

// MarshalText implements encoding.TextMarshaler.
func (k Kind) MarshalText() ([]byte, error) {
	if k < 0 || int(k) >= len(kindNames) {
		return nil, fmt.Errorf("model: invalid kind %d", int(k))
	}
	return []byte(kindNames[k]), nil
}

// UnmarshalText implements encoding.TextUnmarshaler.
func (k *Kind) UnmarshalText(b []byte) error {
	i := slices.Index(kindNames[:], string(b))
	if i < 0 {
		return fmt.Errorf("model: unknown kind %q", b)
	}
	*k = Kind(i)
	return nil
}

// Column is an input column of a model.
type Column struct {
	// Name is the column name in the records.
	Name string `json:"name"`
	// Kind is what the values are read as.
	Kind Kind `json:"kind"`
	// Layout is the format of a Date column, as for time.Parse.
	Layout string `json:"layout,omitempty"`
	// Origin is the earliest date of a Date column in the training data,
	// in seconds since 1970; the first feature counts the days since then.
	Origin float64 `json:"origin,omitempty"`
	// Decimal and Unit describe a formatted Numeric column: Decimal is the
	// decimal separator ("." or ","; the other one and spaces separate
	// thousands), Unit a unit such as %, € or kg before or after the number.
	// Both are empty for plain numbers.
	Decimal string `json:"decimal,omitempty"`
	Unit    string `json:"unit,omitempty"`
	// Family is set for a Numeric column whose values carry different units
	// of one quantity, such as 500 g and 1,2 kg: "mass", "length", "volume",
	// "data", "power", "energy", "voltage", "current", "frequency" or
	// "speed". Every value is converted to Unit, the base unit of the
	// family (g, m, l, b, w, wh, v, a, hz, m/s).
	Family string `json:"family,omitempty"`
	// Levels are the levels of an Ordinal column from lowest to highest,
	// in lower case with runs of other characters than letters and digits
	// collapsed to one space.
	Levels []string `json:"levels,omitempty"`
	// Size is the number of numbers in every value of a Vector column.
	Size int `json:"size,omitempty"`
	// Fills replaces a missing value of a Vector column, one number per
	// position, or of a Coordinates column, latitude and longitude (the
	// medians in the training data); nil means a missing value is an error.
	// Fill is not used for them.
	Fills []float64 `json:"fills,omitempty"`
	// Fill replaces a missing value of a column that is a single number
	// (see IsMissing), as a value of Column.Parse;
	// nil means a missing value is an error. Train sets it to the median of
	// the column with Config.Impute.
	Fill *float64 `json:"fill,omitempty"`
	// Indicator adds a feature right after the features of a column that
	// is not text (see Kind), 1 if the value was missing and 0 otherwise. Train sets it for
	// columns with missing values in the training data, so a model can learn
	// from the fact that a value is missing.
	Indicator bool `json:"indicator,omitempty"`
	// Gaps turns a missing value into missing features (NaN) instead of a
	// fill value, for gradient-boosted trees that learn the side of missing
	// values per split. Train sets it with Config.Gaps TreeGaps; it excludes
	// Fill, Fills and Indicator.
	Gaps bool `json:"gaps,omitempty"`
	// Codes are the categories of a categorical column whose trees split
	// by sets of categories (Config.Categories TreeCategories), the most
	// frequent first: a value becomes its position, a category not among
	// them len(Codes), a blank value NaN. Nil means the column goes through
	// the encoders.
	Codes []string `json:"codes,omitempty"`
}

// coded reports whether a categorical column goes to the trees as codes.
func (c Column) coded() bool { return c.Kind == Categorical && c.Codes != nil }

// numericPart reports whether the features of a column come before the
// encoded ones (and are scaled): all but the columns of the encoders.
func (c Column) numericPart() bool { return c.Kind != Categorical || c.Codes != nil }

// code returns the code of a value of a coded column.
func (c Column) code(s string) float64 {
	s = strings.TrimSpace(s)
	if s == "" {
		return math.NaN()
	}
	if i := slices.Index(c.Codes, s); i >= 0 {
		return float64(i)
	}
	return float64(len(c.Codes))
}

// missingTokens are the values IsMissing treats as missing besides an empty
// string, compared without case.
var missingTokens = []string{"na", "n/a", "nan", "null", "none", "?"}

// IsMissing reports whether a value counts as missing for imputation: an
// empty or blank string, or one of NA, N/A, NaN, null, None and ? (in any
// case).
func IsMissing(s string) bool {
	s = strings.TrimSpace(s)
	return s == "" || slices.Contains(missingTokens, strings.ToLower(s))
}

// Prediction is the result of Predict.
type Prediction struct {
	// Label is the predicted class (classification only).
	Label string `json:"label,omitempty"`
	// Scores maps every class to its network output (classification only).
	Scores map[string]float64 `json:"scores,omitempty"`
	// Value is the predicted value in the units of the target (regression only).
	Value float64 `json:"value,omitempty"`
	// Interval is the predicted range of the target for a model trained
	// with Config.Intervals (regression networks only), nil otherwise.
	Interval *Interval `json:"interval,omitempty"`
	// Replaced counts the trees of a forest that Learn replaced after a
	// drift on this record (learner Forest only); a sign that the data
	// changed.
	Replaced int `json:"replaced,omitempty"`
}

// Model turns raw records into predictions. The number features of the
// columns that are not categorical come first in the feature vector, in
// column order and each followed by its missing-value indicator if it has
// one, followed by the encodings of the categorical columns and of the text
// parts of e-mail addresses, URLs and the other kinds with parts.
type Model struct {
	// Task is classification or regression.
	Task nn.Task `json:"task"`
	// Target is the name of the predicted column.
	Target string `json:"target"`
	// Columns lists the input columns in alphabetical order, with how
	// each one is read.
	Columns []Column `json:"columns"`
	// Encoder encodes the categorical columns; nil without any.
	Encoder *encoders.Encoder `json:"encoder,omitempty"`
	// Scaler scales the numeric columns; nil without numeric columns or
	// with scaling turned off.
	Scaler *learn.Scaler `json:"scaler,omitempty"`
	// TargetScaler maps regression targets to the range the network
	// learned; nil for classification.
	TargetScaler *learn.Scaler `json:"target_scaler,omitempty"`
	// Network, Trees, Linear (linear regression), Logistic (logistic
	// regression) or Ensemble makes the predictions; a model has exactly
	// one. An ensemble has no Encoder or Scaler of its own: its members
	// encode the records, and Columns lists the columns of all of them.
	Network  *nn.Network        `json:"network,omitempty"`
	Trees    *gbdt.Model        `json:"trees,omitempty"`
	Linear   *linear.Regression `json:"linear,omitempty"`
	Logistic *linear.Logistic   `json:"logistic,omitempty"`
	Forest   *hoeffding.Forest  `json:"forest,omitempty"`
	Ensemble *Ensemble          `json:"ensemble,omitempty"`
	// Calibration, if set, maps the class scores to calibrated
	// probabilities when the model predicts (see TrainCalibrated).
	Calibration *Calibration `json:"calibration,omitempty"`
	// Threshold, if set, decides the label of a binary classifier: the
	// positive class if its score, after calibration, is at least the
	// threshold (see ChooseThreshold). The scores stay as they are.
	Threshold *Threshold `json:"threshold,omitempty"`
	// Intervals holds the two quantile levels of Prediction.Interval of a
	// regression model trained with Config.Intervals: a network has two
	// more outputs for them, trees have the tree models Bounds. Nil
	// without intervals.
	Intervals []float64 `json:"intervals,omitempty"`
	// Bounds are the quantile tree models of the levels Intervals, for the
	// learner Trees.
	Bounds []*gbdt.Model `json:"bounds,omitempty"`
	// Means is the mean of every encoded feature over the training records,
	// weighted like them: the reference Explain replaces the features of a
	// column with to see what it contributes. Models saved before v0.15
	// have none.
	Means []float64 `json:"means,omitempty"`
	// Series computes features from the past of a record (Config.Series);
	// nil without.
	Series *Series `json:"series,omitempty"`
}

// Learner returns the kind of learner that makes the predictions.
func (m *Model) Learner() Learner {
	switch {
	case m.Trees != nil:
		return Trees
	case m.Linear != nil || m.Logistic != nil:
		return Linear
	case m.Ensemble != nil:
		return Combined
	case m.Forest != nil:
		return Forest
	}
	return Network
}

// Labels returns the classes of a classification model.
func (m *Model) Labels() []string { return slices.Clone(m.labels()) }

func (m *Model) labels() []string {
	switch {
	case m.Trees != nil:
		return m.Trees.Labels
	case m.Logistic != nil:
		return m.Logistic.Labels
	case m.Linear != nil:
		return nil
	case m.Ensemble != nil:
		return m.Ensemble.Members[0].labels()
	case m.Forest != nil:
		if m.Task != nn.Classification {
			return nil
		}
		return m.Forest.Config.Tree.Labels
	}
	return m.Network.Labels
}

// inputs returns the number of features the learner expects.
func (m *Model) inputs() int {
	switch {
	case m.Trees != nil:
		return m.Trees.Inputs
	case m.Logistic != nil:
		return len(m.Logistic.Weights[0])
	case m.Linear != nil:
		return len(m.Linear.Weights)
	case m.Forest != nil:
		return m.Forest.Config.Tree.Inputs
	}
	return m.Network.InputSize()
}

// learners returns the number of learners the model holds.
func (m *Model) learners() int {
	n := 0
	for _, set := range []bool{m.Network != nil, m.Trees != nil, m.Linear != nil, m.Logistic != nil, m.Ensemble != nil, m.Forest != nil} {
		if set {
			n++
		}
	}
	return n
}

// encoded returns the keys under which the encoder encodes the column: its
// name for a categorical column, one key per text part for a kind with
// parts, none for the others.
func (c Column) encoded() []string {
	if c.coded() {
		return nil
	}
	if c.Kind == Categorical {
		return []string{c.Name}
	}
	var keys []string
	for _, p := range textParts(c.Kind) {
		keys = append(keys, partKey(c.Name, p.name))
	}
	return keys
}

// numericCount returns the number of features of the columns that are not
// categorical, missing-value indicators included.
func (m *Model) numericCount() int {
	n := 0
	for _, c := range m.Columns {
		if c.numericPart() {
			n += c.width()
		}
	}
	return n
}

// width returns the length of the encoded feature vector.
func (m *Model) width() (int, error) {
	w := m.numericCount()
	for _, c := range m.Columns {
		for _, key := range c.encoded() {
			if m.Encoder == nil {
				return 0, fmt.Errorf("model: %v column %q without encoder", c.Kind, c.Name)
			}
			d, ok := m.Encoder.Dimensions[key]
			if !ok || d.Model == nil {
				return 0, fmt.Errorf("model: column %q is not fitted", key)
			}
			w += d.Model.Dimensions()
		}
	}
	return w, nil
}

// Validate checks that the parts of the model fit together, e.g. after
// decoding.
func (m *Model) Validate() error {
	if err := m.validate(); err != nil {
		return err
	}
	if m.Series != nil {
		if err := m.Series.validate(); err != nil {
			return err
		}
		for _, n := range m.Series.Names() {
			if !slices.ContainsFunc(m.Columns, func(c Column) bool { return c.Name == n }) {
				return fmt.Errorf("model: Series feature %q is not a column", n)
			}
		}
	}
	if (m.Calibration != nil || m.Threshold != nil) && m.Task != nn.Classification {
		return errors.New("model: calibration and threshold need classification")
	}
	if m.Calibration != nil {
		if err := m.Calibration.validate(m.labels()); err != nil {
			return err
		}
	}
	if m.Threshold != nil {
		return m.Threshold.validate(m.labels())
	}
	return nil
}

func (m *Model) validate() error {
	switch {
	case m.learners() != 1:
		return errors.New("model: needs exactly one of network, trees, linear or logistic regression, a forest, or an ensemble")
	case m.Ensemble != nil:
		if m.Encoder != nil || m.Scaler != nil || m.TargetScaler != nil {
			return errors.New("model: an ensemble has no encoder or scalers of its own")
		}
		if err := m.Ensemble.validate(m.Task, m.Target, m.Columns); err != nil {
			return err
		}
	case m.Trees != nil:
		if err := m.Trees.Validate(); err != nil {
			return err
		}
		if m.Trees.Task != m.Task || m.TargetScaler != nil {
			return errors.New("model: trees have another task or a target scaler")
		}
	case m.Linear != nil:
		if err := m.Linear.Validate(); err != nil {
			return err
		}
		if m.Task != nn.Regression || m.TargetScaler != nil {
			return errors.New("model: linear regression needs the task regression and no target scaler")
		}
	case m.Logistic != nil:
		if err := m.Logistic.Validate(); err != nil {
			return err
		}
		if m.Task != nn.Classification || m.TargetScaler != nil {
			return errors.New("model: logistic regression needs the task classification and no target scaler")
		}
	case m.Forest != nil:
		if m.Forest.Config.Tree.Task != m.Task || m.TargetScaler != nil || m.Intervals != nil {
			return errors.New("model: the forest has another task, or the model a target scaler or intervals")
		}
	default:
		if err := m.Network.Validate(); err != nil {
			return err
		}
	}
	if len(m.Columns) == 0 {
		return errors.New("model: no columns")
	}
	seen := make(map[string]bool, len(m.Columns))
	for _, c := range m.Columns {
		if c.Kind < Numeric || c.Kind > lastKind {
			return fmt.Errorf("model: column %q has invalid kind %v", c.Name, c.Kind)
		}
		switch {
		case c.Kind == Date && c.Layout == "":
			return fmt.Errorf("model: date column %q has no layout", c.Name)
		case c.Kind != Date && (c.Layout != "" || c.Origin != 0):
			return fmt.Errorf("model: column %q has a date layout but is %v", c.Name, c.Kind)
		case c.Decimal != "" && c.Decimal != "." && c.Decimal != ",":
			return fmt.Errorf("model: column %q has invalid decimal separator %q", c.Name, c.Decimal)
		case c.Kind != Numeric && (c.Decimal != "" || c.Unit != ""):
			return fmt.Errorf("model: column %q has a number format but is %v", c.Name, c.Kind)
		case c.Kind == Ordinal && len(c.Levels) < 2:
			return fmt.Errorf("model: ordinal column %q needs at least two levels", c.Name)
		case c.Kind != Ordinal && c.Levels != nil:
			return fmt.Errorf("model: column %q has levels but is %v", c.Name, c.Kind)
		case c.Kind == Vector && c.Size < 1:
			return fmt.Errorf("model: vector column %q has no size", c.Name)
		case c.Kind != Vector && c.Size != 0:
			return fmt.Errorf("model: column %q has a vector size but is %v", c.Name, c.Kind)
		case c.Kind != Vector && c.Kind != Coordinates && c.Fills != nil:
			return fmt.Errorf("model: column %q has fills but is %v", c.Name, c.Kind)
		case c.Kind == Vector && (c.Fill != nil || c.Fills != nil && len(c.Fills) != c.Size):
			return fmt.Errorf("model: vector column %q needs one fill value per position", c.Name)
		case c.Kind == Coordinates && (c.Fill != nil || c.Fills != nil && len(c.Fills) != 2):
			return fmt.Errorf("model: coordinates column %q needs two fill values", c.Name)
		case c.Family != "" && (c.Kind != Numeric || familyOf(c.Family) < 0 || unitFamilies[max(familyOf(c.Family), 0)].base != c.Unit):
			return fmt.Errorf("model: column %q has an invalid unit family %q", c.Name, c.Family)
		}
		if c.Kind == Ordinal {
			for i, l := range c.Levels {
				if l == "" || slices.Contains(c.Levels[:i], l) {
					return fmt.Errorf("model: ordinal column %q has an empty or repeated level %q", c.Name, l)
				}
			}
		}
		for _, f := range c.Fills {
			if math.IsNaN(f) || math.IsInf(f, 0) {
				return fmt.Errorf("model: column %q has an invalid fill value", c.Name)
			}
		}
		if seen[c.Name] || c.Name == m.Target {
			return fmt.Errorf("model: duplicate column %q", c.Name)
		}
		if (c.Kind == Categorical || splitKind(c.Kind)) && (c.Fill != nil || c.Indicator) {
			return fmt.Errorf("model: %v column %q has a fill value or indicator", c.Kind, c.Name)
		}
		if c.Fill != nil && (math.IsNaN(*c.Fill) || math.IsInf(*c.Fill, 0)) {
			return fmt.Errorf("model: column %q has an invalid fill value", c.Name)
		}
		if c.Gaps && (c.Kind == Categorical || splitKind(c.Kind) || c.Fill != nil || c.Fills != nil || c.Indicator) {
			return fmt.Errorf("model: column %q has gaps with a fill value or indicator, or is %v", c.Name, c.Kind)
		}
		if c.Gaps && m.Trees == nil && m.Ensemble == nil {
			return fmt.Errorf("model: column %q has gaps, which only trees take", c.Name)
		}
		if c.Codes != nil {
			switch {
			case c.Kind != Categorical:
				return fmt.Errorf("model: column %q has codes but is %v", c.Name, c.Kind)
			case m.Trees == nil && m.Ensemble == nil:
				return fmt.Errorf("model: column %q has codes, which only trees take", c.Name)
			case len(c.Codes) == 0 || len(c.Codes) > maxCodes || slices.Contains(c.Codes, "") || len(slices.Compact(slices.Sorted(slices.Values(c.Codes)))) != len(c.Codes):
				return fmt.Errorf("model: column %q needs 1 to %d different, non-empty codes", c.Name, maxCodes)
			}
		}
		seen[c.Name] = true
	}
	if m.Ensemble != nil {
		return nil // the members checked their columns
	}
	w, err := m.width()
	if err != nil {
		return err
	}
	if w != m.inputs() {
		return fmt.Errorf("%w: model encodes %d features, the learner expects %d", nn.ErrDimension, w, m.inputs())
	}
	if m.Scaler != nil {
		if err := m.Scaler.Validate(); err != nil {
			return err
		}
		if m.Scaler.Size() != m.numericCount() {
			return fmt.Errorf("%w: scaler for %d features, model has %d numeric features", nn.ErrDimension, m.Scaler.Size(), m.numericCount())
		}
	}
	if err := m.validateBounds(); err != nil {
		return err
	}
	if m.Means != nil {
		w, err := m.width()
		if err != nil {
			return err
		}
		if len(m.Means) != w {
			return fmt.Errorf("%w: %d means for %d features", nn.ErrDimension, len(m.Means), w)
		}
		for _, v := range m.Means {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				return errors.New("model: invalid feature mean")
			}
		}
	}
	if m.Network == nil {
		if m.Intervals != nil && m.Trees == nil {
			return errors.New("model: intervals need a regression network or trees")
		}
		return nil
	}
	switch m.Task {
	case nn.Classification:
		if len(m.Network.Labels) != m.Network.OutputSize() || m.TargetScaler != nil {
			return errors.New("model: classification network needs one label per output and no target scaler")
		}
	case nn.Regression:
		if m.Network.OutputSize() != 1+len(m.Intervals) {
			return fmt.Errorf("model: regression network has %d outputs, want %d", m.Network.OutputSize(), 1+len(m.Intervals))
		}
		if m.TargetScaler != nil {
			if err := m.TargetScaler.Validate(); err != nil {
				return err
			}
			if m.TargetScaler.Size() != 1 {
				return errors.New("model: target scaler must have one feature")
			}
		}
	default:
		return fmt.Errorf("model: invalid task %v", m.Task)
	}
	return nil
}

// parseNumber parses a numeric value; it rejects NaN and infinity.
func parseNumber(s string) (float64, bool) {
	f, err := strconv.ParseFloat(strings.TrimSpace(s), 64)
	if err != nil || math.IsNaN(f) || math.IsInf(f, 0) {
		return 0, false
	}
	return f, true
}

// numeric returns the features of the columns that are not categorical, in
// column order, each followed by its missing-value indicator if it has one.
func (m *Model) numeric(r Record) ([]float64, error) {
	out := make([]float64, 0, m.numericCount())
	for _, c := range m.Columns {
		if !c.numericPart() {
			continue
		}
		if c.coded() {
			out = append(out, c.code(r[c.Name]))
			continue
		}
		var err error
		if out, err = c.features(out, r[c.Name]); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// Encode turns a raw record into the feature vector the network sees.
func (m *Model) Encode(r Record) ([]float64, error) {
	if m.Ensemble != nil {
		return nil, errors.New("model: an ensemble has no single encoding; its members encode the records")
	}
	if m.Series != nil {
		for _, n := range m.Series.names {
			if _, ok := r[n]; !ok {
				return nil, fmt.Errorf("%w: column %q comes from the past of the record: predict with a History or PredictSeries", ErrHistory, n)
			}
		}
	}
	v, err := m.numeric(r)
	if err != nil {
		return nil, err
	}
	if m.Scaler != nil {
		if v, err = m.Scaler.Transform(v); err != nil {
			return nil, err
		}
	}
	var one, oneText [1]string // a categorical column without allocating
	for _, c := range m.Columns {
		var keys []string
		switch {
		case c.Kind == Categorical && !c.coded():
			one[0] = c.Name
			keys = one[:]
		default:
			keys = c.encoded()
		}
		if len(keys) == 0 {
			continue
		}
		if m.Encoder == nil {
			return nil, fmt.Errorf("model: %v column %q without encoder", c.Kind, c.Name)
		}
		oneText[0] = r[c.Name]
		texts := oneText[:]
		if splitKind(c.Kind) {
			var ok bool
			if _, texts, ok = c.splitValue(r[c.Name]); !ok {
				return nil, fmt.Errorf("%w: column %q: %q is not %s", ErrInvalid, c.Name, r[c.Name], c.describe())
			}
		}
		for i, key := range keys {
			e, err := m.Encoder.EncodeString(key, texts[i])
			if err != nil {
				return nil, err
			}
			v = append(v, e...)
		}
	}
	return v, nil
}

// Predict encodes a raw record and runs the learner.
func (m *Model) Predict(r Record) (Prediction, error) {
	p, err := m.predict(r)
	if err != nil {
		return p, err
	}
	return m.finish(p)
}

// finish calibrates a prediction and applies the threshold.
func (m *Model) finish(p Prediction) (Prediction, error) {
	if c := m.Calibration; c != nil {
		if err := c.check(m.labels()); err != nil {
			return Prediction{}, err
		}
		c.apply(&p)
	}
	if t := m.Threshold; t != nil {
		if err := t.validate(m.labels()); err != nil {
			return Prediction{}, err
		}
		t.apply(&p, m.labels())
	}
	return p, nil
}

// predict returns the prediction before calibration.
func (m *Model) predict(r Record) (Prediction, error) {
	if m.Ensemble != nil {
		return m.Ensemble.predict(r)
	}
	x, err := m.Encode(r)
	if err != nil {
		return Prediction{}, err
	}
	return m.predictEncoded(x)
}

// predictEncoded runs the learner of a model that is no ensemble on an
// encoded record, before calibration.
func (m *Model) predictEncoded(x []float64) (Prediction, error) {
	switch {
	case m.Trees != nil:
		return m.predictTrees(x)
	case m.Linear != nil:
		v, err := m.Linear.Predict(x)
		return Prediction{Value: v}, err
	case m.Logistic != nil:
		p, err := m.Logistic.Probabilities(x)
		if err != nil {
			return Prediction{}, err
		}
		return scores(m.Logistic.Labels, p), nil
	case m.Forest != nil:
		out, err := m.Forest.Predict(x)
		if err != nil {
			return Prediction{}, err
		}
		if m.Task == nn.Regression {
			return Prediction{Value: out[0]}, nil
		}
		return scores(m.Forest.Config.Tree.Labels, out), nil
	}
	out, err := m.Network.Predict(x)
	if err != nil {
		return Prediction{}, err
	}
	if m.Task == nn.Regression {
		values := out
		if m.TargetScaler != nil {
			values = make([]float64, len(out))
			for i, v := range out {
				inv, err := m.TargetScaler.Inverse([]float64{v})
				if err != nil {
					return Prediction{}, err
				}
				values[i] = inv[0]
			}
		}
		p := Prediction{Value: values[0]}
		if len(values) == 3 {
			// the quantiles are learned apart and may cross
			p.Interval = &Interval{Low: min(values[1], values[2]), High: max(values[1], values[2])}
		}
		return p, nil
	}
	return scores(m.Network.Labels, out), nil
}

func (m *Model) predictTrees(x []float64) (Prediction, error) {
	if m.Task == nn.Regression {
		v, err := m.Trees.Predict(x)
		if err != nil || m.Bounds == nil {
			return Prediction{Value: v}, err
		}
		var b [2]float64
		for i, q := range m.Bounds {
			if b[i], err = q.Predict(x); err != nil {
				return Prediction{}, err
			}
		}
		return Prediction{Value: v, Interval: &Interval{Low: min(b[0], b[1]), High: max(b[0], b[1])}}, nil
	}
	p, err := m.Trees.Probabilities(x)
	if err != nil {
		return Prediction{}, err
	}
	return scores(m.Trees.Labels, p), nil
}

// scores returns the classification prediction for the class scores p.
func scores(labels []string, p []float64) Prediction {
	pred := Prediction{Label: labels[nn.ArgMax(p)], Scores: make(map[string]float64, len(p))}
	for i, l := range labels {
		pred.Scores[l] = p[i]
	}
	return pred
}

// Evaluate predicts every record and compares the result with its target
// value. For regression, threshold is the largest error that counts as
// correct; it is ignored for classification.
func (m *Model) Evaluate(records []Record, threshold float64) (*evaluation.Evaluation, error) {
	preds := make([]Prediction, len(records))
	for i, r := range records {
		var err error
		if preds[i], err = m.Predict(r); err != nil {
			return nil, fmt.Errorf("model: record %d: %w", i, err)
		}
	}
	return m.EvaluatePredictions(records, preds, threshold)
}

// EvaluatePredictions compares predictions made for records, one per
// record, with their target values, like Evaluate, for predictions that
// were already made, by this model or one with the same task, target and
// classes.
func (m *Model) EvaluatePredictions(records []Record, preds []Prediction, threshold float64) (*evaluation.Evaluation, error) {
	if len(preds) != len(records) {
		return nil, fmt.Errorf("model: %d predictions for %d records", len(preds), len(records))
	}
	labels := m.labels()
	e := evaluation.New(m.Task, labels)
	e.Threshold = threshold
	for i, r := range records {
		p := preds[i]
		actual, ok := r[m.Target]
		if !ok {
			return nil, fmt.Errorf("model: record %d: %w: target %q", i, ErrMissing, m.Target)
		}
		if m.Task == nn.Regression {
			y, ok := parseNumber(actual)
			if !ok {
				return nil, fmt.Errorf("model: record %d: %w: target %q is not a number", i, ErrInvalid, actual)
			}
			e.AddRegression(y, p.Value)
			continue
		}
		c := slices.Index(labels, strings.TrimSpace(actual))
		if c < 0 {
			return nil, fmt.Errorf("model: record %d: %w: unknown class %q", i, ErrInvalid, actual)
		}
		scores := make([]float64, len(labels))
		for j, l := range labels {
			scores[j] = p.Scores[l]
		}
		e.Add(labels[c], p.Label)
		if err := e.AddScores(scores, c); err != nil {
			return nil, err
		}
	}
	return e, nil
}

// Importance computes the permutation importance of every input column on
// records with targets, most important first: the values of one column are
// shuffled across the records and the loss of quality is measured. Use
// records the model was not trained on. Numeric and categorical columns are
// treated alike, so the importance of a categorical column covers all of
// its encoded features.
func (m *Model) Importance(records []Record, cfg explain.Config) ([]explain.Importance, error) {
	if len(records) < 2 {
		return nil, errors.New("model: need at least two records")
	}
	metric := cfg.Metric
	if metric.Value == nil {
		metric = evaluation.Accuracy
		if m.Task == nn.Regression {
			metric = evaluation.RMSE
		}
	}
	names := make([]string, len(m.Columns))
	for j, c := range m.Columns {
		names[j] = c.Name
	}
	// every worker shuffles the values of its own copy of the records
	newScore := func() explain.ScoreFunc {
		shuffled := make([]Record, len(records))
		for i, r := range records {
			shuffled[i] = maps.Clone(r)
		}
		return func(feature int, order []int) (float64, error) {
			if feature >= 0 {
				name := names[feature]
				for i := range shuffled {
					shuffled[i][name] = records[order[i]][name]
				}
				defer func() {
					for i := range shuffled {
						shuffled[i][name] = records[i][name]
					}
				}()
			}
			e, err := m.Evaluate(shuffled, cfg.RegressionThreshold)
			if err != nil {
				return 0, err
			}
			return metric.Value(e), nil
		}
	}
	return explain.PermuteParallel(names, len(records), newScore, metric, cfg)
}

// Diagnose runs the training doctor of the network on records, usually the
// training records, and the history Train returned (nil to check only the
// data and the network; see nn.Diagnose). The records are encoded as the
// network sees them, scaled and with the features of a series; a record
// that cannot be encoded is left out. Models without a network have no
// findings.
func (m *Model) Diagnose(records []Record, h *nn.History) ([]nn.Finding, error) {
	if m.Network == nil {
		return nil, nil
	}
	if m.Series != nil {
		var err error
		if records, err = m.Series.Features(records); err != nil {
			return nil, err
		}
	}
	labels := m.labels()
	var d nn.Data
	for _, r := range records {
		x, err := m.Encode(r)
		if err != nil {
			continue
		}
		var y []float64
		if len(labels) > 0 {
			i := slices.Index(labels, r[m.Target])
			if i < 0 {
				continue
			}
			y = make([]float64, len(labels))
			y[i] = 1
		}
		d.X, d.Y = append(d.X, x), append(d.Y, y)
	}
	if len(records) > 0 && len(d.X) == 0 {
		return nil, errors.New("model: no record could be encoded")
	}
	return nn.Diagnose(m.Network, h, d, m.featureLabels()...), nil
}

// featureLabels names the features of Encode by their column: "price", or
// "ordered[2]" for the third feature of a column with several; nil if the
// count does not match the network.
func (m *Model) featureLabels() []string {
	var names []string
	add := func(column string, n int) {
		for i := range n {
			if n == 1 {
				names = append(names, column)
			} else {
				names = append(names, column+"["+strconv.Itoa(i)+"]")
			}
		}
	}
	for _, c := range m.Columns {
		if !c.numericPart() {
			continue
		}
		if c.coded() {
			add(c.Name, 1)
		} else {
			add(c.Name, c.width())
		}
	}
	for _, c := range m.Columns {
		keys := c.encoded()
		if c.Kind == Categorical && !c.coded() {
			keys = []string{c.Name}
		}
		n := 0
		for _, key := range keys {
			if m.Encoder == nil {
				return nil
			}
			d, ok := m.Encoder.Dimensions[key]
			if !ok || d.Model == nil {
				return nil
			}
			n += d.Model.Dimensions()
		}
		add(c.Name, n)
	}
	if m.Network == nil || len(names) != m.Network.InputSize() {
		return nil
	}
	return names
}
