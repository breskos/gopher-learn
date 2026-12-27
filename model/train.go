package model

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"math"
	"math/rand/v2"
	"slices"
	"strings"

	"github.com/breskos/gopher-learn/encoders"
	"github.com/breskos/gopher-learn/gbdt"
	"github.com/breskos/gopher-learn/hoeffding"
	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/linear"
	"github.com/breskos/gopher-learn/nn"
)

// Learner selects what makes the predictions.
type Learner int

const (
	// Network trains a neural network (the default).
	Network Learner = iota
	// Trees trains gradient-boosted decision trees, usually the stronger
	// choice for tabular data. Numeric columns are not scaled for them.
	Trees
	// Linear trains linear regression for the task Regression and logistic
	// regression for Classification: exact or convex, fast, small and
	// interpretable baselines. They standardize internally, so numeric
	// columns are not scaled, and they train on all records.
	Linear
	// Combined is the learner of an ensemble of models (see Ensemble). It
	// is trained with TrainEnsemble, Vote or Stack, not with Train.
	Combined
	// Forest is an adaptive random forest of Hoeffding trees
	// (github.com/breskos/gopher-learn/hoeffding), a learner for streams:
	// Train feeds it the records once, in their order, and it keeps
	// learning afterwards with Model.Learn or in gopher-learn serve -learn,
	// replacing trees when the data drifts. Numeric columns are not scaled.
	Forest
)

var learnerNames = [...]string{"network", "trees", "linear", "ensemble", "forest"}

// String returns the name of the learner.
func (l Learner) String() string {
	if l < 0 || int(l) >= len(learnerNames) {
		return fmt.Sprintf("Learner(%d)", int(l))
	}
	return learnerNames[l]
}

// ParseLearner returns the learner with the given name ("network", "trees",
// "linear", "ensemble" or "forest").
func ParseLearner(name string) (Learner, error) {
	i := slices.Index(learnerNames[:], name)
	if i < 0 {
		return 0, fmt.Errorf("model: unknown learner %q", name)
	}
	return Learner(i), nil
}

// Config configures Train. Only Target is required.
type Config struct {
	// Learner is Network (the default), Trees or Linear.
	Learner Learner
	// Trees configures the trees; its Validation is set from
	// ValidationRatio.
	Trees gbdt.Config
	// Linear configures the linear regression of the learner Linear
	// (task Regression).
	Linear linear.RegressionConfig
	// Monotone constrains the predictions of the learner Trees per column:
	// +1 the prediction never falls when the column grows (all other
	// columns fixed), -1 it never rises, for example
	// {"income": +1, "debt": -1} for a credit score. For numeric, duration,
	// boolean and ordinal columns, regression and two classes (the
	// probability of the second class). Config.Trees.Monotone is set from
	// it.
	Monotone map[string]int
	// Forest configures the learner Forest; Train sets the task, the
	// inputs and the labels, zero values mean the defaults of
	// hoeffding.DefaultForestConfig.
	Forest hoeffding.ForestConfig
	// Logistic configures the logistic regression of the learner Linear
	// (task Classification).
	Logistic linear.LogisticConfig
	// Target is the column to predict.
	Target string
	// Task is Classification (the zero value) or Regression.
	Task nn.Task
	// Ignore lists columns that are not used as input, such as IDs.
	Ignore []string
	// Weight names a column with a weight per record, a number of at least
	// 0: how much the record counts in training relative to the others (2
	// like two copies). The column is not an input; a model predicts
	// without it. Every learner uses the weights, also for early stopping.
	Weight string
	// ClassWeights multiplies the weight of every record of a class, for
	// example {"fraud": 20} so that a rare class is not ignored;
	// BalancedWeights weighs every class inversely to its frequency.
	// Classification only; together with Weight both apply.
	ClassWeights map[string]float64
	// Kinds overrides the detected kind of columns. Without an entry, the
	// kind is the first that fits every value that is not missing: Numeric
	// for plain numbers, Boolean for yes/no words, Date for dates and times
	// in one of the common formats, Duration for durations and Numeric for
	// formatted numbers (1.234,56, 12 %, € 9,99, 5 kg), Vector for lists of
	// numbers of the same length, Ordinal for levels of a known order
	// (low/medium/high, S/M/L, never/sometimes/always), Email, URL, IP,
	// Phone and PostalCode for addresses, numbers and codes that are split
	// into their parts, Coordinates for latitude and longitude, otherwise
	// Categorical. Unix timestamps are a Date and plain numbers or lists a
	// PostalCode, Phone or Coordinates only in a column whose name says so.
	// For a kind set here, the format is still detected.
	Kinds map[string]Kind
	// Levels sets the order of an Ordinal column, lowest first, for orders
	// Train does not know, e.g. {"bronze", "silver", "gold"}. A column with
	// levels is Ordinal; a value that is not a level is an error.
	Levels map[string][]string
	// Encodings chooses the encoder of categorical columns. Without an
	// entry, the encoders package picks one from the data.
	Encodings map[string]encoders.Type
	// Encoder configures the encoders. Nil uses encoders.DefaultConfig.
	Encoder *encoders.Config
	// Impute fills missing values of numeric columns instead of rejecting
	// them: with the median of the column in the training data, plus an
	// indicator feature for every column that has missing values there (see
	// Column.Fill and Column.Indicator). Values such as NA or ? count as
	// missing too (see IsMissing), also when the kinds are detected. Missing
	// values of categorical columns are always allowed and encode to zeros.
	Impute bool
	// Gaps decides how the learner Trees sees missing values: MedianFill
	// (the default) fills them as Impute does, TreeGaps hands them to the
	// trees, which learn per split on which side they go (see
	// Column.Gaps). TreeGaps implies Impute.
	Gaps Gaps
	// Categories decides how the learner Trees sees categorical columns:
	// Encoders (the default) encodes them into features (see Encodings),
	// TreeCategories gives every column one feature, the code of its
	// category, which the trees split by sets of categories (see
	// Column.Codes and gbdt.Config.Categorical). A column named in
	// Encodings keeps its encoder.
	Categories Categories
	// Series adds features from the past of every record: lags, windows
	// and differences of chosen columns, the target among them, computed
	// per entity in time order (see Series). The validation records are
	// then the latest ones. Without Impute or TreeGaps the records whose
	// past is too short for a feature are left out of training. A series
	// model predicts with a History or Model.PredictSeries, which compute
	// the features of a record from the records before it.
	Series *Series
	// Scale is the method used to scale numeric columns. Default Standardize.
	Scale learn.ScaleMethod
	// NoScaling feeds numeric columns to the network unscaled.
	NoScaling bool
	// Hidden holds the sizes of the hidden layers. Nil means one layer of 32
	// neurons; an empty, non-nil slice means no hidden layer.
	Hidden []int
	// HiddenActivation is used for all hidden layers. Default Sigmoid. The
	// output layer is Softmax for classification and Linear for regression.
	HiddenActivation nn.Activation
	// Dropout, LayerNorm and Init regularize and initialize the network;
	// see nn.Config.
	Dropout   float64
	LayerNorm bool
	Init      nn.Init
	// ValidationRatio is the share of records held out to select the best
	// epoch, stratified by class. Default 0.2; negative disables validation.
	// The learner Linear has nothing to stop early and ignores it.
	ValidationRatio float64
	// Fit configures training. If Fit.Patience is zero, it is set to 10 when
	// there is validation data; a negative value disables early stopping.
	// Fit.Rand defaults to Rand. Fit.Loss trains a regression network with
	// another loss, such as nn.Huber{Delta: 1} against outliers or
	// nn.AbsoluteError{} for the median; the target is standardized first,
	// so a Huber delta is in standard deviations of the target. Losses with
	// several outputs (nn.Gaussian, nn.Quantile with several levels) do not
	// fit a model with one value; use Intervals.
	Fit nn.FitConfig
	// Intervals, two quantile levels such as {0.1, 0.9}, makes a regression
	// model also predict the range in which the target lies with the
	// probability between them (80 % for {0.1, 0.9}): Prediction.Interval.
	// A network gets two more outputs, trained with the pinball loss next to
	// the value; trees get two more tree models trained with the quantile
	// loss (gbdt.Quantile), with the settings of Trees. Linear models do not
	// support it.
	Intervals []float64
	// Rand drives the validation split, weight initialization and shuffling.
	// Nil uses a randomly seeded source.
	Rand *rand.Rand
}

// Train builds and trains a model from raw records. It detects the kind of
// every column, fits the encoders and the scaler on the training part only
// and trains the learner chosen in Config.Learner: a network with nn.Fit,
// gradient-boosted trees or a linear model. It returns the model and, for a
// network, the training history (nil for the other learners).
func Train(ctx context.Context, records []Record, cfg Config) (*Model, *nn.History, error) {
	if len(records) == 0 {
		return nil, nil, errors.New("model: no records")
	}
	if cfg.Target == "" {
		return nil, nil, errors.New("model: no target column")
	}
	if cfg.Task != nn.Classification && cfg.Task != nn.Regression {
		return nil, nil, fmt.Errorf("model: invalid task %v", cfg.Task)
	}
	switch cfg.Learner {
	case Network:
	case Trees:
		cfg.NoScaling = true // splits do not depend on the scale
	case Linear:
		cfg.NoScaling = true // the linear models standardize internally
	case Forest:
		cfg.NoScaling = true // splits do not depend on the scale
	case Combined:
		return nil, nil, errors.New("model: train an ensemble with TrainEnsemble")
	default:
		return nil, nil, fmt.Errorf("model: invalid learner %v", cfg.Learner)
	}
	if err := checkLoss(cfg); err != nil {
		return nil, nil, err
	}
	if len(cfg.Monotone) > 0 && cfg.Learner != Trees {
		return nil, nil, fmt.Errorf("model: Monotone needs the learner trees, not %v", cfg.Learner)
	}
	switch cfg.Categories {
	case Encoders:
	case TreeCategories:
		if cfg.Learner != Trees {
			return nil, nil, fmt.Errorf("model: Categories TreeCategories needs the learner trees, not %v", cfg.Learner)
		}
	default:
		return nil, nil, fmt.Errorf("model: invalid %v", cfg.Categories)
	}
	switch cfg.Gaps {
	case MedianFill:
	case TreeGaps:
		if cfg.Learner != Trees {
			return nil, nil, fmt.Errorf("model: Gaps TreeGaps needs the learner trees, not %v", cfg.Learner)
		}
		cfg.Impute = true
	default:
		return nil, nil, fmt.Errorf("model: invalid %v", cfg.Gaps)
	}
	rng := cfg.Rand
	if rng == nil {
		rng = rand.New(rand.NewPCG(rand.Uint64(), rand.Uint64()))
	}

	m := &Model{Task: cfg.Task, Target: cfg.Target}
	var err error
	var times []float64 // the time of every record of a series
	if cfg.Series != nil {
		if records, times, cfg, err = m.seriesRecords(records, cfg); err != nil {
			return nil, nil, err
		}
	}
	if m.Columns, err = columns(records, cfg); err != nil {
		return nil, nil, err
	}

	// targets
	var labels []string
	values := make([]float64, len(records))
	classes := make([]string, len(records))
	for i, r := range records {
		s, ok := r[cfg.Target]
		s = strings.TrimSpace(s)
		if !ok || s == "" {
			return nil, nil, fmt.Errorf("model: record %d: %w: target %q", i, ErrMissing, cfg.Target)
		}
		if cfg.Task == nn.Regression {
			if values[i], ok = parseNumber(s); !ok {
				return nil, nil, fmt.Errorf("model: record %d: %w: target %q is not a number", i, ErrInvalid, s)
			}
			continue
		}
		classes[i] = s
		if !slices.Contains(labels, s) {
			labels = append(labels, s)
		}
	}
	if cfg.Task == nn.Classification && len(labels) < 2 {
		return nil, nil, fmt.Errorf("model: classification needs at least two classes, got %d", len(labels))
	}
	slices.Sort(labels)
	weights, err := recordWeights(records, classes, labels, cfg)
	if err != nil {
		return nil, nil, err
	}

	ratio := cfg.ValidationRatio
	if ratio == 0 {
		ratio = 0.2
	}
	var trainIdx, valIdx []int
	if cfg.Learner == Linear || cfg.Learner == Forest {
		// all records in their order: the result does not depend on Rand,
		// and a stream is learned in the order it came
		trainIdx = make([]int, len(records))
		for i := range trainIdx {
			trainIdx[i] = i
		}
	} else if times != nil {
		trainIdx, valIdx = timeSplit(times, ratio)
	} else {
		trainIdx, valIdx = split(classes, ratio, rng)
	}
	if len(trainIdx) == 0 {
		return nil, nil, errors.New("model: no records left for training")
	}
	if weights != nil && !slices.ContainsFunc(trainIdx, func(i int) bool { return weights[i] > 0 }) {
		return nil, nil, errors.New("model: every record left for training has the weight 0")
	}

	m.fitFormats(records, trainIdx)
	switch {
	case cfg.Gaps == TreeGaps:
		m.fitGaps()
	case cfg.Impute:
		m.fitImpute(records, trainIdx)
	}
	if cfg.Categories == TreeCategories {
		m.fitCodes(records, trainIdx, cfg)
	}
	if err := m.fitEncoders(records, trainIdx, cfg); err != nil {
		return nil, nil, err
	}
	if err := m.fitScaler(records, trainIdx, cfg); err != nil {
		return nil, nil, err
	}
	if cfg.Task == nn.Regression && cfg.Learner == Network {
		ys := make([][]float64, len(trainIdx))
		for i, idx := range trainIdx {
			ys[i] = []float64{values[idx]}
		}
		if m.TargetScaler, err = learn.FitScalerVectors(ys, learn.Standardize); err != nil {
			return nil, nil, err
		}
	}

	width, err := m.width()
	if err != nil {
		return nil, nil, err
	}
	if width == 0 {
		return nil, nil, errors.New("model: the columns encode to no features")
	}
	if err := m.fitMeans(records, trainIdx, weights, width); err != nil {
		return nil, nil, err
	}
	switch cfg.Learner {
	case Trees:
		return m, nil, m.fitTrees(records, trainIdx, valIdx, labels, classes, values, weights, cfg)
	case Linear:
		return m, nil, m.fitLinear(records, trainIdx, labels, classes, values, weights, cfg)
	case Forest:
		return m, nil, m.fitForest(records, trainIdx, labels, classes, values, weights, cfg)
	}
	hidden := cfg.Hidden
	if hidden == nil {
		hidden = []int{32}
	}
	netCfg := nn.Config{Inputs: width, Hidden: hidden, HiddenActivation: cfg.HiddenActivation, Dropout: cfg.Dropout, LayerNorm: cfg.LayerNorm, Init: cfg.Init, Rand: rng}
	if cfg.Task == nn.Classification {
		netCfg.Labels, netCfg.OutputActivation = labels, nn.Softmax
	} else {
		netCfg.Outputs, netCfg.OutputActivation = 1+len(cfg.Intervals), nn.Linear
		m.Intervals = slices.Clone(cfg.Intervals)
	}
	if m.Network, err = nn.New(netCfg); err != nil {
		return nil, nil, err
	}

	data := func(idx []int) (nn.Data, error) {
		var d nn.Data
		if weights != nil {
			d.W = make([]float64, len(idx))
			for k, i := range idx {
				d.W[k] = weights[i]
			}
		}
		for _, i := range idx {
			x, err := m.Encode(records[i])
			if err != nil {
				return d, fmt.Errorf("model: record %d: %w", i, err)
			}
			var y []float64
			if cfg.Task == nn.Classification {
				y = make([]float64, len(labels))
				y[slices.Index(labels, classes[i])] = 1
			} else if y, err = m.TargetScaler.Transform([]float64{values[i]}); err != nil {
				return d, err
			}
			d.X, d.Y = append(d.X, x), append(d.Y, y)
		}
		return d, nil
	}
	train, err := data(trainIdx)
	if err != nil {
		return nil, nil, err
	}
	val, err := data(valIdx)
	if err != nil {
		return nil, nil, err
	}

	fit := cfg.Fit
	if fit.Rand == nil {
		fit.Rand = rng
	}
	if m.Intervals != nil {
		fit.Loss = intervalLoss{point: cfg.Fit.Loss, levels: m.Intervals}
	}
	switch {
	case fit.Patience < 0:
		fit.Patience = 0
	case fit.Patience == 0 && val.Len() > 0:
		fit.Patience = 10
	}
	h, err := nn.Fit(ctx, m.Network, train, val, fit)
	if err != nil {
		return nil, h, err
	}
	return m, h, nil
}

// fitTrees trains gradient-boosted trees; the validation records stop the
// training early.
func (m *Model) fitTrees(records []Record, trainIdx, valIdx []int, labels, classes []string, values, weights []float64, cfg Config) error {
	train, err := m.set(records, trainIdx, labels, classes, values, weights)
	if err != nil {
		return err
	}
	tc := cfg.Trees
	if len(valIdx) > 0 {
		if tc.Validation, err = m.set(records, valIdx, labels, classes, values, weights); err != nil {
			return err
		}
	}
	if tc.Seed == 0 && cfg.Rand != nil {
		tc.Seed = cfg.Rand.Uint64()
	}
	if len(cfg.Monotone) > 0 {
		if tc.Monotone, err = m.monotone(cfg.Monotone); err != nil {
			return err
		}
	}
	cats, err := m.categorical()
	if err != nil {
		return err
	}
	if len(cats) > 0 {
		tc.Categorical = cats
	}
	if m.Trees, err = gbdt.Fit(train, tc); err != nil {
		return err
	}
	if cfg.Intervals == nil {
		return nil
	}
	m.Intervals = slices.Clone(cfg.Intervals)
	m.Bounds = make([]*gbdt.Model, len(cfg.Intervals))
	for i, alpha := range cfg.Intervals {
		qc := tc
		qc.Loss, qc.Alpha = gbdt.Quantile, alpha
		if m.Bounds[i], err = gbdt.Fit(train, qc); err != nil {
			return err
		}
	}
	return nil
}

// fitLinear trains linear regression or logistic regression on the encoded
// records.
func (m *Model) fitLinear(records []Record, idx []int, labels, classes []string, values, weights []float64, cfg Config) error {
	train, err := m.set(records, idx, labels, classes, values, weights)
	if err != nil {
		return err
	}
	if m.Task == nn.Regression {
		m.Linear, err = linear.FitRegression(train, cfg.Linear)
		return err
	}
	m.Logistic, err = linear.FitLogistic(train, cfg.Logistic)
	return err
}

// monotone turns constraints per column into constraints per feature: on
// the value of the column, not on its indicator of missing values.
func (m *Model) monotone(byColumn map[string]int) ([]int, error) {
	cols, err := m.featureColumns()
	if err != nil {
		return nil, err
	}
	out := make([]int, len(cols))
	for name, c := range byColumn {
		if c != 1 && c != -1 {
			return nil, fmt.Errorf("model: Monotone of %q is %d, want +1 or -1", name, c)
		}
		i := slices.IndexFunc(m.Columns, func(col Column) bool { return col.Name == name })
		if i < 0 {
			return nil, fmt.Errorf("model: Monotone names %q, which is not an input column", name)
		}
		switch m.Columns[i].Kind {
		case Numeric, Duration, Boolean, Ordinal:
		default:
			return nil, fmt.Errorf("model: Monotone needs a numeric, duration, boolean or ordinal column; %q is %v", name, m.Columns[i].Kind)
		}
		out[slices.Index(cols, i)] = c
	}
	return out, nil
}

// fitForest feeds the records to a new forest once, in their order.
func (m *Model) fitForest(records []Record, idx []int, labels, classes []string, values, weights []float64, cfg Config) error {
	train, err := m.set(records, idx, labels, classes, values, weights)
	if err != nil {
		return err
	}
	fc := cfg.Forest
	fc.Tree.Task, fc.Tree.Inputs, fc.Tree.Labels = m.Task, train.InputSize(), labels
	if m.Forest, err = hoeffding.NewForest(fc); err != nil {
		return err
	}
	for _, s := range train.Samples {
		if err := m.Forest.Learn(s); err != nil {
			return err
		}
	}
	return nil
}

// set encodes the records with the given indices as a data set with the
// model's task and, for classification, the given labels in their order,
// with the weights of the records unless weights is nil or they are all 0
// (a validation part of records of weight 0 then counts every record once).
func (m *Model) set(records []Record, idx []int, labels, classes []string, values, weights []float64) (*learn.Set, error) {
	if weights != nil && !slices.ContainsFunc(idx, func(i int) bool { return weights[i] > 0 }) {
		weights = nil
	}
	s := learn.NewSet(m.Task)
	s.Missing = m.gaps()
	for _, l := range labels {
		if err := s.AddClass(l); err != nil {
			return nil, err
		}
	}
	for _, i := range idx {
		x, err := m.Encode(records[i])
		if err != nil {
			return nil, fmt.Errorf("model: record %d: %w", i, err)
		}
		sample := learn.NewClassificationSample(x, classes[i])
		if m.Task == nn.Regression {
			sample = learn.NewRegressionSample(x, values[i])
		}
		if weights != nil {
			sample.Weight = weights[i]
			if sample.Weight == 0 {
				sample.Weight = math.SmallestNonzeroFloat64 // 0 would mean 1
			}
		}
		if err := s.Add(sample); err != nil {
			return nil, fmt.Errorf("model: record %d: %w", i, err)
		}
	}
	return s, nil
}

// columns returns the input columns in sorted order with their kinds.
func columns(records []Record, cfg Config) ([]Column, error) {
	names := map[string]bool{}
	for _, r := range records {
		for k := range r {
			names[k] = true
		}
	}
	if !names[cfg.Target] {
		return nil, fmt.Errorf("model: target column %q not found", cfg.Target)
	}
	for _, n := range cfg.Ignore {
		if !names[n] {
			return nil, fmt.Errorf("model: ignored column %q not found", n)
		}
	}
	if cfg.Weight != "" && !names[cfg.Weight] {
		return nil, fmt.Errorf("model: weight column %q not found", cfg.Weight)
	}
	for n := range cfg.Kinds {
		if !names[n] {
			return nil, fmt.Errorf("model: column %q in Kinds not found", n)
		}
	}
	for n := range cfg.Levels {
		if !names[n] {
			return nil, fmt.Errorf("model: column %q in Levels not found", n)
		}
	}
	var cols []Column
	for n := range names {
		if n == cfg.Target || n == cfg.Weight || slices.Contains(cfg.Ignore, n) {
			continue
		}
		c, err := DetectColumn(records, n, cfg)
		if err != nil {
			return nil, err
		}
		if _, ok := cfg.Encodings[n]; ok && c.Kind != Categorical {
			return nil, fmt.Errorf("model: encoding set for %v column %q", c.Kind, n)
		}
		cols = append(cols, c)
	}
	if len(cols) == 0 {
		return nil, errors.New("model: no input columns")
	}
	slices.SortFunc(cols, func(a, b Column) int { return strings.Compare(a.Name, b.Name) })
	return cols, nil
}

// split divides record indices into training and validation, stratified by
// class (all records form one group for regression, where classes are empty).
func split(classes []string, ratio float64, rng *rand.Rand) (train, val []int) {
	groups := map[string][]int{}
	var keys []string
	for i, c := range classes {
		if _, ok := groups[c]; !ok {
			keys = append(keys, c)
		}
		groups[c] = append(groups[c], i)
	}
	slices.Sort(keys)
	for _, k := range keys {
		g := groups[k]
		rng.Shuffle(len(g), func(i, j int) { g[i], g[j] = g[j], g[i] })
		n := 0
		if ratio > 0 {
			n = min(int(float64(len(g))*ratio+0.5), len(g)-1)
		}
		val = append(val, g[:n]...)
		train = append(train, g[n:]...)
	}
	return train, val
}

// DetectColumn returns the input column name as Train sets it up: its
// kind from cfg.Kinds or detected from the records (see Config.Kinds) and
// its format, before any fitting. cfg.Impute decides whether values such as
// NA count as missing.
func DetectColumn(records []Record, name string, cfg Config) (Column, error) {
	if levels, ok := cfg.Levels[name]; ok {
		return ordinalColumn(records, name, levels, cfg)
	}
	kind, ok := cfg.Kinds[name]
	if !ok {
		return detectColumn(records, name, cfg.Impute), nil
	}
	if kind < Numeric || kind > lastKind {
		return Column{}, fmt.Errorf("model: column %q has invalid kind %v", name, kind)
	}
	return fitFormat(records, name, kind, cfg.Impute)
}

// ordinalColumn returns the Ordinal column name with the given levels and
// checks that every value is one of them.
func ordinalColumn(records []Record, name string, levels []string, cfg Config) (Column, error) {
	if k, ok := cfg.Kinds[name]; ok && k != Ordinal {
		return Column{}, fmt.Errorf("model: column %q has levels but kind %v", name, k)
	}
	c := Column{Name: name, Kind: Ordinal, Levels: make([]string, len(levels))}
	for i, l := range levels {
		c.Levels[i] = level(l)
		if c.Levels[i] == "" || slices.Contains(c.Levels[:i], c.Levels[i]) {
			return Column{}, fmt.Errorf("model: column %q has an empty or repeated level %q", name, l)
		}
	}
	if len(c.Levels) < 2 {
		return Column{}, fmt.Errorf("model: column %q needs at least two levels", name)
	}
	for _, r := range records {
		s := r[name]
		if strings.TrimSpace(s) == "" || cfg.Impute && IsMissing(s) {
			continue
		}
		if _, err := c.Parse(s); err != nil {
			return Column{}, fmt.Errorf("model: %w", err)
		}
	}
	return c, nil
}

// fitFormats sets the origin of every date column to its earliest date on
// the records idx.
func (m *Model) fitFormats(records []Record, idx []int) {
	for k := range m.Columns {
		c := &m.Columns[k]
		if c.Kind != Date || !hasDate(c.Layout) {
			continue
		}
		first := math.Inf(1)
		for _, i := range idx {
			if _, v, ok := c.parseTime(records[i][c.Name]); ok {
				first = min(first, v)
			}
		}
		if !math.IsInf(first, 1) {
			c.Origin = first
		}
	}
}

// Gaps is how trees see missing values; see Config.Gaps.
type Gaps int

const (
	// MedianFill fills a missing value with the median of the training
	// data and adds an indicator feature.
	MedianFill Gaps = iota
	// TreeGaps hands missing values to the trees as missing features.
	TreeGaps
)

func (g Gaps) String() string {
	switch g {
	case MedianFill:
		return "median"
	case TreeGaps:
		return "trees"
	}
	return fmt.Sprintf("Gaps(%d)", int(g))
}

// fitGaps lets every column that is not text hand missing values to the
// trees, also the columns without missing values in the training data.
func (m *Model) fitGaps() {
	for k := range m.Columns {
		c := &m.Columns[k]
		if c.Kind != Categorical && !splitKind(c.Kind) {
			c.Gaps = true
		}
	}
}

// gaps reports whether a column hands missing values to the trees: a
// column with Gaps, or a coded one, whose blank values are NaN.
func (m *Model) gaps() bool {
	return slices.ContainsFunc(m.Columns, func(c Column) bool { return c.Gaps || c.coded() })
}

// Categories is how trees see categorical columns; see Config.Categories.
type Categories int

const (
	// Encoders encodes categorical columns into features.
	Encoders Categories = iota
	// TreeCategories gives the trees the code of the category.
	TreeCategories
)

func (c Categories) String() string {
	switch c {
	case Encoders:
		return "encoders"
	case TreeCategories:
		return "trees"
	}
	return fmt.Sprintf("Categories(%d)", int(c))
}

// maxCodes is the number of categories a coded column keeps; the others
// share the code maxCodes, so the trees see at most 255 codes.
const maxCodes = 254

// fitCodes sets the codes of every categorical column without an encoding
// in cfg.Encodings: its most frequent categories on the records idx, up to
// maxCodes, ties in the order of the text.
func (m *Model) fitCodes(records []Record, idx []int, cfg Config) {
	for k := range m.Columns {
		c := &m.Columns[k]
		if c.Kind != Categorical {
			continue
		}
		if _, ok := cfg.Encodings[c.Name]; ok {
			continue
		}
		counts := map[string]int{}
		for _, i := range idx {
			if s := strings.TrimSpace(records[i][c.Name]); s != "" {
				counts[s]++
			}
		}
		codes := slices.Collect(maps.Keys(counts))
		slices.SortFunc(codes, func(a, b string) int {
			if d := counts[b] - counts[a]; d != 0 {
				return d
			}
			return strings.Compare(a, b)
		})
		if len(codes) == 0 {
			continue // no value in training: the encoders give zeros
		}
		c.Codes = codes[:min(len(codes), maxCodes)]
	}
}

// categorical returns the features of the coded columns.
func (m *Model) categorical() ([]int, error) {
	cols, err := m.featureColumns()
	if err != nil {
		return nil, err
	}
	var out []int
	for j, c := range cols {
		if m.Columns[c].coded() {
			out = append(out, j)
		}
	}
	return out, nil
}

// fitImpute sets the fill value of every column that is not categorical to
// the median of its values on the records idx (0 if it has none there) and
// an indicator for the columns with missing values.
func (m *Model) fitImpute(records []Record, idx []int) {
	for k := range m.Columns {
		c := &m.Columns[k]
		if c.Kind == Categorical || splitKind(c.Kind) {
			continue // text: a missing value encodes to zeros
		}
		if c.Kind == Vector || c.Kind == Coordinates {
			c.fitFills(records, idx)
			continue
		}
		var vals []float64
		for _, i := range idx {
			s := records[i][c.Name]
			if IsMissing(s) {
				c.Indicator = true
				continue
			}
			if v, err := c.Parse(s); err == nil {
				vals = append(vals, v)
			}
		}
		fill := median(vals)
		c.Fill = &fill
	}
}

// fitFills sets the fill values of a vector column to the median of every
// position on the records idx and its indicator if values are missing.
func (c *Column) fitFills(records []Record, idx []int) {
	size := c.Size
	if c.Kind == Coordinates {
		size = 2
	}
	pos := make([][]float64, size)
	for _, i := range idx {
		s := records[i][c.Name]
		if IsMissing(s) {
			c.Indicator = true
			continue
		}
		v, ok := parseVector(s)
		if c.Kind == Coordinates {
			lat, lon, _, fits := parseCoordinates(s)
			v, ok = []float64{lat, lon}, fits
		}
		if ok && len(v) == size {
			for k, x := range v {
				pos[k] = append(pos[k], x)
			}
		}
	}
	c.Fills = make([]float64, size)
	for k := range pos {
		c.Fills[k] = median(pos[k])
	}
}

// frequent returns texts with every value replaced by "" that is not among
// the max most frequent ones (ties broken by the value).
func frequent(texts []string, max int) []string {
	counts := map[string]int{}
	for _, s := range texts {
		counts[s]++
	}
	if len(counts) <= max {
		return texts
	}
	values := make([]string, 0, len(counts))
	for s := range counts {
		values = append(values, s)
	}
	slices.SortFunc(values, func(a, b string) int {
		if counts[a] != counts[b] {
			return counts[b] - counts[a]
		}
		return strings.Compare(a, b)
	})
	keep := map[string]bool{}
	for _, s := range values[:max] {
		keep[s] = true
	}
	out := make([]string, len(texts))
	for i, s := range texts {
		if keep[s] {
			out[i] = s
		}
	}
	return out
}

// median returns the median of vals (sorting them), 0 for none.
func median(vals []float64) float64 {
	n := len(vals)
	if n == 0 {
		return 0
	}
	slices.Sort(vals)
	if n%2 == 0 {
		return (vals[n/2-1] + vals[n/2]) / 2
	}
	return vals[n/2]
}

func (m *Model) fitEncoders(records []Record, idx []int, cfg Config) error {
	for _, c := range m.Columns {
		for k, key := range c.encoded() {
			if m.Encoder == nil {
				m.Encoder = encoders.New("model")
				if cfg.Encoder != nil {
					m.Encoder.Config = *cfg.Encoder
				}
			}
			in := encoders.NewInput(encoders.String)
			if splitKind(c.Kind) {
				texts := make([]string, len(idx))
				for j, i := range idx {
					_, parts, ok := c.splitValue(records[i][c.Name])
					if !ok {
						return fmt.Errorf("model: record %d: %w: column %q: %q is not %s", i, ErrInvalid, c.Name, records[i][c.Name], c.describe())
					}
					texts[j] = parts[k]
				}
				for _, s := range frequent(texts, m.Encoder.Config.DictionaryMaxEntries) {
					in.AddString(s)
				}
			} else {
				for _, i := range idx {
					in.AddString(records[i][c.Name])
				}
			}
			t := cfg.Encodings[c.Name]
			if splitKind(c.Kind) {
				// parts such as domains or networks are categories, one
				// feature for each of the most frequent ones; the others
				// encode to zeros like unknown values
				t = encoders.StringDictionary
			}
			if err := m.Encoder.Scan(key, in, t); err != nil {
				return fmt.Errorf("model: column %q: %w", key, err)
			}
			if err := m.Encoder.Fit(key, in); err != nil {
				return fmt.Errorf("model: column %q: %w", key, err)
			}
		}
	}
	return nil
}

func (m *Model) fitScaler(records []Record, idx []int, cfg Config) error {
	if cfg.NoScaling || m.numericCount() == 0 {
		return nil
	}
	vectors := make([][]float64, len(idx))
	for k, i := range idx {
		v, err := m.numeric(records[i])
		if err != nil {
			return fmt.Errorf("model: record %d: %w", i, err)
		}
		vectors[k] = v
	}
	sc, err := learn.FitScalerVectors(vectors, cfg.Scale)
	if err != nil {
		return err
	}
	m.Scaler = sc
	return nil
}

// recordWeights returns the weight of every record from Config.Weight and
// Config.ClassWeights, or nil if neither is set.
func recordWeights(records []Record, classes, labels []string, cfg Config) ([]float64, error) {
	if cfg.Weight == "" && cfg.ClassWeights == nil {
		return nil, nil
	}
	if cfg.ClassWeights != nil && cfg.Task != nn.Classification {
		return nil, errors.New("model: ClassWeights need classification")
	}
	for l, w := range cfg.ClassWeights {
		if !slices.Contains(labels, l) {
			return nil, fmt.Errorf("model: class %q in ClassWeights not found", l)
		}
		if !(w >= 0) || math.IsInf(w, 0) {
			return nil, fmt.Errorf("model: weight %v of class %q must be finite and not negative", w, l)
		}
	}
	weights := make([]float64, len(records))
	var total float64
	for i, r := range records {
		w := 1.0
		if cfg.Weight != "" {
			s := strings.TrimSpace(r[cfg.Weight])
			v, ok := parseNumber(s)
			if !ok || !(v >= 0) || math.IsInf(v, 0) {
				return nil, fmt.Errorf("model: record %d: %w: weight %q must be a number of at least 0", i, ErrInvalid, s)
			}
			w = v
		}
		if cw, ok := cfg.ClassWeights[classes[i]]; ok {
			w *= cw
		}
		weights[i] = w
		total += w
	}
	if total == 0 {
		return nil, errors.New("model: every record has the weight 0")
	}
	return weights, nil
}

// BalancedWeights returns class weights for Config.ClassWeights that make
// every class count as much as the others: the number of records divided
// by the number of classes and by the number of records of the class. Two
// classes of 900 and 100 records get 0.56 and 5.
func BalancedWeights(records []Record, target string) map[string]float64 {
	counts := map[string]int{}
	for _, r := range records {
		if v := strings.TrimSpace(r[target]); v != "" {
			counts[v]++
		}
	}
	n := 0
	for _, c := range counts {
		n += c
	}
	out := make(map[string]float64, len(counts))
	for l, c := range counts {
		out[l] = float64(n) / float64(len(counts)*c)
	}
	return out
}

// fitMeans sets Means, the weighted mean of every encoded feature over the
// training records.
func (m *Model) fitMeans(records []Record, idx []int, weights []float64, width int) error {
	// the mean of the values a feature has: missing ones (NaN) left out
	sum, totals := make([]float64, width), make([]float64, width)
	for _, i := range idx {
		w := 1.0
		if weights != nil {
			w = weights[i]
		}
		if w == 0 {
			continue
		}
		x, err := m.Encode(records[i])
		if err != nil {
			return fmt.Errorf("model: record %d: %w", i, err)
		}
		for j, v := range x {
			if !math.IsNaN(v) {
				sum[j] += w * v
				totals[j] += w
			}
		}
	}
	for j := range sum {
		if totals[j] > 0 {
			sum[j] /= totals[j]
		}
	}
	m.Means = sum
	return nil
}
