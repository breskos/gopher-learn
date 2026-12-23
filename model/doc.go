/*
Package model takes you from raw records to predictions: it reads what every
column holds, encodes and scales it, trains a network, gradient-boosted trees
or a linear model, and bundles all of it into one [Model] that predicts raw
records and is saved as one file.

	records, err := model.LoadRecords("machines.csv") // the first row names the columns
	if err != nil {
		return err
	}
	m, _, err := model.Train(ctx, records, model.Config{
		Target:  "status",
		Ignore:  []string{"machine_id"},
		Learner: model.Trees, // or model.Network (the default), model.Linear or model.Forest
		Impute:  true,        // fill gaps with the median plus an indicator
	})
	if err != nil {
		return err
	}
	p, err := m.Predict(model.Record{"temperature": "91,5 °C", "installed": "14.03.2024", "vendor": "acme"})
	fmt.Println(p.Label, p.Scores)

The serving code never repeats the preprocessing: persist.SaveModel writes the
columns, encoders, scalers and learner together, and persist.LoadModel gives
back a model that predicts raw records the same way
([github.com/breskos/gopher-learn/persist]). To let gopher-learn also choose
the learner, its size and the encodings, use
[github.com/breskos/gopher-learn/auto], which returns a Model too.

# Records

A [Record] maps column names to raw text values, as in a CSV file or a JSON
request. [LoadRecords] and [ReadRecords] read CSV with a header row
([WithComma] for other delimiters). Columns a model does not use, including
the target, are ignored when it predicts.

# Columns and formats

[Train] makes every column except the target and [Config.Ignore] an input and
reads it as the first [Kind] that fits all of its values that are not missing:

  - [Numeric]: numbers, also formatted: 1.234,56, 1,200.50, 12 %, € 9,99,
    2,5 kg (the decimal separator and unit are kept in [Column.Decimal] and
    [Column.Unit])
  - [Boolean]: yes/no, true/false, ja/nein, on/off, …
  - [Date]: dates and times in common layouts (2026-03-14, RFC 3339,
    14.03.2026 08:30, 03/14/2026, Mar 14, 2026, 08:30); they become the
    days since the earliest training date, month, day, weekday, weekend and
    hour, the cyclic ones also as sine and cosine
  - [Duration]: 1:30:00, PT1H30M, 1h30m, 45 min, 2 days, as seconds
  - [Vector]: lists of numbers of equal length such as embeddings,
    [0.12, -0.5, 0.33], one feature per position
  - [Ordinal]: levels of a known order (low/medium/high, S/M/L/XL,
    never … always, strongly disagree … strongly agree, beginner … expert,
    German scales), as their position; [Config.Levels] sets other orders
  - [Email], [URL], [IP], [Phone], [PostalCode]: e-mail addresses, web
    addresses, IPv4 and IPv6 addresses, phone numbers and postal codes,
    split into their parts (domain, host, network, country code, region,
    encoded as categories) and flags (free mail, https, IPv6, private)
  - [Coordinates]: latitude and longitude (52.52° N, 13.405° E), also as
    the point on the unit sphere
  - Unix timestamps in a column named like a time become a [Date], and
    units of one quantity in one column (500 g, 1,2 kg) the number in the
    base unit ([Column.Family])
  - [Categorical]: everything else, encoded by
    [github.com/breskos/gopher-learn/encoders] (tags, dictionary, words or
    n-grams, or [Config.Encodings])

Plain numbers and lists that could be postal codes, phone numbers, times or
coordinates are read as such only in a column whose name says so (plz, zip,
phone, created_at, timestamp, location, …). [Config.Kinds] overrides the
detection, for example to read a postal code as a category. [DetectColumn] shows what Train would read, and [Column.Format]
describes its format in words ("DD.MM.YYYY hh:mm", "decimal comma, unit €",
"low < medium < high").

# Learners

  - [Network] (the default): one hidden layer of 32 ([Config.Hidden]),
    Adam and early stopping on a validation part ([Config.ValidationRatio]);
    [Config.Fit] passes [nn.FitConfig] options through.
  - [Trees]: gradient-boosted trees ([Config.Trees], see
    [github.com/breskos/gopher-learn/gbdt]), with early stopping on the
    validation part.
  - [Linear]: linear regression or logistic regression on all records
    ([Config.Linear], [Config.Logistic]); the coefficients are in raw units.
  - [Combined]: an [Ensemble] of models trained on the same records,
    voting or stacking ([TrainEnsemble], [Vote], [Stack]); the meta model
    of stacking learns from out-of-fold predictions.
  - [Forest]: an adaptive random forest of Hoeffding trees (see
    [github.com/breskos/gopher-learn/hoeffding]) that keeps learning record
    by record with [Model.Learn], which returns the prediction made before
    learning and how many trees a drift replaced.

For trees, [Config.Monotone] keeps the prediction from falling (+1) or
rising (-1) as a column grows, and [Config.Categories] set to
[TreeCategories] gives every categorical column one code feature that the
trees split as sets of categories instead of the encoders. For networks,
[Model.Diagnose] runs the training doctor ([nn.Diagnose]) on the training
records and the history.

Numeric features are standardized for networks ([Config.Scale],
[Config.NoScaling]); regression targets too. Trees and linear models need no
scaling.

# Missing values

A missing value (empty, NA, N/A, NaN, null, None, ?; see [IsMissing]) in a
column that is not text is an error by default ([ErrMissing]). With
[Config.Impute], it is filled with the median of the training data, and every
column with gaps gets an indicator feature, so the model can learn from the
gap itself. The model stores the fill values and applies them when it
predicts. With [Config.Gaps] set to [TreeGaps], trees get the gaps
themselves and learn per split on which side they go. Without Impute, a
column whose values have gaps stays text, so data that trained before still
trains. Missing text is always allowed.

# Time series

[Config.Series] adds features from the past of every record: lags, windows
(mean, minimum, maximum, standard deviation over the last values or a
period) and differences of chosen columns, the target among them, computed
per entity from the records before it in time ([Series]). A series model
predicts with a [History], which keeps the latest records of every series
in a service, or with [Model.PredictSeries]; [History.Forecast] predicts
several steps ahead.

# Weights, calibration and threshold

[Config.Weight] names a column with the weight of every record and
[Config.ClassWeights] weights the classes; [BalancedWeights] makes every
class count as much as the others. [TrainCalibrated] maps the scores of a
classifier to probabilities with Platt scaling or isotonic regression
([Calibration]), learned from out-of-fold predictions; [FitCalibration] fits
one on predictions you have. [ChooseThreshold] chooses the decision threshold
of a binary classifier for a [ThresholdGoal] such as at most 1 % false
alarms; set it as [Model.Threshold]. The model applies calibration and
threshold when it predicts and saves them.

# Losses and intervals

Config.Fit.Loss trains a regression network with another loss than squared
error, such as nn.Huber against outliers, in standard deviations of the
target. [Config.Intervals] gives a network two more outputs for two
quantiles and trees two more quantile models ([Model.Bounds]), and
[Prediction.Interval] holds the range in which the target lies with the
probability between them.

# Predictions

[Model.Predict] returns a [Prediction]: the label and the score of every
class, or the value in the units of the target (and its interval). A value
that does not fit its column (another date layout or unit, an unknown level, a list of another
length) is an error that wraps [ErrInvalid] and names the column and the
expected format; an unknown category or tag encodes to zeros. Predict is
safe for concurrent use. [Model.Evaluate] scores labeled records,
[Model.Importance] measures which columns the model relies on (see
[github.com/breskos/gopher-learn/explain]) and [Model.Encode] shows the
feature vector the learner sees.

# Explaining a prediction

[Model.Explain] splits one prediction into the contribution of every column
([Explanation]): Shapley values that add up to the explained value, exactly
with TreeSHAP for trees and from the coefficients for linear models, and
against the mean of the training features ([Model.Means]) for networks and
ensembles, exact up to ten columns and from sampled orders above. Models
saved before v0.15 and models read from ONNX have no means and return
[ErrNoMeans]; [Model.SetBackground] computes them from records like the
training data.

See the [guide] for every option and the file format.

[guide]: https://github.com/breskos/gopher-learn/blob/master/docs/model.md
*/
package model
