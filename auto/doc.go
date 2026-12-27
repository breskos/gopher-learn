/*
Package auto chooses the encoding and the model for raw records. It reads
what the columns hold, picks the encoding of every column, trains linear
models, gradient-boosted trees and networks of several sizes, compares them
fairly with cross-validation and returns the one that fits a goal best: the
most accurate, the smallest or fastest that is about as good, or the simplest
that is about as good. A report explains every choice.

	records, err := model.LoadRecords("orders.csv")
	if err != nil {
		return err
	}
	m, report, err := auto.Fit(ctx, records, auto.Config{Target: "late", Goal: auto.Balanced})
	if err != nil {
		return err
	}
	fmt.Print(report) // what it read, the encodings, every candidate and why the winner was chosen
	err = persist.SaveModel("model.json", m)

The result is an ordinary [model.Model]: it predicts raw records, saves with
persist.SaveModel, serves with "gopher-learn serve" and, for numeric inputs,
exports to ONNX. On the command line, "gopher-learn auto data.csv -target
late" does the same.

# How Fit decides

 1. Profile the data: rows, task, class balance and what every column holds.
    Numbers in text (1.234,56, 12 %, € 9,99, 2,5 kg), dates and times,
    durations, yes/no, levels of a known order (low/medium/high, S/M/L,
    never … always; [Config.Levels] for others), lists of numbers such as
    embeddings and tag lists are recognized when every value fits.
    E-mail addresses, URLs, IP addresses, phone numbers, postal codes,
    coordinates, Unix timestamps and mixed units of one quantity are split
    into their parts or converted; where plain numbers, lists or text
    could be read otherwise, both readings are compared like encodings.
    IDs, running numbers and constant columns are left out. The metric is
    chosen from the data: balanced accuracy for a rare class, accuracy
    otherwise, RMSE for regression.
 2. Choose the encoding of every column by cross-validating the suitable
    ones with two quick probes, a linear model and small trees: for text
    the dictionary, words, tags, TF-IDF, hashing or character n-grams of
    [github.com/breskos/gopher-learn/encoders]; for whole numbers with
    few values, a number or category codes; for levels, their position or
    category codes. Missing values are filled with the median of the
    column, and an indicator feature tells the model that a value was
    missing.
 3. Cross-validate every candidate on the same stratified folds with
    [model.Train], so encoders and scalers are fitted on the training part
    of every fold only. With successive halving, all candidates start on a
    small part of the data and only the best and the close ones move on.
 4. Measure every remaining candidate: the score (mean and standard
    deviation over the folds), the size of the saved model, the time per
    prediction and the training time.
 5. Combine the best model of every learner, up to three, into two more
    candidates, voting and stacking, scored on the out-of-fold
    predictions of the search without training of their own.
 6. Filter by the hard limits and choose by the goal.
 7. Tune the winner: [Config.Trials] configurations around it (depth,
    learning rate, leaf size, L2 and subsample of trees; layer sizes,
    learning rate, dropout and weight decay of networks; the L2 penalty of
    linear models), compared on its folds with successive halving. One is
    adopted only if it is more than one standard deviation better and
    keeps the limits and the goal; [Report.Tuning] shows before and after.
 8. For a regression won by a network or trees, train it with an 80 %
    prediction interval on the folds and count how often the interval held
    the target ([Report.Interval]); the final model gets the interval only
    if that is 70 to 90 % and it keeps the limits.
 9. Train the winner on all records and return it.

# Candidates

	Name       Model                                     Rank
	linear     linear or logistic regression             0
	trees-s    up to 50 trees of depth 3                 1
	trees-m    up to 200 trees of depth 5                2
	network-s  a hidden layer of 16                      3
	network-l  hidden layers of 64 and 32 (1,000 rows)   4
	trees-l    up to 800 trees of depth 8 (300 rows)     5
	voting     vote of the best of every learner         100
	stacking   regression on their out-of-fold outputs   101

[Config.Learners] restricts the kinds that compete; [model.Combined] stands
for the ensembles. An ensemble is as large and as slow as its members
together. The rank orders the
candidates from simple to complex for the goal Balanced.

# Goals and limits

  - [Balanced] (the default): the simplest model whose score is within one
    standard deviation of the best.
  - [Accuracy]: the best score.
  - [Speed], [Size]: the fastest or smallest model within
    [Config.Tolerance] (default 1 %) of the best.

[Config.MaxSize], [Config.MaxLatency] and [Config.MaxTrainTime] are hard
limits applied before the goal; if no candidate meets them, Fit returns
[ErrNoModel] with the report. [Config.Budget] bounds the search: when it runs
out, Fit chooses among the candidates measured on the most data, and the
tuning stops.

# Overriding the choices

[Config.Kinds] sets what a column holds, [Config.Levels] the order of its
levels, [Config.Encodings] its encoder and [Config.Ignore] leaves it out; a
column set this way is not tried otherwise. [Config.Task] and
[Config.Metric] override the detected task and metric.

# Time order, rare classes, intervals and probabilities

With exactly one date column (with a day, without gaps), Fit cross-validates
in time order: every fold trains on the past and is scored on the period
after it ([Config.TimeColumn], [Config.Gap]). For an imbalanced target every
candidate also competes with balanced class weights, as the "+w" twin; a
weight column is [Config.Weight]. For a regression target with outliers
([Profile.Outliers]) and the metric MAE, every network also competes with
the Huber loss, as the "+huber" twin. After the choice, Fit calibrates the scores
of a classifier if that lowers the log loss of its out-of-fold predictions
([Calibration], [Config.Calibration]), keeping its labels, and with
[Config.Threshold] chooses a decision threshold on them ([ThresholdReport]).
A regression model gets an 80 % interval ([IntervalReport]) when it held
on the folds: in time order, a target that leaves the range of the past
shows here as a coverage far below 80 %, and the interval is left out.

A regression in time order also gets the candidates linear-lags and
trees-lags, whose features are lags and a mean of the target
([model.Series]), chosen from the step of the time (1, 24 and 168 for
hours); [Config.Entity] names the column of several series.

# The report

[Report] prints as text (fmt.Print) and marshals to JSON. It holds the
[Profile] (what was read and left out), every [ColumnEncoding] with its
trials, every candidate as a [Result] with score, size, latency and training
time and whether it is on the Pareto front, the winner and [Report.Reason],
one sentence that explains the choice. [Config.OnEncoding] and
[Config.OnResult] report progress while Fit runs.

# Reproducibility

The same [Config.Seed] gives the same folds, scores and choice on any number
of cores ([Config.Workers]). Size and score do not depend on the machine;
latency and training time do, so the goal Speed and the limits MaxLatency
and MaxTrainTime can decide differently elsewhere when candidates are close.
Latencies within a factor of 1.5 count as equal, so timing noise does not
flip the choice.

See the [guide] for the results on every data set of gopher-learn-data.

[guide]: https://github.com/breskos/gopher-learn/blob/master/docs/auto.md
*/
package auto
