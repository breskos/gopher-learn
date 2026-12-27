/*
Command gopher-learn trains, compares, evaluates, exports, imports and serves
machine learning models on CSV files, without writing Go. It is one static binary
with no dependencies; the models are the ones of [gopher-learn]: networks,
gradient-boosted trees, linear or logistic regression and forests of
Hoeffding trees that keep learning.

	gopher-learn auto orders.csv -target late       # choose the encoding and the model, save model.json
	gopher-learn predict model.json new.csv         # predictions with class probabilities as CSV
	gopher-learn serve model.json -addr :8080       # the same over HTTP

# Install

With Go 1.24 or later:

	go install github.com/breskos/gopher-learn/cmd/gopher-learn@latest
	gopher-learn version

# Quick start

The data sets of [gopher-learn-data] are made for trying the commands. The
folder auto holds raw records whose text columns hide dates, prices, units,
flags, levels, tags and embeddings:

	git clone https://github.com/breskos/gopher-learn-data
	cd gopher-learn-data/synthetic
	gopher-learn auto auto/orders.csv -target late -out orders.json

auto reads the formats, leaves out IDs, compares encodings and models on the
same cross-validation folds and explains its choice:

	data:   5000 rows, 3 numeric, 1 date, 1 duration and 1 boolean columns, 281 missing values, classification with 2 classes (balanced)
	        read as: discount (numeric, decimal comma, unit %), express (boolean), ordered (date, D.M.YYYY hh:mm), packing (duration), price (numeric, decimal comma, unit €), weight (numeric, decimal comma, unit kg)
	        left out: nr (a running number, like an ID), order (every value is different, like an ID), shop (a single value)
	...
	Chose trees-s (up to 50 trees of depth 3, accuracy 0.9668): the best score, and no simpler model is within one standard deviation of it.

	saved orders.json (trees)

Then predict new rows, or serve the model:

	gopher-learn predict orders.json new.csv > predictions.csv
	gopher-learn serve orders.json

# Commands

	gopher-learn train <data.csv> -target <column> [flags]   train one model and save it as JSON
	gopher-learn auto <data.csv> -target <column> [flags]    choose the best model for a goal and save it
	gopher-learn evaluate <model.json> <data.csv> [flags]    measure a model on labeled data
	gopher-learn predict <model.json> <data.csv> [flags]     write predictions as CSV
	gopher-learn explain <model.json> <record.json> [flags]  show what every column contributed to a prediction
	gopher-learn export <model.json> [flags]                 export a model to ONNX
	gopher-learn import <model.onnx> [flags]                 read an ONNX model into a model file
	gopher-learn serve <model.json> [flags]                  serve a model over HTTP
	gopher-learn stream <data.csv> -target <column> [flags]  replay a stream and compare how models keep up with drift
	gopher-learn datasets [folder]                           list the synthetic data sets
	gopher-learn try <data set> [flags]                      generate a data set and let auto choose a model
	gopher-learn version                                     print the version

Flags may come before or after the file names. "gopher-learn <command> -h"
lists the flags of a command.

# Train

train fits one model of the kind you choose. It holds out a part of the rows
(-test), trains on the rest, prints the format it read for every input and
the quality on the held-out rows, and writes the model:

	gopher-learn train auto/orders.csv -target late -learner trees -impute -ignore order,nr,shop

	training classification (trees) on 4000 rows, testing on 1000
	trained in 138ms, saved model.json
	inputs: discount (numeric, decimal comma, unit %), express (boolean), ordered (date, D.M.YYYY hh:mm), packing (duration), price (numeric, decimal comma, unit €), weight (numeric, decimal comma, unit kg)
	trees: 92 rounds

	quality on the 1000 test rows:
	  accuracy 0.9590
	  balanced accuracy 0.9588
	  macro F1 0.9589
	  ...

Classification reports accuracy, balanced accuracy, macro F1, macro AUC, log
loss and the confusion matrix; regression R², RMSE and MAE. Networks and
trees stop early on a validation part of the training rows.

Flags:

  - -target column: the column to predict (required).
  - -task classification|regression|auto: auto (the default) chooses
    regression when the target holds numbers with more than 20 distinct
    values.
  - -learner network|trees|linear|forest: a network (the default),
    gradient-boosted trees, linear or logistic regression on all training
    rows, or a forest of Hoeffding trees that learns the training rows once
    in their order and keeps learning with serve -learn.
  - -ignore a,b: columns that are not inputs, such as IDs. train keeps
    every column you do not name; auto leaves out IDs by itself.
  - -impute: fill missing values of columns that are not text with the
    median and add an indicator feature (see Input data below).
  - -levels column=low,medium,high: the order of levels that are not
    known, lowest first; repeat it for more columns.
  - -test 0.2: the share of rows held out to report the quality; 0 trains
    on all rows and reports nothing.
  - -out model.json: the file to write.
  - -seed 1: the same seed gives the same model.
  - -hidden 32, -epochs 100: networks: sizes of the hidden layers
    (comma-separated) and the maximum number of epochs.
  - -trees 500, -depth 6: trees: the maximum number of boosting rounds and
    the maximum depth.
  - -gaps median|trees: trees: a missing number becomes the median plus an
    indicator feature (median, the default, needs -impute), or goes to the
    trees as a missing value, whose side every split learns (trees, implies
    -impute); a model with -gaps trees can be exported to ONNX, where NaN is
    the missing value.
  - -categories encoders|trees: trees: text columns go through the encoders
    (encoders, the default), or every column becomes one feature, the code
    of its category, and the trees split by sets of categories (trees),
    which suits columns with many values such as shops or machines.
  - -monotone income=+1,debt=-1: trees: the prediction only rises (+1) or
    only falls (-1) when the column grows and all others stay, for
    numeric, duration, boolean and ordinal columns; for regression and two
    classes (the probability of the second class).
  - -time at, -entity store: time series: the column that orders the rows
    (a date with a day or a number) and, optionally, the one that tells
    the series apart; the test part is then the latest rows, and so are
    the validation rows of the training.
  - -lags demand=1,24,168: time series: the values of a column 1, 24 and
    168 rows back in the same series as inputs (demand_lag24); repeat the
    flag for more columns. The target may be one of them: a feature only
    uses rows before its row.
  - -windows demand=mean:24,max:7d,std:48t: time series: a statistic (mean,
    min, max or std) of the earlier values of a column, over the last 24
    rows, the last 7 days of a date (also 24h, 90m) or the last 48 units of
    a numeric time (demand_mean24, demand_max_7d, demand_std_48t).
  - -diffs temperature=1: time series: the change of a column, the
    previous value minus the one 1 row before it (temperature_diff1).
    Without -impute, rows whose past is too short for a feature are left
    out of training.
  - -rate 0: the learning rate; 0 uses 0.01 for networks and 0.05 for
    trees.
  - -loss squared|absolute|huber=1: networks for regression: squared error
    (the mean, the default), absolute error (the median) or Huber, squared
    up to delta standard deviations of the target and linear beyond, which
    keeps a few wrong targets from pulling the network towards them.
  - -interval 0.8: regression with a network or trees: also learn the
    range that holds the target with this probability (here the 10 % and
    the 90 % quantile; a network gets two more outputs, trees two more tree
    models); predict then writes the columns low and high. 0 (the default)
    means none.
  - -comma ",": the field delimiter, for example -comma ';'.
  - -report report.html: write an HTML report: the quality on the test
    rows (a confusion matrix and the metrics of every class, or predicted
    against actual values), the loss curves of a network, its layers and
    the training doctor. One file without scripts, the plots inline SVG.

For a network, train prints its layers and what the training doctor
found: unscaled inputs, a learning rate too high, saturated or dead
neurons, overfitting, imbalanced classes (see the package nn, Diagnose).

# Auto

auto lets linear models, gradient-boosted trees and networks of several sizes
compete for the best fit to a goal (see [gopher-learn/auto]). Before that, it
chooses the encoding of every column by cross-validation: for text a
dictionary, words, TF-IDF, hashing, character n-grams or tags, for whole
numbers with few values a number or category codes. Missing values are always
filled with the median plus an indicator. Successive halving trains every
candidate on a part of the rows first and moves only the best on to all rows.
The winner is trained on all rows and saved; the report lists every encoding
and candidate with score, size, time per prediction and training time, marks
the Pareto front and gives the reason for the choice. Progress goes to
standard error, the report to standard output.

	gopher-learn auto auto/tickets.csv -target status -levels tier=bronze,silver,gold
	gopher-learn auto data.csv -target price -goal size -max-size 64KB -budget 1m

Flags:

  - -target column: the column to predict (required).
  - -goal balanced|accuracy|speed|size: balanced (the default) takes the
    simplest model within one standard deviation of the best score;
    accuracy the best score; speed and size the fastest or smallest model
    within -tolerance of the best.
  - -tolerance 0.01: for the goals speed and size, how much worse than the
    best score still counts as about as good (0.01 = 1 %).
  - -max-size 64KB, -max-latency 5us, -max-train 30s: hard limits on the
    size of the saved model, the time per prediction and the training time
    on all rows. If no candidate meets them, auto prints the report and
    fails.
  - -budget 1m: a time limit for the whole search; 0 (the default) means
    none. When it runs out, auto chooses among the candidates measured so
    far.
  - -metric name: accuracy, macro-f1, balanced-accuracy, macro-auc,
    log-loss, rmse, mae or r2. By default accuracy, balanced accuracy for a
    rare class, and RMSE for regression.
  - -learners linear,trees,network,ensemble: the kinds that compete;
    default all. ensemble adds two candidates built from the best model
    of every other kind, up to three: voting averages their predictions,
    weighted by their scores, and stacking feeds them to a linear or
    logistic regression that learned from their out-of-fold predictions.
    An ensemble is as large and as slow as its members together, and the
    goal balanced takes it only if no single model is within one standard
    deviation of its score.
  - -trials 12: after the choice, auto tries this many configurations
    around the winner (depth, learning rate, leaf size, L2 and subsample
    of trees; layer sizes, learning rate, dropout and weight decay of
    networks; the L2 penalty of linear models) on the same folds, within
    the rest of the budget, and keeps one only if it is more than one
    standard deviation better. The report shows the score before and
    after. -1 turns this off.
  - -folds 5: the number of cross-validation folds.
  - -time column: the date column that puts the rows in time order, so
    every fold trains on the past and is scored on the rows after it, as
    the model will be used. Without it, auto uses the only input column
    that is a date with a day and has no gaps and says so in the report;
    -time - turns it off. Random folds on data in time order learn from
    the future and look better than they are.
  - -gap 0: with folds in time order, the period before every test part
    that is left out of its training, for targets that are known only
    later, e.g. -gap 720h for a payment default after 30 days.
  - -weight column: the weight of every row, e.g. an amount or how much
    a row is to be trusted; a row of weight 2 counts as two rows, 0 as
    none. The column is not an input. For an imbalanced target auto also
    tries every candidate with balanced class weights (the "+w" rows of
    the report).
  - -calibration method: how auto calibrates the scores of a classifier,
    so that a score of 0.8 means about 80 %. best (the default) tries
    Platt scaling and isotonic regression and uses the one that lowers
    the log loss of the out-of-fold predictions more, if by more than
    1 %; platt or isotonic tries only that method (platt is more robust
    on a few hundred rows); none keeps the scores. The labels stay those
    the search scored.
  - -threshold goal: the decision threshold of a binary classifier,
    chosen on the out-of-fold predictions: max-f1,
    max-balanced-accuracy, min-precision=0.9 (the most positives found
    with at least 90 % of the alarms right), max-false-positive-rate=0.01
    (at most 1 % false alarms) or min-cost=1:5 (a missed positive costs
    five times a false alarm). The report shows the threshold with its
    precision and recall.
  - -positive class: with -threshold, the class to find, e.g. fraud;
    default the rarer class.
  - -task, -ignore, -levels, -out, -seed, -comma: as for train. The same
    seed gives the same choice on any number of cores.

# Evaluate

evaluate measures a saved model on labeled rows that contain its target
column, with the same metrics as train:

	gopher-learn evaluate orders.json auto/orders.csv

	5000 rows, target "late":
	  accuracy 0.9774
	  ...
	  actual \ predicted  late  on time
	                late  2641       62
	             on time    51     2246

Flags: -comma, -history (see Predict), and -report report.html, which
writes the quality as an HTML report (see Train).

# Predict

predict writes one row per input row: the input columns (unless -keep=false),
the prediction and, for classification, the probability of every class:

	gopher-learn predict orders.json new.csv -keep=false

	prediction,p_late,p_on time
	on time,0.0170127,0.982987
	late,0.747224,0.252776

Regression writes the predicted value, and for a model trained with
-interval the columns low and high. The rows are read exactly as in
training: the same formats, levels and fill values. A row that does not fit,
for example "gestern" in a date column, stops with an error that names the
line and the column.

Flags: -out file (default standard output), -keep true|false, -comma, -history.

A time series model (train -time) computes the lags and windows of a row
from the rows before it in the file. -history train.csv puts earlier rows
in front, so the first rows have their past too:

	gopher-learn train load.csv -target load -learner trees -time at -lags load=1,24,168
	gopher-learn predict model.json tomorrow.csv -history load.csv

# Explain

explain shows how much every column moved the prediction of a record. The
record is a JSON object, as for serve; the file may also hold an array of
them or {"records": [...]}, and "-" reads standard input:

	echo '{"ordered": "14.03.2026 23:10", "packing": "35 min", "price": "€ 12,50",
	    "discount": "5 %", "express": "nein", "weight": "16,2 kg"}' > order.json
	gopher-learn explain orders.json order.json

	late: log-odds 3.61334 = base 0.387965 + contributions (exact)

	  column    contribution
	  ordered   +1.861        ++++++++++++
	  express   +0.6966       ++++
	  weight    +0.5926       ++++
	  packing   +0.04899
	  discount  +0.02062
	  price     +0.006006

The order at 23:10 makes it late more than anything else. The contributions
are Shapley values and add up to the prediction: for trees exactly
(TreeSHAP), on the log-odds of the class for two classes and the class
score for more; for linear models exactly, from the coefficients; for
networks and ensembles against the mean of the training features, exactly
for up to ten columns and estimated from 64 orders of the columns for more.
Calibration is not part of it. Models saved before v0.15 cannot be explained
(the trees lack the share of the training data in every node, the other
models the means of their features): train them again. See
[github.com/breskos/gopher-learn/model.Model.Explain].

Flags:

  - -top 5: show the five columns with the largest contributions and sum
    the others in one line; 0 (the default) shows all.
  - -json: print the explanations as JSON (the fields of
    [github.com/breskos/gopher-learn/model.Explanation]).

# Export

export writes the model as ONNX (IR 8, opset 17), to run it in ONNX Runtime
from Python, C#, Java, JavaScript or C++. Classifiers output probabilities
and label, regressors value; the class and feature names are stored as
metadata. Only models whose inputs are all numeric columns (formatted numbers
such as "€ 9,99" included) can be exported, and no missing-value indicators;
see [gopher-learn/onnx].

	gopher-learn export deliveries.json -out deliveries.onnx

	wrote deliveries.onnx
	input: float32 [N, 5] with the columns distance_km, hour, items, rain, traffic
	outputs: value [N, 1]

Flags: -out model.onnx.

# Import

import reads an ONNX model that another tool wrote, PyTorch, scikit-learn,
XGBoost, LightGBM or gopher-learn itself, and saves it as a model file, so
that evaluate, predict and serve work with it:

	gopher-learn import churn.onnx -out churn.json

	read churn.onnx: classification of churn into stay, churn (network 4-16-2 with input scaling)
	columns: age, calls, minutes, plan
	explain needs -background: the file holds no feature means or tree covers
	saved churn.json

It reads models with one input of numeric features: dense networks (Gemm or
MatMul layers with ReLU, Tanh, Sigmoid or Softmax, LayerNormalization,
BatchNormalization), gradient-boosted trees and random forest regressors
(TreeEnsembleRegressor, TreeEnsembleClassifier) and linear models
(LinearRegressor, LinearClassifier), with scaling of the inputs before
them. The metadata entries "features", "labels" and "target" name the
columns, the classes and the target; without them the columns are x0, x1, …
Other graphs fail with a message that names the node it cannot read; the
profile it reads is described in [gopher-learn/onnx] and, with recipes for
PyTorch, scikit-learn, LightGBM and XGBoost, in docs/onnx-import.md of the
repository. A network keeps learning with serve -learn.

explain compares a record with the training data: the mean of every
feature and, for trees, the share of the records in every node. An ONNX
file does not hold them; -background names a CSV file of records like the
training data (the target is not needed) to compute them from:

	gopher-learn import churn.onnx -background customers.csv -out churn.json
	gopher-learn explain churn.json customer.json

Flags: -out model.json, -background data.csv, -comma ",".

# Serve

serve answers predictions over HTTP:

	gopher-learn serve orders.json -addr :8080

	POST /predict   one record                       {"label": "late", "scores": {"late": 0.958, "on time": 0.042}}
	                or {"records": [{...}, {...}]}   {"predictions": [{...}, {"error": "..."}]}
	POST /explain   one record                       {"label": "late", "scale": "log-odds", "base": 0.388, "value": 3.61,
	                                                  "contributions": [{"column": "ordered", "value": 1.86}, ...], "exact": true}
	                or {"records": [{...}, {...}]}   {"explanations": [{...}, {"error": "..."}]}
	GET  /model                                      task, target, learner, labels and every column with its format
	GET  /health                                     {"status": "ok"}

For example:

	curl -X POST localhost:8080/predict -d '{"ordered": "14.03.2026 23:10", "packing": "35 min",
	    "price": "€ 12,50", "discount": "5 %", "express": "nein", "weight": "16,2 kg"}'

Values may be JSON strings, numbers or booleans. A single record that does not
fit the model answers 400 with the reason; in a batch, such a record gets an
error entry and the others are predicted. Regression answers {"value": ...},
with "low" and "high" for a model trained with -interval. /explain gives the
contributions of every column, in the order of the columns, as explain does.

With -learn, a network or forest model keeps learning from feedback through the
[gopher-learn/service] package: /predict also returns an event "id" (or uses
the "id" you send), POST /feedback with {"id": "...", "label": "..."} (or
"value") trains on the true outcome when it is known, and GET /stats shows
the state. Feedback passes an outlier filter and trains a shadow copy; a new
version goes live only after it holds up on a rolling holdout set. A forest
learns every feedback once and replaces its trees after a drift.
Gradient-boosted trees and linear models cannot learn online.

With -anomaly 0.01, serve also checks whether a record looks like the ones
before it, with an anomaly detector of [gopher-learn/anomaly] that learns
from every record of /predict. Once it has seen 256 records, the answer
holds "anomaly", a score between 0 (as normal as it gets) and 1 (no more normal
than any of the last 256 records), and "anomalous", true for about the
given share of the records, the most unusual ones:

	{"label": "late", "scores": {...}, "anomaly": 1, "anomalous": true}

A record far outside the data the model was trained on is flagged this way
instead of getting a confident prediction without comment. The detector
forgets what it saw more than two windows (512 records) ago, so it follows
a stream that changes; it starts fresh when serve starts. It works with and
without -learn, for every model but ensembles.

Flags:

  - -addr :8080: the address to listen on.
  - -learn: keep learning from feedback; needs a network or forest model.
  - -holdout 500: with -learn, the size of the rolling holdout set that
    guards every new version.
  - -save live.json: with -learn, write every new version to this file, so
    a restarted server continues with what it learned.
  - -state state.json: with -learn, keep the predictions that wait for
    feedback, the replay buffer and the holdout set in this file: read at
    the start if it exists, written every 30 seconds, after every new
    version and when the server stops (Ctrl-C or SIGTERM). With -save,
    "serve live.json -learn -save live.json -state state.json" takes
    feedback for predictions it made before a restart.
  - -anomaly 0.01: score every record for anomalies and flag about this
    share of them as anomalous; 0 (the default) means off.
  - -history load.csv: a time series model: the latest known rows, the
    start of the history.

A time series model (train -time) keeps a history of the latest rows of
every series ([github.com/breskos/gopher-learn/model.History]): /predict
and /explain compute the lags and windows of a record from it, and two more
endpoints feed and use it:

	POST /observe   rows whose target is known, one or {"records": [...]}     {"added": 2, "kept": 338}
	POST /forecast  {"records": [future rows]} in time order                  {"predictions": [{...}, ...]}

/forecast predicts the rows one after another, every prediction the target
of its row for the ones after it, without changing the history. -learn does
not support time series models yet.

# Stream

stream replays a stream in the order of its rows and compares three ways
to keep a model up to date, each predicting every row before it learns it
(test then train):

  - static: trees trained on the first rows that never learn again
  - retrain: trees trained anew every -retrain rows on the last -retrain rows
  - forest: an adaptive random forest of Hoeffding trees that learns every
    row and replaces trees when it detects a drift

For example, on a stream whose concept changes in the middle:

	gopher-learn stream online/abrupt-drift.csv -target label -ignore t -report stream.html

	the concept changes at row 50001
	accuracy per 1000 rows:
	  up to row  static  retrain  forest
	      50000   0.921    0.901   0.926
	      54000   0.519    0.908   0.867  ← the concept changes at row 50001
	      ...
	accuracy over the 99000 rows after the warm-up: static 0.7104 retrain 0.9106 forest 0.9126
	forest: trees replaced at 9 rows
	  the change at row 50001: first replaced at row 50232, 231 rows later

A column named concept (or the one -concept names) tells which concept
generated a row, as in the streams of gopher-learn-data: its changes are
marked as the true drifts, and it is no input. Changes less than a window
apart, as in a gradual drift, count as one transition. The metric is accuracy for
a classification and the mean absolute error for a regression. Flags:

  - -target label: the column to predict (required).
  - -task auto: classification, regression or auto.
  - -ignore t: columns that are not inputs.
  - -concept concept: the column of the true concept; - for none.
  - -warmup 1000: the first rows every model trains on.
  - -window 1000: rows per point of the curve.
  - -retrain 1000: how often, and on how many of the last rows, the strategy
    retrain trains anew.
  - -report stream.html: an HTML report with the curves and the drifts.
  - -seed 1: the random seed.
  - -comma ",": the field delimiter.

# Datasets

	gopher-learn datasets [folder]

lists the synthetic data sets that try generates, by folder, with their task,
default rows, target, reference result and what they test: Gaussian clusters, spirals, drift
streams, sensors, raw orders with prices and dates in text, a smart meter.
They are the data sets of the catalog gopher-learn-data, generated by the
same code. A folder (classification, regression, online, service, auto, ...)
lists only its data sets.

# Try

	gopher-learn try orders
	gopher-learn try smart-meter -rows 17520 -goal accuracy -save meter.csv

generates a data set of the catalog on the fly and runs auto on it with its
target, its ignored columns and its task, writing the chosen model to
model.json. A data set is named by its path (auto/orders), its name
(orders) or a unique part of its path. Its own flags:

	-rows N      rows to generate (default the rows of the data set, at most 5000)
	-seed N      random seed; the same seed generates the same rows (default 1)
	-save FILE   keep the generated data in this CSV file, e.g. to train on it

Every flag of auto works too, for example -goal, -budget, -learners or -out.

At the end try prints the reference result of the data set: the model auto
chooses with the defaults and its cross-validated score, for example
"accuracy 0.9659 (trees-s)" for orders. A setup that scores clearly worse
than the reference has a problem worth looking for.

# Input data

The data is a CSV file with a header row; -comma sets another delimiter.
Every column except the target and the ignored ones is an input. Columns are
read by what their values look like; a format is taken only when every value
that is not missing fits it:

  - numbers, also formatted: 1.234,56, 1,200.50, 12 %, € 9,99, 2,5 kg
  - dates and times: 2026-03-14, 14.03.2026 08:30, 03/14/2026,
    Mar 14, 2026, RFC 3339, 08:30
  - durations: 1:30:00, PT1H30M, 1h30m, 45 min, 2 days
  - yes/no: yes/no, true/false, ja/nein, …
  - levels of a known order: low/medium/high, S/M/L/XL, never … always,
    strongly disagree … strongly agree, niedrig/mittel/hoch, …; -levels
    sets other orders
  - lists of numbers such as embeddings: [0.12, -0.5, 0.33]
  - tag lists: billing; login; outage
  - everything else is text, encoded as categories or words

Missing values (empty, NA, N/A, NaN, null, None, ?) are allowed in text. In
other columns they need -impute for train; auto always imputes. The model
stores the formats, levels and fill values and applies them when it predicts.
See [Formats in text] for the details.

# Model files

train and auto write JSON that holds everything needed to predict: the
columns with their formats, the encoders, the scaling and the network, trees
or linear model. evaluate, predict, export and serve read it, and so does
persist.LoadModel in Go programs (see [gopher-learn/persist]).

# Exit status

gopher-learn exits with 0 on success and 2 on any error, including wrong
flags; the error goes to standard error.

# See also

  - [Interop guide]: every command with examples, ONNX in Python.
  - [Automatic model choice]: how auto decides, with results on every data set.
  - [Models on raw records]: columns, formats, encoders and missing values.

[gopher-learn]: https://github.com/breskos/gopher-learn
[gopher-learn-data]: https://github.com/breskos/gopher-learn-data
[gopher-learn/anomaly]: https://pkg.go.dev/github.com/breskos/gopher-learn/anomaly
[gopher-learn/auto]: https://pkg.go.dev/github.com/breskos/gopher-learn/auto
[gopher-learn/onnx]: https://pkg.go.dev/github.com/breskos/gopher-learn/onnx
[gopher-learn/service]: https://pkg.go.dev/github.com/breskos/gopher-learn/service
[gopher-learn/persist]: https://pkg.go.dev/github.com/breskos/gopher-learn/persist
[Formats in text]: https://github.com/breskos/gopher-learn/blob/master/docs/model.md#formats-in-text
[Interop guide]: https://github.com/breskos/gopher-learn/blob/master/docs/interop.md
[Automatic model choice]: https://github.com/breskos/gopher-learn/blob/master/docs/auto.md
[Models on raw records]: https://github.com/breskos/gopher-learn/blob/master/docs/model.md
*/
package main
