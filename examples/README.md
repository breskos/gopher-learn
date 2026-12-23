# Examples for gopher-learn

![The gopher-learn logo](https://breskos.com/wp-content/uploads/2026/11/gopher.png)

## Important
All the data needed for the examples can be found at [gopher-learn-data](https://github.com/breskos/gopher-learn-data).

## Sonar

Basic example that uses the engine of gopher-learn to train a small neural network with basic parameters.
More information in sonar ReadMe file.
Data from: https://archive.ics.uci.edu/ml/datasets/Connectionist+Bench+%28Sonar%2C+Mines+vs.+Rocks%29

## Wine quality

In this example we train a regressor (we don't have classes but real value to determine).
The quality of the wine is very important because wine is tasty (or should be).
So here we have some criteria we can use to determine good from bad wine.
Data from: http://archive.ics.uci.edu/ml/datasets/Wine+Quality

## Dictionary (Encoder)

This example shows the encoder to a dictionary approach.
The data was collected by Alexander Bresk.

## NGram (Encoder)

This example shows how to encode strings via ngram encoder.
The data was collected by Alexander Bresk.

## Online Generator (Online)

This example shows the online learning part of gopher-learn.
It shows you how to apply this functionality.

## Online Sonar (Online)

Using the data from the Sonar example, this example shows you how to use it in online mode.

## Boosted trees

Trains gradient-boosted trees on synthetic data sets (spirals, imbalanced classes, Friedman #1, unscaled features) and compares them with linear and logistic regression. Needs no data files. See [boosted-trees](boosted-trees) and [docs/gbdt.md](../docs/gbdt.md).

## Automatic model choice

Lets `auto.Fit` choose the encoding and between linear models, trees and networks of several sizes for nine differently structured data sets, free text, missing values, formats, orders, tags and number lists hidden in text included: a different kind of model wins each time, and the report says why. Needs no data files. See [auto](auto) and [docs/auto.md](../docs/auto.md).

## Honest evaluation

Checks the promises of the search on records it never saw: daily sales with folds in time order against random folds, and card payments with 3 % fraud with class weights, calibrated scores and a threshold for at most 5 % false alarms. Needs no data files. See [evaluation](evaluation) and [docs/auto.md](../docs/auto.md#time-order).

## Custom losses and gradients

Trains networks with losses other than squared error: Huber and absolute error on data with outliers, one network for the bounds of an 80 % interval, a softmax policy that learns from clicks with a policy gradient, and gradients with respect to the inputs that show which input a network relies on. Needs no data files. See [custom-loss](custom-loss) and [docs/gradients.md](../docs/gradients.md).

## Trust

How sure is a prediction, why does it say that, and does the record fit at all: an 80 % interval of trees on noise that grows sixteen-fold, the contribution of every column to two predictions, and an anomaly detector on a pump stream whose normal changes halfway. Needs no data files. See [trust](trust), [docs/explain.md](../docs/explain.md) and [docs/anomaly.md](../docs/anomaly.md).

## Online service (production online learning)

Trains a model on the history of an event log, then runs it as a live service with delayed, wrong and corrupt feedback, corrections and a concept drift, and compares it with the frozen model. Also serves the model over HTTP. Needs no data files. See [online-service](online-service) and [docs/service.md](../docs/service.md).

## Embedded (float32 model)

Trains a motor fault detector on a computer, exports it as a 1 KB float32 model and runs it on an embedded device with a 1.5 to 1.9 MB program. See [embedded](embedded) and [docs/embedded.md](../docs/embedded.md).

## ONNX import

Reads an ONNX model into gopher-learn: trees exported here stand in for a model of Python, the imported model predicts what the original predicts on 1,000 new records, explains a prediction after `SetBackground` and saves as JSON. With `-model` it reads your own file from PyTorch, scikit-learn, LightGBM or XGBoost. Needs no data files. See [onnx-import](onnx-import) and [docs/onnx-import.md](../docs/onnx-import.md).

## Online trees

Compares a Hoeffding tree, an adaptive random forest and the online network on the drifting streams of gopher-learn-data, record by record. See [online-trees](online-trees) and [docs/online-trees.md](../docs/online-trees.md).

## Command line and ONNX

No Go code needed: `gopher-learn train` trains a network or trees on a CSV file, `serve` runs it as an HTTP API (with `-learn` it keeps learning from feedback), and `export` writes an ONNX file for Python, C#, Java or the browser. The walk-through uses the synthetic data of [gopher-learn-data](https://github.com/breskos/gopher-learn-data/tree/main/synthetic). See [cmd/gopher-learn](../cmd/gopher-learn) and [docs/interop.md](../docs/interop.md).
