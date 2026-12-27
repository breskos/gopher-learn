# Examples for gopher-learn

![The gopher-learn logo](https://breskos.com/wp-content/uploads/2026/11/gopher.png)

Every example is a small program: `cd` into its folder and `go run .`. Most need no data files and generate their data with gopher-learn itself. The others take `-data` with a path into [gopher-learn-data](https://github.com/breskos/gopher-learn-data). New to gopher-learn? Start with the [tour](../docs/tour.md), which needs no Go code at all.

## From raw records to a model

| Example | Shows | Data | Guide |
| --- | --- | --- | --- |
| [auto](auto) | `auto.Fit` chooses the encoding and the model for nine differently structured data sets (free text, missing values, formats, orders, tags, number lists); another kind of model wins each time, and the report says why | none | [Automatic model choice](../docs/auto.md) |
| [evaluation](evaluation) | folds in time order against random folds on daily sales; class weights, calibrated scores and a threshold for at most 5 % false alarms on card payments with 3 % fraud | none | [Time order](../docs/auto.md#time-order) |
| [boosted-trees](boosted-trees) | gradient-boosted trees against linear and logistic regression on spirals, imbalanced classes, Friedman #1 and unscaled features | none | [Gradient-boosted trees](../docs/gbdt.md) |
| [trust](trust) | an 80 % prediction interval, the contribution of every column to a prediction, and an anomaly detector on a pump stream whose normal changes | none | [Explainability](../docs/explain.md), [anomalies](../docs/anomaly.md) |
| [http-handler](http-handler) | a model in your own `net/http` service: load once, score JSON records, answer with the three columns that moved the risk most, errors as 422 | none | [Explainability](../docs/explain.md) |
| [forecast](forecast) | daily sales one day and two weeks ahead with lags, a window and a difference of the target, a `History` as in a service, and a linear model for a growing level | none | [Time series](../docs/time-series.md) |
| [custom-loss](custom-loss) | Huber and absolute error against outliers, one network for the bounds of an interval, a softmax policy that learns from clicks, gradients with respect to the inputs | none | [Custom losses and gradients](../docs/gradients.md) |

## Learning while it runs

| Example | Shows | Data | Guide |
| --- | --- | --- | --- |
| [online-service](online-service) | a live service with delayed, wrong and corrupt feedback, corrections and a concept drift, against the frozen model; also over HTTP | none | [Production online learning](../docs/service.md) |
| [online-trees](online-trees) | a Hoeffding tree, an adaptive random forest and the online network on drifting streams, test then train | [synthetic/online](https://github.com/breskos/gopher-learn-data/tree/main/synthetic/online) | [Online trees](../docs/online-trees.md) |
| [online-generator](online-generator) | the online learner of a network adapts to generated two-class data | none | [Online learning](../docs/online.md) |
| [online-sonar](online-sonar) | the sonar data fed to the online learner one sample at a time | [online-sonar](https://github.com/breskos/gopher-learn-data/tree/main/online-sonar) | [Online learning](../docs/online.md) |

## Leaving Go and coming back

| Example | Shows | Data | Guide |
| --- | --- | --- | --- |
| [onnx-import](onnx-import) | an ONNX model read into gopher-learn predicts like the original on 1,000 new records and is explained after `SetBackground`; `-model` reads your own file from PyTorch, scikit-learn, LightGBM or XGBoost | none | [Reading ONNX models](../docs/onnx-import.md) |
| [embedded](embedded) | a motor fault detector trained on a computer, saved as a 1 KB float32 model and run by a 1.5 to 1.9 MB device program | none | [Embedded systems](../docs/embedded.md) |

The command line needs no example program: `gopher-learn train`, `auto`, `serve`, `export` and `import` work on CSV files directly ([Interop](../docs/interop.md), [the command line](../cmd/gopher-learn)).

## The basics of networks and encoders

| Example | Shows | Data | Guide |
| --- | --- | --- | --- |
| [sonar](sonar) | the engine trains a network classifier on a CSV file and keeps the best one | [sonar](https://github.com/breskos/gopher-learn-data/tree/main/sonar) | [Engine](../docs/engine.md) |
| [wine-quality](wine-quality) | a network regressor with features standardized on the training data only | [wine-quality](https://github.com/breskos/gopher-learn-data/tree/main/wine-quality) | [Engine](../docs/engine.md) |
| [dictionary](dictionary) | string states encoded by the dictionary encoder (chosen automatically) and a classifier on them | none | [Encoders](../docs/encoders.md) |
| [ngram](ngram) | German questions classified by the kind of answer with the n-gram encoder, which is saved and loaded again | [ngram](https://github.com/breskos/gopher-learn-data/tree/main/ngram) | [Encoders](../docs/encoders.md) |
| [float-reducer](float-reducer) | constant and highly correlated dimensions removed from float vectors | none | [Encoders](../docs/encoders.md) |
