# Documentation of gopher-learn

The guides, ordered by what you want to do. Every guide has runnable code or a command; the [examples](../examples) are programs to start from, and the [API reference](https://pkg.go.dev/github.com/breskos/gopher-learn) has the details of every type.

## Getting started

| You want to | Read |
| --- | --- |
| see everything once, without writing Go | [A tour of gopher-learn](tour.md): ten steps from a CSV file to a served, explained and exported model |
| know whether gopher-learn fits your project | [When to use gopher-learn](comparison.md) |
| train a model on your records in Go | [Models](model.md): columns, formats, encoders and the learners behind `model.Train` |
| let the data choose the model | [Automatic model choice](auto.md) |

## Getting a good model

| You want to | Read |
| --- | --- |
| the strongest model for tabular data | [Gradient-boosted trees](gbdt.md) |
| a fast, exact baseline | [Classic models](classic.md): linear and logistic regression, k-means, PCA |
| trust the score you measure | [Honest evaluation](auto.md#time-order): folds in time order, class weights, calibration, thresholds |
| measure a network in detail | [Evaluation](evaluation.md): confusion matrix, ROC-AUC, log loss, reliability |
| tune settings and see which inputs matter | [Model selection](selection.md) |
| know why a network does not learn | [Training doctor and HTML report](doctor.md) |
| predict from the past of a series | [Time series](time-series.md): lags, windows, a `History`, forecasts |
| text and other strings as features | [Encoders](encoders.md) |
| a loss of your own, or gradients for reinforcement learning | [Custom losses and gradients](gradients.md) |
| train networks with a schedule and keep the best | [Engine](engine.md) |

## In production

| You want to | Read |
| --- | --- |
| a model inside your own HTTP service | the [http-handler](../examples/http-handler) example |
| a ready-made server, without code | [Interop: ONNX and the command line](interop.md) (`gopher-learn serve`) |
| explain a single prediction | [Explainability](explain.md) |
| an interval, and a warning when a record looks wrong | [Models: losses and intervals](model.md#losses-and-intervals), [Anomaly detection](anomaly.md) |
| learn from feedback while the service runs | [Production online learning](service.md) |
| learn from a stream with bounded memory and drift | [Online learning](online.md), [Online trees](online-trees.md) |
| know the speed and memory of a model | [Performance](performance.md) |

## Between Go and other tools

| You want to | Read |
| --- | --- |
| run a gopher-learn model in Python, C++, Java or the browser | [Interop: ONNX and the command line](interop.md) |
| use a model from PyTorch, scikit-learn, LightGBM or XGBoost in Go | [Reading ONNX models](onnx-import.md) |
| predict on a microcontroller or a small Linux device | [Embedded systems](embedded.md) |
| run gopher-learn in WebAssembly | [WebAssembly](wasm.md) |

## Reference

- [API reference on pkg.go.dev](https://pkg.go.dev/github.com/breskos/gopher-learn): every package, with examples
- [The command line](../cmd/gopher-learn): every command and flag of `gopher-learn`
- [Changelog](../CHANGELOG.md), including the migration guide from 0.3
- [Roadmap](../ROADMAP.md)
- [Data sets](https://github.com/breskos/gopher-learn-data) for the examples and the tour
