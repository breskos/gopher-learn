# gopher-learn

[![Go Reference](https://pkg.go.dev/badge/github.com/breskos/gopher-learn.svg)](https://pkg.go.dev/github.com/breskos/gopher-learn)
[![CI](https://github.com/breskos/gopher-learn/actions/workflows/ci.yml/badge.svg)](https://github.com/breskos/gopher-learn/actions/workflows/ci.yml)
[![Go Report Card](https://goreportcard.com/badge/github.com/breskos/gopher-learn)](https://goreportcard.com/report/github.com/breskos/gopher-learn)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

![The gopher-learn logo](https://breskos.com/wp-content/uploads/2026/11/gopher.png)

Machine learning for tabular data and streams in pure Go, with no dependencies outside the standard library: from raw CSV records to a model that runs inside your Go service, keeps learning from what it sees and fits on small devices. gopher-learn does not compete with PyTorch or GoMLX: no GPUs, no deep learning, but small and medium models that are honest about how good they are and easy to embed ([when to use it](docs/comparison.md)).

- Automatic model choice from raw records: dates, durations, yes/no, formatted numbers, levels, tag lists and number lists hidden in text (14.03.2026 08:30, 35 min, ja/nein, € 1.234,50, 12 %, 2,5 kg, low/medium/high, go; ml, [0.12, -0.5]) are read as such, IDs and constant columns left out, every column gets the encoding that separates the data best, and linear models, trees, networks and their ensembles compete on the same folds; the best fit for accuracy, size, speed or simplicity wins, with a report that explains why
- Honest evaluation: folds in time order for data with a date, sample and class weights for rare classes, calibrated probabilities and a decision threshold for a goal such as at most 5 % false alarms, all chosen on out-of-fold predictions
- Models that go from raw CSV records to predictions: column detection, encoders, scaling and the model saved as one file
- Gradient-boosted decision trees: histogram-based, deterministic, on all cores; usually the strongest model for tabular data; with monotone constraints, missing values and sets of categories in the splits
- Linear and logistic regression, k-means clustering and PCA as fast, exact baselines
- Feed-forward networks (multi-layer perceptrons) with sigmoid, tanh, ReLU, linear and softmax activations, SGD, momentum and Adam, dropout, layer and batch normalization (with batch renormalization) and early stopping
- Custom losses for networks: absolute error, Huber against outliers, quantiles and the Gaussian likelihood for prediction intervals (also in `model`, `auto` and the command line), or any loss given as its gradient at the outputs (policy gradients for reinforcement learning), gradients of the whole batch (the target of one row from another, as in CrossQ), gradients with respect to the inputs and per sample with respect to every parameter, soft updates of target networks and optimizer state that survives a restart
- A training engine that decays the learning rate and keeps the best network according to a criterion of your choice
- Online learning for streams: test-then-train evaluation, bounded memory and concept drift detection (ADWIN, Page-Hinkley)
- Online trees: Hoeffding trees and adaptive random forests that learn one record at a time with bounded memory and replace a tree after a drift, also on raw records (`model.Forest`) and in the service
- A production online learning service: delayed feedback and corrections by event ID, experience replay, outlier filter, gradient clipping, guardrail with automatic rollback and lock-free live predictions
- Fast: batched training on all CPU cores with bit-identical results, allocation-free inference, and float32 models with a compact binary format for small devices
- Rich evaluation: confusion matrix, precision, recall, F1, balanced accuracy, ROC-AUC, log loss, Brier score, reliability, RMSE, R² and more
- Model selection and explainability: grid and random hyperparameter search with cross-validation, permutation feature importance, and the contribution of every column to a single prediction (TreeSHAP for trees, exact for linear models)
- Prediction intervals for networks and trees, with their coverage checked on the folds by `auto`
- A training doctor that names typical mistakes of a network with a hint (unscaled inputs, a learning rate too high, saturated or dead neurons, overfitting, imbalanced classes), an HTML report of a training run (`train -report`), a stream simulator that compares static, retrained and online models under drift (`gopher-learn stream`), and `gopher-learn try` to explore the synthetic data sets
- Time series features: lags, windows and differences per series from the past only, a `History` for services, forecasts of several steps, and lag candidates in `auto`
- Anomaly detection in a stream: Half-Space Trees that learn one record at a time with bounded memory and follow a drift, also in the service and the HTTP server
- Encoders that turn strings and float vectors into feature vectors, including the hashing trick and TF-IDF for text streams
- Versioned JSON persistence for models, networks, trees, forests, data sets, online learners, encoders and scalers
- ONNX export for networks, trees and linear models with their calibration and threshold, ONNX import of networks, trees and linear models from PyTorch, scikit-learn, LightGBM and XGBoost, and a `gopher-learn` command to train, evaluate, export, import and serve models from CSV files

## Performance

Built for ordinary CPUs and small devices: no cgo, no BLAS, no GPU. Measured on an Apple M1 ([details](docs/performance.md)):

| Network | Prediction | Training epoch (1,024 samples) |
| --- | ---: | ---: |
| tiny sensor model, 4 × 8 × 2 | 0.12 µs | 0.22 ms |
| sonar, 60 × 100 × 2 | 2.6 µs | 5.0 ms |
| MNIST-sized, 784 × 128 × 64 × 10 | 31 µs | 37 ms |

- **Fast kernels:** dot products with eight accumulators and fused multiply-add, cache-friendly batched training; 2 to 5 times faster than v0.6 on medium and large networks.
- **All cores, same result:** large layers are trained in parallel, and the trained network is bit for bit identical for any number of cores.
- **No garbage:** prediction with a `Predictor` and every training step allocate no memory.
- **Robust:** a NaN or infinite gradient never destroys a network, every loader validates what it reads, and all readers are fuzz-tested.
- **Checked in CI:** every pull request is benchmarked against the base branch and fails on regressions.

## Embedded systems

Train on a computer, predict on the device ([guide](docs/embedded.md), [example](examples/embedded)):

```go
data, _ := network.Float32().MarshalBinary() // on the computer: 4 bytes per parameter

var n nn.Network32                           // on the device: only the nn package
if err := n.UnmarshalBinary(data); err != nil {
	return err
}
label, err := n.NewPredictor().Classify(reading) // no allocation
```

A motor fault detector with 234 parameters is a 1 KB model file; the complete device program is 1.5 to 1.9 MB and classifies 1.5 million readings per second on one core of an M1. CI builds for ARMv7, RISC-V and WebAssembly and runs the tests on 32-bit and in WebAssembly.

## WebAssembly

Every test also runs in WebAssembly (`js/wasm` and `wasip1`), and the command line runs in WASI runtimes with the same results as natively ([guide](docs/wasm.md)). To predict in the browser, see [gopher-learn-ui](https://github.com/breskos/gopher-learn-ui): a Go package that exposes a model to JavaScript, `gopher-learn.js` and a demo page.

## Online learning in production

Predict now, learn when the outcome is known, and never let bad feedback reach the live model ([guide](docs/service.md)):

```go
s, _ := service.New(net, nn.Classification, service.Config{Reference: trusted})

p, _ := s.Predict(features)        // live answer + event ID, never waits for training
// ... minutes or days later
u, _ := s.Feedback(p.ID, "bought") // a second call with the same ID corrects the label
```

Feedback passes an outlier filter, trains a shadow copy together with a replay mini-batch and clipped gradients, and the shadow copy only goes live if it does as well as the live model on the reference set; otherwise it is rolled back. A concept drift raises the learning rate and a warning. The [example](examples/online-service) replays realistic event logs with late, wrong and corrupt feedback and a drift: after the drift the service is at 89.9 % accuracy, the frozen model at 63.7 %.

## Automatic model choice

Not sure whether your data needs a linear model, trees or a network? Let them compete ([guide](docs/auto.md), [example](examples/auto)):

```go
m, report, err := auto.Fit(ctx, records, auto.Config{Target: "price", Goal: auto.Size, Budget: time.Minute})
fmt.Print(report) // ranking, size, latency, Pareto front and why the winner was chosen
```

First formats hidden in text are read, IDs left out, every column gets the encoding that separates the data best, and missing values are filled with the median plus an indicator. Every candidate is then cross-validated on the same folds with preprocessing fitted inside each fold; successive halving keeps large data sets within the budget. On rule-like business data small trees win, on a linear relation linear regression, on curved spirals a network. `gopher-learn auto data.csv -target price -goal size` does the same on the command line.

## Honest evaluation

A score from random folds on data in time order is a promise the model will not keep, and accuracy on 3 % fraud is a model that always says "ok". `auto.Fit` cross-validates in time order when the data has one date column, lets every candidate compete a second time with balanced class weights on a rare class, calibrates the scores of the winner and chooses a decision threshold for your goal, all on out-of-fold predictions ([guide](docs/auto.md#time-order), [example](examples/evaluation)):

```go
m, report, err := auto.Fit(ctx, payments, auto.Config{
	Target:    "label",
	Threshold: &model.ThresholdGoal{Objective: model.MaxFalsePositiveRate, Value: 0.05},
})
```

On card payments with 3 % fraud, every model without weights stays at a balanced accuracy of 0.52, the weighted ones reach 0.71, Platt scaling lowers the log loss from 0.55 to 0.11, and on 20,000 new payments the model raises 4.7 % false alarms and finds 36 % of the fraud. On daily sales, random folds promise an RMSE of 3.5 and the model is off by 20 on the next year; time folds promise 10.5. `model.TrainCalibrated`, `model.ChooseThreshold` and `model.Config.Weight` do the same without `auto`; `gopher-learn auto data.csv -target label -threshold max-false-positive-rate=0.05` on the command line.

## Command line and ONNX

Train, evaluate and serve without writing Go, run the models anywhere ONNX runs, and bring models of PyTorch, scikit-learn, LightGBM or XGBoost into Go ([guide](docs/interop.md), [ONNX import](docs/onnx-import.md)):

```
go install github.com/breskos/gopher-learn/cmd/gopher-learn@latest

gopher-learn train houses.csv -target price -learner trees   # R², RMSE, MAE on a held-out part
gopher-learn auto houses.csv -target price -goal size        # compare all kinds and sizes, keep the best fit
gopher-learn serve model.json -addr :8080                     # POST /predict {"area": 84, "rooms": 3}
gopher-learn export model.json -out model.onnx                # for ONNX Runtime in Python, C#, Java, JS
gopher-learn import torch.onnx -out model.json                # a PyTorch or scikit-learn model, served by gopher-learn
```

## Explainability

Which inputs does a model rely on? `explain.Permutation` shuffles one feature at a time and measures how much worse the model gets ([guide](docs/explain.md)):

```go
imp, _ := m.Importance(testRecords, explain.Config{}) // or explain.Permutation(network, testSet, …)
for _, f := range imp {
	fmt.Printf("%-8s %.3f ± %.3f\n", f.Feature, f.Mean, f.Std)
}
```

```
income   0.326 ± 0.021   ← 33 accuracy points lost without it
x        0.243 ± 0.015
color    0.186 ± 0.009
noise    0.002 ± 0.003   ← unused
```

It works for every model, needs no retraining, runs on all cores and exposes data leaks: a column that is only known after the outcome stands out with a far higher importance than everything else.

Why did the model predict this for this record? `m.Explain` splits one prediction into the contribution of every column, which add up to it: exactly with TreeSHAP for trees and from the coefficients for linear models, against the mean of the training data for networks. Also `gopher-learn explain` and `POST /explain`.

```go
e, _ := m.Explain(order) // late: log-odds 3.613 = base 0.388 +1.861 (ordered) +0.697 (express) +0.593 (weight) …
```

## Intervals and anomalies

How sure is a prediction, and does the record fit at all? `Config.Intervals` trains the bounds of an 80 % interval next to a network or trees, and an `anomaly.Detector` scores every record against the recent ones without labels ([intervals](docs/model.md#losses-and-intervals), [anomalies](docs/anomaly.md), [example](examples/trust)):

```go
m, _, _ := model.Train(ctx, records, model.Config{Target: "y", Task: nn.Regression, Learner: model.Trees, Intervals: []float64{0.1, 0.9}})
p, _ := m.Predict(record) // p.Value 4.44, p.Interval.Low 2.60, p.Interval.High 6.04

d, _ := anomaly.New(6, anomaly.Config{})
s, err := d.Score(reading) // 0.5 is typical, above d.Threshold() the most unusual 1 %
_ = d.Learn(reading)
```

On noise that grows sixteen-fold, the interval of the trees holds 79 % of new records and is five times wider where the noise is large; `auto` gives the winner of a regression the interval only if it held on its folds. The detector takes 0.3 µs per record, finds anomalies in a pump stream with an AUC of 0.96 and, after the pump changes, scores against the new normal two windows later. `service.Config.Anomaly` and `gopher-learn serve -anomaly 0.01` flag every request that does not look like the ones before.

## Custom losses and gradients

Train a network with a loss of your own: a median or Huber against outliers, quantiles for an interval, or a gradient at the outputs for losses without targets, such as a policy that learns from rewards ([guide](docs/gradients.md), [example](examples/custom-loss)):

```go
nn.Fit(ctx, net, train, val, nn.FitConfig{Loss: nn.Quantile{Levels: []float64{0.1, 0.9}}}) // an 80 % interval

net.TrainBatchGradient(states, func(k int, y, dz []float64) float64 {
	for o := range dz {
		dz[o] = advantage[k] * y[o] // −advantage · (onehot(action) − π) at the logits
	}
	dz[action[k]] -= advantage[k]
	return -advantage[k] * math.Log(y[action[k]])
}, step)
```

In `model` it is one field: `Config.Fit.Loss` for regression networks and `Config.Intervals: []float64{0.1, 0.9}` for `Prediction.Interval`; `auto` lets networks compete with Huber when the target has outliers and the metric is MAE.

On data with 10 % outliers, Huber lands 5 times closer to the true curve than squared error; one quantile network covers 78.5 % of new records with its 80 % interval; a softmax policy learns from clicks alone to show every visitor its best offer. The batched training on all cores, the optimizers and the protection against NaN stay the same, and the built-in loss given as a gradient trains the same network bit for bit. [gopher-reward](https://github.com/breskos/gopher-reward) builds reinforcement learning on it.

## Install

```
go get github.com/breskos/gopher-learn@latest
```

Requires Go 1.24 or newer.

## Packages

| Package | Purpose |
| --- | --- |
| [`model`](model) | Raw records in, predictions out: preprocessing and network as one artifact |
| [`nn`](nn) | The neural network: create, train with `nn.Fit` or a custom loss, predict |
| [`learn`](learn) | Data sets and samples, CSV and LIBSVM loaders |
| [`engine`](engine) | Batch training with learning rate decay and model selection |
| [`online`](online) | Continuous training from a stream of samples |
| [`service`](service) | Production online learning: delayed feedback, replay, guardrails, rollback |
| [`hoeffding`](hoeffding) | Decision trees and adaptive random forests that learn from a stream |
| [`drift`](drift) | Concept drift detection: ADWIN and Page-Hinkley |
| [`evaluation`](evaluation) | Metrics and reports |
| [`gbdt`](gbdt) | Gradient-boosted decision trees |
| [`linear`](linear) | Linear (ridge) and logistic regression |
| [`cluster`](cluster) | k-means clustering |
| [`pca`](pca) | Principal component analysis |
| [`tune`](tune) | Hyperparameter search with cross-validation |
| [`auto`](auto) | Automatic model choice and encoding: linear, trees or network, by goal |
| [`explain`](explain) | Permutation feature importance |
| [`anomaly`](anomaly) | Anomaly detection in a stream: Half-Space Trees |
| [`encoders`](encoders) | Feature encoding for strings and float vectors |
| [`persist`](persist) | Save and load everything as JSON |
| [`onnx`](onnx) | Export models to ONNX and read ONNX models of PyTorch, scikit-learn, LightGBM and XGBoost |
| [`report`](report) | An HTML page of a training run: quality, loss curves, the training doctor and the network |
| [`cmd/gopher-learn`](cmd/gopher-learn) | Command line: train, auto, evaluate, predict, explain, export, import, serve, stream, datasets, try |

## Quickstart

Train a model on a CSV file with a header row and predict from raw values:

```go
package main

import (
	"context"
	"fmt"
	"log"

	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/persist"
)

func main() {
	records, err := model.LoadRecords("machines.csv")
	if err != nil {
		log.Fatal(err)
	}
	m, _, err := model.Train(context.Background(), records, model.Config{
		Target: "status",
		Ignore: []string{"machine_id"},
	})
	if err != nil {
		log.Fatal(err)
	}
	if err := persist.SaveModel("model.json", m); err != nil {
		log.Fatal(err)
	}

	p, err := m.Predict(model.Record{"temperature": "91.5", "vibration": "2.1", "vendor": "acme"})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(p.Label, p.Scores)
}
```

Numbers, dates and other formats in text become scaled features, text columns are encoded, and the network trains with Adam and early stopping. Use `model.Config{Task: nn.Regression}` to predict numbers. See [Models](docs/model.md).

### Using the engine

Train a classifier from a CSV file whose last column is the class label:

```go
package main

import (
	"context"
	"log"
	"os"

	"github.com/breskos/gopher-learn/engine"
	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-learn/persist"
)

func main() {
	data := learn.NewSet(nn.Classification)
	if err := data.LoadCSV("data.csv"); err != nil {
		log.Fatal(err)
	}

	e, err := engine.New(data, []int{20}, engine.DefaultConfig())
	if err != nil {
		log.Fatal(err)
	}
	if err := e.Run(context.Background(), engine.FMeasure); err != nil {
		log.Fatal(err)
	}

	network, eval := e.Winner()
	_ = eval.WriteSummaries(os.Stdout)
	_ = eval.WriteConfusionMatrix(os.Stdout)

	if err := persist.SaveNetwork("network.json", network); err != nil {
		log.Fatal(err)
	}

	label, err := network.Classify(data.Samples[0].Vector)
	if err != nil {
		log.Fatal(err)
	}
	log.Printf("%s -> %s", data.Samples[0].Label, label)
}
```

For regression use `learn.NewSet(nn.Regression)`, choose `engine.Distance` as criterion and call `network.Predict(vector)`. With the default sigmoid output layer, targets must lie in [0, 1]; set `Config.OutputActivation = nn.Linear` for unbounded targets.

### Using the network directly

```go
net, err := nn.New(nn.Config{
	Inputs:           2,
	Hidden:           []int{8},
	Labels:           []string{"same", "different"},
	HiddenActivation: nn.Tanh,
	OutputActivation: nn.Softmax,
})
// ...
loss, err := net.TrainBatch(inputs, targets, 0.5)
label, err := net.Classify([]float64{0, 1})
```

## Documentation

The [documentation index](docs/README.md) orders the guides by what you want to do. Not sure gopher-learn fits? Read [When to use gopher-learn](docs/comparison.md).

- **Start:** [Tour of gopher-learn](docs/tour.md) (ten steps from data to production, one command each), [Models](docs/model.md), [Automatic model choice](docs/auto.md)
- **Models:** [Gradient-boosted trees](docs/gbdt.md), [Classic models](docs/classic.md), [Time series](docs/time-series.md), [Encoders](docs/encoders.md), [Custom losses and gradients](docs/gradients.md), [Engine](docs/engine.md)
- **Quality:** [Evaluation](docs/evaluation.md), [Model selection](docs/selection.md), [Explainability](docs/explain.md), [Training doctor and HTML report](docs/doctor.md)
- **Production:** [Production online learning](docs/service.md), [Online learning](docs/online.md), [Online trees](docs/online-trees.md), [Anomaly detection](docs/anomaly.md), [Performance](docs/performance.md)
- **Elsewhere:** [Interop: ONNX and the command line](docs/interop.md), [Reading ONNX models](docs/onnx-import.md), [Embedded systems](docs/embedded.md), [WebAssembly](docs/wasm.md)
- [Examples](examples), with data in [gopher-learn-data](https://github.com/breskos/gopher-learn-data)
- [Changelog](CHANGELOG.md), including the migration guide from 0.3
- [Roadmap](ROADMAP.md)
- [Contributing](CONTRIBUTING.md), [Security](SECURITY.md), [Code of conduct](CODE_OF_CONDUCT.md)

## License

Apache License 2.0, see [LICENSE](LICENSE). Versions up to and including v0.3.0 were released under the GPL-3.0.
