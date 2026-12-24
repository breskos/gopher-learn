# Online trees

The [`hoeffding`](../hoeffding) package learns decision trees from a stream, one record at a time and with bounded memory. A **Hoeffding tree** grows a split once the data shows it is the right one; an **adaptive random forest** of them notices when the data drifts and replaces its trees. Both need no scaled inputs, learn in microseconds, and save as JSON with everything they need to go on learning. They sit next to the [online network](online.md) and the [service](service.md), which runs either one with delayed feedback and a guardrail.

## Which learner for a stream

Measured with [examples/online-trees](../examples/online-trees) on the drifting streams of [gopher-learn-data](https://github.com/breskos/gopher-learn-data/tree/main/synthetic/online), every record predicted before the learner saw it (test then train), all learners with their defaults:

| Stream | Records | Metric | Tree | Forest | Network | µs per record: tree | forest | network |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `abrupt-drift.csv` | 100,000 | accuracy | 0.8204 | 0.9041 | **0.9346** | 0.5 | 7.9 | 49.5 |
| `gradual-drift.csv` | 100,000 | accuracy | 0.8122 | 0.8808 | **0.9166** | 0.5 | 8.6 | 48.9 |
| `recurring-concepts.csv` | 100,000 | accuracy | 0.7321 | 0.8837 | **0.9139** | 0.5 | 7.0 | 39.6 |
| `sensor-health.csv` | 60,000 | accuracy | 0.9264 | 0.9631 | **0.9838** | 0.6 | 11.2 | 54.9 |
| `room-occupancy.csv` | 16,128 | accuracy | 0.9856 | 0.9883 | **0.9933** | 0.6 | 7.7 | 54.8 |
| `incremental-drift.csv` | 50,000 | MAE | 0.0266 | **0.0223** | 0.0255 | 0.3 | 7.4 | 37.8 |
| `air-quality-aging.csv` | 17,520 | MAE | **0.0103** | 0.0135 | 0.0125 | 0.2 | 5.7 | 32.0 |

The network is the online network of [`online`](online.md) with a hidden layer of 16, inputs standardized with the first 1,000 records, retrained every 1,000 records. What the numbers say:

- **The online network is the most accurate on these classification streams**, at five to seven times the time per record of the forest. Their class boundaries are smooth functions of a few numeric inputs, which a network fits better than splits do. Keep using the network where it is good.
- **The forest is the better regressor on `incremental-drift`**, and always far ahead of a single tree once the data drifts: a tree without detectors keeps the old concept in its leaves (0.73 against 0.88 on recurring concepts).
- **A single tree is the cheapest learner by two orders of magnitude** (0.2 to 0.6 µs per record) and the best on `air-quality-aging`, where a slowly aging sensor makes the linear models in its leaves pay off. A forest whose trees consider all five features there gets 0.0097 (`ForestConfig.Tree.Features = 5`), better than both; with the default (the square root of the features, three of five) it gets 0.0135. On `incremental-drift` the square root is better (0.0223 against 0.0258), so the default stays.
- **Trees need no preparation:** no scaling, no clipping (the network diverges on `air-quality-aging` unless its inputs are clipped to five standard deviations), no learning rate.

## A tree, a forest

```go
cfg := hoeffding.DefaultForestConfig(nn.Classification, 4, []string{"ok", "fault"})
cfg.Seed = 1 // reproducible
f, err := hoeffding.NewForest(cfg)
if err != nil {
	return err
}
for s := range stream { // *learn.Sample with Vector and Label (or Value)
	r, err := f.LearnResult(s) // predict, then learn
	if err != nil {
		return err
	}
	_ = r.Output   // the class probabilities before learning s
	_ = r.Replaced // trees replaced after a drift
}
p, err := f.Predict(x)
```

`hoeffding.New(hoeffding.DefaultConfig(...))` makes a single tree with the same `Learn` and `Predict`. The settings that matter:

| Field | Default | Meaning |
| --- | --- | --- |
| `Config.Grace` | 200 | samples a leaf sees between attempts to split |
| `Config.Delta`, `Config.Tie` | 1e-7, 0.05 | confidence of a split, and the bound below which the best of two close candidates is taken |
| `Config.Bins` | 32 | bins per feature and leaf: the split candidates |
| `Config.MaxLeaves`, `Config.MaxDepth` | 1000, 20 | the bound of the memory |
| `Config.Leaves` | `Adaptive` | `Mean` (class distribution or mean), `ModelLeaves` (Naive Bayes or a linear model), or `Adaptive`: the model once it is better on the samples of the leaf |
| `Config.Features` | all (tree), √inputs (forest) | features a leaf considers |
| `ForestConfig.Trees`, `Lambda` | 10, 6 | trees, and the mean of the Poisson weight of online bagging |
| `ForestConfig.Warning`, `Drift` | 0.01, 0.001 | confidences of the two ADWIN detectors per tree; a negative `Drift` switches replacement off |
| `ForestConfig.Clock` | 1 | how often the detectors check, in values; 8 or 32 learn about a third faster and cost about a point of accuracy on bursty streams |

## How a tree grows

A tree starts as one leaf. The leaf counts its samples per feature in 32 bins: the classes for classification, weight, sum and sum of squares of the target for regression. The bins of the first leaf come from the quantiles of the first 200 samples (with at most 32 distinct values, every value gets its own bin, so binary and small integer features split exactly); a new leaf spreads its bins over the values its parent saw on its side, so the bins stay about equally full as the tree deepens. Every 200 samples the leaf computes the best split of every feature: the information gain, or the share of the variance it removes. It splits on the best one when the Hoeffding bound says that, with probability 1 − δ, the best is better than the second best on infinite data, or when the bound has shrunk below 0.05 and the two are simply equally good. A split needs at least 1 % of the weight on each side.

A leaf predicts the class distribution of its samples or their mean. Adaptive leaves also keep Naive Bayes on their bins (classification) or a linear model on the standardized inputs, learned by normalized least mean squares (regression), and use it once it has made fewer errors on the samples of the leaf. A new leaf starts with the counts of its side and the linear model of its parent, so it predicts well from the first sample on.

Memory is bounded by `MaxLeaves`: a leaf holds `Bins` numbers per feature and class. With ten features and three classes a tree holds at most about 1.3 million numbers (10 MB); `Tree.Size` reports the count. Over a million records of the Friedman stream a tree of at most 200 leaves stayed below its bound of 268,233 numbers, and the time per 250,000 records stayed flat at 134 to 156 ms (tested in `TestBoundedMemory`).

## How a forest adapts

Every tree of the forest sees every record with a weight drawn from a Poisson distribution with mean 6, so the trees differ like those of a random forest, and every leaf chooses its splits from a random subset of the features. Every tree has two ADWIN detectors on its own errors. When its error rises, the warning detector starts a background tree that learns alongside; when the rise is confirmed, the background tree takes over.

The forest of gopher-learn differs from the published algorithm in two ways, both found on the data sets above:

1. **Only a rising error counts.** ADWIN reports any change of the mean, also the falling error of a tree that is learning; the original reacted to those too. On a stable stream that replaced 66 trees in 40,000 records; now it replaces none or one once the trees have grown (`TestForestStable`).
2. **A background tree takes over only once it has made fewer errors** than the tree on the samples since it started, at least `Grace` of them, and it is dropped if it has not after 20 × `Grace` samples. In `sensor-health.csv` and `room-occupancy.csv` the classes come in runs of about 110 to 135 records (a fault lasts a while), so every change of state is a burst of errors without any change of concept. The original replaced good trees with young ones at every burst, 2,611 times in 60,000 records, and reached 0.9003 and 0.9455; with the proof it replaces 198 and 10 trees and reaches 0.9631 and 0.9883. On the streams with real drifts the result is the same as before (abrupt drift 0.9041 against 0.9062).

Classes are voted with the probabilities of the trees, weighted by their accuracy over about the last 500 records; values are averaged.

## In a model, a service and the command line

`model.Forest` is a learner like the others, on raw records with formats and encoders:

```go
m, _, err := model.Train(ctx, records, model.Config{Target: "state", Learner: model.Forest})
// later, in the stream: test then train on raw records
p, err := m.Learn(model.Record{"temperature": "81.2", "vendor": "acme", "state": "ok"})
```

`Train` feeds the records once, in their order; numeric columns are not scaled. `Model.Learn` encodes the record with the columns fitted by `Train`, returns the prediction made before learning it, and learns it; a class `Train` did not see is an error. `Explain` works through the feature means (sampled Shapley values, as for networks). Forests cannot be exported to ONNX: Naive Bayes and linear leaves have no ONNX operator.

`service.NewForest(f, cfg)` runs a forest like a network, with delayed feedback by event ID, the outlier filter, the guardrail on the rolling holdout set, versions, rollback, snapshots (`forest-000042.json`) and the saved state ([service](service.md#forests)). On the command line:

```
gopher-learn train sensors.csv -target state -learner forest -out live.json
gopher-learn serve live.json -learn -save live.json -state state.json
```

A served forest learns only from feedback, and feedback comes later than the prediction. On streams whose recent past predicts the next record well, that delay costs accuracy, whatever the learner: on `sensor-health.csv` the forest reached 0.966 with immediate feedback, 0.941 with feedback 20 records late and 0.896 with 120 records; served with feedback 20 records late and a new live version every 100 updates, 0.869. Repeating the label of the previous record would reach 0.993 there, so on such a stream the lag of the feedback matters more than the learner. `service.Config.PublishEvery` makes the live version follow sooner, at the cost of a copy of the forest per version.
