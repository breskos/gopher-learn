# Explainability

A model that predicts well is not automatically a model you can trust. gopher-learn answers the two questions every user, auditor or colleague asks:

- **Which inputs does the model rely on?** The `explain` package measures it with *permutation feature importance*, which works for every model gopher-learn trains, needs no retraining and gives results in the units of a metric you already know.
- **Why did it predict this for this record?** `model.Model.Explain` splits one prediction into the contribution of every column, which add up to the prediction: exact for trees (TreeSHAP), linear models and networks and ensembles of up to ten columns, estimated for more. See [One prediction](#one-prediction-modelexplain).

## In short

```go
imp, err := explain.Permutation(network, testSet, explain.Config{})
if err != nil {
	return err
}
for _, f := range imp {
	fmt.Printf("%-10s %.3f ± %.3f\n", f.Feature, f.Mean, f.Std)
}
```

For a model trained on raw records (see [Models](model.md)):

```go
imp, err := m.Importance(testRecords, explain.Config{})
```

And for one prediction of such a model:

```go
e, err := m.Explain(record)
// e.Value = e.Base + the Value of every e.Contributions entry
```

## How it works

1. Evaluate the model on test data: this is the **baseline** score, e.g. 95 % accuracy.
2. Take one feature and **shuffle its values across the samples**. Every sample now carries the value of a random other sample for this feature. The distribution of the feature stays the same, but its relation to the target is gone.
3. Evaluate again. If the model relied on the feature, it gets worse; if it ignored it, nothing changes.
4. The **importance** is the loss: baseline minus shuffled score. Repeat the shuffle a few times (`Config.Repeats`, default 5) and report the mean and the standard deviation.

Every feature is shuffled on its own while all others keep their real values. The model is never retrained.

## Reading the result

The result is a list of `explain.Importance`, sorted from most to least important:

| Field | Meaning |
| --- | --- |
| `Feature` | name from `learn.Set.Features` (e.g. the CSV header) or the column name of a model; `x1`, `x2`, … without names |
| `Index` | position of the feature in the input |
| `Mean` | average loss of quality when the feature is shuffled, in units of the metric |
| `Std` | standard deviation of the loss over the repeats |
| `Drops` | the loss of every repeat |

**The unit is the metric.** With accuracy (the default for classification), a `Mean` of 0.15 means the model gets 15 percentage points worse without this feature. With RMSE (the default for regression), it means the root mean squared error grows by 0.15 in the units of the target. The sign is oriented so that **larger always means more important**, also for metrics where lower is better.

**Zero means unused.** Values around zero (within about two standard deviations) mean the model does not rely on the feature. Small negative values are random noise: by chance, the shuffled data happened to suit the model slightly better. They are not an error.

### Example: a shop model

A `model.Model` predicts whether a customer buys, from a numeric score `x`, the income and a color preference. A column of pure random numbers (`noise`) was added on purpose. On 600 test records the model reaches 99.5 % accuracy; `Importance` with 3 repeats gives:

| Column | Mean | Std |
| --- | ---: | ---: |
| `income` | 0.326 | 0.021 |
| `x` | 0.243 | 0.015 |
| `color` | 0.186 | 0.009 |
| `noise` | 0.002 | 0.003 |

Shuffling the income costs 33 accuracy points; the model leans on it most. The noise column is correctly worthless. The categorical `color` column is measured as one column, even though it becomes several encoded inputs inside the model.

### Example: Friedman #1

In this benchmark the target depends on x1 to x5 only: `10 sin(π x1 x2) + 20 (x3 − 0.5)² + 10 x4 + 5 x5`; x6 to x10 are irrelevant. A network trained on 4,200 samples (R² 0.94 on the test data) gives, as RMSE increase:

| Feature | Mean | | Feature | Mean |
| --- | ---: | --- | --- | ---: |
| x4 | 0.0795 | | x8 | 0.0000 |
| x2 | 0.0718 | | x10 | -0.0000 |
| x1 | 0.0678 | | x7 | -0.0000 |
| x5 | 0.0317 | | x6 | -0.0001 |
| x3 | 0.0304 | | x9 | -0.0002 |

All five relevant features come first, all five irrelevant ones are at zero. Both examples run as tests (`model.TestImportance`, `internal/synth.TestImportanceFriedman`), so the documentation stays true.

## Recipes

### Find data leaks

A **leak** is an input that is only known *after* the outcome, for example a voucher that a shop issues only after a purchase. A model happily uses it and looks excellent in testing, but in production the value is not available yet. Leaks show up as one feature that is far more important than everything else.

The shop model above, trained without income but with a `voucher` column that is set for 90 % of the buyers:

| Column | Mean | Std |
| --- | ---: | ---: |
| `voucher` | 0.365 | 0.016 |
| `x` | 0.032 | 0.006 |
| `color` | 0.028 | 0.007 |
| `noise` | 0.001 | 0.001 |

Test accuracy: 95.3 %. Without the voucher column the honest accuracy is 76.8 %, and `x` (0.154) and `color` (0.112) carry the model. If one column dominates like this, check when its value becomes known. IDs, timestamps and columns derived from the target are the usual suspects. (`model.TestImportanceFindsLeak` checks this example.)

### Remove useless features

Features with an importance around zero can usually be dropped: the model gets smaller and faster, which matters on [embedded devices](embedded.md), and less prone to overfitting. Drop them, **retrain** and compare the test score, because the model may redistribute what it learned.

### Compare model versions

Compute the importance for the old and the new model on the same test data. A feature that suddenly matters much more (or no longer at all) explains changed predictions, and a large shift is worth a look before deploying.

### Check what an online learner uses

For a stream, compute the importance of the network of an `online.Online` on recent samples, for example the samples in `o.Data` after a detected drift: `explain.Permutation(o.Network, o.Data, cfg)`. If the important features changed with the drift, the world changed, not only the noise.

## Choosing the metric

`Config.Metric` accepts any `evaluation.Metric`. The default is accuracy for classification and RMSE for regression.

- For imbalanced classes use `evaluation.MacroF1` or `evaluation.BalancedAccuracy`: with 95 % of one class, a feature can matter a lot for the rare class without moving the accuracy.
- `evaluation.LogLoss` also sees changes in confidence that do not flip a prediction, so it shows smaller effects.
- Use the metric you care about in production; the importance answers "how much of *this* do I lose without the feature".

## Cost

Every importance computation evaluates the model `1 + features × repeats` times on the test data. Measured on an Apple M1 with a network of 32 hidden neurons, 1,000 test samples and 5 repeats:

| Features | Evaluations | 1 core | 8 cores |
| ---: | ---: | ---: | ---: |
| 10 | 51 | 35 ms | 16 ms |
| 50 | 251 | 198 ms | 61 ms |
| 200 | 1,001 | 2.0 s | 0.44 s |

The shop model (5 columns, 600 records, 5 repeats) takes 16 ms on one core and 9 ms on eight.

Features are evaluated in parallel on all cores; `Config.Workers` limits that, and the result does not depend on it (every feature has its own shuffle seed). To make it faster:

- Use fewer test samples: 1,000 to 5,000 are usually enough for stable values; check that `Std` is small compared with `Mean`.
- Use fewer repeats (`Repeats: 2` or `3`) for a first look, more for a report.
- Compute it once per model version, not per request.

## Limits

- **It explains the model, not the world.** A high importance means the model relies on the feature, not that the feature causes the outcome. A model may use a proxy, e.g. the postal code instead of the income.
- **It explains the model as a whole, not a single prediction.** It does not tell why one customer got a particular answer; [Model.Explain](#one-prediction-modelexplain) does.
- **Correlated features share their importance.** If two features carry the same information, the model can fall back on one when the other is shuffled, so both look less important than they are. Look at such features together, or drop one and retrain to see the real effect.
- **Shuffling can create unrealistic samples**, e.g. a 30 m² flat with 9 rooms, when features depend on each other. The model is then judged partly on inputs it never sees in practice. With strongly dependent features, interpret the values with care.
- **Use test data.** On training data the importance also rewards what the model merely memorized, so overfitted features look more important than they are.

## Other models

`explain.Permute` computes the importance for anything you can evaluate: give it the feature names, the number of samples and a function that returns the score with one feature shuffled (row `i` takes the value of row `order[i]`; feature `-1` means unshuffled). `explain.PermuteParallel` does the same on several cores, with one score function per worker:

```go
imp, err := explain.Permute(names, rows, func(feature int, order []int) (float64, error) {
	return myScore(feature, order)
}, evaluation.Accuracy, explain.Config{})
```

## One prediction: Model.Explain

`Model.Explain` says how much every column of a record moved its prediction:

```go
e, err := m.Explain(model.Record{"ordered": "14.03.2026 23:10", "packing": "35 min", "price": "€ 12,50",
	"discount": "5 %", "express": "nein", "weight": "16,2 kg"})
fmt.Printf("%s: %s %.3f = base %.3f", e.Label, e.Scale, e.Value, e.Base)
for _, c := range e.Contributions {
	fmt.Printf(" %+.3f (%s)", c.Value, c.Column)
}
// late: log-odds 3.613 = base 0.388 +0.021 (discount) +0.697 (express) +1.861 (ordered) +0.049 (packing) +0.006 (price) +0.593 (weight)
```

The contributions are **Shapley values**: the share of the difference between the prediction and a base that every column is responsible for, fairly split over all orders in which the columns could be revealed. They add up: `Base` plus all contributions is `Value`, up to rounding. A column is explained as one, whatever it encodes to: the one-hot features of a category, the parts of an e-mail address, the missing-value indicator of a number.

| Field | Meaning |
| --- | --- |
| `Label` | the class whose score is explained, the one `Predict` returns (empty for regression) |
| `Scale` | what `Base` and `Value` are: `value` (regression), `log-odds` of the class (trees and logistic regression with two classes), `score` (their class score before the softmax with more classes), `probability` (networks and ensembles) |
| `Base` | the output without knowing the record (see below) |
| `Value` | the output explained |
| `Contributions` | one per column, in the order of the columns; positive values raise the output |
| `Exact` | true unless the contributions were estimated from sampled orders |

### How it is computed

| Learner | Method | Base | Exact |
| --- | --- | --- | --- |
| Trees | TreeSHAP (Lundberg et al. 2020): the expected output when only some columns are known, over the training records as the trees split them | the mean output over the training records | yes |
| Linear and logistic regression | the coefficients times the distance of the features to their mean | the output for the mean features | yes |
| Networks, ensembles | the output when the unknown columns take the mean of their training features, over all orders of the columns | the output for the mean features | up to 10 columns; with more, 64 sampled orders (half of them reversed), fixed seed |

For trees, every node keeps the weight of the training records that reached it (`gbdt.Tree.Cover`); the test compares TreeSHAP with the Shapley values computed over every subset of the features, on regression, weighted, subsampled, quantile and two- and three-class models, to 1e-9. For models of more than ten columns the sampled contributions still add up exactly (each order adds up), and on a network of twelve columns they are within 5 % of the largest exact contribution. The same record always gets the same explanation.

### Example: a proxy feature

In `explain/proxy-feature.csv` of [gopher-learn-data](https://github.com/breskos/gopher-learn-data/tree/main/synthetic), y = 0.6 x1 + 0.3 x3 + noise, with x1, x3 uniform in [0, 1]; x2 is a near copy of x1 (correlation 0.98) without an effect of its own, x4 to x6 are noise. The mean absolute contribution of a column on 1,000 new records should then be 0.6 · E|x1 − 0.5| = 0.15 for x1 and 0.075 for x3:

| Column | trees | linear | network | permutation importance (trees) |
| --- | ---: | ---: | ---: | ---: |
| x1 | 0.142 | 0.147 | 0.144 | 0.215 |
| x2 | 0.005 | 0.000 | 0.004 | 0.001 |
| x3 | 0.075 | 0.076 | 0.074 | 0.103 |
| x4–x6 | ≤ 0.001 | ≤ 0.001 | ≤ 0.001 | 0.000 |

All three models put the weight where the data was made from and do not blame the proxy. A model that used x2 in place of x1 would show it here, too: the explanation describes the model, not the world.

### On the command line and over HTTP

```
gopher-learn explain orders.json order.json          # a table, the largest contributions first
gopher-learn explain orders.json order.json -json    # the Explanation as JSON
curl -X POST localhost:8080/explain -d @order.json    # gopher-learn serve, the same as JSON
```

See [cmd/gopher-learn](../cmd/gopher-learn) and [Interop](interop.md).

### Cost

| Model | Time per record |
| --- | ---: |
| 200 trees of depth 5 (TreeSHAP) | 0.22 ms |
| linear regression, 6 columns | 1.2 µs |
| network of 32 neurons, 3 columns (8 subsets) | 5 µs |
| network, 6 columns (64 subsets) | 22 µs |
| network or ensemble, more than 10 columns | about 64 × columns predictions |

Measured on an Apple M-series machine, one core. TreeSHAP grows with the number of trees times the number of leaves times the depth squared; networks with 2 to the number of columns, up to ten.

### Limits

- **The mean is a simplification.** Networks and ensembles are explained against the mean of the training features. When columns depend on each other, a record with some columns at their mean may be one that never occurs; the contributions are exact for that reference, not for the distribution of the data. Trees use the distribution the trees saw instead.
- **Calibration and thresholds are not part of it.** The explained value is the score before them; the label is the one `Predict` returns.
- **Intervals are not explained**, only the point prediction.
- **Models saved before v0.15 and models read from ONNX have no cover and no feature means:** `Explain` returns `gbdt.ErrNoCover` or `model.ErrNoMeans`. `Model.SetBackground(records)` computes both from records like the training data (`gbdt.Model.SetCover` for trees alone), or train them again. Trees without cover fall back to the means where they have them.
