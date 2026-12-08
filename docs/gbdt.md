# Gradient-boosted trees

Gradient-boosted decision trees (GBDT) are the strongest general method for tabular data: they need no feature scaling, handle very different feature types and nonlinear interactions, train in seconds and rarely need tuning. The [`gbdt`](../gbdt) package implements them in pure Go, deterministic and on all cores.

```go
m, err := gbdt.Fit(train, gbdt.Config{})   // classification or regression, from the set's task
label, err := m.Classify(x)
p, err := m.Probabilities(x)                // one probability per class
y, err := m.Predict(x)                      // regression
e, err := m.Evaluate(test, 0)
```

## How it works

Each round adds a small regression tree that corrects the errors of all trees before it: the tree is fitted to the gradient of the loss (squared error for regression, cross-entropy for classification), and its leaf values are the Newton steps `-G / (H + L2)`, shrunk by the learning rate.

- **Histograms:** every feature is cut once into at most `Bins` (256) value ranges at quantiles of its values. Split search then only sums gradients per range and scans 256 candidates per feature, independent of the number of distinct values. The histogram of one child is computed, the other one by subtracting it from the parent.
- **Trees** grow depth-first up to `MaxDepth`. A split needs at least `MinLeaf` samples and `MinHessian` on each side and a gain above `MinGain`.
- **Classification:** two classes use one tree per round (logistic loss), more classes one tree per class and round (softmax).
- **Deterministic:** histograms are built in parallel per feature and partitions keep the sample order, so the model is bit for bit the same for any number of `Workers` and on any machine; `Seed` drives `Subsample` and `ColSample`.

## Configuration

| Field | Default | Meaning |
| --- | --- | --- |
| `Trees` | 200 | boosting rounds |
| `LearningRate` | 0.1 | shrinkage; smaller values need more trees and generalize better |
| `MaxDepth` | 6 | depth of every tree |
| `MinLeaf` | 20 | minimum samples per leaf |
| `L2`, `MinGain`, `MinHessian` | 1, 0, 1e-3 | regularization of leaf values and splits |
| `Subsample`, `ColSample` | 1, 1 | share of samples and features per tree (stochastic boosting) |
| `Bins` | 256 | value ranges per feature |
| `Validation`, `EarlyStopping` | –, 20 | stop when the validation loss has not improved for 20 rounds, keep the best round |
| `Workers`, `Seed` | all cores, 0 | parallelism, randomness |

A good recipe: set a `Validation` set, a small learning rate (0.05) and many trees (1000); early stopping picks the number of trees.

## Feature importance

`m.Importance()` returns the total gain of the splits on each feature and its share, largest first. On Friedman #1, where only x1–x5 matter, these five features get over 99 % of the gain. The permutation importance of the [`explain`](explain.md) package works too, through `model.Model.Importance` or `explain.Permute` with a score function.

## Raw records

The [`model`](model.md) package trains trees directly on CSV records, with categorical columns encoded and no scaling:

```go
m, _, err := model.Train(ctx, records, model.Config{Target: "price", Task: nn.Regression, Learner: model.Trees})
p, err := m.Predict(model.Record{"area": "84", "city": "leipzig", "rooms": "3"})
```

The held-out validation records (`ValidationRatio`, 20 %) stop the training early.

## Quality

On the synthetic data, compared with the classic baselines on the same split (test part, 30 %):

| Data | Metric | Trees | Linear / logistic | Network |
| --- | --- | ---: | ---: | ---: |
| `classification/spirals` | accuracy | **99.8 %** | 31.7 % | 99.5 % |
| `regression/friedman1` | R² | **0.943** | 0.718 | 0.94 |
| `regression/unscaled` | R² | **0.965** | 0.874 | – |
| `classification/blobs` | accuracy | 99.8 % | 100 % | 100 % |
| `classification/imbalanced` | macro AUC | 0.982 | 0.992 | – |
| `classification/high-dim` | accuracy | 91.9 % | 94.5 % | 92.7 % |

Trees win where the relation is nonlinear and need no scaling; on (nearly) linear problems the linear models stay slightly ahead. Try both.

## Speed

Apple M1, 8 cores:

| Operation | Data | Time |
| --- | --- | ---: |
| `gbdt.Fit` | 10,000 samples × 20 features, 100 trees of depth 6 | 0.16 s |
| `gbdt.Fit` | 4,000 × 200 features (high-dim), 200 trees | 0.9 s |
| `Model.Predict` | 200 trees | 1.6 µs, no allocation |
| `Model.ProbabilitiesInto` | 4 classes × 100 trees | 7.6 µs, no allocation |

## Saving

`persist.SaveGBDT` and `LoadGBDT` store the model as JSON (validated on load: every tree must be a proper binary tree with finite values). A `model.Model` with trees is saved with `persist.SaveModel` like any other model.

## Limits

- Missing values are not supported (like in the rest of gopher-learn): impute them before.
- Trees cannot extrapolate: beyond the range of the training data, the prediction stays constant.
