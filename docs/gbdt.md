# Gradient-boosted trees

Gradient-boosted decision trees (GBDT) are the strongest general method for tabular data: they need no feature scaling, handle very different feature types and nonlinear interactions, train in seconds and rarely need tuning. The [`gbdt`](../gbdt) package implements them in pure Go, deterministic and on all cores.

```go
m, err := gbdt.Fit(train, gbdt.Config{})   // classification or regression, from the set's task
label, err := m.Classify(x)
p, err := m.Probabilities(x)                // one probability per class
y, err := m.Predict(x)                      // regression
e, err := m.Evaluate(test, 0)
base, phi, err := m.Contributions(x, 0)     // why: base + the sum of phi is the score (TreeSHAP)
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
| `Loss`, `Alpha` | `SquaredError`, – | regression: the mean, or with `Quantile` the quantile `Alpha` (default 0.5, the median) |
| `Categorical` | – | the features that hold category codes 0 to 254, split by sets of categories ([categorical splits](#categorical-splits)) |
| `Monotone` | – | per feature +1, -1 or 0: the score only rises, only falls or is free when the feature grows ([monotone constraints](#monotone-constraints)) |

A good recipe: set a `Validation` set, a small learning rate (0.05) and many trees (1000); early stopping picks the number of trees.

## Quantiles

With `Loss: gbdt.Quantile` and `Alpha`, a regression model learns the quantile of the target instead of its mean, with the pinball loss: below the prediction lies the share `Alpha` of the targets. The gradient is the sign of the error weighted by `Alpha`, and every leaf gets the `Alpha` quantile of the residuals of its samples (weighted by the sample weights), so the trees step to the quantile directly; the base is the quantile of the target, and early stopping watches the pinball loss of the validation set.

```go
lo, _ := gbdt.Fit(train, gbdt.Config{Loss: gbdt.Quantile, Alpha: 0.1, Validation: val})
hi, _ := gbdt.Fit(train, gbdt.Config{Loss: gbdt.Quantile, Alpha: 0.9, Validation: val})
// [lo.Predict(x), hi.Predict(x)] holds the target with 80 % probability
```

On noise whose spread grows from 0.1 to 1.6, the models with `Alpha` 0.1, 0.5 and 0.9 have 9.2 %, 51.8 % and 90.4 % of new samples below them, and the interval is five times wider where the noise is large. `model.Config.Intervals` trains both bounds next to the trees of a `model.Model` ([Models](model.md#losses-and-intervals)). Classification always uses the log loss.

## Monotone constraints

Some relations are known before the data is seen: more income never lowers a credit score, a longer delay never raises the satisfaction. A model that has learned noise can still break such a rule here and there, and a rule broken for one customer is hard to explain. `Monotone` makes the rule part of the model: per feature +1 (the score never falls when the feature grows and all other features stay), -1 (it never rises) or 0 (free).

```go
m, _ := gbdt.Fit(train, gbdt.Config{Monotone: []int{+1, -1, 0}}) // income, debt, age
```

How it works, as in XGBoost and LightGBM: a split on a constrained feature is only taken if the leaf values of its sides are in the right order, and its children inherit bounds: everything below the left side stays below the middle of both values, everything below the right side above it. So no deeper split can turn the order around, every tree is monotone, and so is their sum. The score of regression (also with `Quantile`) and the log odds of two classes are constrained, so the probability of the second class is monotone too; several classes have no single score and are refused. The guarantee holds on every input, not only on the training data: the tests walk a grid over each constrained feature from hundreds of points, also for models saved as JSON and exported to ONNX.

The cost is small where the rule is true. On a wavy relation with noise, R² goes from 0.9856 to 0.9829 and the accuracy of two classes from 0.958 to 0.957. On the wine quality data of gopher-learn-data (with the column names of the UCI description as a header), with `alcohol` +1 and `volatile_acidity` -1, R² goes from 0.445 to 0.442 (red) and 0.445 to 0.437 (white), mean of three seeds. `model.Config.Monotone` sets the constraints by column name ([Models](model.md#monotone-constraints)), `gopher-learn train -monotone income=+1,debt=-1` on the command line.

## Missing values

A set with `Missing: true` may hold NaN in its features for missing values, and `gbdt` learns from them directly, as XGBoost and LightGBM do: the missing values of a feature get a bin of their own after the value bins, and every split on the feature tries them on both sides and keeps the better one (`Tree.MissingLeft`). If a node has no missing values in a feature that has them elsewhere, they go to the side with more samples; a feature without any missing values in the training data sends them right, as models saved before v0.17 do. A prediction with NaN goes the learned way, also in the explanations (`Contributions`), after saving and in ONNX (`nodes_missing_value_tracks_true`).

```go
set := learn.NewSet(nn.Regression)
set.Missing = true // NaN means missing; infinite values stay invalid
set.Add(learn.NewRegressionSample([]float64{math.NaN(), 2.5}, 7))
m, _ := gbdt.Fit(set, gbdt.Config{})
```

The other learners (networks, linear models, PCA, anomaly detection, `online`, `tune`) refuse a set with `Missing` with `learn.ErrMissing`. Filling with the median is about as good for trees, because the many equal values get a bin of their own that a split can isolate like an indicator: on random gaps both are within 1 % of each other, and where a gap means something (a sensor that fails when it is hot), the trees are 5 % better (RMSE 0.474 against 0.501). The gains are elsewhere: no fill values to keep, two features fewer per column with gaps, and a model that ONNX can run with gaps. Data without missing values trains and predicts exactly as before, at the same speed. `model.Config.Gaps` passes the gaps of raw records ([Models](model.md#missing-values)).

## Categorical splits

A feature in `Categorical` holds the code of a category, 0 to 254 (NaN for a missing one in a set with `Missing`). A split on it sends a set of categories left instead of the values up to a threshold, so one split can group shops 3, 17 and 42 against the rest, which one-hot features need many splits for and codes taken as numbers cannot do at all. As in LightGBM, the categories of a node are sorted by their ratio of gradient to Hessian (smoothed by 10), and every prefix of the order from both ends, up to 32 categories, is a candidate; with up to four categories each is tried alone against the rest. Categories with fewer than 10 samples in the node are not ordered and stay on the right with those the training did not see, and categorical splits get an extra L2 of 10: with 143 machines and five rows each, ordering them all fit the noise (RMSE 0.0398 against 0.0329 with the encoders), with these rules both are equal, and from 15 rows per machine on the sets win (0.0286 against 0.0331).

```go
m, _ := gbdt.Fit(set, gbdt.Config{Categorical: []int{0}}) // feature 0 is the shop
```

On 60 shops with an effect each and a curved numeric feature, trees of depth 4 reach an RMSE of 0.31 with categorical splits, 0.63 with the codes as numbers and 1.18 one-hot (61 features). The sets are in `Tree.Categories`; predictions, `Contributions`, monotone constraints on the other features and JSON work as for numeric splits, and plain models train and predict exactly as fast as before. The ONNX export refuses trees with categorical splits, because `TreeEnsembleRegressor` of opset 3 cannot express sets. `model.Config.Categories` codes the categorical columns of raw records ([Models](model.md#categories-in-the-trees)).

## Explaining a prediction

`m.Contributions(x, output)` splits the score of one sample into the part of every feature with TreeSHAP (Lundberg et al. 2020): `base` is the mean score over the training data, and `base` plus all contributions is the raw score, exactly (`output` 0 for regression and two classes, where the score is the log-odds of the second class; else the class). The expectation over the features not yet known follows the training samples as the trees split them: every node stores their weight, `Tree.Cover`. Tests compare the result with the Shapley values over all subsets of the features. 200 trees of depth 5 are explained in 0.37 ms with two allocations. `model.Model.Explain` does this for raw records and sums the features of every column ([Explainability](explain.md#one-prediction-modelexplain)).

## Feature importance

`m.Importance()` returns the total gain of the splits on each feature and its share, largest first. On Friedman #1, where only x1–x5 matter, these five features get over 99 % of the gain. The permutation importance of the [`explain`](explain.md) package works too, through `model.Model.Importance` or `explain.Permute` with a score function.

## Raw records

The [`model`](model.md) package trains trees directly on CSV records, with categorical columns encoded and no scaling:

```go
m, _, err := model.Train(ctx, records, model.Config{Target: "price", Task: nn.Regression, Learner: model.Trees})
p, err := m.Predict(model.Record{"area": "84", "city": "leipzig", "rooms": "3"})
```

The held-out validation records (`ValidationRatio`, 20 %) stop the training early. The command line does the same: `gopher-learn train data.csv -target price -learner trees`.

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

## Speed and memory

Apple M1, 8 cores (4 performance, 4 efficiency):

| Operation | Data | Time | Memory per run |
| --- | --- | ---: | ---: |
| `gbdt.Fit` | 10,000 samples × 20 features, 100 trees of depth 6 | 0.10 s | 3.7 MB |
| `gbdt.Fit` | 200,000 × 20, 100 trees of depth 6 | 0.87 s (1.9 s on one core) | 18 MB |
| `gbdt.Fit` | 4,000 × 200 features (high-dim), 200 trees | 0.62 s | |
| `Model.Predict` | 200 trees | 0.74 µs | no allocation |
| `Model.ProbabilitiesInto` | 4 classes × 100 trees | 3.6 µs | no allocation |

What makes it fast and small:

- **One byte per value:** the training data is kept as bin indices (`uint8`), column by column: 200,000 × 20 values take 4 MB instead of 32 MB. The bin edges are computed from at most 50,000 sampled values per feature.
- **Histograms only where needed:** a node that cannot be split any more (maximum depth, too few samples) gets no histogram, which saves the whole last level. Of two children, only the smaller one is summed; the other one is the parent minus the smaller one.
- **Histograms as large as the feature:** a binary feature needs 2 bins, not 256, so models with one-hot or few-valued features need a fraction of the memory. Histogram buffers are reused across nodes and trees.
- **Gradients in node order and as float32:** before a histogram is built, the gradients of the node's samples are gathered into one contiguous array, so the loop over every feature reads them sequentially; float32 halves the memory traffic, the sums stay float64.
- **All cores, same result:** histograms are built per feature, the features are handed out dynamically so slower cores never hold up the rest; large nodes are partitioned in parallel chunks joined in order, and the left sums come from the histogram. The model is bit for bit the same for any number of workers.
- **Compact prediction:** for prediction, the trees are stored as one array of 16-byte nodes in preorder (the left child follows its parent), four nodes per cache line.

## Saving

`persist.SaveGBDT` and `LoadGBDT` store the model as JSON (validated on load: every tree must be a proper binary tree with finite values). Since v0.15 every node also stores its cover, which makes the file about 9 % larger; models saved before load and predict as before, but `Contributions` returns `ErrNoCover` for them. A `model.Model` with trees is saved with `persist.SaveModel` like any other model. `onnx.GBDT` exports the trees to ONNX with the `TreeEnsembleRegressor` operator of the `ai.onnx.ml` domain; see [interop](interop.md).

## Limits

- Missing values need a set with `Missing` ([missing values](#missing-values)); a NaN in a feature that had none in training goes right.
- Trees cannot extrapolate: beyond the range of the training data, the prediction stays constant.
