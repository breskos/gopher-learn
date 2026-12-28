# Roadmap

> **The simplest pure-Go library for tabular data and online learning — no cgo, embeddable in any Go service.**

gopher-learn does not try to compete with PyTorch, GoMLX or ONNX Runtime. It focuses on small and medium tabular models and on models that keep learning while a service runs. Every feature below is judged against that focus.

Until v1.0.0 minor versions may change the API; every breaking change is listed in the [changelog](CHANGELOG.md) with migration notes. Patch versions never break the API.

## Overview

| Version | Theme | Status |
| --- | --- | --- |
| v0.4.0 | Rewrite for current Go, Apache-2.0 | released |
| v0.4.x | Project hygiene | released (v0.4.1) |
| v0.5.0 | Tabular essentials | released |
| v0.6.0 | Online learning done right | released |
| v0.7.0 | Performance and robustness | released |
| v0.8.0 | Model selection and explainability | released |
| v0.9.0 | Classic models | released |
| v0.10.0 | Production online learning | released |
| v0.11.0 | Gradient-boosted trees | released |
| v0.12.0 | Interop and tooling | released |
| v0.13.0 | Automatic model choice and encoding | released |
| v0.13.1 | Formats in parts, ensembles and tuning | released |
| v0.14.0 | Honest evaluation: time, weights and thresholds | released |
| v0.15.0 | Explanations, intervals, anomalies and custom losses | released |
| v0.15.1 | ONNX import | released |
| v0.15.2 | Tightening: newer trees, explanations without statistics, service state | released in v0.20.0 |
| v0.16.0 | Online trees | released in v0.20.0 |
| v0.17.0 | Trees with constraints, gaps and categories | released in v0.20.0 |
| v0.18.0 | Time series features and performance | released in v0.20.0 |
| v0.19.0 | WebAssembly and TinyGo | WebAssembly released in v0.20.0; TinyGo moved to v0.22.0 |
| v0.20.0 | Developer experience | released (2026-12-27), with v0.15.2 to v0.19.0; playground and notebooks moved to v0.22.0 |
| v0.21.0 | Network building blocks for reinforcement learning | released (2026-12-28) |
| v0.22.0 | TinyGo, playground and notebooks | planned |
| v1.0.0 | Stable API | planned |

v0.15.2 to v0.19.0 were developed on one branch and released together as v0.20.0; they have no tags of their own. Their sections below keep their requirements and say what was done.

## v0.4.x — Project hygiene

No API changes.

- Runnable examples (`Example…` tests) for every package on pkg.go.dev
- Fuzz tests for the CSV and LIBSVM loaders
- `CONTRIBUTING.md`, issue and pull request templates, `good first issue` labels
- Coverage and Go Report Card badges
- Move the logo into the repository (served over HTTPS)

## v0.5.0 — Tabular essentials

Make gopher-learn a serious choice for everyday tabular problems.

- **Feature scaling:** standard and min-max scalers in `learn`, fitted on training data and persisted
- **CSV loading:** header rows, selectable target column, ignored columns, clear errors for missing values
- **Metrics:** MAE, RMSE and R² for regression; log loss and ROC-AUC for classification
- **Optimizers:** momentum and Adam, plus L2 weight decay
- **Training API:** `nn.Fit` with epochs, batch size, validation split, learning-rate schedule and early stopping; the engine builds on it
- **Data splits:** stratified split and k-fold cross-validation
- **Pipeline model:** encoders, scaler and network saved as one artifact, used with `model.Predict(record)` on raw input
- Persistence format version 2 (version 1 files stay readable)

## v0.6.0 — Online learning done right

The distinguishing feature of gopher-learn.

- **Prequential evaluation** (test-then-train) instead of evaluating on samples that were already trained on
- **Concept drift detection** (ADWIN, Page-Hinkley) with hooks to react to drift
- **Bounded memory:** sliding window and reservoir sampling instead of an ever-growing data set
- **Encoders:** hashing trick (fixed dimensions, ideal for streams), TF-IDF weighting, one-hot for numeric categories

## v0.7.0 — Performance and robustness

Goal: fast, small enough for embedded devices and robust against bad data.

- Parallel mini-batch training with goroutines
- Optional `float32` networks (inference-only `Network32` with a compact binary format)
- Benchmarks in CI with regression alerts
- Allocation-free inference, faster pure-Go kernels and hardened loading
- Dropout, layer normalization, selectable weight initialization
- ~~Optional BLAS backend behind a build tag~~: dropped, because it needs cgo, which defeats the embedded goal; optimized pure-Go kernels instead

## v0.8.0 — Model selection and explainability

- Hyperparameter search (random and grid) on top of `nn.Fit` and cross-validation
- Permutation feature importance

## v0.9.0 — Classic models

Strong, fast baselines that every tabular project needs.

- Linear and logistic regression
- k-means clustering
- PCA

## v0.10.0 — Production online learning

Goal: a stable online learning service that works with delayed feedback and later corrections of labels and values, and protects the live model against noisy data and degradation.

Implemented in the [`service`](service) package, see [docs/service.md](docs/service.md).

Data flow: input → `event_id` and live prediction → park the input vector (ID store) → later feedback or correction by `event_id` → outlier filter and replay buffer → online update (with clipping and drift check) → guardrail test → live swap or rollback.

### Functional requirements

| ID | Requirement | Description | Status |
| --- | --- | --- | --- |
| FR-01 | ID-based delayed feedback | Every prediction gets a unique `event_id`. Its input vector is stored temporarily until the true label or regression value arrives. | done: `Predict` / `PredictID` and `Feedback`, with TTL and capacity |
| FR-02 | Later correction | Labels or values already given can be overwritten by `event_id`, which triggers another update. | done: feedback for a labeled event replaces it and trains again |
| FR-03 | Experience replay | A sliding window (ring buffer) of past labeled samples, addressable by `event_id`. Every online update trains the new or corrected sample together with a sample from the buffer to prevent catastrophic forgetting. | done: ring buffer by event ID, 15 replay samples per update |
| FR-04 | Concept drift detection | Continuous monitoring of the prediction error. On significant changes the learning rate is adapted automatically or a warning is raised. | done: ADWIN / Page-Hinkley, `OnDrift` warning, learning-rate boost, replay forgets the old concept |
| FR-05 | Exploration vs. exploitation (optional, for agents) | Controlled trying of alternative actions (e.g. ε-greedy) to avoid dead ends caused by one-sided feedback. | done: `Epsilon` for classification |

### Non-functional requirements and guardrails

| ID | Requirement | Description | Status |
| --- | --- | --- | --- |
| NFR-01 | Outlier filter and plausibility | Incoming feedback is checked for outliers and valid ranges before training, so single corrupt values cannot destroy the network. | done: ranges, robust z-score, custom `Check`; regression needs no targets in [0, 1] (linear outputs and target scaling exist since v0.5) |
| NFR-02 | Gradient clipping / step limit | The largest weight change per update is limited. | done: `ClipNorm` on every update, non-finite steps skipped |
| NFR-03 | Snapshot versioning and auto-rollback | Model weights are persisted regularly. Before going live (or periodically) the network is checked against a stable reference set; if the quality drops, it is rolled back automatically. | done: versions with history, reference set or rolling holdout, auto-rollback, `SnapshotDir` |
| NFR-04 | Decoupled inference and training | Live predictions must not be blocked or see inconsistent weights while updates run (shadow update and atomic model swap). | done: live version behind an atomic pointer, training on a shadow copy |

## v0.11.0 — Gradient-boosted trees

The state of the art for tabular data and usually stronger than neural networks there.

- Gradient-boosted decision trees for classification and regression: done in the [`gbdt`](gbdt) package ([guide](docs/gbdt.md)), histogram-based, deterministic and parallel
- Same `Fit` / `Predict` / persistence interface as the other models: done, plus trees as a learner of `model.Model` for raw records

## v0.12.0 — Interop and tooling

Done, see [docs/interop.md](docs/interop.md):

- **ONNX export** to serve gopher-learn models anywhere and to exchange models with the Python ecosystem: the [`onnx`](onnx) package exports models, networks, trees and linear models; CI checks every export with ONNX Runtime
- **ONNX import** ([v0.15.1](#v0151--onnx-import)): networks, trees and linear models of PyTorch, scikit-learn, LightGBM and XGBoost become gopher-learn models, in the profile defined in [docs/onnx-import.md](docs/onnx-import.md); `gopher-learn import`
- **CLI:** `gopher-learn train data.csv` and `gopher-learn evaluate`, plus `predict` and `export`
- **Serving:** `gopher-learn serve model.json` as an HTTP endpoint, with `-learn` for online learning through the `service` package

## v0.13.0 — Automatic model choice and encoding

Goal: hand gopher-learn a CSV file or records and a goal — accuracy, speed, size or a balance of them — and it trains several kinds of model, compares them fairly and returns the best fit for that goal, with a report that explains the choice. Users should not need to know whether their data is linear, needs trees or a network, nor how text, codes or gaps in their data should become features: they pour in raw records and get a finished encoding together with the fitting model.

All building blocks exist: linear and logistic regression (v0.9), networks and `tune` (v0.5, v0.8), gradient-boosted trees (v0.11), `model.Model` for raw records, float32 networks (v0.7) and ONNX export (v0.12). What is missing is the part that lets them compete and decides.

Planned for a new `auto` package and a `gopher-learn auto` command:

```go
m, report, err := auto.Fit(ctx, records, auto.Config{
	Target:     "price",
	Goal:       auto.Balanced,          // Accuracy, Speed, Size or Balanced (default)
	MaxSize:    64 << 10,               // optional hard limits: bytes of the saved model …
	MaxLatency: 5 * time.Microsecond,   // … time per prediction …
	Budget:     time.Minute,            // … and time for the whole search
})
fmt.Print(report) // ranking, measurements and why the winner was chosen
persist.SaveModel("model.json", m)
```

```
gopher-learn auto data.csv -target price -goal size -budget 1m
```

### How it decides

1. **Profile the data:** rows, features, share of categorical columns, missing values, task, class balance. From this it picks the metric (balanced accuracy or macro F1 for imbalanced classes, accuracy otherwise; RMSE for regression, or the metric set in `Config.Metric`) and drops candidates that cannot win (for example large networks on a few hundred rows).
2. **Candidates:** linear or logistic regression; gradient-boosted trees in several sizes (shallow and few rounds up to deep and many); networks small and large; with the goal Size or Speed also float32 networks. `Config.Learners` restricts the list.
3. **Fair comparison:** every candidate is scored on the same folds, and all preprocessing (encoders, scaling) is fitted on the training part of each fold only, as `tune` does today.
4. **Within the budget:** successive halving: all candidates train on a small part of the data first; only the best move on to more data and the full cross-validation. The search stops at `Config.Budget` or when the context is cancelled and returns the best result so far.
5. **Measure everything:** for every candidate the score (mean and standard deviation over the folds), the size of the saved model in bytes, the time per prediction (measured, not estimated) and the training time.
6. **Choose by goal:** hard limits (`MaxSize`, `MaxLatency`, `MaxTrainTime`) filter first. Then:
   - **Accuracy:** the best score.
   - **Size / Speed:** the smallest / fastest model whose score is within `Config.Tolerance` (default 1 %) of the best.
   - **Balanced:** the simplest model (linear < small trees < network < large trees, then size) that is within one standard deviation of the best.
7. **Final fit:** the winner is trained again on all data and returned as a normal `model.Model`, so it can be saved, served (`gopher-learn serve`), exported to ONNX and explained like every other model.

### Report

`auto.Report` lists every candidate with score, size, latency and training time, marks the ones on the Pareto front (no other candidate is better in score and size and speed) and states the decision in one sentence, for example: *"Trees are 0.3 % more accurate but 40× larger; chose logistic regression (goal Size)."* It prints as a table and is available as data for the CLI and later for the HTML report (v0.20).

### Requirements

| ID | Requirement | Description | Status |
| --- | --- | --- | --- |
| FR-01 | Linear learner in `model.Model` | `model.Config.Learner = model.Linear` trains linear or logistic regression on raw records, so a linear winner is a `model.Model` too (persistence, serving and ONNX export included). | done: `model.Linear`, `Model.Learner` |
| FR-02 | Search for every learner | `tune` (or `auto`) searches trees and linear models, not only networks, on the same folds. | done in `auto`: all learners on the same stratified folds through `model.Train` |
| FR-03 | Goals and limits | `Goal` (Accuracy, Speed, Size, Balanced), `Tolerance`, `MaxSize`, `MaxLatency`, `MaxTrainTime`, `Budget`, `Metric`, `Learners`. | done |
| FR-04 | Successive halving | Candidates are pruned on growing subsets so large data sets stay within the budget. | done: up to four rounds, each on three times the rows of the one before (at least 500), the last on all rows, keeping the best third and every candidate close to the best |
| FR-05 | Report | Ranking, measurements, Pareto front and a readable reason for the choice. | done: `auto.Report` |
| FR-06 | CLI | `gopher-learn auto data.csv -target … -goal … -budget …` writes the model and prints the report. | done |
| FR-07 | Encoding per column | For every column, the suitable encodings are compared on the same folds (text: dictionary, words, TF-IDF, hashing, character n-grams; whole numbers with few values: number or category codes) and the one that separates the data best is kept; `Config.Encodings` fixes encoders. | done: two probes (linear, small trees) on up to 3,000 rows; best score, among those within one standard deviation the fewest features; `Report.Encodings` |
| FR-08 | Missing values | Missing numbers (empty, NA, ?) do not stop the search: they are filled from the training part of each fold, and the gap itself becomes a feature. | done: `model.Config.Impute` (median plus indicator), always on in `auto`; `gopher-learn train -impute` |
| FR-09 | Formats in text | Dates, times, durations, yes/no and formatted numbers (decimal comma, thousands separators, percent, currency, units) hidden in text columns are recognized and turned into features; IDs and constant columns are left out. | done: `model.Date`, `Duration`, `Boolean`, `Column.Decimal`/`Unit`, detected when every value fits; `auto` leaves out IDs, running numbers and constant columns |
| FR-10 | Orders, tags and lists in text | Levels of a known or given order (low/medium/high, S/M/L), tag lists (a; b; c) and lists of numbers (embeddings) are recognized and encoded as positions, one feature per tag and one per number. | done: `model.Ordinal` with `Column.Levels` and `Config.Levels`, `model.Vector` with `Column.Size` and `Column.Fills`, `encoders.StringTags`; `auto` compares ordinal against categories and offers tags |
| NFR-01 | Deterministic | The same seed gives the same winner on any number of cores (as `tune` and `gbdt` already are). Latency is measured but only used for decisions when it differs clearly, so timing noise cannot flip the choice. | done: scores and choice do not depend on the workers; latencies within 1.5× count as equal |
| NFR-02 | No leakage | Preprocessing is fitted inside each fold only; the final model never sees the test data of the comparison. | done: `model.Train` per fold |
| NFR-03 | Bounded memory | Candidates are trained and dropped one after another per worker; the search keeps only scores and the current best models. | done: one model per candidate (first fold) for size and latency |

### Data and example

- An example (`examples/auto`) that runs `auto.Fit` on several synthetic data sets and shows that a different model wins each time, and why: linear data → linear model, Friedman #1 → trees, spirals → network, any data with the goal Size → the smallest model within the tolerance. Needs no data files.
- Tests that assert exactly these choices, so the decision logic cannot silently change.
- If needed, a new synthetic data set in gopher-learn-data with a purely linear relation (for the "linear wins" case).
- A guide `docs/auto.md`.

Status: implemented in the [`auto`](auto) package and `gopher-learn auto`, see [docs/auto.md](docs/auto.md). Deviations from the plan:

- Friedman #1 goes to trees only with the full 20,000 rows of the catalog; on a few thousand rows the small network wins, because the function is smooth. The example and the tests use loan decisions from rules on numbers and categories for "trees win" instead.
- The data for "linear wins" and "trees win" is generated (`synth.LinearRecords`, `synth.RulesRecords`) instead of taken from the existing catalog; together with the reviews, orders and tickets it is in the new folder `auto` of gopher-learn-data, so `gopher-learn auto` can be tried on files.
- No float32 networks among the candidates: `model.Model` holds float64 networks; the guide shows how to convert the chosen network.
- Added during the release: the encoding of every column is chosen like the model (FR-07), missing numbers are imputed (FR-08) and formats, orders, tags and lists hidden in text are read (FR-09, FR-10), so the whole of gopher-learn-data runs through `auto.Fit`. The quality tests check that free text gets a word encoding (`synth.ReviewsRecords`), that `loading/missing-values.csv` trains and that the formats of the files in `auto` survive the round trip through CSV; `gopher-learn train` and `auto` take `-levels`.

### Not in this release

- Ensembles of several models (stacking, voting): in v0.13.1.
- Automatic feature engineering (interactions, polynomial features).
- Further formats (stage 3): e-mail addresses, URLs, IP addresses, phone numbers, postal codes and coordinates split into their parts, Unix timestamps and mixed units in one column: in v0.13.1.
- Pretrained text embeddings; the text encoders count words or character n-grams.
- Searching hyperparameters of the winner beyond the predefined sizes: in v0.13.1.

## v0.13.1 — Formats in parts, ensembles and tuning

The three parts that v0.13.0 left out, in a patch release without breaking changes (new kinds, fields and functions only).

| ID | Requirement | Description | Status |
| --- | --- | --- | --- |
| FR-11 | Formats in parts | E-mail addresses, URLs, IP addresses, phone numbers and postal codes become their parts (domain, host, network, country code, region; encoded as categories) and flags (free mail, https, IPv6, private), coordinates become latitude, longitude and the point on the sphere, Unix timestamps become dates, mixed units of one quantity (500 g, 1,2 kg, 0,8 t) the number in the base unit. A format counts only if every value fits; numbers and lists that could be postal codes, phone numbers, times or coordinates need a column name that says so. `auto` compares every such format with its plain reading (FR-07). | done: `model.Email`, `URL`, `IP`, `Phone`, `PostalCode`, `Coordinates`, Date layouts `unix` and `unixms`, `Column.Family` |
| FR-12 | Ensembles | Voting (probabilities or values averaged, weighted by the cross-validated score) and stacking (a logistic or linear regression on out-of-fold predictions of the members) of the best model of every learner, up to three. In `auto` two more candidates, scored on the out-of-fold predictions of the search; size and latency are those of all members together; Balanced takes one only if no single model is within one standard deviation. | done: `model.Ensemble`, `Vote`, `Stack`, `TrainEnsemble`, learner `model.Combined`; candidates `voting` and `stacking` |
| FR-13 | Tuning the winner | A second phase after the choice: configurations around the winner (trees: depth ±1, learning rate 0.03–0.2, leaf size, L2, subsample; networks: layer sizes, learning rate, dropout, weight decay; linear: L2) with successive halving, the last round on the winner's folds, within the rest of the budget. Adopted only if more than one standard deviation better and within the limits and the goal; the report shows before and after. `tune` searches trees and linear models too. | done: `auto.Config.Trials`, `Report.Tuning`; `tune.SearchTrees`, `tune.SearchLinear`, `tune.TreesSpace`, `tune.LinearSpace` |

Not done: ONNX export of ensembles (an ensemble is refused with a clear error; its members export) and of the new kinds, which have no ONNX equivalent.

## v0.14.0 — Honest evaluation: time, weights and thresholds

Goal: the scores that `auto`, `tune` and `model` report are the scores a user gets in production, also for data in time order, rare classes and decisions that need a threshold. Today folds are drawn at random, so on data in time order the models learn from the future and look better than they are; rare classes can only be handled by the choice of the metric; and the scores of trees and networks are no probabilities a decision can rely on. All three are quality problems that users do not notice themselves.

| ID | Requirement | Description | Status |
| --- | --- | --- | --- |
| FR-01 | Folds in time order | `auto.Config.TimeColumn` and `tune.Config.Ordered` cross-validate with growing windows: every fold trains on the past and is scored on the period after it, optionally with a gap between them (`Gap`). The final model trains on all records. | done |
| FR-02 | Time order by default in `auto` | When exactly one column is a date (not only a time of day), `auto.Fit` uses it as `TimeColumn` and says so in the report; `TimeColumn: "-"` turns it off. With several date columns the report warns that the folds are random. | done |
| FR-03 | Sample and class weights | `gbdt`, `linear` (both models) and `nn.Fit` take a weight per record; `model.Config.Weight` names a weight column, `model.Config.ClassWeights` sets weights per class and `model.BalancedWeights` weights classes inversely to their frequency. Metrics in `evaluation` take weights too. | done, except weighted metrics: `evaluation.Evaluation` counts records in exported `int` fields, so they would break the API; planned for v1.0 |
| FR-04 | Rare classes in `auto` | For an imbalanced target, `auto.Fit` compares every candidate with and without balanced weights on the same folds and keeps the better; the report shows both. | done |
| FR-05 | Calibration | `model.TrainCalibrated` and `model.FitCalibration` fit Platt scaling or isotonic regression on out-of-fold predictions, so the scores of trees, networks and ensembles are probabilities; the model stores the calibration and applies it when it predicts. `evaluation` gains the Brier score and a reliability table. `auto.Fit` calibrates when it improves the log loss. | done |
| FR-06 | Decision threshold | Binary classifiers get `Model.Threshold`; `model.ChooseThreshold` and `auto.Config.Threshold` choose it on out-of-fold predictions for a target: best F1, best balanced accuracy, precision of at least x, false positive rate of at most x, or the lowest cost for a cost matrix. `Prediction` reports the label by the threshold and the calibrated score. | done |
| NFR-01 | No leakage | Calibration and threshold are fitted on out-of-fold predictions only; time folds never train on a record later than one they are scored on (tested). | done |
| NFR-02 | Deterministic | Same seed, same folds, weights, calibration and threshold on any number of cores. | done |
| NFR-03 | Compatible | Models saved before load and predict as before; without weights, calibration and threshold every result of `model` stays bit for bit the same; `auto.Fit` changes by design (time folds, `+w` twins, calibration, see the change log). `onnx.Model` exports both calibrations and thresholds, checked against ONNX Runtime. | done |

Data and tests (done: `auto/demand.csv` and `auto/payments.csv` in gopher-learn-data with the quality test `TestAutoTimeAndRareFiles`, plus generators in the tests of `auto`, `tune` and `model`): a synthetic data set with a trend over time on which random folds clearly overestimate the score and time folds do not (RMSE 3.6 against 16.3), and a fraud-like data set with 3 % positives on which weights raise the balanced accuracy from 0.50 to 0.73 and the threshold holds its false positive rate on new records.

Added during the release: `auto.Config.Calibration` chooses the calibration (best, Platt, isotonic or none), isotonic calibration is exported to ONNX, the threshold is for the rarer class by default, and tree thresholds in ONNX round to the nearest float32 (a fix for inputs that equal a threshold).

## v0.15.0 — Explanations, intervals, anomalies and custom losses

Goal: answers to the three questions a service is asked after "what is the prediction": *why?*, *how sure is it?* and *is this record normal?* All three serve models that run inside a Go service, the focus of gopher-learn; the anomaly detector learns from the stream like the online learners, instead of being one more batch model.

Networks get a fourth part: training with a loss the caller defines, given as the gradient at the outputs of the network. A network then learns a median or a quantile instead of a mean, ignores outliers, or learns a policy whose loss depends on rewards rather than targets, which is what [gopher-reward](https://github.com/breskos/gopher-reward) needs for PPO, actor-critic, DQN and SAC. The batched training on all cores, the optimizers, gradient clipping and the protection against NaN stay as they are; only the first step of the backward pass, the gradient at the outputs, comes from outside. It is not an automatic differentiation: the networks stay the dense networks of `nn`.

| ID | Requirement | Description | Status |
| --- | --- | --- | --- |
| FR-01 | Explaining single predictions | `Model.Explain(record)` returns the contribution of every raw column to one prediction plus the base value, so that they add up to the prediction (raw score for classification). Exact for trees (TreeSHAP) and linear models (coefficient times the distance to the mean), approximated for networks and ensembles (sampling Shapley values with a fixed seed). The features of one column (one-hot, parts, dates) are summed to that column. | done: TreeSHAP for trees (`gbdt.Model.Contributions`, every node keeps its cover), exact for linear and logistic regression, baseline Shapley against the feature means for networks and ensembles (exact up to ten columns, else 64 antithetic orders); `Explanation` with base, value, scale and one contribution per column |
| FR-02 | Explanations in the service and the CLI | `POST /explain` in `service` and `gopher-learn serve`, `gopher-learn explain model.json record.json`. | done: `gopher-learn explain` (table or `-json`) and `POST /explain` in `gopher-learn serve`, with `-learn` on the live network; `service` serves networks on feature vectors, so the explanation of raw records lives in `model` |
| FR-03 | Prediction intervals | `gbdt.Config.Loss = gbdt.Quantile` with `Alpha` trains quantile regression; `model.Config.Intervals = []float64{0.1, 0.9}` trains the quantile models next to the model, and `Prediction.Interval` (`Low`, `High`) gives the interval. `auto.Fit` reports the coverage of the interval on its folds (in time order where it uses them). | done: `gbdt.Quantile` with `Alpha`, `model.Config.Intervals` for networks (two more outputs) and trees (two quantile models, `Model.Bounds`), `low` and `high` in `predict` and `serve`, `Report.Interval` in `auto` with the coverage per fold; adopted only within 10 points of 80 %. ONNX export of intervals is not in this release |
| FR-04 | Anomalies in a stream | A new package `anomaly` with Half-Space Trees: a detector that learns one record at a time with bounded memory and forgets the old normal when the data drifts, with `Learn`, `Score` (between 0 and 1) and a threshold for a share of anomalies. A first pass over a `learn.Set` starts it on history. Saved and loaded like the online learners. | done: package `anomaly` with `New`, `Fit`, `Learn`, `Score`, `Threshold`, two windows and a rebuild when the data leaves the range, `persist.SaveAnomaly` (kind `anomaly`) |
| FR-05 | Anomalies in the service | `service.Config.Anomaly` scores every record sent to `/predict` (`"anomaly"` in the answer) and keeps the detector learning from the records it sees; `gopher-learn serve -anomaly`. A record far outside the training data is flagged instead of getting a confident prediction without comment. | done: `service.Config.Anomaly`, `Prediction.Anomaly` and `Anomalous`, `Stats.Anomalies`; `gopher-learn serve -anomaly 0.01`, with and without `-learn` |
| FR-06 | Training with a gradient | `nn.Network.TrainBatchGradient(xs, grad, step)` trains one batch with a `nn.Gradient`: a function that gets every sample's outputs and writes the gradient of its loss with respect to the sums of the output layer before the activation (the logits). `nn.Activation.Backward` turns a gradient with respect to the outputs into one with respect to the logits, the Jacobian of softmax included. | done |
| FR-07 | Losses for regression | `nn.Loss` with `nn.SquaredError` (the loss used so far), `nn.AbsoluteError` (median), `nn.Huber` (robust against outliers) and `nn.Quantile` (pinball loss, one level per output, so one network learns the bounds of an interval) and `nn.Gaussian` (the negative log-likelihood of a normal distribution: one network learns the mean and the variance of every target, with the β-weighting of Seitzer et al.); `nn.FitConfig.Loss` trains with it, early stopping and the validation loss included. In `model` the losses with one output train regression networks (`Config.Fit.Loss`, `gopher-learn train -loss`); `auto.Fit` profiles outliers in a regression target and, with the metric MAE, lets every network compete with the Huber loss too (`+huber`). | done |
| FR-08 | Gradients with respect to the inputs | `nn.Network.InputGradients(xs, grad)` returns the gradient of a loss with respect to every input without changing the network: how the output reacts to each input (saliency), and the gradient of a critic with respect to an action, which trains the policy of SAC. | done |
| FR-09 | Soft updates | `nn.Network.Blend(src, tau)` moves every weight a share tau towards those of another network of the same shape (Polyak averaging), for the target networks of DQN and SAC and for an average of weights over training. | done |
| FR-10 | Saving the optimizer | `nn.MarshalOptimizer` and `nn.UnmarshalOptimizer` save and restore the state of the built-in optimizers (Momentum: velocities; Adam: moments and step counts), `persist` writes them as the kind `optimizer`; `service` saves the state with every snapshot if `service.Config.SnapshotOptimizer` is on (off by default) and `service.Config.Resume` goes on with it after a restart. Training restored halfway gives the same network bit for bit as without the break. Not for `online`, whose every iteration starts a new optimizer. | done |
| NFR-01 | Additive explanations | Tests check that contributions add up to the prediction (exactly for trees and linear models, within a tolerance for the approximation) and that TreeSHAP matches a brute-force computation over all subsets on small trees. | done: contributions add up to 1e-9 for every learner, also when sampled; TreeSHAP equals the brute force over all subsets on regression, weighted, subsampled, quantile, binary and multiclass trees; sampled Shapley within 5 % of the exact values |
| NFR-02 | Calibrated intervals | On synthetic data with known noise, an 80 % interval covers between 75 % and 85 % of new records (tested). | done: networks 0.808, trees 0.792 in `model`; on `regression/uneven-noise.csv` trees 0.781 and networks 0.831 with widths within 16 % of the true ones; `auto` 0.79 on the folds |
| NFR-03 | Anomalies found before and after a drift | On a synthetic stream with injected anomalies and a concept drift, the detector reaches an AUC of at least 0.9 before the drift and again within a bounded number of records after it; memory and time per record stay bounded on a million records (tested). | done: AUC 0.967 before and 0.971 to 0.981 after a drift on the test stream, 0.962 and 0.916 on `online/anomaly-stream.csv`, 0.993 on `anomaly/transactions.csv`; flat heap and no allocation over a million records |
| NFR-04 | Fast enough to serve | Explaining one prediction of a model with 200 trees of depth 5 takes below 1 ms; scoring a record for anomalies below 10 µs. | done: 0.22 ms for 200 trees of depth 5 through `Model.Explain`; 0.28 µs to score, 0.77 µs to learn a record |
| NFR-05 | Small API | Everything is opt-in, and results without it stay bit for bit the same: one method (`Model.Explain`), one field per feature in `model.Config` and `service.Config`, one package (`anomaly`), no new field in `auto.Config`; in `nn` three methods (`TrainBatchGradient`, `InputGradients`, `Blend`), one function type (`Gradient`), one interface with five losses (`Loss`), one field (`FitConfig.Loss`), `Activation.Backward` and two functions for the optimizer state (`MarshalOptimizer`, `UnmarshalOptimizer`). | done: one method `Model.Explain` (and `gbdt.Model.Contributions`), `model.Config.Intervals` now for trees too, `gbdt.Config.Loss` and `Alpha`, `service.Config.Anomaly`, one package `anomaly`, `auto.Config` unchanged; models without the new fields train bit for bit as before, except the feature means and the cover now saved with them |
| NFR-06 | Correct gradients | Tests compare every gradient (of the weights for `TrainBatchGradient`, of the inputs for `InputGradients`, of every loss and of `Activation.Backward`) with finite differences, for every activation, with dropout off, with layer normalization and with several layers; the gradient of the built-in loss gives the same network bit for bit as `TrainBatchWith`, and `nn.SquaredError` in `Fit` the same as no loss; results do not depend on the number of workers. | done |
| NFR-07 | No slower | `TrainBatchGradient` trains as fast as `TrainBatchWith` (within 5 % on the benchmark networks) and allocates nothing per step. | done |
| NFR-08 | Learns what it should | On data with outliers, `nn.Huber` lands closer to the true function than squared error, in `nn` and in `model`; a network with `nn.Quantile` levels 0.1 and 0.9 covers between 75 % and 85 % of new records, and so does μ ± 1.28σ of `nn.Gaussian`, whose σ follows the true noise within 25 %; under MAE, `auto.Fit` chooses a `+huber` network on data with 5 % outliers; a softmax policy trained with a policy gradient through `TrainBatchGradient` finds the best arm of a bandit (tested, and shown in an example). | done |

Data and tests (with generators in `internal/synth` and files in gopher-learn-data): `regression/uneven-noise.csv`, a regression with known noise that grows sixteen-fold, for the intervals; `online/anomaly-stream.csv`, the readings of a pump with 1 % injected anomalies and a drift; `anomaly/transactions.csv` now has its generator again.

### Not in this release

- Losses for classification other than cross-entropy (focal loss): balanced class weights (v0.14) and the threshold do the same for rare classes, measured on gopher-learn-data.
- Losses for trees and linear models: `gbdt` gets its quantile loss with FR-03; linear models stay least squares.
- Huber twins under RMSE: RMSE rewards predicting outliers, so `auto.Fit` only warns there and suggests MAE.
- Intervals in ONNX: the bounds of trees are two more tree ensembles, those of networks two more outputs; the export rejects them for now.
- Explanations of the interval: `Explain` explains the point prediction.
- A batch Isolation Forest (planned here before): a detector fitted once does not notice when the normal changes, which is what a service needs; Half-Space Trees cover a fixed data set with one pass, too.

## v0.15.1 — ONNX import

Goal: models trained in Python come into Go. A network of PyTorch, gradient-boosted trees of scikit-learn, LightGBM or XGBoost, or a logistic regression of scikit-learn becomes a gopher-learn model that predicts inside a Go service without ONNX Runtime, saves as JSON, serves with `gopher-learn serve` and, for a network, keeps learning with `serve -learn`. Until now the [`onnx`](onnx) package only wrote files.

| ID | Requirement | Status |
| --- | --- | --- |
| FR-01 | Readers | `onnx.ReadModel` and `LoadModel` return a `model.Model` with numeric columns; `ReadNetwork`, `ReadGBDT`, `ReadRegression` and `ReadLogistic` return the learner alone, with the scaling folded in | done |
| FR-02 | A defined profile | one input `[N, features]`, scaling of the inputs, one learner (dense layers, tree ensembles, linear operators), scaling of the result; metadata `features`, `labels`, `target`, `learner`; written down node by node in [docs/onnx-import.md](docs/onnx-import.md) | done |
| FR-03 | Clear refusals | everything outside the profile fails with `onnx.ErrUnsupported` and names the node and the reason; broken files fail with `ErrFormat`, files above `MaxFileSize` with `ErrTooLarge` | done |
| FR-04 | Command line | `gopher-learn import model.onnx -out model.json` | done |
| NFR-01 | Exact | weights as the file stores them; tree thresholds such that a float64 input takes the branch an ONNX runtime takes with the float32 input; every model `onnx.Model` writes reads back with the same predictions, calibration and threshold included | done |
| NFR-02 | Pure Go | the protocol buffers are decoded by hand, no new dependency; no input makes a reader panic (`FuzzReadONNX`) | done |
| NFR-03 | Checked against the real tools | [testdata/foreign.py](onnx/testdata/foreign.py) exports models of scikit-learn, PyTorch, LightGBM and XGBoost; the CI job `onnx-import` compares the imported models with ONNX Runtime | done in v0.21.1 for scikit-learn and PyTorch; LightGBM and XGBoost are left out, onnxmltools does not support the newest ONNX |

## v0.15.2 — Tightening

Goal: close the gaps the scan after v0.15.1 found, before new features start. No API breaks.

| ID | Requirement | Status |
| --- | --- | --- |
| FR-01 | Newer tree files | `TreeEnsemble` of `ai.onnx.ml` opset 5, which newer converters write instead of `TreeEnsembleRegressor` and `TreeEnsembleClassifier`: modes LEQ, LT, GTE and GT, SUM or AVERAGE, a logistic or softmax result; set membership and MIN/MAX are refused with their name | done |
| FR-02 | Explaining imported models | an ONNX file holds no feature means and no tree covers; `model.Model.SetBackground(records)` (and `gbdt.Model.SetCover`) computes them from records, `gopher-learn import -background data.csv` does it on import; without it `Explain` says what is missing | done |
| FR-03 | Example | [examples/onnx-import](examples/onnx-import): export, import, compare 1,000 records, explain before and after `SetBackground` | done |
| FR-04 | Service state across restarts | `service.Service.WriteState` and `Config.State` keep the predictions that wait for feedback, the replay buffer, the holdout set, the event counter and the range of the outlier filter; `gopher-learn serve -learn -state state.json` writes them every 30 s, after every new version and on Ctrl-C or SIGTERM, and stops cleanly | done |
| NFR-01 | Coverage | the `onnx` package from 86.8 % to 87.5 % (refusals of scaling, BatchNormalization, Normalizer and result scaling; every file cut at every byte reads or fails cleanly); every library package is above 85 % | done |
| NFR-02 | Readable code | the column formats of `model` (1,035 lines in one file) split into `parse.go`, `formats.go` and `detect.go`, without changes | done |
| NFR-03 | Real files | the export of `foreign.py` run against the current converters (needs CI or a local Python setup) | moved to [v0.22.0](#v0220--tinygo-playground-and-notebooks) |

## v0.16.0 — Online trees

Goal: models that keep learning while a service runs are the focus of gopher-learn, but online learning works with networks only. On tabular data trees are often better, so `online` gets them too.

| ID | Requirement | Description | Status |
| --- | --- | --- | --- |
| FR-01 | Hoeffding tree | An incremental decision tree (Hoeffding tree with adaptive Naive Bayes leaves) that learns one record at a time with bounded memory, for classification and regression. | done: `hoeffding.Tree`, with quantile bins, adaptive Naive Bayes (classification) or linear (regression) leaves |
| FR-02 | Adaptive random forest | A forest of Hoeffding trees on online bagging, every tree with its own drift detector from `drift` (ADWIN): a tree whose error drifts grows a background tree that replaces it. | done: `hoeffding.Forest`; a background tree replaces a tree only after a rising error and once it has made fewer errors, which the bursty streams of gopher-learn-data needed |
| FR-03 | In `online` and `service` | `online` and `service` (and `gopher-learn serve -learn`) learn with these trees like with networks: drift events, rollback, persistence of the full state. | done for `service` (`NewForest`) and `serve -learn`; `online` stays the package of the network, since a forest needs neither its memory nor its retraining |
| FR-04 | On raw records | `model.Model` can be the input of online learning, so encoders and formats work in a stream as in a batch. | done: `model.Forest` and `Model.Learn` |
| NFR-01 | Compared fairly | Prequential evaluation (`evaluation.Prequential`) of trees, forest and networks on the online data sets of gopher-learn-data, with the results in the guide. | done: [docs/online-trees.md](docs/online-trees.md); the online network is more accurate on the classification streams, the forest on `incremental-drift`, a single tree on `air-quality-aging` |
| NFR-02 | Bounded memory and time | Memory per tree and time per record stay bounded on an endless stream (tested with a million records). | done: `TestBoundedMemory`, a million records at a flat 0.6 µs each |

## v0.17.0 — Trees with constraints, gaps and categories

Goal: gradient-boosted trees that respect business rules and handle gaps and categories themselves instead of through extra features.

| ID | Requirement | Description | Status |
| --- | --- | --- | --- |
| FR-01 | Monotonic constraints | `gbdt.Config.Monotone` (per feature: +1, -1 or 0) and `model.Config.Monotone` (per raw column) force a prediction that never falls (or never rises) when that input grows, for example "more income never lowers the credit score". | done, also `gopher-learn train -monotone`; R² on wine quality 0.445 → 0.442 (red) |
| FR-02 | Missing values in the trees | Every split learns the side for missing values; `model` passes gaps to the trees directly instead of the median and an indicator. `auto` compares both. | done: `learn.Set.Missing`, `gbdt.Tree.MissingLeft`, `model.Config.Gaps`, `train -gaps trees`, the candidate `trees-gaps`; as good as the median, 5 % better where a gap means something |
| FR-03 | Categorical splits | Categories split as sets (ordered by their gradient statistics, as in LightGBM) instead of one feature per value, for columns with many values. | done: `gbdt.Config.Categorical`, `model.Config.Categories`, `train -categories trees`, the candidate `trees-cats`; RMSE 0.0295 → 0.0172 on 143 machines |
| NFR-01 | Constraints hold | Tests check monotonicity on a grid over every constrained input, also for models loaded from a file and exported to ONNX. | done for the constraints: `TestMonotone`, `TestMonotoneModel`, `TestMonotoneExport` |
| NFR-02 | Compatible | Models saved before predict as before; ONNX export supports the missing-value side, categorical splits only where the ONNX tree operator can express them. | done: old models predict as before (`TestMissingSets`), the missing-value side is exported and read (`TestMissingExport`); opset 3 cannot express sets of categories, so their export is refused with a clear message; an export with `BRANCH_MEMBER` of opset 5 is left for later |

## v0.18.0 — Time series features and performance

Goal: simple forecasting without another library, and a core that is measured to be fast.

| ID | Requirement | Description | Status |
| --- | --- | --- | --- |
| FR-01 | Lags and windows | `model.Config.Series` names a time column and optionally an entity column (store, sensor); `Lags`, `Windows` (mean, minimum, maximum, standard deviation over the last n values or a duration) and `Differences` of chosen columns become features, computed from the past of the same entity only. | done: `model.Series` with `Window.Size`, `Span` and `Distance`; `train -time -entity -lags -windows -diffs`; [docs/time-series.md](docs/time-series.md) |
| FR-02 | Predicting with history | `Model.PredictSeries` takes the recent history of an entity; a `model.History` keeps it in a service. Forecasting several steps ahead by feeding predictions back. | done: `History` (Add, Predict, Forecast; parsed values, 3 µs per prediction), `PredictSeries`, `predict -history`, `serve` with `POST /observe` and `POST /forecast` |
| FR-03 | In `auto` | `auto.Fit` tries lags and windows of the target and the numeric columns on time folds (v0.14) and keeps what helps. | done for the target: `linear-lags` and `trees-lags` with lags from the step of the time, features computed once over all records; smart-meter 0.0667 → 0.0579. Lags of the numeric inputs are left for later. |
| FR-04 | Profiling the core | Profiles of training and prediction for `gbdt`, `nn`, `linear`, the encoders and `model.Predict` on the data sets of gopher-learn-data; the hot spots found are optimized (for example allocations per record in `model.Predict` and the encoders, and the binning of `gbdt`; histogram subtraction is already there). | done: `model.Predict` on records with formats 4 × faster (5.4 → 1.35 µs, 58 → 12 allocations), training on them 2.2 ×, the binning of `gbdt` 12 %; tree prediction measured at 4 ns per node, a version without jumps was slower and is not used |
| NFR-01 | No leakage | A feature at time t only uses values before t (tested on series where the future would be visible). | done: `TestSeriesNoLeakage` (R² ≤ 0.05 on a target of pure noise, features unchanged when the record and later ones change) |
| NFR-02 | Measured | Every optimization is shown by the benchmarks of CI (`benchcheck`), and the guide states training and prediction times on reference data. | done: `BenchmarkPredictOrders`, `BenchmarkTrainOrders` and `gbdt` in the CI comparison; times on gopher-learn-data in [docs/performance.md](docs/performance.md#raw-records-and-reference-data) |

## v0.19.0 — WebAssembly and TinyGo

Goal: a model trained with gopher-learn predicts in the browser, in any WebAssembly runtime and on small devices, with the same results as in Go and without a server, cgo or dependencies.

Planned as v0.14 first and moved back behind the model work. Everything with JavaScript, HTML or Node.js (FR-01, FR-02, FR-05) lives in the separate repository [gopher-learn-ui](https://github.com/breskos/gopher-learn-ui); gopher-learn stays a pure Go library.

| ID | Requirement | Description | Status |
| --- | --- | --- | --- |
| FR-01 | JavaScript API | A WebAssembly module (`GOOS=js`) that loads a saved model from JSON and predicts raw records from JavaScript (`gl.load(json).predict({...})`), with `labels`, `columns` and `predictBatch`; errors become JavaScript exceptions. | done in gopher-learn-ui |
| FR-02 | Browser example | An HTML page with a model, a form generated from its columns and the prediction as you type, built with one `go build`. | done in gopher-learn-ui |
| FR-03 | WASI | `gopher-learn` runs under `wasip1` (wasmtime, wazero, Node.js); `serve` needs sockets and stays native. | done: all commands but `serve`; a series model predicts byte for byte as natively ([docs/wasm.md](docs/wasm.md)) |
| FR-04 | TinyGo | The inference paths (`nn.Network32`, `gbdt`, `linear`, `model.Model`) compile with TinyGo for WebAssembly and microcontrollers; where `encoding/json` is not available, a compact binary format loads the model. | moved to [v0.22.0](#v0220--tinygo-playground-and-notebooks) |
| FR-05 | Embedded model | A model compiled into the binary (`//go:embed`), so the device or page needs no file access. | done in gopher-learn-ui (`wasm.ExposeModel`) |
| NFR-01 | Same predictions | WebAssembly builds predict as native Go on the same models. | done: all tests pass in `js/wasm` and `wasip1`; gopher-learn-ui checks the browser; TinyGo open |
| NFR-02 | CI | The tests run under `js/wasm` and `wasip1`; the sizes of the `.wasm` files are known. | done: the job `wasm` of CI; sizes in [docs/wasm.md](docs/wasm.md#sizes) |
| NFR-03 | Small | The browser module stays below 2 MB gzip with the standard compiler; with TinyGo well below 500 KB. | standard compiler: 1.5 MB gzip for a `model.Model`, 0.84 MB for a `Network32`; TinyGo open |
| NFR-04 | No dependencies | Only the standard library and `wasm_exec.js` of the Go distribution; no npm packages, no cgo. | done |

## v0.20.0 — Developer experience

Make it easy and fun to explore what gopher-learn can do. This comes after the technical releases; the training callbacks it builds on (`nn.FitConfig.OnEpoch`) are already part of v0.5.

- **Training doctor:** warnings with hints for typical mistakes: stagnating or diverging loss, saturated neurons (learning rate too high), unscaled features, strongly imbalanced classes misleading accuracy, NaN values (done: `nn.Diagnose`, `Model.Diagnose`, printed by `train`; also overfitting, dead ReLU neurons, constant features, not converged; [docs/doctor.md](docs/doctor.md))
- **Model summary:** `network.Summary()` with layers, activations and parameter count (done, with `Params()`)
- **HTML report:** one call writes `report.html` with loss curves, confusion matrix, per-class metrics and the network summary (standard library and inline SVG only) (done: package `report`, `train -report`, `evaluate -report`; also the doctor and a scatter plot for regression)
- **Online learning simulator:** replay a stream such as `online/abrupt-drift.csv`, plot accuracy over time, mark the true drift points from the `concept` column and compare strategies (done: `gopher-learn stream` with static, retrain and forest, `-report` with the curves; [docs/online.md](docs/online.md#simulate-a-stream))
- **CLI for exploring:** `gopher-learn datasets list`, `gopher-learn try <data set>` with the synthetic data generated on the fly, plus `train` and `predict` (extends the v0.12 CLI) (done: `gopher-learn datasets [folder]` and `gopher-learn try <name>` with `-rows`, `-seed`, `-save` and every flag of auto)
- **Browser playground:** gopher-learn compiled to WebAssembly; pick a data set, set layers and learning rate and watch the decision boundary form live (moved to v0.22.0)
- **Go notebooks:** interactive Jupyter notebooks in Go (GoNB), one per data set folder (moved to v0.22.0)
- **Tour of gopher-learn:** a guided step-by-step introduction like the Go tour: load, scale, train, evaluate, learn online, persist (done as [docs/tour.md](docs/tour.md): ten steps on the command line and in Go; an interactive tour in the browser belongs to the playground)
- **Service example:** a small HTTP service with `/predict` and `/learn` that keeps learning and survives restarts (covered by `gopher-learn serve -learn -save live.json -state state.json`, which also keeps the pending events and the replay buffer across restarts)
- **Reference results:** the expected quality per synthetic data set in the data catalog, so users know whether their setup does well (done in gopher-learn: `synth.Dataset.Reference`, shown by `datasets` and `try` for all 34 data sets; the README of gopher-learn-data gets them with its next regeneration)

## v0.21.0 — Network building blocks for reinforcement learning

What [gopher-reward](https://github.com/breskos/gopher-reward) needs of `nn` for CrossQ (Bhatt et al., ICLR 2024) and for gradients per sample, built so that everything else stays as it was: a network without the new options computes the same bits as in v0.20.0 (and v0.15.0), in training, prediction, input gradients and soft updates, for every number of workers (`TestGolden`).

| ID | Requirement | Status |
| --- | --- | --- |
| FR-01 | Gradients of the whole batch: `BatchGradient`, `TrainBatchGradients`, `BatchInputGradients`; the target of a row may come from another row, rows with a zero gradient are a stop-gradient | done |
| FR-02 | Batch normalization (`Config.BatchNorm`), of the inputs of every layer as in CrossQ or before the hidden activations; running statistics for predictions; batch renormalization with `RMax`, `DMax` and `Warmup`; not combinable with layer normalization | done |
| FR-03 | Batch normalization in `Clone`, `Blend`, `Validate`, the optimizer state, `persist` (format version 3, written only where needed), `onnx` (`BatchNormalization` in inference mode, read back), `Float32` and `Summary` | done |
| FR-04 | `ParameterGradient`: the gradient of one sample with respect to every parameter, as one vector in a documented order | done |
| NFR-01 | Bit-identical results for networks without the new options; every gradient checked against finite differences; results independent of the number of workers | done |
| NFR-02 | Training with several workers allocates nothing per update and is not slower: one shared pool of goroutines | done |
| NFR-03 | No breaking change: only additions | done |

## v0.22.0 — TinyGo, playground and notebooks

What v0.19.0 and v0.20.0 left open. Needs tools that are not installed here yet (TinyGo, GoNB, Python for the ONNX files), and the CI, which is blocked by a billing problem of the account.

| ID | Requirement | From | Status |
| --- | --- | --- | --- |
| FR-01 | TinyGo: the inference paths compile with TinyGo for WebAssembly and microcontrollers, with a compact binary format where `encoding/json` is missing; the browser module well below 500 KB | v0.19.0 FR-04, NFR-03 | planned |
| FR-02 | Browser playground: pick a data set, set layers and learning rate and watch the decision boundary form (in gopher-learn-ui) | v0.20.0 | planned |
| FR-03 | Go notebooks with GoNB, one per data set folder | v0.20.0 | planned |
| NFR-01 | The ONNX files of `foreign.py` checked against the current converters of PyTorch, scikit-learn, LightGBM and XGBoost | v0.15.2 NFR-03 | planned |

## v1.0.0 — Stable API

- API freeze with semantic-versioning guarantees
- Test coverage above 85 % in every package (holds: since the work on v0.20 every library package, the command line and the internal packages are at 95 % or more; the lowest is `onnx` with 95.0 %; the example programs are not counted)
- Complete documentation and guides

What the API review of v0.15.2 found to decide before the freeze (nothing renamed yet, since every rename breaks callers):

- `model.Train` returns the training history of the network, `TrainCalibrated` and `TrainEnsemble` return none; one shape for all three (for example a result struct) would be easier to extend.
- `persist` has four functions per type (`Load`, `Save`, `Read`, `Write` for 14 types, 56 in all) and `onnx` four per learner (20 in all); a generic `persist.Load[T]` could replace them, or they stay as the clearest form.
- `ChooseThreshold` and `FitCalibration` take the same five arguments; a shared options struct would keep them in step.
- `online`, `service` and the online trees of `hoeffding` (v0.20) share no learner interface: `service` takes a network (`service.New`) or a forest (`service.NewForest`). One interface would let it serve any learner that learns record by record.

## Not planned

- **Automatic differentiation and deep-learning layers** (convolution, recurrent, attention). These are better served by GoMLX or ONNX Runtime and would pull gopher-learn away from its focus.
