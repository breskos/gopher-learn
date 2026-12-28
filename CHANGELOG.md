# Change Log
All notable changes to this project will be documented in this file.

## [0.21.1] 2026-12-28

A Hoeffding tree or forest saves in every state, the CI job that reads the models of scikit-learn and PyTorch runs green, and the library packages are covered to 98.1 %. No API changes.

### Fixed
- **A Hoeffding tree or forest saves in every state:** right after a split, the new leaves hold histograms that have seen no value yet, with a minimum of +Inf and a maximum of -Inf, which JSON cannot hold, so saving failed with `json: unsupported value: +Inf`. Such a histogram now leaves out `min` and `max`, and reading restores them. Every other file is written as before, and files of earlier versions read as before.
- **The CI job `onnx-import` runs green:** the one-vs-rest model is expected to be refused again, and the expected values of a network with one sigmoid output hold the probabilities of both classes, as the reader predicts them. LightGBM and XGBoost are no longer exported there: onnxmltools does not support the opset of the newest ONNX, and their files use the same tree operators as scikit-learn.

### Tests
- The library packages are covered to 98.1 % (from 96.6 %): broken models and files, invalid configurations, ONNX graphs the reader refuses, failing writers and the edge cases of the parsers. What stays uncovered is mostly an error passed on after the same input was already validated.

## [0.21.0] 2026-12-28

Network building blocks for reinforcement learning, as [gopher-reward](https://github.com/breskos/gopher-reward) needs them for CrossQ: gradients of the whole batch, batch normalization and batch renormalization, gradients per sample, and a faster pool of workers. Networks without the new options compute the same bits as in v0.20.0. TinyGo, the browser playground and the notebooks move to v0.22.0.

No breaking API changes: everything is added. Models saved by earlier versions load and predict as before, and every file without batch normalization is still written in format version 2.

### Added
- **Gradients of the whole batch:** `nn.BatchGradient` sees the outputs of every sample of a batch at once, so the target of one row can come from another row, as in CrossQ, where the critic computes (s, a) and (s', a') in one batch. `Network.TrainBatchGradients` trains with it, `Network.BatchInputGradients` returns the gradients of the inputs. A row whose gradient stays zero gets no gradient of its own (a stop-gradient). Computed row by row, both give the same bits as `TrainBatchGradient` and `InputGradients`.
- **Batch normalization:** `nn.Config.BatchNorm` adds batch normalization (Ioffe and Szegedy, 2015), of the sums of every hidden layer before its activation, or with `BatchNorm.Inputs` of the inputs of every layer as in CrossQ (Bhatt et al., ICLR 2024). Training normalizes with the statistics of the batch and backpropagates exactly through them, then moves the running mean and variance by `Momentum` (default 0.99); predictions, `Loss` and `InputGradients` use the running statistics and change nothing, and `Predictor` still allocates nothing. Batch renormalization (Ioffe, 2017) with `RMax`, `DMax` and `Warmup`. `BatchInputGradients` takes `RunningStatistics` or `BatchStatistics`. The statistics are not weighted by `TrainBatchWeighted`. A batch of one sample returns `nn.ErrBatchTooSmall`; `Fit` joins a last sample to the batch before it. It cannot be combined with `LayerNorm`. `Float32` folds it into the weights; `Params` and `Summary` count its gain and shift.
- **Batch normalization everywhere a network goes:** `Clone` copies its state, `Blend` mixes its gain, shift and running statistics with tau, `Validate` checks them, and `MarshalOptimizer` keeps the moments of its gain and shift (keys 4L+2i and 4L+2i+1, after those of layer normalization). `persist` writes format version 3 for a network with batch normalization, and for an online learner or model that holds one, and version 2 for every other document, so earlier releases read every file that needs nothing new; a version 2 document with batch normalization is rejected. `onnx.Network` writes `BatchNormalization` in inference mode with the running statistics, and the reader folds a `BatchNormalization` after an activation into the next layer, so an exported network reads back.
- **Gradients per sample:** `Network.ParameterGradient` returns the gradient of the loss of one sample with respect to every trained parameter as one flat vector, in a fixed order (per layer: weights, biases, the gain and shift of layer normalization, those of batch normalization). It allocates nothing with a large enough `dst` and does not change the network; it is the step of SGD with a learning rate of 1 bit for bit. For Fisher information, influence functions and the norms of single gradients.

### Changed
- **Faster parallel training in `nn`:** the goroutines that compute large layers are started once and shared by all networks instead of being started for every layer of every update. An update with several workers allocates nothing now (before: 72 allocations for a network of 8 × 64 × 64 × 4 on a batch of 32, 156 for 23 × 256 × 256 × 1 on 256), and the calling goroutine computes chunks itself, so a busy machine never leaves a chunk waiting for a worker. The results are the same bit for bit as before, for every number of workers; `TestGolden` checks it against v0.20.0, which computes as v0.15.0.

## [0.20.0] 2026-12-27

The work planned as v0.15.2 to v0.20.0 of the [roadmap](ROADMAP.md), released together: online trees (`hoeffding`, `model.Forest`, [docs/online-trees.md](docs/online-trees.md)), gradient-boosted trees with monotone constraints, missing values and categorical splits ([docs/gbdt.md](docs/gbdt.md)), time series features and forecasts ([docs/time-series.md](docs/time-series.md)), gopher-learn in WebAssembly ([docs/wasm.md](docs/wasm.md)), and tools to explore and understand models: the training doctor, the HTML report, the stream simulator, `datasets`, `try` and the [tour](docs/tour.md). There are no tags v0.15.2 to v0.19.0. TinyGo, the browser playground and the notebooks moved to v0.21.0.

Small API changes: `gbdt.Config` holds a slice (`Monotone`), so it can no longer be compared with `==` or used as a map key. Everything else is added; models saved by earlier versions load and predict as before.

### Added
- **[Tour of gopher-learn](docs/tour.md):** ten steps from finding data to forecasting, one command each, with the data generated by `try`; every output is what the commands print.
- **Stream simulator, `gopher-learn stream`:** replays a stream in order and compares a static model, trees retrained on the latest rows and the adaptive forest, test then train, with the true drifts from the concept column marked, a table, the detection delay of the forest and an HTML report with the curves (`-report`). On abrupt-drift the static model falls to chance after the change, the forest notices it 231 rows later. Changes less than a window apart count as one transition, so a gradual drift is one line, and a delay is only counted before the next change.
- **`Prediction.Replaced`:** how many trees `Model.Learn` replaced after a drift on this record.
- **Line charts in reports:** `report.Chart` with several series and marked x values.
- **HTML report, package `report`:** `gopher-learn train -report report.html` and `evaluate -report` write one self-contained page (no scripts, inline SVG) with the quality on the test rows, a confusion matrix and the metrics of every class or predicted against actual values, the loss curves with the best epoch, the training doctor and the layers of the network.
- **Training doctor, [docs/doctor.md](docs/doctor.md):** `nn.Diagnose` and `Model.Diagnose` find non-finite, unscaled and constant inputs, imbalanced classes, a diverged, unstable or stagnant loss, overfitting, training stopped while still improving, and saturated or dead neurons, each with a hint; `gopher-learn train` prints them for networks. On gopher-learn-data it is silent on blobs, spirals, friedman1 and run-to-failure and warns on imbalanced, high-dim and unscaled with a high learning rate.
- **`Network.Summary` and `Network.Params`:** the layers with size, activation and parameters, the total and its size as float64 and float32.
- **`gopher-learn datasets` and `gopher-learn try`:** list the synthetic data sets of the catalog and let auto choose a model for one, generated on the fly (`gopher-learn try orders`); every flag of auto works. Both show the reference result of every data set: the model auto chooses with the defaults and its score, measured on all 34.
- **WebAssembly, [docs/wasm.md](docs/wasm.md):** every test also runs in WebAssembly in CI, in Node.js for `js/wasm` and in the WASI of Node.js for `wasip1` (`.github/wasi_exec.mjs`); the command line runs under `wasip1` with the same results as natively. Predicting in the browser lives in [gopher-learn-ui](https://github.com/breskos/gopher-learn-ui), so gopher-learn stays free of JavaScript.
- **Time series features, [`model.Series`](docs/time-series.md):** lags, windows (mean, minimum, maximum, standard deviation over the last n values, a period of a date or of a numeric time) and differences of chosen columns, the target among them, computed per entity only from earlier records (`TestSeriesNoLeakage`). `Config.Series` trains with them and validates on the latest records; `model.History` keeps the latest records of every series for a service, `Model.PredictSeries` predicts from given records, `History.Forecast` several steps ahead. On smart-meter the computed lags equal the file's lag columns in all 17,320 records.
- **Time series on the command line:** `train -time -entity -lags -windows -diffs` (the test part is the latest rows), `predict` and `evaluate -history`, `serve -history` with `POST /observe` and `POST /forecast`.
- **Lag candidates in `auto`:** `linear-lags` and `trees-lags` for a regression in time order, lags chosen from the step of the time, `Config.Entity` (`-entity`) for several series; on smart-meter without its lag columns `trees-lags` wins with an RMSE of 0.0579 against 0.0667.
- **Online trees, package [`hoeffding`](hoeffding):** Hoeffding trees (VFDT with quantile bins, adaptive Naive Bayes or linear leaves, bounded memory) and adaptive random forests of them (online bagging, random features per leaf, ADWIN per tree). A background tree replaces a tree only once it has made fewer errors and only after a rising error, which keeps the forest from replacing good trees at every burst of errors (0.9003 → 0.9631 on `sensor-health`). Trees and forests save as JSON with their random state, `Clone` copies them. Comparison with the online network on the drifting streams of gopher-learn-data in [docs/online-trees.md](docs/online-trees.md) and [examples/online-trees](examples/online-trees).
- **The learner `model.Forest`** (`gopher-learn train -learner forest`): trains on raw records with formats and encoders and keeps learning record by record with `Model.Learn`, which returns the prediction before learning.
- **Forests in the service:** `service.NewForest`, `Version.Forest`, snapshots as `forest-000042.json`; `gopher-learn serve -learn` runs forest models. `persist.SaveForest`, `LoadForest`, `WriteForest`, `ReadForest`; `evaluation.EvaluatePredictor` evaluates anything that predicts.
- **The service survives restarts with its state:** `service.Service.WriteState`, `State` and `ReadState` save the predictions that wait for feedback, the replay buffer, the holdout set, the event counter and the value range of the outlier filter; `service.Config.State` restores them, so feedback for events of before a restart still trains the network. `gopher-learn serve -learn -state state.json` keeps the file current (every 30 seconds, after every new version, when the server stops) and stops cleanly on Ctrl-C and SIGTERM; `-save` now writes through a temporary file.
- **Explanations for models without training statistics:** `model.Model.SetBackground(records)` computes the feature means and tree covers that `Explain` compares with from records like the training data, and `gbdt.Model.SetCover` the covers of trees. Models read from ONNX and models saved before v0.15 can be explained; `gopher-learn import -background data.csv` does it on the command line. `ErrNoMeans` and `ErrNoCover` name the way out.
- **Example [onnx-import](examples/onnx-import):** reads an ONNX model, predicts like the original on 1,000 new records, explains after `SetBackground` and saves as JSON; `-model` reads your own file.
- **ONNX import of `TreeEnsemble`** (`ai.onnx.ml` opset 5), the tree operator of ONNX 1.16 and later that replaces `TreeEnsembleRegressor` and `TreeEnsembleClassifier`: regressors (`SUM`, `AVERAGE`), binary classifiers (`LOGISTIC`) and multi-class classifiers (`SOFTMAX`), with float or double thresholds and the same float32 semantics at the thresholds.
- **Categorical splits:** `gbdt.Config.Categorical` names features that hold category codes; their splits send a set of categories left, ordered by their gradients as in LightGBM (`gbdt.Tree.Categories`). `model.Config.Categories: model.TreeCategories` (`gopher-learn train -categories trees`) gives every categorical column one code feature (`model.Column.Codes`) instead of the encoders; `auto` tries it as `trees-cats` when a text column has more than 10 values. On 143 machines of gopher-learn-data the RMSE falls from 0.0295 to 0.0172.
- **Missing values in the trees:** `learn.Set.Missing` lets features be NaN; `gbdt` gives missing values a bin of their own and learns per split on which side they go (`gbdt.Tree.MissingLeft`), also in `Contributions` and the ONNX export and import (`nodes_missing_value_tracks_true`). `model.Config.Gaps: model.TreeGaps` (`gopher-learn train -gaps trees`) hands the gaps of records to the trees instead of the median and an indicator (`model.Column.Gaps`), and such a model exports to ONNX; `auto` tries it as `trees-gaps` when numbers have gaps. An imported ONNX tree model with a missing-value side takes records with gaps. The other learners refuse a set with gaps (`learn.ErrMissing`).
- **Monotone constraints for gradient-boosted trees:** `gbdt.Config.Monotone` (+1, -1 or 0 per feature), `model.Config.Monotone` (per column name), `gopher-learn train -monotone income=+1,debt=-1`. Splits respect the order of their leaf values and pass bounds to their children, so the prediction is monotone on every input, also after saving and the ONNX export. Regression, quantiles, intervals and two classes.

- **Two new examples:** [http-handler](examples/http-handler) embeds a model in an ordinary `net/http` service, scores JSON records and answers with the three columns that moved the prediction most; [forecast](examples/forecast) predicts daily sales one day and two weeks ahead with a `model.History`. Both have tests.
- **Documentation:** an [index of the guides](docs/README.md) by what you want to do, [When to use gopher-learn](docs/comparison.md), `SECURITY.md`, `CODE_OF_CONDUCT.md`, `CITATION.cff` and examples for `hoeffding` on pkg.go.dev.
- **Documentation checked in CI:** `internal/doccheck` compiles every Go block of the README, the guides and the example READMEs against the current API, and checks local links and anchors, every flag in a `gopher-learn` command line and every `Type.Member` in backticks. A new CI job runs the tests of the examples and every example program, the ones with data on gopher-learn-data.

### Fixed
- `nn.EpochStats.Epoch` was documented as counting from 1; it counts from 0, as `Schedule` and `History.BestEpoch` (`Epochs[BestEpoch]`). The documentation now says so; the behaviour is unchanged.
- `online.Online.Iterate` returned a score for a network whose loss was not finite from the first epoch on (a NaN weight, for example), as if it had trained. It now returns an error that wraps `nn.ErrNonFinite`.

### Changed
- Three tests no longer assume more than one thread or file permissions, so they pass in WebAssembly too.
- Test coverage is at 95 % or more in every library package, the command line and the internal packages (the example programs are not counted); `onnx` reads cut and mutated files of every kind without a panic.
- `gopher-learn train` names `-impute` and `-gaps trees` when a value is missing.
- `model.Model.Explain` is documented as safe for concurrent use; a test runs it in parallel under the race detector.
- **Faster on raw records:** `model.Model.Predict` on records with formats (dates, durations, numbers with units) is 4 times faster with a fifth of the allocations (5.4 → 1.35 µs for trees), training on them 2.2 times; `gbdt.Fit` bins large sets 12 % faster. Times on gopher-learn-data in [docs/performance.md](docs/performance.md#raw-records-and-reference-data); the CI benchmark comparison covers records with formats and `gbdt`.
- `gbdt.Config` holds a slice now (`Monotone`), so it can no longer be compared with `==` or used as a map key.
- ONNX export of a forest fails with a clear message; `onnx.Model` refuses it instead of panicking.

## [0.15.1] 2026-12-23

Models from Python come into Go: the `onnx` package reads ONNX models of PyTorch, scikit-learn, LightGBM and XGBoost into gopher-learn models. See [docs/onnx-import.md](docs/onnx-import.md), which defines the graphs the reader understands.

No breaking API changes: new functions only. `onnx.Model` writes three more metadata entries (`learner`, and `calibration`, `scores` and `threshold` for models that have them), so the files read back as they were; the graph is unchanged.

### Added
- **ONNX import:** `onnx.ReadModel` and `LoadModel` read an ONNX model into a `model.Model` with numeric columns, which predicts, saves as JSON, serves and, for a network, keeps learning like a model that gopher-learn trained; `ReadNetwork`, `ReadGBDT`, `ReadRegression`, `ReadLogistic` and their `Load` functions return the learner alone with the scaling folded in. The reader understands one profile of tabular models: one input `[N, features]`, scaling of the inputs (`Sub`, `Add`, `Mul`, `Div`, `Scaler`, `BatchNormalization`), one learner (dense layers of `Gemm` or `MatMul` with ReLU, tanh, sigmoid and softmax, `BatchNormalization` and `LayerNormalization`; `TreeEnsembleRegressor` with `SUM` or `AVERAGE` and `TreeEnsembleClassifier` with `LOGISTIC` or `SOFTMAX`; `LinearRegressor` and `LinearClassifier`), and the scaling of the result. The metadata entries `features`, `labels`, `target` and `learner` name what the graph cannot. Everything else fails with `onnx.ErrUnsupported` and a message that names the node and the reason; broken files with `onnx.ErrFormat`, files above `onnx.MaxFileSize` (1 GiB) with `onnx.ErrTooLarge`. No dependency: the protocol buffers are decoded by hand.
- **Exact at the thresholds:** a tree threshold becomes the largest float64 that rounds to it as a float32, so a float64 input takes the branch that an ONNX runtime takes with the float32 input, also halfway between two float32 values.
- **Round trips:** every model `onnx.Model` writes reads back with the same predictions, its calibration and threshold included.
- **Command line:** `gopher-learn import model.onnx -out model.json` reads a file and says what it read, or which node it cannot read.
- **Tests:** the 25 kinds of export read back; 60 random networks and 12 tree models with every weight and threshold equal to their float32 values; 19 graphs as other tools write them against an independent computation of the ONNX operators (largest relative difference 1.3·10⁻¹¹); 39 refusals with their messages; `FuzzReadONNX`; [testdata/foreign.py](onnx/testdata/foreign.py) exports models of scikit-learn, PyTorch, LightGBM and XGBoost and `TestForeignFiles` compares the imported models with ONNX Runtime.

### Changed
- `onnx.Model` writes the metadata entries `learner`, and `calibration`, `scores` and `threshold` for models that have them, so that `onnx.ReadModel` restores the model as it was.

### Removed
- The concept pages `docs/analysis.md`, `docs/recos.md` and `docs/textos.md` from before v0.4, for packages that were never built and that no page links to.

## [0.15.0] 2026-12-23

Explanations, intervals, anomalies and custom losses: the answers to *why?*, *how sure?* and *is this record normal?* for a model inside a Go service, and networks that train with a loss of their own. See [docs/explain.md](docs/explain.md), [docs/anomaly.md](docs/anomaly.md), [docs/gradients.md](docs/gradients.md) and the example [trust](examples/trust).

No breaking API changes: new methods, types and fields only. Training without them gives the same networks and trees bit for bit. Saved models get two new fields, the mean of every encoded feature (`Model.Means`) and the cover of every tree node (`gbdt.Tree.Cover`, about 9 % larger files); models saved before load and predict as before but cannot be explained. `auto.Fit` changes for regression: the winner gets an 80 % interval if it held on the folds (one more line in the report), and for targets with outliers the profile and the report mention them, and under MAE the networks get `+huber` twins. Snapshots of `service` stay as they were unless `Config.SnapshotOptimizer` is on.

### Added
- **Explaining one prediction:** `model.Model.Explain(record)` returns an `Explanation`: the base, the explained value, its scale and the contribution of every raw column, which add up to the value (Shapley values; the features of one column, such as one-hot codes or the parts of a date, are summed). Trees use TreeSHAP (Lundberg et al. 2020) through the new `gbdt.Model.Contributions`, equal to the brute force over all subsets to 1e-9; linear and logistic regression are exact from the coefficients; networks and ensembles are explained against the mean of the training features, exactly up to ten columns and from 64 sampled orders with a fixed seed above. 200 trees of depth 5 are explained in 0.22 ms. On `explain/proxy-feature.csv` of gopher-learn-data, trees, linear models and networks give the near copy of x1 almost nothing (0.005 against 0.14).
- **Explanations on the command line and over HTTP:** `gopher-learn explain model.json record.json` (a table sorted by size, `-top`, `-json`) and `POST /explain` in `gopher-learn serve`, for single records and batches, with `-learn` on the live network.
- **Quantile loss for trees:** `gbdt.Config.Loss = gbdt.Quantile` with `Alpha` learns a quantile of the target with the pinball loss: the leaves step to the quantile of their residuals, early stopping watches the pinball loss. 9.2 %, 51.8 % and 90.4 % of new samples lie below the models with `Alpha` 0.1, 0.5 and 0.9 in the test.
- **Intervals for trees:** `model.Config.Intervals` now works with `Learner: model.Trees` too: two quantile models next to the trees (`Model.Bounds`), so the point prediction stays as it was. The 80 % interval covers 79.2 % of new records in the test and 78.1 % on the new `regression/uneven-noise.csv`, whose noise grows sixteen-fold, with widths within 16 % of the true ones. `serve` answers `low` and `high` for models with intervals.
- **Intervals in `auto`:** after the tuning, the winner of a regression (a network or trees) is trained with an 80 % interval on its folds; `Report.Interval` (`IntervalReport`) has the coverage, per fold too, the width and the point metric with it. The final model gets the interval only if the coverage is within 10 points of 80 % and the limits hold: on `auto/demand.csv` in time order the interval held only 23 % of later days, and is left out. 80 % to 82 % on four regression files of gopher-learn-data.
- **Anomalies in a stream:** the new package `anomaly` with Half-Space Trees (Tan, Ting and Liu 2011): `New`, `Fit` (start on a `learn.Set`), `Learn`, `Score` (the share of the last window that looks at least as normal, between 0 and 1) and `Threshold` for a share of alarms (`Config.Share`, 1 %). Two windows let it forget the old normal after a drift, and it builds new trees when the data leaves their range. AUC 0.967 before and 0.971 to 0.981 after a drift on the test stream, 0.962 and 0.916 on the new `online/anomaly-stream.csv`, 0.993 on `anomaly/transactions.csv`, without labels; 0.28 µs to score and 0.77 µs to learn a record, no allocation, safe for concurrent use. Saved as JSON, also with `persist.SaveAnomaly`, `LoadAnomaly`, `WriteAnomaly` and `ReadAnomaly` (kind `anomaly`).
- **Anomalies in the service:** `service.Config.Anomaly` scores every input of `Predict` before learning it, `Prediction.Anomaly` and `Prediction.Anomalous` tell the caller, `Stats.Anomalies` counts them; `gopher-learn serve -anomaly 0.01` adds `anomaly` and `anomalous` to every answer of `/predict`, with and without `-learn`.
- **Data:** the generators of `regression/uneven-noise.csv`, `online/anomaly-stream.csv` and, again, `anomaly/transactions.csv` in `internal/synth`, with the files in gopher-learn-data.
- **Example [trust](examples/trust):** an interval of trees on uneven noise, the explanation of two predictions and an anomaly detector on a pump stream with a drift; no data files needed.
- **Custom losses in `nn`:** the interface `nn.Loss` with `nn.SquaredError` (the built-in loss of networks without softmax), `nn.AbsoluteError` (the median), `nn.Huber` (squared up to `Delta`, linear beyond) and `nn.Quantile` (the pinball loss, one level per output); `nn.FitConfig.Loss` trains with it, and the training and validation losses and early stopping use it. On data with 10 % outliers a network trained with Huber lands 5 times closer to the true curve than with squared error; a network with the levels 0.1 and 0.9 covers 78.5 % of new records with its 80 % interval.
- **Mean and variance:** `nn.Gaussian` is the negative log-likelihood of a normal distribution: a network with two outputs per target learns the mean and the log-variance, so it says how sure it is for every record; `Beta` weights it as β-NLL (Seitzer et al. 2022), which learns the mean better where the noise is large. On noise that grows with x, the learned σ follows the true one within 4 % and μ ± 1.28σ covers 79.4 % of new records. Losses can now say how many target values they need (`TargetSize`).
- **Losses and intervals in `model`:** `model.Config.Fit.Loss` trains a regression network with absolute error, Huber or a quantile (in standard deviations of the target, which `model` standardizes); `model.Config.Intervals`, for example `{0.1, 0.9}`, gives the network two more outputs trained with the pinball loss next to the value, and `Prediction.Interval` holds the range (in the JSON of `/predict` too). On 5 % outliers Huber lands 4 times closer to the true function (0.30 against 1.22); the 80 % interval covers 80.8 % of new records and widens with the noise. Classification, trees, linear models and the losses with several outputs are rejected with an error; models with intervals cannot be exported to ONNX or learn online yet.
- **Outliers in `auto`:** the profile counts the regression targets more than 4.5 robust standard deviations from the median (`Profile.Outliers`, shown in the report). From 1 % on and with the metric MAE, every network also competes with the Huber loss, as the `+huber` row right after it, on the same folds; under RMSE the report warns instead. With 5 % outliers the MAE falls from 2.18 to 1.42; on `regression/air-quality-calibration.csv`, whose high values are real, the plain networks keep winning.
- **Saving the optimizer:** `nn.MarshalOptimizer` and `nn.UnmarshalOptimizer` save and restore the state of SGD, Momentum and Adam (velocities, moments, step counts), `persist.SaveOptimizer`, `LoadOptimizer`, `WriteOptimizer` and `ReadOptimizer` as files of the kind `optimizer`. Restored after 10 of 20 steps, training gives the same network bit for bit as without the break; a new Adam instead throws a trained network back (worst loss of the next 20 steps 74 times as high in the test, 28 times on `spirals.csv` of gopher-learn-data, 1.0 to 1.2 times on noisy data, where both are equal after an epoch; in the service with its guardrail the results differ by less than 0.3 %). Nothing is saved unless you ask for it. With `service.Config.SnapshotOptimizer` (off by default, so snapshots stay as they were) the service writes `optimizer-<version>.json` next to every snapshot in `SnapshotDir` (not for optimizers of your own), and `service.Config.Resume` starts the shadow network with it after a restart.
- **Command line:** `gopher-learn train -loss absolute|huber=<delta>` and `-interval 0.8`; `predict` writes the columns `low` and `high` for a model with intervals.
- **Training with a gradient:** `nn.Network.TrainBatchGradient` trains a batch with a `nn.Gradient`, a function that writes the gradient of any loss with respect to the logits of the output layer, for losses without targets such as policy gradients; it goes through the same training as `TrainBatchWith` (all cores with the same result, optimizers, weight decay, clipping, NaN protection, no allocation per step), and the built-in loss given as a gradient trains the same network bit for bit. `nn.Activation.Backward` converts a gradient with respect to the outputs into one at the logits, through the Jacobian for softmax.
- **Gradients with respect to the inputs:** `nn.Network.InputGradients` returns them without changing the network: saliency, and the gradient of a critic with respect to an action.
- **Soft updates:** `nn.Network.Blend` moves every parameter a share towards those of another network of the same shape (target networks of DQN and SAC, averaged weights).
- **Example [custom-loss](examples/custom-loss):** outliers, an interval, a softmax policy that learns from clicks (click rate 0.045 → 0.086, best possible 0.085) and saliency; no data files needed.
- **Benchmarks:** `BenchmarkTrainBatchGradient32` and `BenchmarkInputGradients32`, part of the benchmark comparison in CI from the next pull request on; `BenchmarkContributions` in `gbdt`, `BenchmarkExplain*` in `model` and `BenchmarkScore`, `BenchmarkLearn` in `anomaly`.

### Changed
- `model.Config.Intervals` is no longer rejected for trees, only for linear models and classification; `model.Config.Fit.Loss` stays a network loss (trees take `Config.Trees.Loss`).
- `gopher-learn train -interval` works for networks and trees.

## [0.14.0] 2026-12-20

Honest evaluation: folds in time order, weights, calibration and decision thresholds. See [docs/auto.md](docs/auto.md#time-order), [docs/model.md](docs/model.md#weights) and [docs/evaluation.md](docs/evaluation.md#probabilities).

No breaking API changes: new fields, functions and types only. Models saved before load and predict as before, and `model.Train` without weights gives the same models bit for bit. Behavior changes of `auto.Fit`: with exactly one date column (with a day, without gaps) it now cross-validates in time order, so scores on such data are lower and closer to what the model reaches on later records (`Config.TimeColumn: "-"` for random folds); for an imbalanced target every candidate competes a second time with balanced class weights (`+w`), which also changes the seeds and thus the scores of the other candidates on such data; and it calibrates the scores of a classifier when that lowers the log loss of the out-of-fold predictions by more than 1 % (`Config.Calibration: auto.CalibrateNone` turns it off). Calibration changes only the scores, not the labels. `onnx.Model` rounds tree thresholds to the nearest float32 instead of down (see Fixed).

### Added
- **Folds in time order:** `learn.Set.TimeFolds` (growing windows with a gap) and `learn.Set.SplitOrdered`; `tune.Config.Ordered` and `Gap`; `auto.Config.TimeColumn` and `Gap`, the only date column by default, `Profile.Time` and `Profile.Warnings` in the report. Stacking is left out in time order. On a target with a trend, random folds report an RMSE of 1.4 and time folds 10.8.
- **Weights:** `learn.Sample.Weight`, used by `gbdt` (gradients, hessians, base and loss), `linear` (weighted least squares and weighted log loss) and `nn` (`Data.W`, `TrainBatchWeighted`); `model.Config.Weight` (a weight column) and `ClassWeights`, `model.BalancedWeights`; `auto.Config.Weight`. Integer weights give the same model as duplicated records.
- **Rare classes in `auto`:** for an imbalanced target, a `+w` twin with balanced class weights after every candidate, on the same folds; on records with 4 % fraud their balanced accuracy is 0.70 to 0.79 against 0.50.
- **Calibration:** `model.Calibration` with `model.Platt` and `model.Isotonic`, `model.TrainCalibrated` (out-of-fold predictions on stratified folds), `model.FitCalibration`, `Calibration.Apply` and `KeepLabels`; `Model.Calibration` is applied in `Predict` and saved. `auto` calibrates its winner with the better of both, or the one `auto.Config.Calibration` (`auto.Calibrate`) names (`auto.Calibration` in `Report.Calibration`); on the classification files of gopher-learn-data the log loss of the out-of-fold predictions falls by 4 to 21 %, on `auto/payments.csv` from 0.53 to 0.12.
- **Decision threshold:** `model.ChooseThreshold` for a `model.ThresholdGoal` (`MaxF1`, `MaxBalancedAccuracy`, `MinPrecision`, `MaxFalsePositiveRate`, `MinCost`), by default for the rarer class, `Model.Threshold`; `auto.Config.Threshold` with `auto.ThresholdReport` in `Report.Threshold`.
- **`evaluation`:** `Brier` (also a `Metric`, `"brier"`), `Reliability` and `CalibrationError`.
- **`onnx`:** `onnx.Model` exports Platt scaling, isotonic calibration (a gather of the piece of the function, exact up to float32) and thresholds; checked against ONNX Runtime.
- **`cmd/gopher-learn`:** `auto -time`, `-gap`, `-weight`, `-calibration`, `-threshold` and `-positive`; `-metric brier`.
- **Example [evaluation](examples/evaluation):** daily sales scored on a later year (random folds promise an RMSE of 3.5 and the model is off by 20; time folds promise 10.5) and card payments with 3 % fraud scored on 20,000 new ones (balanced accuracy 0.52 without and 0.71 with weights, log loss 0.55 → 0.11 with Platt scaling, 4.7 % false alarms for a goal of 5 %). The output of [auto](examples/auto) is current again; a rare class is now won by `linear+w`.
- **Data sets:** `auto/demand.csv` (daily sales with a wandering level: RMSE 3.6 on random folds, 16.3 in time order) and `auto/payments.csv` (3 % fraud) in gopher-learn-data, with a quality test.

### Fixed
- **`onnx`:** tree thresholds are values of the training data, such as amounts with two decimals, and were rounded down to float32; an input equal to such a threshold could take the other branch (16 of 20,000 payments, some with another label). They are now rounded to the nearest float32, as the inputs are.
- **`learn`:** `Set.Validate` checks the sample weights, so a decoded set with negative weights is rejected.

### Not done
- Weighted metrics in `evaluation`: `Evaluation` counts records in exported `int` fields (`Confusion`, `Correct`, `Wrong`), so weighted counts would break the API. Metrics count every record once.

## [0.13.1] 2026-12-19

Formats split into their parts, ensembles and tuning of the winner, the three parts v0.13.0 left out. See [docs/model.md](docs/model.md#formats-in-text), [docs/auto.md](docs/auto.md#ensembles) and [docs/selection.md](docs/selection.md#trees-and-linear-models).

No breaking API changes: new kinds, fields, functions and a learner only. Behavior changes: `model.Train` now reads e-mail addresses, URLs, IP addresses, phone numbers with a country code, postal codes with a country prefix, coordinates written with `°` or N/S/E/W and mixed units of one quantity, which it used to encode as text, and in columns named like them also plain postal codes, phone numbers, coordinates and Unix timestamps, which it used to read as numbers or vectors. Whole numbers with a leading zero (`01067`, `00042`) are now codes and read as text instead of numbers, so the zero is kept; `auto.Fit` then leaves zero-padded customer numbers out as IDs. Set `Config.Kinds` for the old behavior. Saved models are not affected: they keep the kinds they were trained with. `auto.Fit` tunes its winner by default and takes up to 85 % longer; `Config.Trials: -1` turns it off.

### Added
- **`model` formats in parts:** the kinds `Email` (domain, top-level domain, free mail), `URL` (host, top-level domain, first path segment, depth, https), `IP` (the /24 or /48 network, IPv6, private), `Phone` (country calling code, the first three digits) and `PostalCode` (code, region, area) split a value into parts; text parts are encoded as categories of their 50 most frequent values. `Coordinates` read `52.52° N, 13.405° E`, `[52.52, 13.405]` and more as latitude, longitude and the point on the unit sphere. Unix timestamps in seconds or milliseconds become a `Date` (layouts `unix`, `unixms`), and units of one quantity (`500 g`, `1,2 kg`, `0,8 t`; volume, length, data, power, energy, voltage, current, frequency, speed) the number in the base unit, with the quantity in `Column.Family`. Plain numbers and lists count as postal codes, phone numbers, times or coordinates only in a column whose name says so. `Model.Features` returns the number of features of a column. `onnx.Model` exports columns with mixed units (input in the base unit) and refuses the other new kinds.
- **`model` ensembles:** the learner `model.Combined` with `Model.Ensemble`: `model.Vote` (weighted average of probabilities or values) and `model.Stack` (logistic or linear regression on out-of-fold predictions of the members, `StackConfig`), `model.TrainEnsemble` (members and out-of-fold predictions on stratified folds, `EnsembleConfig`), `Ensemble.Combine` and `Model.EvaluatePredictions`. Ensembles predict, evaluate, save and load like other models; `onnx.Model` refuses them.
- **`auto` ensembles:** the candidates `voting` and `stacking` combine the best model of every learner, up to three, scored on the out-of-fold predictions of the search without training of their own; size and latency are those of all members. With `Config.Learners` set, `model.Combined` includes them. On a sum of many columns plus a step, stacking reaches an RMSE of 1.42 against 1.55 of the best single model.
- **`auto` tuning:** after the choice, `Config.Trials` (default 12) configurations around the winner are compared with successive halving on its folds within the budget: depth, learning rate, leaf size, L2 and subsample of trees, layer sizes, learning rate, dropout and weight decay of networks, the L2 penalty of linear models. One is adopted only if it is more than one standard deviation better and keeps the limits and the goal. `Report.Tuning` (`auto.Tuning`, `auto.TuneTrial`) and the report show every configuration and the score before and after. On `auto/reviews.csv` the tuned trees are right 1.1 to 1.8 points more often on new reviews.
- **`tune` for trees and linear models:** `tune.SearchTrees` with `tune.TreesSpace` and `tune.SearchLinear` with `tune.LinearSpace`, on the same folds as `tune.Search`; results as `tune.Outcome` and `tune.Scored`, `tune.TreesString`.
- **`cmd/gopher-learn`:** `auto -trials N`; `-learners` takes `ensemble`; `train` prints the new formats.

## [0.13.0] 2026-12-19

Automatic model choice and encoding. See [docs/auto.md](docs/auto.md).

Small API changes: `model.Column` has new fields, so unkeyed literals such as `model.Column{"x", model.Numeric}` need field names, and because two of them are slices (`Levels`, `Fills`), columns can no longer be compared with `==`. `model.Train` now reads dates, durations, yes/no, formatted numbers, levels and lists of numbers in text columns that it used to encode as text, and the encoders package picks `StringTags` for tag lists; set `Config.Kinds` to `model.Categorical` or `Config.Encodings` for the old behavior.

### Added
- **`model` formats in text:** the new kinds `Date` (dates, times of day or both in common layouts such as `2026-03-14`, RFC 3339, `14.03.2026 08:30`, `03/14/2026`, `Mar 14, 2026`, `08:30`), `Duration` (`1:30:00`, `PT1H30M`, `1h30m`, `2 days`, `45 min`) and `Boolean` (`yes/no`, `true/false`, `ja/nein`, …), and formatted numbers (`1.234,56`, `1,200.50`, `12 %`, `€ 9,99`, `2,5 kg`) as `Numeric` with `Column.Decimal` and `Column.Unit`. A format is taken when every value fits it; the model stores it and reads it the same way when it predicts. Dates become the days since the earliest training date, month, day, weekday, weekend and hour, cyclic ones also as sine and cosine. Without `Config.Impute`, a column with gaps stays text, so data that trained before still trains. `model.DetectColumn`, `Column.Parse` and `Column.Format` (`DD.MM.YYYY hh:mm`, `decimal comma, unit €`) expose the detection; `gopher-learn train` prints the format of every input.
- **`model` orders and lists, `encoders` tags:** the kind `Ordinal` reads levels of a known order (low/medium/high, S/M/L/XL, never … always, strongly disagree … strongly agree, beginner … expert, niedrig/mittel/hoch, ungenügend … sehr gut and more) as their position, with the whole order in `Column.Levels`; `Config.Levels` sets other orders. The kind `Vector` reads lists of numbers such as embeddings (`[0.12, -0.5]`, `1;2;3`) as one feature per position (`Column.Size`), imputed per position (`Column.Fills`). The encoder `StringTags` encodes tag lists (`go; machine learning`) as one feature per tag; `encoders.LooksLikeTags` recognizes them and `Automatic` picks it. `Column.Width` returns the number of features of a column. `auto.Fit` compares `ordinal` with `categories`, offers `string-tags` for tag lists and passes `Config.Levels` through. On support tickets with levels, tags and an embedding (`synth.TicketsRecords`), the held-out accuracy is 0.932 instead of 0.733 when read as text.
- **`auto` IDs and constant columns:** text without spaces whose values are almost all different and running numbers are left out as IDs, columns with one value as constant; `Profile.Ignored` and the report say so, `Config.Kinds` or `Config.Encodings` keep a column. The report lists the formats it read. On orders of an online shop with dates, durations, prices, percentages, weights and flags in text (`synth.OrdersRecords`), the held-out accuracy is 0.969 instead of 0.900 when read as text.
- **`auto` encodings:** before the models compete, `auto.Fit` chooses the encoding of every column by cross-validating the suitable ones with two quick probes (linear model and small trees): for text `string-dictionary`, `string-split-dictionary`, `string-tfidf`, `string-hashing` and `string-ngrams`, for whole numbers with 3 to 30 values `numeric` or `categories`. The best one wins, among those within one standard deviation the one with the fewest features. `Report.Encodings` lists every trial, `Config.Encodings` fixes encoders, `Config.OnEncoding` reports progress. On reviews with free text (`synth.ReviewsRecords`), the held-out accuracy rises from 0.69 (heuristic: character n-grams) to 0.86.
- **`model` imputation:** `Config.Impute` fills missing values of columns that are not text (empty, `NA`, `N/A`, `NaN`, `null`, `None`, `?`; `model.IsMissing`) with the median of the training data and adds an indicator feature for every column with gaps (`Column.Fill`, `Column.Fills` for vectors, `Column.Indicator`); the model applies it when it predicts. `auto.Fit` always imputes, so `loading/missing-values.csv` trains instead of failing. `onnx.Model` refuses models with indicators.
- **`cmd/gopher-learn`:** `train -impute`; `auto` prints the encodings it compares; `train` and `auto` take `-levels tier=bronze,silver,gold` for `Config.Levels`. The command documentation (`go doc`, pkg.go.dev) describes every command and flag with real output, the input formats, the HTTP API and the exit status; a test keeps it complete.
- **Package documentation:** every package has an overview on pkg.go.dev with a quick start, sections and links to related packages; every exported field is documented, and `cluster`, `linear` and `pca` have runnable examples.
- **`auto`:** `auto.Fit` chooses the model for raw records. Linear or logistic regression, gradient-boosted trees in three sizes and networks in two sizes are cross-validated on the same stratified folds, with encoders and scalers fitted inside every fold; successive halving trains all candidates on a part of the data first and moves only the best and the close ones on. Every remaining candidate is measured: score (mean and standard deviation), size of the saved model, time per prediction and training time. The goal decides: `Accuracy` (best score), `Size` or `Speed` (smallest or fastest within `Tolerance`, default 1 %), or `Balanced` (simplest within one standard deviation, the default); `MaxSize`, `MaxLatency` and `MaxTrainTime` are hard limits, `Budget` bounds the search. The task and the metric are chosen from the data (balanced accuracy for a rare class). The winner is trained on all records and returned as a `model.Model`; `auto.Report` lists every candidate with the Pareto front and explains the choice in one sentence. The same seed gives the same choice on any number of cores.
- **`cmd/gopher-learn`:** `auto` with `-goal`, `-budget`, `-max-size`, `-max-latency`, `-max-train`, `-tolerance`, `-metric` and `-learners`.
- **Data:** the new folder [auto](https://github.com/breskos/gopher-learn-data/tree/main/synthetic/auto) of gopher-learn-data holds `linear.csv`, `loans.csv`, `reviews.csv`, `orders.csv` and `tickets.csv`, raw records with text columns to try `gopher-learn auto` on; the reader of the data module returns their columns in `Record.Values` (`Dataset.Text`).
- **Example [auto](examples/auto):** a linear relation goes to linear regression, loan rules to small trees, spirals to a network and clusters with the goal Size to logistic regression; free text next to numbers gets TF-IDF, missing numbers are filled, and dates, durations, prices, flags, levels, tags and embeddings hidden in text are read as such. Quality tests assert these choices.
- **`model`:** `Config.Learner = model.Linear` trains linear regression (task Regression) or logistic regression (Classification) on raw records; `Config.Linear` and `Config.Logistic` pass the `linear` options through. The models standardize internally, so numeric columns are not scaled and the coefficients are in raw units; they train on all records in their order, independent of `ValidationRatio` and `Rand`. `Model.Linear` and `Model.Logistic` hold them, `Model.Learner` tells which learner a model uses, and `persist.SaveModel`, `LoadModel` and `onnx.Model` handle them like networks and trees.
- **`cmd/gopher-learn`:** `train -learner linear`; `GET /model` of `serve` reports the learner `linear`.

## [0.12.0] 2026-12-09

Interop and tooling: ONNX export and the `gopher-learn` command. See [docs/interop.md](docs/interop.md).

No breaking API changes.

### Added
- **`onnx`:** exports `model.Model` (numeric columns, network or trees, with input and target scaling), `nn.Network`, `gbdt.Model` and the linear models to ONNX (IR 8, opset 17, `ai.onnx.ml` opset 3) without dependencies. Classifiers output `probabilities` and `label`, regressors `value`; class and feature names are stored as metadata. Tree thresholds are rounded so float32 inputs split exactly as in Go.
- **`cmd/gopher-learn`:** `train` (network or trees on raw CSV, task detection, held-out quality report), `evaluate`, `predict` (CSV with class probabilities), `export` (ONNX) and `serve` (HTTP `/predict` for single records and batches, `/model`, `/health`; with `-learn` online learning with `/feedback` and `/stats` through the `service` package, `-save` writes every new version).
- CI exports every kind of model and checks it with the ONNX checker and ONNX Runtime.

## [0.11.0] 2026-12-09

Gradient-boosted trees. See [docs/gbdt.md](docs/gbdt.md).

No breaking API changes.

### Added
- **`gbdt`:** gradient-boosted decision trees for regression (squared error) and classification (logistic loss for two classes, softmax for more). Histogram-based with up to 256 value ranges per feature and histogram subtraction, depth-first trees with `MaxDepth`, `MinLeaf`, `L2`, `MinGain`, row and column subsampling and early stopping on a validation set. Deterministic for any number of workers. The training data takes one byte per value, histograms are built only for nodes that can split and only as large as a feature's bins, and prediction uses a compact array of 16-byte nodes: 100 trees on 10,000 × 20 samples train in 0.1 s, 200 trees predict in 0.74 µs. `Predict`, `Classify`, `Probabilities`, allocation-free `ProbabilitiesInto` and `ScoresInto`, `Evaluate`, and gain-based `Importance`.
- **`model`:** `Config.Learner = model.Trees` trains gradient-boosted trees on raw records instead of a network; `model.ParseLearner`.
- `persist.SaveGBDT`, `LoadGBDT` and their readers, validated and fuzz-tested.
- Quality tests: 99.8 % on the spirals (logistic regression 31.7 %), R² 0.943 on Friedman #1 (linear 0.718) and 0.965 on unscaled features.

## [0.10.0] 2026-11-26

Production online learning. See [docs/service.md](docs/service.md).

No breaking API changes.

### Added
- **`service`:** a production online learning service around a network.
  - `Predict` answers with the live network and parks the input under an event ID (TTL and capacity bounded); `Feedback` / `FeedbackValue` deliver the label or value later and in any order; feedback for an already labeled event is a correction.
  - Every update trains the new sample together with a mini-batch from a replay buffer addressed by event ID, with gradient clipping, on a shadow copy of the network.
  - An outlier filter (finite values, ranges, robust z-score of regression values, custom check) rejects implausible feedback before training.
  - The errors of the live predictions feed ADWIN or Page-Hinkley; a drift raises a warning, boosts the learning rate for a while and makes the replay buffer forget the old concept.
  - Every 100 updates a guardrail scores the shadow copy on a reference set or a rolling holdout set: it goes live by an atomic swap, or it is rolled back. Versions are kept in a history, can be rolled back by hand and saved to a snapshot directory.
  - `Scaler` and `TargetScaler`: raw features and values in, raw values out.
  - Optional ε-greedy exploration for classification.
  - `Predict` never waits for training: 0.4 µs including parking; one update takes 5.7 µs for a small network.
- **Example [online-service](examples/online-service):** trains on the history of an event log, replays the rest with delayed, wrong and corrupt feedback, corrections and a drift (live 89.9 % vs. frozen 63.7 % accuracy after the drift), and serves the model over HTTP.
- **Synthetic data:** the event logs `service/offers.csv` and `service/deliveries.csv` with feedback delays, wrong and corrupt feedback, corrections and a concept drift; regression data sets can now be in raw units (`RawTarget`).

## [0.9.0] 2026-11-26

Classic models: fast, exact, deterministic baselines. See [docs/classic.md](docs/classic.md).

No breaking API changes.

### Added
- **`linear`:** `FitRegression` (least squares with optional ridge, solved exactly by Cholesky) and `FitLogistic` (multinomial logistic regression with L2, minimized with L-BFGS). Both standardize internally and report coefficients in original units; `ProbabilitiesInto` predicts without allocating.
- **`cluster`:** k-means with k-means++ starts, restarts and parallel, machine-independent assignment; `Silhouette` to choose the number of clusters.
- **`pca`:** principal component analysis from the eigen decomposition of the covariance matrix (Householder and implicit QL) with standardization, whitening, a minimum explained variance, `Inverse` reconstruction and `TransformSet`.
- `persist.SaveRegression`, `SaveLogistic`, `SaveKMeans`, `SavePCA` and their readers, validated and fuzz-tested.
- Quality tests on the synthetic data: logistic regression 100 % on blobs and macro AUC 0.992 on imbalanced classes, linear regression R² 0.72 on Friedman #1 (network 0.94), k-means 100 % purity, PCA keeps the accuracy of 200 features with 20 components.

## [0.8.0] 2026-11-26

Model selection and explainability. See [docs/selection.md](docs/selection.md) and [docs/explain.md](docs/explain.md).

No breaking API changes.

### Added
- **Hyperparameter search:** the new `tune` package. `tune.Space` lists the values to try (hidden layers, activation, learning rate, batch size, dropout, weight decay, layer normalization); `Grid` returns every combination, `Random` a sample. `tune.Search` evaluates candidates with k-fold cross-validation on the same folds for all, fits the scaler on the training part of every fold, trains with `nn.Fit` and early stopping and runs trials in parallel with results independent of the number of workers. `tune.Fit` trains the chosen candidate on all data.
- **Permutation feature importance:** the new `explain` package. `explain.Permutation` measures for a network on a data set how much worse it gets when each feature is shuffled; `model.Model.Importance` does the same for raw record columns; `explain.Permute` and `explain.PermuteParallel` work with any score function. Features are evaluated in parallel (`Config.Workers`) with results independent of the number of workers: 0.44 s instead of 2.0 s for 200 features on 8 cores. See [docs/explain.md](docs/explain.md).
- `evaluation.Metric` with `Accuracy`, `MacroF1`, `BalancedAccuracy`, `MacroAUC`, `LogLoss`, `RMSE`, `MAE` and `R2`, and `evaluation.MetricByName`.
- Quality tests: the search finds a configuration with 99.8 % on the synthetic spirals; the importance ranks the five relevant features of Friedman #1 above the five irrelevant ones.

## [0.7.0] 2026-11-25

Performance and robustness: faster on large networks, as fast on tiny ones, no allocations at inference, float32 models for small devices and protection against bad data. See [docs/performance.md](docs/performance.md) and [docs/embedded.md](docs/embedded.md).

No breaking API changes. Files written by `persist` keep format version 2.

### Performance (Apple M1, against v0.6)
| | v0.6 | v0.7 |
| --- | ---: | ---: |
| Predict, 60 × 100 × 2 | 5.2 µs | 2.6 µs |
| Predict, 784 × 128 × 64 × 10 | 128 µs | 31 µs |
| Training epoch, 784 × 128 × 64 × 10, 8 cores | 193 ms | 37 ms |
| Training epoch, same, 1 core | 193 ms | 69 ms |
| Training epoch, 60 × 100 × 2 | 9.4 ms | 5.0 ms |

### Added
- **Parallel mini-batch training:** large layers are computed on several goroutines with results that do not depend on the number of workers. `nn.Step.Workers` and `nn.FitConfig.Workers` (zero: GOMAXPROCS, one: sequential).
- **Allocation-free inference:** `Network.NewPredictor` returns a `Predictor` whose `Predict` and `Classify` do not allocate. `Network.Predict` allocates only the result, `Network.Classify` nothing.
- **float32 models:** `Network.Float32` returns an inference-only `nn.Network32` with half the memory and its own allocation-free `Predictor32`. `MarshalBinary`/`UnmarshalBinary` use a compact binary format that checks every size before allocating.
- **Regularization:** `nn.Config.Dropout` (inverted dropout on hidden layers) and `nn.Config.LayerNorm` (layer normalization with learned gain and shift); `nn.Config.Init` selects `GlorotUniform`, `GlorotNormal`, `HeUniform` or `HeNormal`. `model.Config` passes them through.
- **Gradient clipping:** `nn.Step.ClipNorm` and `nn.FitConfig.ClipNorm`.
- `nn.ErrNonFinite`: a training step with a NaN or infinite loss or gradient is skipped instead of destroying the weights; `nn.Fit` stops with `StopDiverged` and keeps the last finite weights.
- `learn.Set.Validate`; `persist.MaxDocumentSize` and `persist.ErrTooLarge` limit the size of loaded documents.
- Benchmarks for `nn`, `model`, `online` and `drift`; CI compares them with the base branch on every pull request (`internal/cmd/benchcheck`) and fails on regressions. CI also tests on 32-bit and builds for ARM, RISC-V and WebAssembly.
- Fuzz tests for every reader in `persist` and for the float32 binary format.
- `examples/embedded`: train a motor fault detector on a computer and run it as a 1 KB float32 model on a device.

### Changed
- `persist.ReadSet` and `ReadOnline` validate what they load (sizes, finite values, classes, configuration), so corrupt files fail on load instead of panicking later.
- The online learner skips training on samples with a non-finite gradient.
- `drift.ADWIN` no longer allocates when merging buckets.
- `persist` flushes files to the disk before renaming them, so a power loss leaves either the old or the new file.

## [0.6.0] 2026-11-25

Online learning done right: test-then-train evaluation, concept drift detection with ADWIN and Page-Hinkley, bounded memory and encoders for text streams.

No breaking API changes. `online.DefaultConfig()` now bounds the memory and detects drift; see Changed.

### Added
- **Drift detection:** the new `drift` package with `drift.ADWIN` (adaptive windowing; `Change` tells whether the values rose or fell) and `drift.PageHinkley`, both behind the `drift.Detector` interface and serializable.
- **Test-then-train:** `online.Online.Learn(sample)` predicts a sample, records the result, feeds the error to the drift detector, remembers the sample and trains on it. It returns an `online.Result` with the prediction, the error and whether drift was detected.
- **Prequential evaluation:** `evaluation.Prequential` with windowed accuracy, MAE and RMSE plus a cumulative `Evaluation`; the learner keeps one in `Online.Prequential`.
- **Bounded memory:** `Config.Memory` is `online.Window` (most recent samples), `online.Reservoir` (uniform sample of the stream) or `online.Unbounded`, with `Config.MemorySize`.
- **Drift reaction:** on a rising error the learner forgets the samples from before the change; `Config.OnDrift` is called with an `online.DriftEvent`, at most once per `Config.DriftCooldown` samples. `Config.Drift` selects ADWIN, Page-Hinkley or none.
- **Encoders:** `encoders.StringHashing` (hashing trick, fixed size, no vocabulary), `encoders.StringTFIDF` and `encoders.FloatCategories` (one-hot for numeric category codes), with `Config.HashDimensions`, `TFIDFMaxTerms` and `CategoriesMax`.
- `learn.Set.Prepare`, `Replace` and `DropOldest`.
- Quality tests on the synthetic drift streams: for classification (abrupt, gradual, recurring) drift is detected right after the change and the accuracy after an abrupt drift reaches 0.92 instead of 0.72 without detection; for regression the window memory and drift detection lower the prequential MAE on slowly drifting coefficients and after the replacement of an aging air quality sensor.

### Changed
- `online.DefaultConfig()` now bounds the memory to a window of 5,000 samples and detects drift with ADWIN. Set `Memory = online.Unbounded` and `Drift = online.NoDrift` for the previous behavior. Learners saved with earlier versions load with unbounded memory and no drift detection.
- `Inject` respects the memory bounds.
- `Online.Iterate` trains with `nn.Fit` and keeps the weights of the epoch with the lowest loss on the held-out split. On the synthetic streams this lowers the prequential error by up to 40 % (e.g. 0.024 → 0.015 on sensor health, 0.125 → 0.115 on recurring concepts). The new `Config.Optimizer` selects the optimizer; the default stays SGD, which did better than Adam here.

## [0.5.0] 2026-11-25

Tabular essentials: train on raw CSV records, scale and split data properly, train with Adam and early stopping, measure with the usual metrics and ship the whole pipeline as one file.

No breaking API changes. Note that files are now written in persistence format version 2, which gopher-learn 0.4 cannot read; 0.5 reads both versions.

### Added
- **CSV options** for `learn.Set.ReadCSV` and `LoadCSV`: `WithHeader`, `WithTarget(name)`, `WithTargetColumn(index)`, `WithIgnore(names...)`, `WithIgnoreColumns(indices...)` and `WithComma(rune)`. Without options the behavior is unchanged. Header names are stored in the new `Set.Features` field.
- **Feature scaling:** `learn.FitScaler` with `learn.Standardize` (zero mean, unit variance) and `learn.MinMax` (range [0, 1]). A `Scaler` transforms vectors and whole sets, can invert the transformation and serializes to JSON.
- **Stratified split:** `learn.Set.StratifiedSplit` keeps the class proportions in both parts.
- **Cross-validation:** `learn.Set.KFold` returns k stratified train/test folds.
- **Optimizers:** `nn.SGD`, `nn.Momentum` and `nn.Adam` (`nn.DefaultAdam`) behind the `nn.Optimizer` interface, plus decoupled L2 weight decay. `Network.TrainBatchWith` applies one step with any optimizer; `TrainBatch` keeps plain SGD.
- **Training API:** `nn.Fit` trains on `nn.Data` (`learn.Set.Data` converts a set) with mini-batches, a learning-rate schedule (`nn.StepDecay`, `nn.CosineDecay`), early stopping on the validation loss that restores the best weights, cancellation via context and an `OnEpoch` callback. It returns a `History` of every epoch and why training stopped. With Adam, configurations that got stuck with SGD (e.g. tanh on spirals) now train reliably.
- `Network.Loss` computes the mean loss on samples without training.
- **Metrics:** MAE, RMSE and R² for regression; log loss, per-class ROC-AUC and macro AUC for classification. The reports include them.
- **Models:** the new `model` package goes from raw records to predictions. `model.Train` detects numeric and categorical columns, fits encoders and a scaler on the training part only, standardizes regression targets and trains a network with `nn.Fit` and early stopping. `Model.Predict(record)` takes raw values and returns the label with scores or the value in the units of the target; `Model.Evaluate` scores records with targets. `model.ReadRecords` and `LoadRecords` read CSV files with a header row. See [docs/model.md](docs/model.md).
- **Persistence format version 2:** `persist.SaveModel`/`LoadModel` store a model with its encoders, scaler and network as one file and validate it on load; `persist.SaveScaler`/`LoadScaler` store scalers. Files are now written with version 2; version 1 files stay readable.
- `learn.FitScalerVectors` fits a scaler on plain vectors.
- **Synthetic data sets** for testing and benchmarks (`internal/synth`), grouped by purpose: `classification` and `regression` for batch training, `online` for streams, `text` for the encoders, `loading` for loader edge cases and `benchmark` for performance. They include mathematical benchmarks (blobs, spirals, Friedman #1, ...), applied sensor data generated from physical and behavioral models (predictive maintenance, run-to-failure, activity recognition, Wi-Fi localization, air quality calibration, smart meter, room occupancy, sensor health) and streams for online learning with abrupt, gradual, recurring and incremental drift plus an aging air quality sensor. Streams carry the true concept per row to evaluate drift detection.
- `go run ./internal/cmd/gendata -out <dir>` writes the data with a README and a small Go module (standard library only) containing a catalog, a reader for every format, examples and a test that checks every file. The generated files are published in [gopher-learn-data](https://github.com/breskos/gopher-learn-data/tree/main/synthetic).
- **Quality tests** train models on the synthetic data and fail if the accuracy on a held-out test set drops below fixed thresholds. Online tests feed the streams row by row to `online.Online` and check that each stream is learnable before its drift and that the drift is real. `go test -short` skips them.

### Changed
- The `engine` trains on `nn.Fit`: each try is one run whose schedule lowers the learning rate after every round and whose epoch callback evaluates the validation split at the end of a round. New `engine.Config` fields: `Optimizer` (a function returning a fresh optimizer per try; default SGD as before) and `WeightDecay`. A diverging try ends early with a warning instead of training on with NaN weights.
- `engine` and `online` split classification data stratified, so rare classes are always present in training and validation.
- Empty CSV fields are reported as missing values, naming the column.
- The wine-quality example holds back a test set and standardizes the features.

## [0.4.1] 2026-11-25

Project hygiene and robustness. No breaking API changes.

### Fixed
- `learn.Set.ReadSVM` allocated a dense vector sized by the largest feature index for every row, so a single line such as `1 2147483647:1` tried to allocate about 16 GB. Feature indices above 1,048,576 and inputs with more than 134,217,728 values are now rejected with an error.
- `learn.Set.Add` accepted `NaN` and infinite values (also from CSV and LIBSVM files) and samples without features. They are now rejected; `learn.ErrNonFinite` identifies non-finite values.
- `online.Online.Inject` added a sample with the wrong number of features to the data set before failing, after which every correct sample was rejected. The dimension is now checked first.

### Added
- Fuzz tests for the CSV and LIBSVM loaders, run for 30 seconds each in CI.
- Tests for every package; total coverage is 97.9 %. CI fails below 90 %.
- `CONTRIBUTING.md`, issue and pull request templates, Go Report Card badge.

## [0.4.0] 2026-11-25

Complete rewrite for current Go. This release breaks the API; see the migration notes below.

### Changed
- License changed from GPL-3.0 to Apache-2.0.
- Go module (`go.mod`), requires Go 1.24.
- New package `nn` replaces `net` (which shadowed the standard library). The network is now based on dense weight matrices instead of neuron and synapse objects, has bias terms, and trains about 1.6× and predicts about 1.9× faster (60-100-2 network, allocation-free training).
- Library code never exits the program or panics on bad input anymore; all fallible functions return errors.
- Training is reproducible with `Config.Seed` and cancellable via `context.Context`.
- Logging via `log/slog` (`Config.Logger`) instead of printing to stdout.
- Reports are written to an `io.Writer`; output order is deterministic.
- Persistence uses a versioned JSON envelope, writes files atomically and validates loaded networks. Files written by 0.3 cannot be loaded.
- `learn.Set.Split` shuffles and splits exactly by ratio; each engine try starts with a freshly initialized network.

### Added
- Activations: tanh, ReLU, linear, softmax (with cross-entropy loss).
- Mini-batch training (`Config.BatchSize`, `nn.Network.TrainBatch`).
- `io.Reader` and `io.Writer` variants for loading data and persisting models.
- GitHub Actions CI with race detector and golangci-lint, Dependabot.
- Tests for every package, including a numerical gradient check.

### Fixed
- `FloatReducer` produced dimensions in random order (map iteration).
- `StringDictionary` normalized strings when fitting but not when encoding.
- `StringSplitDictionary` looked up the whole string instead of its tokens, and normalization removed the spaces it split on.
- String normalization dropped non-ASCII letters such as umlauts.
- N-gram vector indices depended on map iteration order.
- `FalseNegatives` was computed incorrectly.
- Loading a CSV left samples with too short target vectors when a new class appeared later in the file.
- LIBSVM loader dropped the highest feature index and did not build target vectors.
- `online.Init` stopped as soon as the score was *below* the target.
- Persisting an online learner stored the output size as input size.
- Metrics returned NaN on empty evaluations.

### Migration from 0.3

| 0.3 | 0.4 |
| --- | --- |
| `net.NewNetwork`, `net.BuildNetwork` | `nn.New(nn.Config{...})` |
| `net.Classification`, `net.Regression` | `nn.Classification`, `nn.Regression` |
| `net.Distance` and other criteria | `engine.Distance`, ... |
| `network.Calculate(v)` | `network.Predict(v)` (returns an error) |
| `network.CalculateWinnerLabel(v)` | `network.Classify(v)` |
| `network.CalculateLabels(v)` | `network.Scores(v)` |
| `learn.Learn(n, in, out, rate)` | `network.Train(in, out, rate)` |
| `set.LoadFromCSV(path)` | `set.LoadCSV(path)` / `set.ReadCSV(r)` |
| `set.LoadFromSVMFile(path)` | `set.LoadSVM(path)` / `set.ReadSVM(r)` |
| `set.AddSample(s)` | `set.Add(s)` |
| `set.ClassToLabel` | `set.Labels` |
| `set.GenerateOutputVector(label)` | `set.OneHot(label)` (target vectors are filled in by `Add`) |
| `learn.NewClassificationSample(v, out, label)` | `learn.NewClassificationSample(v, label)` |
| `engine.NewEngine(usage, hidden, data)` + `SetConfig` + `Start(c)` | `engine.New(data, hidden, cfg)` + `Run(ctx, c)` |
| `e.GetWinner()` | `e.Winner()` |
| `online.NewOnline(usage, inputs, hidden, set)` | `online.New(set, inputs, hidden, cfg)` |
| `o.Iterate()` | `o.Iterate(ctx)` (returns `ErrNotEnoughData` early on) |
| `SetVerbose(true)` | `Config.Logger` |
| `evaluation.GetX(...)` | `evaluation.X(...)` |
| `PrintSummary(label)` etc. | `WriteSummary(w, label)` etc. |
| `persist.ToFile` / `FromFile` | `persist.SaveNetwork` / `LoadNetwork` |
| `persist.SetToFile`, `OnlineToFile`, `EncoderToFile` | `persist.SaveSet`, `SaveOnline`, `SaveEncoder` (and `Load*`) |
| `encoders.NewEncoder(name)` | `encoders.New(name)` |
| `encoders.NewInput(name, type)` | `encoders.NewInput(type)` |
| `e.Transform(name, input)` | `e.Fit(name, input)` |
| `e.Encode(name, encoders.Unified{...})` | `e.Encode(name, encoders.Value{...})`, `EncodeString`, `EncodeFloats` |
| `encoders.EncoderConfig` | `encoders.Config` |

## [0.3.0] 2021-06-07

This version introduces a persitence layer for encoders.

### Added
- Serialization for encoders
  
### Changed
- Interface of encoders
- Minor things in the library

### Fixed
- Some issues with serialization of online, network


## [0.2.5] 2021-06-06

With this version we introduce encoders (automatic encoders) to gopher-learn.
You now can reduce large float slice inputs or encode your string input right away.

### Added
- Encoders for float slices and string input.
- With encoders large float input can be reduced using Spearman.
- Also with encoders strings can be encoded as ngrams and dictionary (Topic modelling to come soon)
  
### Changed
- Relocated the neural net from neural package into an own package called net

### Fixed
- Nothing here


## [0.2] - 2021-05-09
 
Introducing online learning.
 
### Added
- Config for online learner to control learning behavior - easily inject your own config
- Config for engine learner to control learning behavior - easily inject your own config
- Wrote Comments to every function to make everything easier to understand
- Online learner can now be serialized to disk using persist.OnlineToFile() and load using persist.OnlineFromFile()
  
### Changed
- Refactoring of Criterion handling. It is now part of the neural package (usage e.g.: neural.Distance)
- Reworked some of the examples

### Fixed
- Fixed regression example, did not work correctly
