# Reading ONNX models

The [`onnx`](../onnx) package reads ONNX models into gopher-learn models. A network trained in PyTorch, gradient-boosted trees from scikit-learn, LightGBM or XGBoost, or a logistic regression from scikit-learn becomes a `model.Model` or a `nn.Network`, `gbdt.Model`, `linear.Regression` or `linear.Logistic`. Then it runs inside a Go service without ONNX Runtime, saves as JSON, serves with `gopher-learn serve`, and a network keeps learning there (`serve -learn`).

The reader does not run arbitrary ONNX graphs. It understands one profile of tabular models: one input of numeric features, optional scaling, one learner of the kinds gopher-learn has, and optional scaling of the result. This page defines that profile, so that you know how to export a model that gopher-learn reads. Every file outside it fails with `onnx.ErrUnsupported` and a message that names the node and the reason. The reader never guesses.

- [Quick start](#quick-start)
- [The profile](#the-profile)
  - [The file](#the-file)
  - [The path from the input to the output](#the-path-from-the-input-to-the-output)
  - [Scaling of the inputs](#scaling-of-the-inputs)
  - [Networks](#networks)
  - [Tree ensembles](#tree-ensembles)
  - [Linear models](#linear-models)
  - [After the learner](#after-the-learner)
  - [Metadata](#metadata)
- [What you get](#what-you-get)
- [Exporting from Python](#exporting-from-python)
- [Precision](#precision)
- [Not supported, and why](#not-supported-and-why)
- [How the reader is tested](#how-the-reader-is-tested)

## Quick start

[examples/onnx-import](../examples/onnx-import) is a complete program: it reads a model, compares it with the original, explains a prediction and saves it as JSON.

```go
m, err := onnx.LoadModel("churn.onnx") // a model.Model
if errors.Is(err, onnx.ErrUnsupported) {
	log.Fatal(err) // names the node it cannot read
}
p, _ := m.Predict(model.Record{"age": "41", "calls": "3", "minutes": "212.5", "plan": "2"})
fmt.Println(p.Label, p.Scores)
_ = persist.SaveModel("churn.json", m) // now an ordinary gopher-learn model
```

On the command line, with a file of PyTorch that has the metadata of the [recipe below](#exporting-from-python):

```
$ gopher-learn import churn.onnx -out churn.json
read churn.onnx: classification of churn into stay, churn (network 4-16-2)
columns: age, calls, minutes, plan
explain needs -background: the file holds no feature means or tree covers
saved churn.json

$ gopher-learn predict churn.json customers.csv
$ gopher-learn serve churn.json -learn

$ gopher-learn import churn.onnx -background customers.csv -out churn.json   # so that explain works
$ gopher-learn explain churn.json customer.json
```

The first line names the task, the target, the classes and the learner with its layer sizes or number of trees, and the scaling, calibration or threshold the model has. To try it without Python, export a gopher-learn model and read it back (the data is in [gopher-learn-data](https://github.com/breskos/gopher-learn-data)):

```
$ gopher-learn train classification/predictive-maintenance.csv -target state -ignore machine -learner trees -out pm.json
$ gopher-learn export pm.json -out pm.onnx
$ gopher-learn import pm.onnx -out back.json
read pm.onnx: classification of state into bearing_fault, imbalance, misalignment, normal (288 trees)
columns: amp_1x_g, amp_2x_g, amp_bpfo_g, crest_factor, kurtosis, peak_g, rms_g, rpm, temperature_c
explain needs -background: the file holds no feature means or tree covers
saved back.json
```

| Function | Reads | Returns |
| --- | --- | --- |
| `ReadModel`, `LoadModel` | every graph of the profile | `*model.Model` with numeric columns, the scaling of the inputs as `Scaler` |
| `ReadNetwork`, `LoadNetwork` | dense layers, linear operators | `*nn.Network`; the scaling is folded into the first layer, the scaling of the result into a linear output layer |
| `ReadGBDT`, `LoadGBDT` | tree ensembles | `*gbdt.Model`; the scaling is folded into the thresholds, the scaling of a regression result into the leaves |
| `ReadRegression`, `LoadRegression` | one layer without activation, `LinearRegressor` | `*linear.Regression` |
| `ReadLogistic`, `LoadLogistic` | one layer with softmax (or sigmoid for two classes), `LinearClassifier` | `*linear.Logistic` |

The readers take files of up to `onnx.MaxFileSize` bytes (1 GiB; lower it for files from untrusted sources). A file that is not well-formed ONNX fails with `onnx.ErrFormat`, a larger one with `onnx.ErrTooLarge`.

## The profile

### The file

- **Any IR version and opset.** All operators come from the domains `ai.onnx` (the default) and `ai.onnx.ml`. Other domains, such as `com.microsoft`, are refused.
- **One input**: a float or double tensor of shape `[N, features]`. The batch dimension may be symbolic (`N`, `batch_size`) or fixed; the number of features should be fixed. If it is unknown, the reader takes it from the first learner. Initializers that older files list as inputs too (IR version 3) do not count.
- **One output** that the reader takes: the only float or double output, or, if there are several, the one named `probabilities`, `value`, `output`, `variable`, `output_probability` or `probability`. A `ZipMap` output (a sequence of maps from class to probability, as scikit-learn writes it by default) counts as probabilities. Outputs of labels (integer or string tensors from `ArgMax`, `TreeEnsembleClassifier`, `LinearClassifier`, `ArrayFeatureExtractor`) are left out together with the nodes that compute only them: gopher-learn computes the label itself from the probabilities.
- **All weights inside the file.** Tensors in external files (`data_location: EXTERNAL`) and sparse initializers are refused. Tensors may be stored as `raw_data` or as `float_data`, `double_data`, `int32_data`, `int64_data`, in float, double, float16, bfloat16 or integer types; the reader converts them to float64.

### The path from the input to the output

The reader walks back from the output to the input. Every node on that path has exactly one input that depends on the model input. Its other inputs are constants: initializers, `Constant` nodes, and `Identity`, `Cast`, `Transpose`, `Reshape`, `Squeeze`, `Unsqueeze`, `Flatten`, `Add`, `Sub`, `Mul` and `Div` of constants, which the reader computes when it reads the file. There is one exception, the pair `Concat(Sub(1, p), p)` along the last axis, which turns one probability into two (see [after the learner](#after-the-learner)). A graph that joins two branches that both depend on the input, such as a residual connection, is refused.

The path must read as:

```
input → [scaling] → learner → [after the learner] → output
```

`Identity`, `Dropout` (not in training mode), `Cast` to float or double, `Flatten` with axis 1 and `Reshape` to `[-1, features]` may appear anywhere and change nothing.

### Scaling of the inputs

Any number of these before the learner, combined into one per-feature scaling `x' = a·x + c`:

| Node | Condition |
| --- | --- |
| `Sub`, `Add`, `Mul` with a constant | one value, or one per feature (shape `[features]` or `[1, features]`); the input may be either operand |
| `Div` by a constant | the input is the dividend; no zero |
| `Scaler` (`ai.onnx.ml`) | `offset` and `scale`, one value or one per feature: `(x - offset) · scale` |
| `BatchNormalization` | inference mode; `scale`, `B`, `input_mean`, `input_var`, `epsilon` |

This is how scikit-learn writes `StandardScaler` and `MinMaxScaler`, and how a PyTorch model that normalizes its inputs with fixed tensors looks. `ReadModel` keeps the scaling as `Model.Scaler` (offset `-c/a`, factor `a`), so it shows in the model and the network keeps learning on scaled inputs. The other readers fold it into the learner.

### Networks

Dense layers, in this order per layer:

```
Gemm | MatMul [+ Add bias]  →  [BatchNormalization]  →  [LayerNormalization]  →  [activation]
```

| Node | Condition |
| --- | --- |
| `Gemm` | the input is `A`; `B` a constant matrix, `transA = 0`, `transB` 0 (`B` is `[in, out]`) or 1 (`[out, in]`, as PyTorch writes `nn.Linear`); `C` a constant of one value, `[out]` or `[1, out]`, or none; `alpha` and `beta` are applied |
| `MatMul` | the input times a constant matrix `[in, out]`, then optionally `Add` of a bias `[out]` |
| `Add`, `Sub`, `Mul`, `Div` with a constant right after a layer without normalization or activation | folded into the layer's weights and biases |
| `BatchNormalization` right after a layer | inference mode; folded into the layer (PyTorch `nn.BatchNorm1d` in `eval()`) |
| `BatchNormalization` after an activation | inference mode; it normalizes the inputs of the next layer and is folded into that layer's weights, as gopher-learn exports `nn.BatchNorm{Inputs: true}`. Not after the last layer |
| `LayerNormalization` | over the last axis, `epsilon` 1e-5 (the PyTorch default and the one of gopher-learn), with scale and optional bias; opset 17 or later, since older exporters split it into `ReduceMean`, `Sub`, `Pow`, … which the reader refuses. Not on the output layer |
| activation | `Relu`, `Tanh`, `Sigmoid`, or `Softmax` along the last axis on the output layer; none means linear |

The network is a classifier when its output layer has a softmax (one output per class), when it has one sigmoid output followed by `Concat(Sub(1, p), p)`, or when it has one sigmoid output and the metadata names two labels. Then the sigmoid output becomes a softmax over two outputs with the same probabilities (`softmax(0, z) = (1 - σ(z), σ(z))`). Otherwise it is a regression: `ReadModel` needs one output, `ReadNetwork` takes any number.

### Tree ensembles

`TreeEnsembleRegressor`, `TreeEnsembleClassifier` or `TreeEnsemble` of `ai.onnx.ml`, as scikit-learn (`GradientBoosting*`, `HistGradientBoosting*`, `RandomForestRegressor`), LightGBM and XGBoost (through onnxmltools) write them:

| Attribute | Condition |
| --- | --- |
| `nodes_*` | one entry per node; tree ids and node ids are free (they need not start at 0 or be dense); every tree has one root, every other node one parent |
| `nodes_modes` | `BRANCH_LEQ`, `BRANCH_LT`, `BRANCH_GTE`, `BRANCH_GT` and `LEAF`; `BRANCH_EQ`, `BRANCH_NEQ` and set membership are refused |
| `nodes_values`, `nodes_values_as_tensor` | finite thresholds, float or double |
| `nodes_missing_value_tracks_true` | read: the side of a missing value (NaN) per split (`gbdt.Tree.MissingLeft`); a model whose trees have one takes records with gaps (`model.Column.Gaps`), as XGBoost and LightGBM do |
| `nodes_hitrates` | ignored |
| `target_*` / `class_*` weights | on leaves only; a leaf may hold weights for several targets or classes |
| `base_values`, `base_values_as_tensor` | none, or one per score |
| `aggregate_function` (regressor) | `SUM` (boosting) or `AVERAGE` (random forest) |
| `post_transform` | regressor: `NONE`, optionally followed by a `Sigmoid` node (one score) or a `Softmax` node (one score per class). Classifier: `LOGISTIC` with weights for class 0 only and two classes (binary boosting), or `SOFTMAX` (multi-class boosting, and two classes with weights for both) |
| `n_targets` | 1 for a regression; one per class before a `Softmax` |

**`TreeEnsemble`** of `ai.onnx.ml` opset 5, the operator that replaces both from ONNX 1.16 on, is read the same way: nodes and leaves in separate lists (`nodes_*`, `leaf_targetids`, `leaf_weights`), one root per tree (`tree_roots`), the modes, thresholds and weights as tensors.

| Attribute | Condition |
| --- | --- |
| `nodes_modes` | 0 to 3 (`BRANCH_LEQ`, `BRANCH_LT`, `BRANCH_GTE`, `BRANCH_GT`); `BRANCH_EQ`, `BRANCH_NEQ` and `BRANCH_MEMBER` are refused |
| `nodes_splits` | float or double tensor of finite thresholds |
| `nodes_trueleafs`, `nodes_falseleafs` | whether a branch ends in a leaf; a node whose two branches end in the same leaf is that leaf (how a tree of one leaf is written) |
| `tree_roots` | one node per tree; no node may belong to two trees |
| `aggregate_function` | 1 `SUM` (default) or 0 `AVERAGE` |
| `post_transform` | 0 `NONE`, 2 `LOGISTIC` for one score (a binary classifier) or 1 `SOFTMAX` for several (one per class); name the classes with the metadata entry `labels` |
| `nodes_missing_value_tracks_true` | read, as for opset 3 |
| `membership_values`, `nodes_hitrates` | ignored |

The trees become a `gbdt.Model`: a binary classifier has one score whose sigmoid is the probability of the second class; with several classes, tree *i* adds to class *i* mod *k*. The reader copies a tree with weights for several classes once per class and pads with single leaves of 0. A two-class softmax becomes one score, the difference of the two classes. Thresholds are converted to the `x ≤ t` of gopher-learn without loss (see [precision](#precision)). The tree models have no node covers, so `Explain` reports `gbdt.ErrNoCover` (see [what you get](#what-you-get)).

### Linear models

| Node | Condition |
| --- | --- |
| `LinearRegressor` | `coefficients`, `intercepts`, one target, `post_transform` `NONE` |
| `LinearClassifier` | `post_transform` `SOFTMAX` with one row per class (multinomial), or `LOGISTIC` for two classes with one row, or with two rows `-w` and `w` (as scikit-learn writes binary logistic regression), optionally followed by an L1 `Normalizer`. Class names from `classlabels_strings` or `classlabels_ints` |

A single `Gemm` or `MatMul` layer reads as a linear model too, with `ReadRegression` or `ReadLogistic`, or with `ReadModel` when the metadata says `"learner": "linear"`.

### After the learner

| Node | Meaning |
| --- | --- |
| `Concat(Sub(1, p), p)` along the last axis, after one sigmoid output | the probabilities of two classes |
| `Add`, `Sub`, `Mul`, `Div` with one constant value (or one per output) at the end of a regression | the scaling of the result, `y = c·s + d`: `ReadModel` keeps it as the network's `TargetScaler`, or folds it into the leaves of trees and the weights of a linear model |
| `Normalizer` (`norm: L1`) of probabilities that already sum to 1 | nothing |
| `ZipMap` | nothing; its class labels name the classes if no other node does |

Nothing may change probabilities after a softmax or a sigmoid.

### Metadata

Entries of `metadata_props` that you can add to any file to tell the reader what the graph cannot:

| Key | Value | Effect |
| --- | --- | --- |
| `features` | JSON array of names, one per input feature, in order | the column names of the model (else `x0`, `x1`, …) and the feature names of trees and linear models |
| `labels` | JSON array of class names, one per output class | the class names (else the names of the classifier operator or `ZipMap`, else `0`, `1`, …); with two names, a network with one sigmoid output becomes a classifier |
| `target` | name | the name of the predicted column (else `target`) |
| `learner` | `network`, `trees` or `linear` | which learner `ReadModel` builds from Gemm or MatMul layers (default `network`; a single layer can be `linear`) |
| `calibration`, `scores`, `threshold` | written by `onnx.Model` | the calibration and decision threshold of a gopher-learn model: `ReadModel` reads the scores before the calibration (`scores` names that tensor) and restores both, so every model that `onnx.Model` writes reads back as it was |

## What you get

A model read with `ReadModel` is a `model.Model` like one that gopher-learn trained, with numeric columns:

- `Predict`, `Evaluate`, `persist.SaveModel` and `LoadModel`, `onnx.SaveModel` (an export of an imported model reads back the same), `gopher-learn predict`, `evaluate` and `serve`.
- A network keeps learning, for example with `serve -learn`: in the test, a network in the form scikit-learn writes `MLPClassifier` goes from 50 % to 97.5 % accuracy on new data after it is imported.
- **Explanations need a background of records.** `Explain` compares with the mean of the training features (`Model.Means`) and walks the trees with the share of training records per node (`gbdt.Tree.Cover`). An ONNX file has neither, so `Explain` of an imported model fails with `model.ErrNoMeans` or `gbdt.ErrNoCover` until `Model.SetBackground` computes both from records like the training data (the target is not needed); `gopher-learn import -background data.csv` does it on the command line. `Model.Importance` (permutation importance on records with targets) works without it.

  ```go
  m, _ := onnx.LoadModel("churn.onnx")
  background, _ := model.ReadRecords(f) // a sample of the training data
  _ = m.SetBackground(background)
  e, _ := m.Explain(model.Record{"age": "41", "calls": "3", "minutes": "212.5", "plan": "2"})
  ```
- Columns are read as plain numbers. Formatted numbers, dates and text are not, because the file holds no information about them. Change `Model.Columns` after reading if the inputs arrive formatted (a `Decimal` and `Unit` for `€ 9,99`, for example).

## Exporting from Python

**PyTorch.** `torch.onnx.export` writes `nn.Linear` as `Gemm` (or `MatMul` and `Add`), `nn.BatchNorm1d` in `eval()` as `BatchNormalization` and, from opset 17, `nn.LayerNorm` as `LayerNormalization`; both exporters, the TorchScript one (`dynamo=False`) and the newer one (`dynamo=True`, which needs onnxscript and takes `dynamic_shapes` instead of `dynamic_axes`), write graphs the reader understands. Put the model in `eval()` mode, give the batch a dynamic dimension, and add the names:

```python
import json, onnx, torch

net.eval()
torch.onnx.export(net, torch.zeros(1, 4), "churn.onnx", input_names=["input"], output_names=["output"],
                  dynamic_axes={"input": {0: "N"}, "output": {0: "N"}}, opset_version=17, dynamo=False)

m = onnx.load("churn.onnx")
for key, value in {"features": ["age", "calls", "minutes", "plan"], "labels": ["stay", "churn"], "target": "churn"}.items():
    p = m.metadata_props.add()
    p.key, p.value = key, json.dumps(value) if not isinstance(value, str) else value
onnx.save(m, "churn.onnx")
```

End a classifier with `nn.Softmax(dim=1)` (or one output with `nn.Sigmoid()` and two labels) inside the model, not in the loss: `CrossEntropyLoss` trains logits, and a file without the softmax is read as a regression with one output per class. `nn.LogSoftmax`, `nn.GELU`, `nn.LeakyReLU` and other activations are refused.

**scikit-learn** through [skl2onnx](https://onnx.ai/sklearn-onnx/), with a pipeline of `StandardScaler` or `MinMaxScaler` and one of `LinearRegression`, `Ridge`, `LogisticRegression` (multinomial or binary), `MLPRegressor`, `MLPClassifier`, `GradientBoostingRegressor`, `GradientBoostingClassifier`, `HistGradientBoostingRegressor` or `RandomForestRegressor`:

```python
from skl2onnx import to_onnx
onx = to_onnx(pipeline, X[:1].astype("float32"), target_opset={"": 17, "ai.onnx.ml": 3},
              options={id(pipeline.steps[-1][1]): {"zipmap": False}})   # optional: ZipMap is read too
```

**LightGBM and XGBoost** through [onnxmltools](https://github.com/onnx/onnxmltools): `convert_lightgbm` and `convert_xgboost` with `initial_types=[("input", FloatTensorType([None, d]))]`.

Check a file before you ship it with `gopher-learn import model.onnx`: it reads the file and says what it read, or which node it cannot read.

## Precision

The reader stores every weight in float64 exactly as the file holds it, so the gopher-learn model computes what the ONNX model computes, in float64 instead of float32. In the tests networks and linear models agree with a float64 computation of the ONNX operators to 1e-11, and with ONNX Runtime, which computes in float32, to its rounding.

Trees need care at the thresholds. A runtime rounds a float input to float32 before it compares, gopher-learn compares float64 values. The reader therefore stores the largest float64 that rounds to the float32 threshold or below, so `x ≤ t` in gopher-learn holds exactly when `float32(x) ≤ t` holds in the runtime, including inputs halfway between two float32 values. `BRANCH_LT` takes the float32 below the threshold, and `BRANCH_GTE` and `BRANCH_GT` swap the children. For a model with a double input, comparisons are in float64, as in the runtime. `ReadGBDT` folds a scaling of the inputs into the thresholds in float64. That is exact for the real numbers, but an input within a float32 rounding of a threshold can take the other branch than in a runtime that scales in float32. `ReadModel` keeps the scaling separate.

## Not supported, and why

| Graph | Reason |
| --- | --- |
| several inputs, images, sequences (`[N, C, H, W]`, `[N, T, F]`) | gopher-learn models take one vector of numeric features |
| convolution, recurrent layers, attention, residual connections | not part of gopher-learn's networks (see [not planned](../ROADMAP.md#not-planned)) |
| activations other than ReLU, tanh, sigmoid and softmax | gopher-learn networks have these four |
| random forest classifiers (`TreeEnsembleClassifier` with `post_transform` `NONE`) | their leaves hold probabilities that are averaged; gopher-learn trees add up scores and apply a sigmoid or softmax. Random forest regressors work |
| one-vs-rest classifiers (`LOGISTIC` for more than two classes) | independent sigmoids normalized afterwards cannot be expressed as a softmax |
| `LinearClassifier` with `post_transform` `NONE` (SVMs, `RidgeClassifier`) | raw scores, no probabilities |
| text encoders (`OneHotEncoder`, `LabelEncoder`, `TfIdfVectorizer`, `StringNormalizer`), `Imputer` | gopher-learn reads raw text with its own encoders; encode or fill such columns before the model, or train the model in gopher-learn |
| calibrators (`CalibratedClassifierCV`) | not read yet |

## How the reader is tested

- **Round trips:** every model the exporters write (25 kinds, with calibration and thresholds) reads back and predicts what the original predicts. 60 random networks and 12 tree models read back with every weight, threshold and leaf equal to their float32 values.
- **Graphs as other tools write them:** raw data, `Constant` nodes, a transposed weight, double tensors and float16 weights, `BatchNormalization`, `LayerNormalization`, `MatMul` with `Add`, `ZipMap`, `Normalizer`, IR version 3 with initializers as inputs, trees with free ids, every comparison and both aggregations. A reference computation of the ONNX operators, written independently of the reader, gives the expected values; the largest relative difference is 1e-11.
- **Files of the real tools:** [testdata/foreign.py](../onnx/testdata/foreign.py) exports models of scikit-learn and PyTorch (both exporters) in their newest versions and computes their outputs with ONNX Runtime; `TestForeignFiles` reads every file and compares the predictions with those of ONNX Runtime (relative difference at most 10⁻⁴, the float32 rounding of the runtime). The CI job `onnx-import` runs both on every change, and lists the models the reader refuses on purpose (a random forest classifier, a one-vs-rest logistic regression). LightGBM and XGBoost are not part of it: onnxmltools, their converter, does not support the newest ONNX versions; their files use the same tree operators as scikit-learn, which the job reads. To run it yourself:

  ```
  pip install onnx onnxruntime numpy scikit-learn skl2onnx torch onnxscript
  python onnx/testdata/foreign.py /tmp/foreign
  ONNX_FOREIGN=/tmp/foreign go test -v -run TestForeignFiles ./onnx/
  ```
- **Refusals:** 39 graphs outside the profile, each with the message it must give. Truncated and broken files fail with `ErrFormat`.
- **Fuzzing:** `FuzzReadONNX` gives every reader millions of mutated files: none panics, and every model it reads validates.
- **In use:** imported models save and load as JSON, export to ONNX again with the same predictions, and an imported network keeps learning. The command-line test trains models of every learner, exports them to ONNX, imports them and compares every prediction with the original.
