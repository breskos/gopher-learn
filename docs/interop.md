# Interop and tooling

gopher-learn models leave Go in two ways: as **ONNX** files, which ONNX Runtime and many other runtimes run in Python, C#, Java, JavaScript, C++ and on mobile devices, and through the **`gopher-learn` command**, which trains, evaluates, explains, exports and serves models from CSV files without writing Go. Models of PyTorch, scikit-learn, LightGBM and XGBoost come the other way: gopher-learn **reads ONNX** files into its own models ([guide](onnx-import.md)).

## The command line

```
go install github.com/breskos/gopher-learn/cmd/gopher-learn@latest
```

| Command | Does |
| --- | --- |
| `gopher-learn train data.csv -target price` | trains a model on raw CSV records, reports its quality on a held-out 20 % and writes `model.json` |
| `gopher-learn auto data.csv -target price -goal size` | lets linear models, trees and networks of several sizes compete, prints the report and writes the best fit to `model.json` |
| `gopher-learn evaluate model.json test.csv` | measures a saved model on labeled data |
| `gopher-learn predict model.json new.csv` | writes the predictions (and class probabilities, or the interval as `low` and `high`) as CSV |
| `gopher-learn explain model.json record.json` | shows how much every column moved the prediction of a record |
| `gopher-learn export model.json -out model.onnx` | exports a model to ONNX |
| `gopher-learn import model.onnx -out model.json` | reads an ONNX model of PyTorch, scikit-learn, LightGBM, XGBoost or gopher-learn into a model file ([profile](onnx-import.md)) |
| `gopher-learn serve model.json -addr :8080` | serves the model as an HTTP API; `-learn` keeps learning from feedback |
| `gopher-learn stream stream.csv -target label` | replays a stream in order and compares a static model, retrained trees and the online forest under drift ([guide](online.md#simulate-a-stream)) |
| `gopher-learn datasets` and `gopher-learn try orders` | list the synthetic data sets with their reference results, and let auto choose a model for one ([tour](tour.md)) |

`train` detects numeric and categorical columns, dates, durations, yes/no, formatted numbers such as `€ 1.234,50`, lists of numbers, levels such as low/medium/high and tag lists ([formats](model.md#formats-in-text)), prints the format it read for every input, encodes and scales them and trains a network (`-learner network`, the default) or gradient-boosted trees (`-learner trees`), which both stop early on a validation part, or a linear or logistic regression (`-learner linear`) on all training rows. The task is detected from the target (numbers with more than 20 distinct values mean regression) or set with `-task`. Other flags: `-ignore id,timestamp`, `-impute` (fill missing values of columns that are not text with the median plus an indicator), `-levels tier=bronze,silver,gold` (the order of levels that are not known, repeated for more columns), `-hidden 64,32`, `-epochs`, `-trees`, `-depth`, `-rate`, `-test`, `-seed`, `-comma ';'`. The same seed gives the same model.

`auto` chooses the model with [`auto.Fit`](auto.md). Flags: `-goal balanced|accuracy|speed|size`, the limits `-max-size 64KB`, `-max-latency 5us`, `-max-train 30s` and `-budget 1m`, `-tolerance`, `-metric`, `-learners linear,trees`, `-folds`, `-task`, `-ignore`, `-levels`, `-seed`, `-comma` and `-out`. The progress goes to standard error, the report to standard output. The folder [auto](https://github.com/breskos/gopher-learn-data/tree/main/synthetic/auto) of gopher-learn-data has raw records to try it on, for example `gopher-learn auto synthetic/auto/orders.csv -target late`.

With the synthetic data of [gopher-learn-data](https://github.com/breskos/gopher-learn-data/tree/main/synthetic):

```
$ gopher-learn train synthetic/regression/friedman1.csv -target y -learner trees
training regression (trees) on 16000 rows, testing on 4000
trained in 618ms, saved model.json
inputs: x1 (numeric), x10 (numeric), x2 (numeric), …
trees: 325 rounds

quality on the 4000 test rows:
  R² 0.9494
  RMSE 0.03068
  MAE 0.02445

$ gopher-learn train synthetic/classification/spirals.csv -target label -hidden 32,16 -epochs 300 -out spirals.json
quality on the 2000 test rows:
  accuracy 0.9990
  …
  actual \ predicted  spiral_0  spiral_1  spiral_2
            spiral_0       646         0         0
            spiral_1         0       680         1
            spiral_2         0         1       672

$ gopher-learn train synthetic/service/deliveries.csv -target minutes \
    -ignore event,t,concept,feedback_delay,feedback,correction_delay -out deliveries.json
$ gopher-learn export deliveries.json -out deliveries.onnx
wrote deliveries.onnx
input: float32 [N, 5] with the columns distance_km, hour, items, rain, traffic
outputs: value [N, 1]
```

## Serving over HTTP

```
gopher-learn serve model.json -addr :8080
```

| Endpoint | Body | Answer |
| --- | --- | --- |
| `POST /predict` | one record: `{"area": 84, "city": "leipzig", "rooms": 3}` | `{"label": "yes", "scores": {"no": 0.1, "yes": 0.9}}` or `{"value": 312000}` |
| `POST /predict` | several: `{"records": [{…}, {…}]}` | `{"predictions": [{…}, {…}]}`; a broken record gets an `error` entry |
| `POST /explain` | one record or `{"records": […]}` | `{"label": "late", "scale": "log-odds", "base": 0.39, "value": 3.61, "contributions": [{"column": "ordered", "value": 1.86}, …], "exact": true}`, or `{"explanations": […]}` |
| `GET /model` | | task, target, columns, labels, learner |
| `GET /health` | | `{"status": "ok"}` |

Values may be JSON strings, numbers or booleans. A record with a missing value in a column that is not text, or a value that does not fit the column's format, answers 400 with the reason. A regression model trained with an interval (`train -interval 0.8`, or `auto` when the interval held on its folds) also answers `low` and `high`. `/explain` gives the contribution of every column ([explainability](explain.md#one-prediction-modelexplain)).

**Anomalies.** With `-anomaly 0.01`, an [anomaly detector](anomaly.md) scores the encoded features of every record of `/predict` and learns them afterwards: once it has seen one window of 256 records, every answer also has `"anomaly"` (between 0 and 1) and `"anomalous"` (true for about the given share of the records). It needs no labels and works with `-learn` too; `GET /model` shows whether a detector runs (`"anomaly": true`), and with `-learn` `GET /stats` counts the anomalies. Ensembles are rejected: their members encode the records differently.

**Learning while serving.** With `-learn`, a network or forest model runs inside the [`service`](service.md) package: `/predict` also returns an event `id` (or uses an `"id"` you send), `POST /feedback` with `{"id": "...", "label": "..."}` (or `"value"`) trains on the true outcome later, and `GET /stats` shows the state. Feedback passes the outlier filter, trains a shadow copy with replay and clipped gradients, and a new version only goes live after the guardrail on a rolling holdout set (`-holdout 500`). With `-save live.json`, every new version is written to that file, so a restarted server continues with what it learned; with `-state state.json` it also keeps the predictions that wait for feedback, the replay buffer and the holdout set, so feedback for a prediction made before the restart still trains it (`gopher-learn serve live.json -learn -save live.json -state state.json`). Gradient-boosted trees and linear models cannot learn online; a model trained with `-learner forest` can: its Hoeffding trees learn every feedback and replace themselves after a drift (see [online trees](online-trees.md)).

## ONNX export

The [`onnx`](../onnx) package exports every kind of predictive model, with no dependency (the protocol buffers are encoded by hand):

| Function | Model | ONNX operators |
| --- | --- | --- |
| `onnx.Model` | `model.Model` with numeric columns (network, trees, linear or logistic regression, including the input and target scaling) | Sub, Mul, Gemm, activations, Softmax / TreeEnsembleRegressor, Add |
| `onnx.Network` | `nn.Network` | Gemm, Sigmoid, Tanh, Relu, Softmax, LayerNormalization, BatchNormalization (inference mode, with the running statistics) |
| `onnx.GBDT` | `gbdt.Model` | TreeEnsembleRegressor (`ai.onnx.ml`), Sigmoid or Softmax |
| `onnx.Regression`, `onnx.Logistic` | linear models | Gemm, Softmax |

`SaveModel`, `SaveNetwork`, `SaveGBDT`, `SaveRegression` and `SaveLogistic` write files. The models use ONNX IR version 8, opset 17 and `ai.onnx.ml` opset 3, which every current runtime supports.

**Inputs and outputs.** Every model has one input `input`, float32 of shape `[N, features]`; for `onnx.Model` the features are the numeric columns in the order of `Model.Columns` (alphabetical). Regression models output `value` `[N, 1]`, classifiers `probabilities` `[N, classes]` and `label` `[N]`, the index of the most probable class; networks output `output` and, with labels, `label`. A calibration of `onnx.Model` (Platt scaling with Log, Sigmoid and Div; isotonic regression with Less, Cast and Gather of the piece of the function) is part of `probabilities`, and a decision threshold decides `label`, as `Model.Predict` does. The metadata holds the class names (`labels`), feature names (`features`), the target and the kind of model.

**Not exportable:** models with categorical (tags included), date, duration, yes/no, ordinal or vector columns, because the string encoders (dictionaries, n-grams, hashing) and the parsing of text have no ONNX equivalent, and models with missing-value indicators (`model.Config.Impute` on data with gaps). Encode such columns yourself, or export the network on the encoded vector with `onnx.Network`. Fill values of imputation are not part of the graph: an ONNX model needs every input, unless its trees take the gaps themselves (`-gaps trees`, `model.Config.Gaps`): then NaN is a missing value, and the side every split learned for it is in `nodes_missing_value_tracks_true`. Formatted numbers (`12 %`, `€ 9,99`) are fine: the ONNX input is the plain number.

**Precision.** ONNX computes in float32, gopher-learn in float64. Tree thresholds are values of the training data and are rounded to the nearest float32, as the inputs are: an input equal to a threshold, or below it, takes the same branch as in Go, and so does every input more than half a float32 step above it. The tests compare all exported models with the Go models (largest relative difference about 2·10⁻⁷), and CI runs every export through the ONNX checker and ONNX Runtime ([check.py](../onnx/testdata/check.py)).

### In Python

```python
import json
import numpy as np
import onnxruntime as ort

session = ort.InferenceSession("model.onnx")
meta = session.get_modelmeta().custom_metadata_map
labels = json.loads(meta["labels"])

x = np.array([[84.0, 3.0]], dtype=np.float32)   # columns in the order of meta["features"]
probabilities, label = session.run(["probabilities", "label"], {"input": x})
print(labels[label[0]], probabilities[0])
```

The same file runs in ONNX Runtime for C#, Java, JavaScript (onnxruntime-web, in the browser), C/C++ and on Android and iOS.

## ONNX import

`onnx.ReadModel` and `onnx.LoadModel` read an ONNX model into a `model.Model` with numeric columns; `ReadNetwork`, `ReadGBDT`, `ReadRegression` and `ReadLogistic` return the learner alone. Then a model trained in Python predicts inside a Go service without ONNX Runtime, saves as JSON, serves with `gopher-learn serve` and, if it is a network, keeps learning with `serve -learn`:

```go
m, err := onnx.LoadModel("churn.onnx")
if errors.Is(err, onnx.ErrUnsupported) {
	log.Fatal(err) // names the node the reader cannot read
}
p, _ := m.Predict(model.Record{"age": "41", "calls": "3", "minutes": "212.5", "plan": "2"})
```

```
$ gopher-learn import churn.onnx -out churn.json
read churn.onnx: classification of churn into stay, churn (network 4-16-2 with input scaling)
columns: age, calls, minutes, plan
explain needs -background: the file holds no feature means or tree covers
saved churn.json
```

The reader understands one profile of tabular models: one input `[N, features]`, scaling of the inputs (`Sub`, `Mul`, `Div`, `Scaler`, `BatchNormalization`), one learner (dense layers of `Gemm` or `MatMul` with ReLU, tanh, sigmoid and softmax, `LayerNormalization` and `BatchNormalization`; `TreeEnsembleRegressor` and `TreeEnsembleClassifier` of boosting and random forest regressors; `LinearRegressor` and `LinearClassifier`), and the scaling of the result. The metadata entries `features`, `labels`, `target` and `learner` name what the graph cannot. Everything else fails with `onnx.ErrUnsupported` and the reason, for example a random forest classifier, whose averaged leaf probabilities gopher-learn trees cannot express. Every model that `onnx.Model` writes reads back as it was, its calibration and threshold included.

[Reading ONNX models](onnx-import.md) defines the profile node by node, shows how to export from PyTorch, scikit-learn, LightGBM and XGBoost so that gopher-learn reads the file, and explains the precision: tree thresholds are set so that a float64 input takes the branch that an ONNX runtime takes with the float32 input.
