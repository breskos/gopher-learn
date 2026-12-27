# When to use gopher-learn

gopher-learn is machine learning for tabular data and streams, written in Go with nothing but the standard library. It is made for one situation: a Go program that needs predictions from records like the rows of a table, and wants the model inside the program, with no second runtime next to it. This page helps you decide whether that is your situation, and what to use when it is not.

## A good fit

- **Your service is written in Go, and the model should run inside it.** A model is a value in your program: `Predict` is a function call that takes microseconds, is safe for concurrent use and needs no network hop, no sidecar and no Python process. See the [http-handler](../examples/http-handler) example.
- **Your data is records:** rows of numbers, categories, dates, durations, yes/no, formatted numbers, short text and tag lists, such as orders, payments, sensor readings, tickets or sessions. `model.Train` and `auto.Fit` read them as they come ([Models](model.md), [Automatic model choice](auto.md)).
- **One static binary.** No cgo, no BLAS, no shared libraries: `go build` cross-compiles for Linux, macOS, Windows, ARM, RISC-V and WebAssembly, and the model ships in the binary or as one JSON file ([Embedded systems](embedded.md), [WebAssembly](wasm.md)).
- **The model should keep learning.** Online learning with delayed feedback, drift detection, Hoeffding trees, adaptive random forests and a guardrail that rolls back a bad update ([Production online learning](service.md), [Online trees](online-trees.md)).
- **You need to trust the numbers.** Folds in time order, class weights, calibration, decision thresholds, intervals, anomalies and the contribution of every column to a prediction ([Honest evaluation](auto.md#time-order), [Explainability](explain.md)).
- **Small and medium models:** from a few kilobytes on a microcontroller to trees and networks of some megabytes, trained in seconds to minutes on the cores of an ordinary CPU ([Performance](performance.md)).

## Better served elsewhere

- **Images, audio, long text, language models.** gopher-learn has feed-forward networks only: no convolutions, no attention, no recurrent layers, no GPU. Use PyTorch or JAX, or GoMLX if it must be Go.
- **Exploration and research.** Notebooks, plots and the many models of scikit-learn, statsmodels and their neighbours make the Python ecosystem the better place to explore a problem. When the model is found, gopher-learn can often read it ([Reading ONNX models](onnx-import.md)).
- **Data that does not fit in memory.** `model.Train` takes the records as a slice. A stream can be learned online one record at a time, but the batch learners need all of their training data at once.
- **Any ONNX graph.** The ONNX reader understands one profile of tabular models (scaling, a network, trees or a linear model) and refuses everything else with a message that says why. To run arbitrary graphs from Go, use ONNX Runtime through one of its Go bindings, which need cgo and the native library.
- **The largest tabular data sets.** On millions of rows with hundreds of columns, the mature C++ libraries LightGBM and XGBoost, with GPU support, train faster. gopher-learn trains on all cores, but on the CPU only.

## Use both

The two worlds meet in ONNX:

| Train in | Run in | How |
| --- | --- | --- |
| gopher-learn | Python, C++, Java, C#, JavaScript, ONNX Runtime anywhere | `onnx.SaveModel`, `gopher-learn export` ([Interop](interop.md)) |
| PyTorch, scikit-learn, LightGBM, XGBoost | Go, without ONNX Runtime | `onnx.LoadModel`, `gopher-learn import` ([Reading ONNX models](onnx-import.md)) |

A model read from ONNX is a gopher-learn model like any other: it is explained with `Explain` after `SetBackground`, served with `gopher-learn serve`, and an imported network keeps learning with `serve -learn`.

## What gopher-learn does not do (yet)

- **Learners:** no support vector machines and no nearest neighbours; no ranking objectives.
- **Networks:** feed-forward layers with sigmoid, tanh, ReLU, linear and softmax activations only.
- **Time series:** features from the past (lags, windows, differences) for any learner, but no dedicated forecasting models such as ARIMA or exponential smoothing. Series models do not learn online yet.
- **Hardware:** the CPU only, in 64-bit floats for training and 32-bit floats for small devices.

The [roadmap](../ROADMAP.md) says what comes next.
