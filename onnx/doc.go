/*
Package onnx exports gopher-learn models to ONNX, so they can be served by
ONNX Runtime, loaded in Python, C#, Java or JavaScript, or converted for
mobile and edge runtimes, and reads ONNX models of PyTorch, scikit-learn,
LightGBM and XGBoost into gopher-learn models (see [Reading ONNX models]).

	if err := onnx.SaveModel("model.onnx", m); err != nil { // a model.Model
		return err
	}

In Python:

	session = onnxruntime.InferenceSession("model.onnx")
	probabilities, label = session.run(["probabilities", "label"], {"input": x})

# What can be exported

	Function          Model                                         Operators
	Model             model.Model with numeric columns, any learner  Sub, Mul, Gemm, activations / TreeEnsembleRegressor
	Network           nn.Network                                    Gemm, Sigmoid, Tanh, Relu, Softmax, LayerNormalization, BatchNormalization
	GBDT              gbdt.Model                                    TreeEnsembleRegressor, Sigmoid or Softmax
	Regression        linear.Regression                             Gemm
	Logistic          linear.Logistic                               Gemm, Softmax

The Save functions write files. [Model] includes the input and target scaling
of a model.Model. Models with text, date, duration, yes/no, level or list
columns cannot be exported, because the encoders and the parsing of text have
no ONNX equivalent; neither can models with missing-value indicators.
Trees that take missing values themselves (model.Config.Gaps) can: NaN is a
missing value in the graph, and nodes_missing_value_tracks_true holds the
side of every split.
Formatted numbers ("€ 9,99", "12 %") are fine: the ONNX input is the plain
number. To export such models anyway, encode the columns yourself and export
the network on the encoded vector with [Network].

# Inputs and outputs

The exporters write ONNX IR version 8 with opset 17 (and opset 3 of the
ai.onnx.ml domain for trees) and have no dependencies: the protocol buffers
are encoded by hand.

All models take one float tensor "input" of shape [N, features], the numeric
columns in the order of model.Model.Columns (alphabetical), and compute in
float32, so results agree with gopher-learn (float64) up to float32 rounding.
The outputs:

  - regression: "value", shape [N, 1]
  - classification: "probabilities", shape [N, classes], and "label",
    shape [N], the index of the most probable class (int64)
  - networks: "output", shape [N, outputs], plus "label" if the
    network has labels

The class names, feature names and the kind of model are stored in the
model's metadata ("labels", "features", "gopher-learn").

# Precision

Tree thresholds are values of the training data, rounded to the nearest
float32 as the inputs are: an input equal to a threshold, or below it, takes
the branch it takes in Go, and so does every input more than half a float32
step above it. The tests compare every exported model
with the Go model, and CI runs every export through the ONNX checker and
ONNX Runtime. On the command line: "gopher-learn export model.json -out
model.onnx".

# Reading ONNX models

[ReadModel] turns an ONNX model into a model.Model with numeric columns,
which predicts, saves as JSON, serves and keeps learning like a model that
gopher-learn trained:

	m, err := onnx.LoadModel("churn.onnx")
	if errors.Is(err, onnx.ErrUnsupported) {
		return err // names the node the reader cannot read
	}
	p, _ := m.Predict(model.Record{"age": "41", "calls": "3", "minutes": "212.5", "plan": "2"})

[ReadNetwork], [ReadGBDT], [ReadRegression] and [ReadLogistic] return the
learner alone, with the scaling folded in. On the command line:
"gopher-learn import model.onnx -out model.json".

The reader does not run arbitrary graphs: it reads one profile of tabular
models, and refuses everything else with [ErrUnsupported] and the reason.
The full definition, with recipes for PyTorch, scikit-learn, LightGBM and
XGBoost, is in docs/onnx-import.md of the repository. In short:

  - One input, a float or double tensor [N, features]; operators of the
    domains ai.onnx and ai.onnx.ml; all tensors inside the file.
  - The output read is the only float output, or the one named
    probabilities, value or output; a ZipMap counts. Label outputs are
    left out.
  - Every node on the path from the input to that output has one input that
    depends on the model input; the others are constants (initializers,
    Constant nodes, and Transpose, Reshape or Cast of constants).
  - The path is: optional scaling (Sub, Add, Mul, Div with constants,
    Scaler, BatchNormalization), one learner, and optionally the scaling of
    a regression result (Mul, Add, …) or Concat(Sub(1, p), p) after one
    sigmoid output.
  - Learners: dense layers (Gemm or MatMul with Add, then optional
    BatchNormalization and LayerNormalization with epsilon 1e-5, then
    Relu, Tanh, Sigmoid or a final Softmax; a BatchNormalization after an
    activation normalizes the inputs of the next layer and is folded into
    it); TreeEnsembleRegressor (SUM or
    AVERAGE, then optional Sigmoid or Softmax) and TreeEnsembleClassifier
    (LOGISTIC for two classes, SOFTMAX) with the comparisons BRANCH_LEQ,
    BRANCH_LT, BRANCH_GTE and BRANCH_GT; LinearRegressor and
    LinearClassifier (SOFTMAX, or LOGISTIC for two classes); TreeEnsemble of
    ai.onnx.ml opset 5 with the same comparisons.
  - Metadata names what the graph cannot: "features" and "labels" (JSON
    arrays), "target", and "learner" (network, trees or linear).

Weights are kept as the file stores them, in float64. A tree threshold t
becomes the largest float64 that rounds to t as a float32, so that x ≤ t
holds in gopher-learn exactly when it holds for the float32 input of an
ONNX runtime. Every model that [Model] writes reads back as it was, its
calibration and threshold included. Imported models have no feature means
or tree covers, so Model.Explain fails with model.ErrNoMeans or
gbdt.ErrNoCover until Model.SetBackground computes them from records like
the training data (gopher-learn import -background); Model.Importance
works.

[Reading ONNX models]: https://github.com/breskos/gopher-learn/blob/master/docs/onnx-import.md
*/
package onnx
