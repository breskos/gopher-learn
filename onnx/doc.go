/*
Package onnx exports gopher-learn models to ONNX, so they can be served by
ONNX Runtime, loaded in Python, C#, Java or JavaScript, or converted for
mobile and edge runtimes.

	if err := onnx.SaveModel("model.onnx", m); err != nil { // a model.Model
		return err
	}

In Python:

	session = onnxruntime.InferenceSession("model.onnx")
	probabilities, label = session.run(["probabilities", "label"], {"input": x})

# What can be exported

	Function          Model                                         Operators
	Model             model.Model with numeric columns, any learner  Sub, Mul, Gemm, activations / TreeEnsembleRegressor
	Network           nn.Network                                    Gemm, Sigmoid, Tanh, Relu, Softmax, LayerNormalization
	GBDT              gbdt.Model                                    TreeEnsembleRegressor, Sigmoid or Softmax
	Regression        linear.Regression                             Gemm
	Logistic          linear.Logistic                               Gemm, Softmax

The Save functions write files. [Model] includes the input and target scaling
of a model.Model. Models with text, date, duration, yes/no, level or list
columns cannot be exported, because the encoders and the parsing of text have
no ONNX equivalent; neither can models with missing-value indicators.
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
*/
package onnx
