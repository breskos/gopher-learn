# ONNX import

Reads an [ONNX](https://onnx.ai) model into gopher-learn and uses it like a model trained in Go: it predicts, is evaluated, explains its predictions and saves as JSON for `gopher-learn serve`. The reader and the graphs it understands are described in [docs/onnx-import.md](../../docs/onnx-import.md).

```
go run .                     # a model exported here stands in for a file of Python
go run . -model churn.onnx   # your own file, from PyTorch, scikit-learn, LightGBM or XGBoost
```

Without `-model`, the example trains gradient-boosted trees on the predictive maintenance data of [gopher-learn-data](https://github.com/breskos/gopher-learn-data/tree/main/synthetic) (generated in memory), writes them to ONNX as skl2onnx or onnxmltools would, reads the file back and compares the imported model with the original on 1,000 new records.

Output:

```
read maintenance.onnx: trees of "state", 9 columns, classes [bearing_fault imbalance misalignment normal]
1000 new records: the same class for 1000, largest difference of a probability 2e-08
accuracy of the imported model 0.9690
explain without a background: model: the trees have no cover; train the model again or call SetBackground to explain it
explained misalignment: score 1.400 = base -4.195 + contributions
  amp_2x_g       +4.745
  rpm            +0.546
  amp_1x_g       +0.246
saved as JSON: gopher-learn serve imported.json
```

The imported model chooses the same class for every record, and its probabilities differ from the original by the float32 rounding of the file. `Explain` needs the feature means and tree covers of the training data, which an ONNX file does not hold: `Model.SetBackground` computes them from records like the training data (`gopher-learn import -background data.csv` on the command line).

To try it with PyTorch or scikit-learn, export a model with the recipes of the [guide](../../docs/onnx-import.md#exporting-from-python) and pass the file with `-model`; the example then reports what it read, or which node it cannot read.
