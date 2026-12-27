# gopher-learn command

[![Go Reference](https://pkg.go.dev/badge/github.com/breskos/gopher-learn/cmd/gopher-learn.svg)](https://pkg.go.dev/github.com/breskos/gopher-learn/cmd/gopher-learn)

Machine learning on CSV files from the command line: train a network, gradient-boosted trees or a linear model, let them compete for the best fit, then predict, export to ONNX or serve over HTTP. Models of PyTorch or scikit-learn come in through ONNX too. One static binary, no dependencies, no Go code to write.

```
go install github.com/breskos/gopher-learn/cmd/gopher-learn@latest
```

| Command | What it does |
| --- | --- |
| `gopher-learn auto data.csv -target late` | reads dates, prices, units, flags, levels, tags and embeddings in text, chooses the encoding of every column and the best model for a goal (`-goal balanced\|accuracy\|speed\|size`), explains the choice |
| `gopher-learn train data.csv -target price -learner trees` | trains one model (`network`, `trees` or `linear`) and reports its quality on held-out rows |
| `gopher-learn evaluate model.json test.csv` | accuracy, F1, AUC, log loss and the confusion matrix, or R², RMSE and MAE |
| `gopher-learn predict model.json new.csv` | predictions and class probabilities as CSV, with `low` and `high` for a model with an interval |
| `gopher-learn explain model.json record.json` | how much every column moved the prediction of a record (Shapley values, exact for trees and linear models) |
| `gopher-learn export model.json -out model.onnx` | ONNX for ONNX Runtime in Python, C#, Java, JavaScript or C++ |
| `gopher-learn import model.onnx -out model.json` | reads an ONNX model of PyTorch, scikit-learn, LightGBM or XGBoost, so that `predict`, `evaluate` and `serve` work with it, and `explain` with `-background data.csv` ([profile](../../docs/onnx-import.md)) |
| `gopher-learn serve model.json -addr :8080` | `POST /predict` and `POST /explain` for single records and batches; with `-learn` it keeps learning from feedback, with `-anomaly 0.01` it flags records that do not fit |

## Try it

The data sets of [gopher-learn-data](https://github.com/breskos/gopher-learn-data) are made for trying the commands:

```
git clone https://github.com/breskos/gopher-learn-data
cd gopher-learn-data/synthetic
gopher-learn auto auto/orders.csv -target late -out orders.json
```

```
data:   5000 rows, 3 numeric, 1 date, 1 duration and 1 boolean columns, 281 missing values, classification with 2 classes (balanced)
        read as: discount (numeric, decimal comma, unit %), express (boolean), ordered (date, D.M.YYYY hh:mm), packing (duration), price (numeric, decimal comma, unit €), weight (numeric, decimal comma, unit kg)
        left out: nr (a running number, like an ID), order (every value is different, like an ID), shop (a single value)
…
Chose trees-s (up to 50 trees of depth 3, accuracy 0.9668): the best score, and no simpler model is within one standard deviation of it.
```

```
gopher-learn serve orders.json &
curl -X POST localhost:8080/predict -d '{"ordered": "14.03.2026 23:10", "packing": "35 min",
    "price": "€ 12,50", "discount": "5 %", "express": "nein", "weight": "16,2 kg"}'
{"label":"late","scores":{"late":0.9582044589708001,"on time":0.041795541029199954}}
```

Why late? `explain` splits the prediction into the part of every column:

```
gopher-learn explain orders.json order.json
late: log-odds 3.61334 = base 0.387965 + contributions (exact)

  column    contribution
  ordered   +1.861        ++++++++++++
  express   +0.6966       ++++
  weight    +0.5926       ++++
  packing   +0.04899
  discount  +0.02062
  price     +0.006006
```

The order at 23:10 matters most. The same answer as JSON comes from `explain -json` and from `POST /explain` of the server.

## Reference

Every command and flag, the input formats, the HTTP API and the exit status are in the [command documentation](https://pkg.go.dev/github.com/breskos/gopher-learn/cmd/gopher-learn) (`go doc github.com/breskos/gopher-learn/cmd/gopher-learn`). The guides go deeper: [interop](../../docs/interop.md) (ONNX in Python, serving), [automatic model choice](../../docs/auto.md) and [models on raw records](../../docs/model.md).
