# gopher-learn command

Train, evaluate, export and serve models from CSV files without writing Go.

```
go install github.com/breskos/gopher-learn/cmd/gopher-learn@latest

gopher-learn train data.csv -target price                 # network, writes model.json
gopher-learn train data.csv -target label -learner trees  # gradient-boosted trees
gopher-learn train data.csv -target label -learner linear # linear or logistic regression
gopher-learn auto data.csv -target price -goal size       # compare all kinds and sizes, keep the best fit
gopher-learn evaluate model.json test.csv
gopher-learn predict model.json new.csv > predictions.csv
gopher-learn export model.json -out model.onnx
gopher-learn serve model.json -addr :8080 [-learn -save live.json]
```

See [docs/interop.md](../../docs/interop.md) for every flag, the HTTP API and examples with the synthetic data of [gopher-learn-data](https://github.com/breskos/gopher-learn-data/tree/main/synthetic).
