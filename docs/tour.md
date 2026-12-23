# A tour of gopher-learn

Ten steps from nothing to a model in production: find data, let gopher-learn choose a model, look inside a training run, explain a prediction, serve it, keep up with a changing stream and forecast from the past. Every step is one command. You need Go and nothing else: the data comes from gopher-learn itself. Every output below is what these commands print.

```bash
go install github.com/breskos/gopher-learn/cmd/gopher-learn@latest
mkdir tour && cd tour
```

## 1. Find data

gopher-learn carries a catalog of synthetic data sets. Each one tests something: clusters, spirals, drift, sensors, raw business records.

```bash
gopher-learn datasets auto
```

```text
auto/       task            rows   target    reference
  linear    regression      3000   y         rmse 0.3072 (linear)                 y = 3a - 2b + 0.5c + 4 plus a little noise: linear regression …
  loans     classification  3000   decision  accuracy 0.9657 (trees-s)            Loan decisions (approve, reject) from axis-aligned rules on …
  orders    classification  5000   late      accuracy 0.9659 (trees-s)            Orders of an online shop whose columns hide numbers, dates and …
  ...
```

The reference is the model `auto` chooses with the defaults and its score, so you know what a good result looks like.

## 2. Let gopher-learn choose a model

```bash
gopher-learn try orders -save orders.csv -out orders.json
```

`try` generates the data set, saves it, and runs `auto` on it. The orders hide their numbers in text: `14.01.2026 15:36`, `38 min`, `€ 54,49`, `25 %`, `nein`, `4,9 kg`. `auto` reads the formats, leaves out the IDs, puts the folds in time order by the order date, and compares linear models, trees, networks and ensembles:

```text
data:   5000 rows, 3 numeric, 1 date, 1 duration and 1 boolean columns, 281 missing values, classification with 2 classes (balanced)
search: metric accuracy, goal balanced, 5 folds in time order by ordered, rows per round 555 → 1666 → 5000, 1.266s
Chose trees-s (up to 50 trees of depth 3, accuracy 0.9659): the best score, and no simpler model is within one standard deviation of it.
...
reference with the defaults (5000 rows, seed 1, goal balanced): accuracy 0.9659 (trees-s)
```

More in [Automatic model choice](auto.md).

## 3. Look inside a training run

Train a network yourself and ask for the report:

```bash
gopher-learn train orders.csv -target late -ignore order,nr -learner network -impute -out net.json -report orders.html
```

```text
network:
layer  inputs  outputs  activation  parameters
1      19      32       tanh        640
2      32      2        softmax     66
706 parameters: 5.5 KB as float64, 2.8 KB as float32
labels: late, on time
26 epochs, the best was epoch 16: validation loss stopped improving
doctor: 1 feature never changes: shop; a feature that never changes carries no information; leave it out
doctor: the validation loss rose from 0.1684 (epoch 16) to 0.2313 while the training loss kept falling; …

quality on the 1000 test rows:
  accuracy 0.9340
```

The training doctor saw that `shop` is constant and that the network starts to overfit after epoch 16. Early stopping kept the weights of epoch 16. The trees of step 2 do better, 0.9659. `orders.html` shows the loss curves, the confusion matrix and the doctor in one page. See [Training doctor and report](doctor.md).

## 4. Evaluate and predict

```bash
gopher-learn evaluate orders.json orders.csv
gopher-learn predict orders.json orders.csv -out predictions.csv
```

```text
discount,express,ordered,packing,price,weight,prediction,p_late,p_on time
25 %,nein,14.01.2026 15:36,38 min,"€ 54,49","4,9 kg",on time,0.0305421,0.969458
```

## 5. Explain a prediction

```bash
echo '{"ordered": "14.03.2026 23:10", "packing": "35 min", "price": "€ 12,50", "discount": "5 %", "express": "nein", "weight": "16,2 kg"}' > order.json
gopher-learn explain orders.json order.json
```

```text
late: log-odds 3.61334 = base 0.387965 + contributions (exact)

  column    contribution
  ordered   +1.861        ++++++++++++
  express   +0.6966       ++++
  weight    +0.5926       ++++
```

The order at 23:10 makes it late more than anything else; the contributions are exact Shapley values of the trees. See [Explainability](explain.md).

## 6. Serve it

```bash
gopher-learn serve orders.json -addr 127.0.0.1:8080
```

```bash
curl -X POST 127.0.0.1:8080/predict -d @order.json
```

```text
{"label":"late","scores":{"late":0.9840727099774282,"on time":0.01592729002257181}}
```

`/explain` returns the contributions as JSON. See [the command line](../cmd/gopher-learn/doc.go).

## 7. Keep up with a changing stream

The concept of `abrupt-drift` changes in the middle: what was class A becomes B.

```bash
gopher-learn try abrupt-drift -rows 20000 -save drift.csv -out drift.json -budget 10s
gopher-learn stream drift.csv -target label -ignore t
```

```text
the concept changes at row 10001

accuracy per 1000 rows:
  up to row  static  retrain  forest
      10000   0.923    0.914   0.885
      11000   0.513    0.505   0.743  ← the concept changes at row 10001
      12000   0.513    0.918   0.892
      ...
accuracy over the 19000 rows after the warm-up: static 0.7029 retrain 0.8926 forest 0.8812 (295ms)
forest: trees replaced at 12 rows
  the change at row 10001: first replaced at row 10233, 232 rows later
```

A model that never learns again drops to chance. Retrained trees recover at the next retraining. The adaptive forest learns every row and notices the change 232 rows later. See [Online learning](online.md#simulate-a-stream).

## 8. Forecast from the past

A smart meter: the load of the last hour, day and week says a lot about the next hour.

```bash
gopher-learn try smart-meter -rows 17520 -save meter.csv -out meter-auto.json
gopher-learn train meter.csv -target load_kw -task regression -learner trees \
    -ignore timestamp,anomaly,load_lag_24h_kw,load_lag_168h_kw \
    -time timestamp -lags load_kw=1,24,168 -windows load_kw=mean:24 -out meter.json
```

```text
series features: load_kw_lag1, load_kw_lag24, load_kw_lag168, load_kw_mean24

quality on the 3504 test rows:
  R² 0.7487
```

The test rows are the latest quarter. Every lag only uses earlier rows, so the test never sees its own future. To predict the next day, give the known rows as history:

```bash
head -1 meter.csv > next.csv && tail -24 meter.csv >> next.csv
head -n 17497 meter.csv > known.csv
gopher-learn predict meter.json next.csv -history known.csv
```

See [Time series](time-series.md).

## 9. Take it elsewhere

```bash
gopher-learn export meter.json -out meter.onnx
GOOS=wasip1 GOARCH=wasm go build -o gopher-learn.wasm github.com/breskos/gopher-learn/cmd/gopher-learn
```

The ONNX file runs in ONNX Runtime, in Python, Java or C#. The WebAssembly build of the command line predicts byte for byte as the native one. See [Interoperability](interop.md) and [WebAssembly](wasm.md).

## 10. In Go

Everything above is a library first. Steps 2 and 5 in Go:

```go
records, err := model.LoadRecords("orders.csv")
if err != nil {
	log.Fatal(err)
}
m, rep, err := auto.Fit(context.Background(), records, auto.Config{Target: "late", Ignore: []string{"order", "nr"}})
if err != nil {
	log.Fatal(err)
}
if best, ok := rep.Chosen(); ok {
	fmt.Printf("%s: %s %.4f\n", best.Name, rep.Metric, best.Mean) // trees-s: accuracy 0.9659
}
p, err := m.Predict(model.Record{"ordered": "14.03.2026 23:10", "packing": "35 min",
	"price": "€ 12,50", "discount": "5 %", "express": "nein", "weight": "16,2 kg"})
if err != nil {
	log.Fatal(err)
}
fmt.Println(p.Label, p.Scores[p.Label]) // late 0.984
err = persist.SaveModel("orders.json", m)
```

From here: [Model](model.md) for training by hand, [Production online learning](service.md) for a service that keeps learning, [Embedded systems](embedded.md) for small devices.
