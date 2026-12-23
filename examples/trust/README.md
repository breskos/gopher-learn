# Trust

Three questions to ask before acting on a prediction, each answered with one call:

- **How sure is it?** `model.Config.Intervals` trains two more quantile models; `Prediction.Interval` is the range that holds the target with 80 % probability. See [docs/model.md](../../docs/model.md#losses-and-intervals).
- **Why does it say that?** `Model.Explain` gives the contribution of every column, which adds up to the prediction. See [docs/explain.md](../../docs/explain.md#one-prediction-modelexplain).
- **Does the record fit at all?** An `anomaly.Detector` scores every record against the recent ones and follows the stream when it changes. See [docs/anomaly.md](../../docs/anomaly.md).

It uses two data sets of [gopher-learn-data](https://github.com/breskos/gopher-learn-data/tree/main/synthetic): a regression whose noise grows sixteen-fold with x1, and the readings of a pump with 1 % anomalies whose normal changes halfway.

```
go run .                                            # the data is generated in memory
go run . -data path/to/gopher-learn-data/synthetic  # or read from the files
```

Output:

```
regression/uneven-noise.csv: the 80 % interval holds 79.3 % of 3000 new records

x1 = 0.3, x2 = 1: predicted 1.66, 80 % between 1.32 and 1.99 (true spread ± 0.32)
  1.66 = base 3.52 -2.34 (x1) +0.48 (x2) -0.00 (x3)
x1 = 2.7, x2 = 1: predicted 4.44, 80 % between 2.60 and 6.04 (true spread ± 1.86)
  4.44 = base 3.52 +0.36 (x1) +0.58 (x2) -0.01 (x3)

online/anomaly-stream.csv: 40000 readings of a pump, the pump changes at reading 20000
  before the change: 245 of 19488 readings flagged (1.3 %), 110 of them anomalies (45 %, where one reading in a hundred is one); 110 of the 185 anomalies caught
  after it (from two windows on): 244 of 19488 readings flagged (1.3 %), 116 of them anomalies (48 %, where one reading in a hundred is one); 116 of the 210 anomalies caught
```

The interval holds about 80 % of new records and is five times wider where the noise is large: the trees learned the spread, not only the mean (the true half-widths are 0.32 and 1.86, the trees give 0.33 and 1.72). The explanation shows why the two predictions differ: x1 = 0.3 lies far below the average and pulls the prediction down by 2.34, x2 = 1 adds about half a unit in both, and x3, which the target does not depend on, gets nothing.

The detector flags about the share it is told to (1 %; 1.3 % here) before and after the pump changes. Almost half of what it flags is a real anomaly, where only one reading in a hundred is one, and it catches more than half of them, although half of the anomalies differ from the normal in one sensor only. After the change it does not need to be told anything: two windows of 256 readings later it scores against the new normal.
