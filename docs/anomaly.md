# Anomaly detection in a stream

The [`anomaly`](../anomaly) package finds unusual records in a stream without labels: a pump that runs hot, a payment that fits no customer, a sensor that reports nonsense. It learns one record at a time with Half-Space Trees (Tan, Ting and Liu, IJCAI 2011), with memory that does not grow, and it follows the stream when what is normal changes. Pure Go, no allocation per record.

```go
d, err := anomaly.New(6, anomaly.Config{}) // records of six numbers
for x := range readings {
	if s, err := d.Score(x); err == nil && s > d.Threshold() {
		log.Printf("anomaly: %v (score %.3f)", x, s)
	}
	_ = d.Learn(x)
}
```

Score first, then learn: a record is judged by the stream before it, never by itself.

## How it works

A half-space tree takes a box around the data and cuts it in half, in a random dimension at a random point of its range, again and again, `Depth` times (8). The detector counts how many records of a window land in every node. A record that ends in nodes few records reached lies in a sparse region: it is unusual. `Trees` trees (25), each with its own box and cuts, average out the luck of any one of them. Every dimension is cut in its own range, so the scale of the numbers does not matter.

The records arrive in windows of `Window` records (256). While one window fills, the detector scores against the last full window; then the new window takes its place. So it forgets: after a drift, two windows later it scores against the new normal only, and records of the old normal become anomalies. If more than half of a window lies far outside the box the trees were built for (by more than half its width), it builds new trees around the later half of that window. Until the first window is full, `Score` returns `ErrNotReady`.

## Scores and threshold

`Score` is the share of the records of the last full window that look at least as normal as the record, between 0 and 1. A record like the others scores around 0.5; one that looks no more normal than any record of the window, for example one far outside all of them, scores 1. Scores of different detectors and data are comparable for that reason.

`Threshold()` is `1 − Share`: about `Share` of the records (`Config.Share`, 1 %) score above it. Set `Share` to the share of alarms you can afford to look at, not to the share of anomalies you expect; with more alarms you find more of them.

## Configuration

| Field | Default | Meaning |
| --- | --- | --- |
| `Trees` | 25 | trees; more give smoother scores, cost linear |
| `Depth` | 8 | cuts per tree (at most 16); deeper trees see smaller regions |
| `Window` | 256 | records per window (10 to 2^20): how fast the detector forgets |
| `Share` | 0.01 | share of the records above `Threshold` |
| `Seed` | 1 | the trees; the same seed and stream give the same scores |

`anomaly.Fit(set, cfg)` learns the samples of a `learn.Set` first, for example the history before a stream.

## Quality

Measured on the tests and on the files of [gopher-learn-data](https://github.com/breskos/gopher-learn-data/tree/main/synthetic), the AUC says how well the score ranks the anomalies above the normal records (1 is perfect, 0.5 chance); no label is used for learning:

| Data | AUC | Notes |
| --- | ---: | --- |
| test stream, six numbers, 1 % anomalies, half of them off in one value only | 0.967 before a drift, 0.971 to 0.981 after it | the normal moves by 3 or by 40 standard deviations |
| `online/anomaly-stream.csv`, a pump with two operating modes | 0.962 before, 0.916 after the pump changes | half the anomalies are one sensor off by 5 σ |
| `anomaly/transactions.csv`, card payments with 2 % anomalies | 0.993 | read as a stream of 20,000 records |

At `Share` 0.01 the test stream flags 1.15 % of its records and 47 % of its anomalies; at 0.05, 5.0 % and 83 %. On the pump stream about half of what is flagged is a real anomaly, where one reading in a hundred is one ([examples/trust](../examples/trust)).

## Size and speed

A detector with the defaults holds two windows of records and 25 trees of 511 nodes: about 130 KB plus 4 KB per number of a record. On an Apple M-series machine, `Score` takes 0.28 µs and `Learn` 0.77 µs (the swap of the windows included), neither allocates, and a million records leave the heap where it was. It is safe for concurrent use: scores run in parallel, learning takes a lock.

## Saving

A `Detector` is saved as JSON with `encoding/json` or with `persist.SaveAnomaly` and `persist.LoadAnomaly` (kind `anomaly`). The file holds the configuration, the range the trees were built for and both windows; the trees are drawn again from the seed, so a detector read back scores and learns exactly like the one saved. Files are validated when they are read.

## In a service and on the command line

- `service.Config.Anomaly` scores every input of `Predict` before it learns it: `Prediction.Anomaly` and `Prediction.Anomalous`, and `Stats.Anomalies` counts the flagged ones. See [service](service.md#anomalies).
- `gopher-learn serve model.json -anomaly 0.01` adds `"anomaly"` and `"anomalous"` to every answer of `/predict`, from the encoded features of the model, as soon as one window is full. See [cmd/gopher-learn](../cmd/gopher-learn).
- With a `model.Model`, `m.Encode(record)` turns a raw record into the numbers the detector takes.

## Anomalies and drift

Drift detection ([online](online.md), `service.Config.Drift`) and anomaly detection answer different questions. A drift detector watches the error of a model on labeled feedback and says when the world has changed for good; an anomaly detector watches the inputs alone, before any label exists, and says which single records do not fit. After a drift, the anomaly detector flags the new kind of records for up to two windows and then accepts them as normal.

## Limits

- **Numbers only.** Categories and text must be encoded first, for example with `model.Model.Encode`; one-hot features of many categories make the boxes thin.
- **Unusual is not wrong.** A score says a record is rare among the recent ones, not that it is an error or a fraud; rare but valid records score high, and anomalies that look like normal records do not.
- **Forgetting is a choice.** A slow drift becomes the new normal; anomalies that come in bursts of more than a few percent of a window lower each other's scores. Make the window longer to remember more, shorter to follow faster.
- **Independent dimensions.** The cuts are along the axes: an anomaly that is only unusual in the combination of two values that are each normal is found less reliably than one that is far off in one value.
