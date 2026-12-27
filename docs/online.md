# Online learning

The `online` package trains a network on the fly. Samples arrive one by one and the network adapts, which suits streams, services that keep learning and autonomous agents. The [`drift`](../drift) package detects when the data changes.

For a live service where labels arrive later than the predictions, can be corrected or corrupt, and the live model must be protected, use the [`service`](../service) package ([guide](service.md)). Decision trees that learn from a stream, and how they compare with the online network on the drifting data sets, are in [online trees](online-trees.md).

## Learn from a stream

```go
// The set defines the task and the classes; it may start empty.
set := learn.NewSet(nn.Classification)
_ = set.AddClass("ok")
_ = set.AddClass("failing")

cfg := online.DefaultConfig()
cfg.HiddenActivation, cfg.OutputActivation = nn.Tanh, nn.Softmax
cfg.OnDrift = func(e online.DriftEvent) {
	log.Printf("drift after %d samples, forgot %d old ones", e.Sample, e.Forgotten)
}
o, err := online.New(set, 4, []int{12}, cfg)
if err != nil {
	return err
}

for sample := range samples { // e.g. from a message queue
	r, err := o.Learn(sample)
	if err != nil {
		return err
	}
	_ = r.Label // the prediction made before training on the sample
	if o.Learned%250 == 0 {
		if _, err := o.Iterate(ctx); err != nil && !errors.Is(err, online.ErrNotEnoughData) {
			return err
		}
	}
}
log.Printf("accuracy on the last %d samples: %.3f", o.Prequential.Len(), o.Prequential.Accuracy())
```

`Learn` follows the **test-then-train** protocol for every sample:

1. **Predict** the sample with the current network. The result contains the output, the predicted label and the error (0 or 1 for classification, the absolute error for regression).
2. **Evaluate:** the result goes into `o.Prequential`. Because each sample is evaluated before the network has seen it, this measures how well the model does on new data, not how well it remembers. `Prequential.Accuracy`, `MAE` and `RMSE` cover the last `Config.PrequentialWindow` samples, `Prequential.Cumulative` everything since the start.
3. **Detect drift:** the error goes into the drift detector. A significantly *rising* error is a drift; a falling error only means the model got better.
4. **Remember** the sample, within the bounds of the memory.
5. **Train** on the sample with `Config.HotShots` quick steps.

`Iterate` retrains on the remembered samples with `nn.Fit` and returns the macro F1 score (classification) or correct ratio (regression) on a held-out split. The epoch with the lowest loss on that split is kept, so an unlucky learning rate cannot make the network worse. Call it regularly; the hot shots alone adapt quickly but not thoroughly.

`Config.Optimizer` can switch `Iterate` to another optimizer, e.g. `nn.DefaultAdam` with learning rates around 0.005 to 0.02. On the synthetic streams plain SGD did as well or better: each iteration trains only a few epochs on a small memory, where Adam's adaptive steps do not pay off. Every iteration starts with a new optimizer, so there is no optimizer state to save between iterations or restarts; `persist.SaveOnline` saves the network and the memory.

Prefer `nn.Tanh` with `nn.Softmax` outputs for online classification: sigmoid outputs trained on squared error saturate and can get stuck after a change of concept.

## Simulate a stream

`gopher-learn stream` replays a CSV file in order and shows how three strategies keep up when the data changes: a static model trained on the first rows, trees retrained on the latest rows every 1,000 rows, and the adaptive forest that learns every row (see [Online trees](online-trees.md)). Every model predicts a row before it learns it. A `concept` column, as in the streams of gopher-learn-data, marks the true drifts; `-report` draws the curves.

```bash
gopher-learn stream online/abrupt-drift.csv -target label -ignore t -report stream.html
```

On gopher-learn-data, accuracy (MAE for regression) over the rows after the first 1,000:

| Stream | static | retrain | forest | Forest notices the drift |
| --- | ---: | ---: | ---: | --- |
| `online/abrupt-drift.csv` | 0.7104 | 0.9106 | 0.9126 | 231 rows after the change |
| `online/recurring-concepts.csv` | 0.7111 | 0.8849 | 0.8810 | after 190 to 246 rows, each of 7 changes |
| `online/gradual-drift.csv` | 0.7128 | 0.8942 | 0.8773 | 7,051 rows into the transition of rows 40,108 to 59,914 |
| `online/sensor-health.csv` | 0.3700 | 0.7786 | 0.8402 | |
| `online/incremental-drift.csv` (MAE) | 0.2133 | 0.0301 | 0.0223 | |
| `online/air-quality-aging.csv` (MAE) | 0.0277 | 0.0088 | 0.0167 | |

After the abrupt change the static model is at chance (0.50), the retrained trees are back at the next retraining, and the forest replaces trees after a few hundred rows. During a gradual drift both concepts alternate for a while; changes less than a window (`-window`) apart count as one transition, marked at its start. A slowly aging sensor favors retraining on the latest rows. A run over 100,000 rows takes 2.3 seconds of CPU time on an Apple M6. `Prediction.Replaced` tells a program on which records `Model.Learn` replaced trees.

## Memory

| `Config.Memory` | Keeps | Suited for |
| --- | --- | --- |
| `online.Window` (default) | the `MemorySize` most recent samples | data that changes over time |
| `online.Reservoir` | a uniform random sample of `MemorySize` samples from the whole stream | stable data where old samples stay valuable, and rare events such as faults that a window would forget |
| `online.Unbounded` | every sample | small streams, the behavior before v0.6 |

## Concept drift

| `Config.Drift` | Detector | Behavior |
| --- | --- | --- |
| `online.ADWIN` (default) | `drift.ADWIN` | adaptive window; detects abrupt and gradual changes and estimates how many recent samples belong to the new concept |
| `online.PageHinkley` | `drift.PageHinkley` | cumulative test for rising errors; cheap and fast on abrupt changes |
| `online.NoDrift` | none | |

`Config.DriftDelta` tunes the detector (ADWIN's confidence, default 0.002, or Page-Hinkley's threshold, default 50).

On a drift the learner **forgets the samples from before the change**: with ADWIN it keeps as many recent samples as ADWIN's window holds after the change, with Page-Hinkley `MinimumDataPoints`; a reservoir has no time order and is cleared. One change can make ADWIN cut its window several times while the new concept settles; the memory follows every cut, but `OnDrift` is called and `Result.Drift` is set only once per `Config.DriftCooldown` samples (default 200).

On the synthetic streams in `online/` ([gopher-learn-data](https://github.com/breskos/gopher-learn-data/tree/main/synthetic)), drift detection finds the change within about 40 samples and the prequential accuracy after an abrupt drift reaches 0.92 instead of 0.72 without it.

The detectors work on any stream of numbers and can be used on their own:

```go
d := drift.NewADWIN(0.002)
for _, latency := range latencies { // values in [0, 1] give the best guarantees
	if d.Add(latency) && d.Change > 0 {
		log.Printf("latency rose to %.3f", d.Mean())
	}
}
```

A drift detector watches the error of the model and needs labels. To find single records that do not fit, before any label arrives, use an anomaly detector on the inputs: [anomaly detection](anomaly.md) learns the stream the same way, one record at a time with bounded memory, and follows a drift by forgetting the old normal.

## Inject

`Inject` remembers a sample and trains on it without evaluating it first, e.g. to load known data. It rejects samples whose feature vector already exists unless `force` is set. If the set already contains data, `Init` trains until `Config.TargetScore` is reached.

## Persistence

The complete learner, including its memory, the prequential evaluation and the state of the drift detector, is saved and loaded with `persist.SaveOnline` and `persist.LoadOnline`. Learners saved before v0.6 load with unbounded memory and no drift detection.

## Regression

`online.DefaultConfig()` is tuned for classification. For regression:

```go
cfg := online.DefaultConfig()
cfg.HiddenActivation, cfg.OutputActivation = nn.Tanh, nn.Linear
cfg.HotShotRate = 0.05                                // the default 0.5 is too high for unbounded outputs
cfg.MinLearningRate, cfg.MaxLearningRate = 0.01, 0.05 // likewise for Iterate
cfg.RegressionThreshold = 0.1                         // error that counts as correct in Iterate's score
```

Scale features and targets to a range around [-1, 1] before learning (for example with a `learn.Scaler` fitted on the first rows of the stream). The drift detector receives the absolute error of each prediction; on scaled targets it stays small, which suits ADWIN best.

On the synthetic regression streams, the window memory lowers the prequential MAE by 11 % on slowly drifting coefficients, and ADWIN detects the replacement of an aging air quality sensor about 500 samples later and lowers the MAE afterwards by 20 %.

## Config

`Seed` makes runs reproducible.
