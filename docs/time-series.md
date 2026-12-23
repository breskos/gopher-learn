# Time series

Demand per hour, the load of a meter, the wear of a machine: the best hint for the next value is often the value of an hour, a day or a week before. `model.Series` turns these earlier values into features of every record. Its tools:

- **lags:** the value 1, 24 or 168 records back
- **windows:** the mean, minimum, maximum or standard deviation of the last values or of a period
- **differences:** how much a value changed

The features are computed per series (a store, a sensor) and only from records that come before the record in time, so the target itself can be a source. Training, cross-validation in `auto`, prediction with a `History` in a service and forecasts of several steps all use the same features.

For the evaluation in time order see [Automatic model choice](auto.md#time-order).

## Features from the past

```go
series := &model.Series{
	Time:   "at",    // a date with a day, or a number such as an hour counter
	Entity: "store", // optional: the column that tells the series apart
	Lags:   map[string][]int{"demand": {1, 24, 168}},
	Windows: map[string][]model.Window{
		"demand":      {{Size: 24}, {Span: 7 * 24 * time.Hour, Stats: []model.Stat{model.Max}}},
		"temperature": {{Size: 6, Stats: []model.Stat{model.Mean, model.Std}}},
	},
	Differences: map[string][]int{"temperature": {1}},
}
m, _, err := model.Train(ctx, records, model.Config{
	Target: "demand", Task: nn.Regression, Learner: model.Trees,
	Ignore: []string{"at"}, Series: series,
})
```

The features become numeric columns named after their source column:

| Feature | Name | Value at record t of its series |
| --- | --- | --- |
| lag k | `demand_lag24` | the value of the record k positions before t |
| window of the last n values | `demand_mean24` | the statistic of the values of the n records before t |
| window of a period of a date | `demand_max_7d` | the statistic of the records in [t − 7 days, t); also `24h`, `90m` |
| window of a period of a numeric time | `demand_mean_48t` | the records whose time is in [t − 48, t) (`Window.Distance`) |
| difference k | `temperature_diff1` | the previous value minus the value k records before it |

The statistics are `Mean` (the default), `Min`, `Max` and `Std`. A window skips missing values; it is missing if it has no value (the standard deviation needs two) or, for a period, if the series does not yet reach back that far.

The rules:

- **Only the past:** every feature of a record uses only records of the same entity with an earlier time. Records of the same time do not count, and neither does the record itself. `TestSeriesNoLeakage` trains on a target that is pure noise: with any leakage the model would predict it almost perfectly, without leakage it scores an R² of 0.
- **Order:** the records may come in any order; `Series` sorts them by time per entity, stably.
- **Short past:** at the start of a series a feature is missing. With `Config.Impute` (or `Gaps: TreeGaps`) the model handles it like any missing number. Without, `Train` leaves such records out.
- **Validation:** with `Config.Series` the validation part of the training (early stopping of trees and networks) is the latest records, not a random share.
- **No duplicates:** a feature whose name is already a column is refused.

`Series.Features(records)` returns copies of the records with the features, `Series.Names()` their names, and `Series.Order(records)` the records in time order. The fitted series is part of the model (`Model.Series`) and is saved with it.

On `regression/smart-meter.csv` of gopher-learn-data, `Series` with lags of 24 and 168 hours computes, from the timestamp alone, exactly the lag columns the file provides. All 17,320 values agree, up to the factor of 8 by which the target is scaled. A model with the computed lags scores like one with the given ones: R² 0.7467 vs 0.7504 on the last quarter. With the lag of one hour it rises to 0.7635.

## Predicting with the past

A series model needs the past of a record. `Model.Predict` refuses a record without its features with `model.ErrHistory`. There are three ways to supply them:

```go
// in a service: a History keeps the latest records of every series
h, _ := m.NewHistory()
h.Add(known...)            // records whose target is known
p, err := h.Predict(next)  // the features of next from the history
h.Add(nextWithItsTarget)   // once the true value is known

// once, from any records
p, err := m.PredictSeries(earlier, next)

// several steps ahead: every prediction becomes the target of its record
// for the ones after it; the history stays as it is
ps, err := h.Forecast(nextDay) // 24 records of the next hours
```

A `History` keeps per entity as many records as the longest lag, difference or window needs, and the records of the longest period, nothing more. It stores the parsed values, not the records. It is safe for concurrent use. Prediction with a history of 168 hours takes about 3 µs for three lags with trees, adding the record included.

`Forecast` predicts in time order and feeds every prediction back as the target. A lag of 1 then uses the forecast of the previous hour. On `forecast/hourly-demand.csv`, a linear regression with lags of 1, 24 and 168 forecasts the next 24 hours with an RMSE of 4.19, against 3.93 for predictions one step ahead (the noise is 3).

## On the command line

```bash
gopher-learn train load.csv -target load -task regression -learner trees -ignore at \
    -time at -entity meter -lags load=1,24,168 -windows load=mean:24,max:7d -diffs temperature=1
```

- `-windows` takes `statistic:length`: `mean:24` for the last 24 rows, `max:7d` (or `24h`, `90m`) for a period of a date, `std:48t` for 48 units of a numeric time. Repeat `-lags`, `-windows` and `-diffs` for more columns.
- With `-time`, the test part is the latest rows, and the report lists the features.
- `predict` and `evaluate` compute the features of every row from the rows before it in the file; `-history earlier.csv` puts earlier rows in front, so that the first rows have their past too.
- `serve` keeps a `History`, which `-history` starts from known rows. `POST /observe` adds rows whose target is known, `/predict` and `/explain` use the history, and `POST /forecast` predicts future rows one after another. `-learn` does not support series models yet.

## In auto

For a regression in time order (a date column, see [time order](auto.md#time-order)), `auto.Fit` adds two candidates whose features are lags and a mean of the target: `linear-lags` and `trees-lags`. The lags come from the typical step between the records of a series:

| Step | Lags | Mean over |
| --- | --- | --- |
| a minute | 1, 60, 1440 | 60 |
| a quarter of an hour | 1, 4, 96, 672 | 4 |
| an hour | 1, 24, 168 | 24 |
| a day | 1, 7, 364 | 7 |
| a week | 1, 4, 52 | 4 |
| a month | 1, 3, 12 | 3 |

Lags longer than a quarter of a series are left out. For another step there are no such candidates, and the report says so. `Config.Entity` (`-entity`) names the column of the series, so the lags come from records of the same store or sensor.

The candidates compete on the same folds as the others and win only when the past helps. Their features are computed once over all records. In folds in time order they only use records before the test part, and the smaller rounds of the search keep the true lags: the value of an hour before, not the one of the previous record of a subset. They are no members of an ensemble. On `regression/smart-meter.csv` with its lag columns removed (`-ignore anomaly,load_lag_24h_kw,load_lag_168h_kw -time timestamp -goal accuracy`), `trees-lags` wins with an RMSE of 0.0579. The best model without lags reaches 0.0667. With the lag columns of the file kept, it is 0.0584 against 0.0609.

The goal Balanced prefers a simpler model within one standard deviation of the best. On smart-meter it keeps `trees-s` (0.0667) over `trees-lags`, which is 13 % better.

## Limits

- **Trends:** trees cannot predict beyond the values they saw. On `forecast/hourly-demand.csv`, whose demand grows by 0.02 per hour, the test part lies above everything in training: trees reach an R² of 0.14 with the given lags. A linear regression with lags reaches 0.985 (RMSE 3.93). For data with a trend, use `Learner: Linear`. `auto` lets `linear-lags` compete for this reason.
- **Lags of classes:** sources are numbers, durations, yes/no and ordinal columns. The lags of a class label are not supported; use a numeric code.
- **ONNX:** a series model exports with its features as inputs (`load_kw_lag24`, …). Whoever runs it computes them, for example with `Series.Features`.
- **Online learning:** `serve -learn` and `service` do not learn series models yet.
