# Forecasting a time series

Trains a model on three years of the daily sales of a shop with features from the past, keeps a `History` of the latest days the way a service would, and predicts the next two weeks in two ways:

- **one day ahead:** `History.Predict` predicts a day; once its sales are known, `History.Add` adds them.
- **two weeks ahead at once:** `History.Forecast` predicts the days in order, and every forecast stands in for the sales of its day for the days after it.

The sales are generated in memory: a level that wanders and grows, a weekly pattern, promotions, the price and the temperature. The same data is `auto/demand.csv` in [gopher-learn-data](https://github.com/breskos/gopher-learn-data/tree/main/synthetic/auto).

```
go run .
```

Output:

```
features: [units_lag1 units_lag7 units_diff1 units_mean7]

date       promo  units    1 day  14 days
2024-01-04    no    100    101.3    101.3
2024-01-05    no    101     96.8     97.1
2024-01-06    no    106    102.9    102.1
2024-01-07    no     94     93.2     92.2
2024-01-08    no     95    100.0     99.0
2024-01-09    no     86     88.8     88.8
2024-01-10    no     88     89.5     89.6
2024-01-11    no     91     96.3     96.5
2024-01-12   yes    107    106.7    107.4
2024-01-13    no     93     94.2     94.7
2024-01-14    no     86     84.7     86.3
2024-01-15   yes    109    108.4    110.5
2024-01-16    no     96     91.9     93.9
2024-01-17    no    100     94.9     95.7

RMSE one day ahead 3.15, two weeks ahead 2.94
```

What the code does:

- **Features from the past.** `model.Series` adds the sales one and seven days before, their mean over the last seven days and the change from the day before. A feature only uses earlier days, so the target itself can be the source. The first days of training have no past; `Impute` treats the gaps like any missing number.
- **A linear model.** The level grows beyond anything in training. Trees cannot predict above the values they saw; a linear regression extrapolates. The date stays an input, and the model reads its weekday, month and the days since the start from it.
- **The series is part of the model.** `persist` saves it with the model, and a loaded model computes the same features.
- **A `History` keeps only what it needs:** here the last seven days. It is safe for concurrent use.
- **Two weeks ahead** is about as good as one day ahead here, because the weekly pattern, the price and the promotions carry most of the signal. Fourteen days are few: the two errors differ by chance, and neither can be much better than about 2.5, because the level moves by a random 1.2 a day and every day adds noise of 2.

The records for the forecast hold what is known in advance: the date, the price, the promotion and the temperature. The sales are left out.

More in [Time series](../../docs/time-series.md), including lags per store or sensor (`Entity`), windows over periods, the command line and `auto`.
