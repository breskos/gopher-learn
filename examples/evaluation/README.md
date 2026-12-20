# Honest evaluation

Shows what [folds in time order](../../docs/auto.md#time-order), [class weights](../../docs/auto.md#rare-classes), [calibration and a decision threshold](../../docs/auto.md#calibration-and-threshold) change, each checked on records the search never saw. The data is generated in memory; the same records are `auto/demand.csv` and `auto/payments.csv` in [gopher-learn-data](https://github.com/breskos/gopher-learn-data/tree/main/synthetic/auto), for `gopher-learn auto`.

```
go run .
```

Output:

```
Daily sales: fitted on three years, scored on the fourth
  folds in time order  trees-s   promised RMSE  10.5, on the fourth year  20.9
  random folds         trees-m   promised RMSE   3.5, on the fourth year  20.3

Card payments with 3 % fraud: fitted on 20,000, scored on 20,000 new ones
  best without weights network-s  balanced accuracy 0.520
  best with weights    trees-s+w  balanced accuracy 0.711
  chosen               linear+w   balanced accuracy 0.710
  calibration: out-of-fold log loss 0.547, Platt 0.111, isotonic 0.112: platt
  threshold: fraud from a score of 0.0856, out of fold: false alarms 4.9 %, fraud found 34.3 %
  new payments: false alarms 4.7 %, fraud found 35.6 %, precision 0.20, log loss 0.120
```

**Daily sales.** Fitted on the first three years and scored on the fourth. With random folds, a fold trains on days after the ones it is scored on, and the search promises an RMSE of 3.5 units; on the fourth year the model is off by 20.3. Folds in time order (the default when the data has one date column) train on the past only and promise 10.5: still too low, because the level keeps wandering, but twice instead of six times too optimistic, and they choose a smaller model that does as well.

**Card payments.** With 3 % fraud, a model that always says "ok" is right 97 % of the time, so `auto.Fit` scores balanced accuracy. Without weights the best single model stays near 0.5; every candidate also competes with balanced class weights (`+w`) and reaches 0.71. The weighted scores are far from probabilities (log loss 0.547); Platt scaling, fitted on the out-of-fold predictions, brings it to 0.111. The threshold is chosen on the same predictions for at most 5 % false alarms. On 20,000 new payments the model raises 4.7 % false alarms, finds 36 % of the fraud, and its log loss is 0.120.

On the command line:

```
gopher-learn auto payments.csv -target label -threshold max-false-positive-rate=0.05 -out fraud.json
gopher-learn auto demand.csv -target units          # time order by the date column
gopher-learn auto demand.csv -target units -time -  # random folds
```
