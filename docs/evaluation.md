# Evaluation

`evaluation.Evaluate(network, set, threshold)` runs a network on a data set and collects the results. The engine and the online learner use it internally; `Winner()` and `LastEvaluation` expose the result.

## Classification metrics

All per-class metrics take the class label. The `Overall*` variants average over all classes (macro average).

| Method | Definition |
| --- | --- |
| `TruePositives`, `FalsePositives`, `TrueNegatives`, `FalseNegatives` | counts from the confusion matrix |
| `Accuracy` | (TP + TN) / (P + N) |
| `Recall` | TP / P (sensitivity) |
| `Specificity` | TN / N |
| `Precision` | TP / (TP + FP) |
| `Fallout` | FP / N (false positive rate) |
| `FalseDiscoveryRate` | FP / (FP + TP) |
| `NegativePredictiveValue` | TN / (TN + FN) |
| `FMeasure` | 2TP / (2TP + FP + FN) |
| `BalancedAccuracy` | (recall + specificity) / 2 |
| `Informedness` | recall + specificity − 1 |
| `Markedness` | precision + negative predictive value − 1 |

Metrics with a zero denominator return 0.

## Probabilities

With the class scores recorded (`AddScores`, as `model.Evaluate` does), the probabilities themselves are measured, not only the labels:

| Method | Definition |
| --- | --- |
| `LogLoss` | mean −log p of the actual class (lower is better) |
| `Brier` | mean over the records of Σ (p_c − y_c)² over the classes, y_c = 1 for the actual class (0 is perfect, 2 the worst) |
| `MacroAUC`, `AUC(label)` | probability that a record of the class scores higher than one of another |
| `Reliability(label, bins)` | per bin of equal width: the number of records, their mean probability of the class and the share that is of the class |
| `CalibrationError(label, bins)` | mean distance between predicted and observed share over the bins, weighted by their records |

For well calibrated probabilities, `Predicted` and `Observed` of every bin with enough records are close; see [calibration](model.md#calibration). `evaluation.Brier` is also a `Metric` (`MetricByName("brier")`).

## Regression

A regression prediction counts as correct if its absolute error is below `Threshold`. `CorrectRatio` returns the share of correct predictions.

`TotalDistance` is the summed half squared error between outputs and targets for both tasks.

## Reports

`WriteConfusionMatrix`, `WriteSummary`, `WriteSummaries` and `WriteRegressionSummary` write human-readable reports to any `io.Writer`.
