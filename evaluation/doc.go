/*
Package evaluation measures how well a model predicts: confusion matrix and
per-class metrics for classification, MAE, RMSE and R² for regression, and
the test-then-train protocol for models that learn from a stream.

	result, err := evaluation.Evaluate(network, test, 0)
	if err != nil {
		return err
	}
	fmt.Printf("accuracy %.3f, macro F1 %.3f\n", result.CorrectRatio(), result.OverallFMeasure())
	result.WriteConfusionMatrix(os.Stdout)

[Evaluate] runs a network over a [learn.Set]. For any other model (trees,
linear models, a model.Model or code outside gopher-learn), create an
[Evaluation] with [New] and record every prediction: [Evaluation.Add] for a
predicted class, [Evaluation.AddScores] for class probabilities (needed for
log loss and AUC) and [Evaluation.AddRegression] for values.
model.Model.Evaluate and gbdt.Model.Evaluate do this for you.

# Classification

From the confusion matrix ([Evaluation.Confusion], actual by predicted) come,
for every class: precision, recall, specificity, F1, balanced accuracy,
fallout, false discovery rate, negative predictive value, informedness,
markedness and AUC; and over all classes: the share of correct predictions
([Evaluation.CorrectRatio]), macro F1, balanced accuracy, macro AUC and log
loss. [Evaluation.WriteConfusionMatrix] and [Evaluation.WriteSummaries] print
them as tables.

Accuracy misleads when one class is rare: a model that never predicts it
still scores high. Use balanced accuracy, macro F1 or macro AUC then.

# Regression

[Evaluation.MAE], [Evaluation.RMSE] and [Evaluation.R2] summarize the errors;
[Evaluation.WriteRegressionSummary] prints them. A prediction counts as
correct when its error is at most the threshold passed to [Evaluate].

# Metrics

A [Metric] turns an evaluation into one number with a direction, to compare
models in [github.com/breskos/gopher-learn/tune],
[github.com/breskos/gopher-learn/auto] or
[github.com/breskos/gopher-learn/explain]. The predefined metrics are
[Accuracy], [MacroF1], [BalancedAccuracy], [MacroAUC], [LogLoss] and [Brier] for
classification and [RMSE], [MAE] and [R2] for regression; [MetricByName]
finds them by name ("macro-f1", "rmse", …). [Metric.Better] compares two
values the right way round.

[Evaluation.Brier], [Evaluation.Reliability] and
[Evaluation.CalibrationError] measure whether the recorded scores are
probabilities that match the observed frequencies.

# Streams

[Prequential] evaluates a model that learns online: every sample is predicted
first and trained on afterwards, so each one is scored before the model has
seen it. Besides the cumulative [Evaluation] it keeps a sliding window of the
most recent results, which shows how the model does now, for example right
after a concept drift (see [github.com/breskos/gopher-learn/drift]).

Evaluations and prequential evaluations serialize to JSON, so a long-running
service can save and continue them.
*/
package evaluation
