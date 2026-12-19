/*
Package linear provides linear regression (least squares, optionally with a
ridge penalty) and multinomial logistic regression: fast, exact and
interpretable baselines for tabular data.

	reg, err := linear.FitRegression(set, linear.RegressionConfig{L2: 0.01})
	y, err := reg.Predict(x)

	clf, err := linear.FitLogistic(set, linear.LogisticConfig{})
	label, err := clf.Classify(x)
	p, err := clf.Probabilities(x) // in the order of clf.Labels

Both take a [learn.Set] of numeric features. On raw records, use
[github.com/breskos/gopher-learn/model] with Config.Learner = model.Linear,
which encodes text and categories first; [github.com/breskos/gopher-learn/auto]
compares linear models with trees and networks.

# Exact and deterministic

[FitRegression] solves the normal equations exactly with a Cholesky
decomposition; [FitLogistic] minimizes the convex cross-entropy with L-BFGS.
Neither depends on a random start: the same data always gives the same
model, in milliseconds for thousands of rows.

# Coefficients in original units

Both standardize the features internally, so the penalty treats all features
alike and the solution is numerically stable, and both report their weights
in the units of the original features: [Regression.Weights] is the change of
the prediction per unit of a feature, and [Logistic.Weights] the change of a
class's log-odds. With named features ([learn.Set.Features]) the models keep
the names in Features, so the coefficients can be printed as they are. No
scaling is needed before fitting.

# Regularization

[RegressionConfig.L2] adds a ridge penalty that shrinks the weights and helps
with correlated features; zero fits plain least squares.
[LogisticConfig.L2] defaults to a small 1e-4, which keeps the weights finite
on separable data; larger values (0.01 to 1) regularize more.

# Prediction and saving

[Logistic.ProbabilitiesInto] predicts without allocating. Both models
serialize to JSON ([github.com/breskos/gopher-learn/persist]) and export to
ONNX ([github.com/breskos/gopher-learn/onnx]).
*/
package linear
