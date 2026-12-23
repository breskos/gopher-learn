/*
Package gbdt trains gradient-boosted decision trees for classification and
regression: the strongest classic method for tabular data, with no
dependencies.

	m, err := gbdt.Fit(train, gbdt.Config{Validation: val}) // zero values are defaults
	if err != nil {
		return err
	}
	label, err := m.Classify(x)       // classification
	y, err := m.Predict(x)            // regression
	result, err := m.Evaluate(test, 0)
	for _, f := range m.Importance() {
		fmt.Printf("%-12s %.1f %%\n", f.Name, 100*f.Share)
	}

[Fit] takes a [learn.Set] of numeric features; trees need no scaling. On raw
records with text and categories, use [github.com/breskos/gopher-learn/model]
with Config.Learner = model.Trees; [github.com/breskos/gopher-learn/auto]
compares trees of several sizes with linear models and networks.

# How it works

Every round adds a small regression tree that corrects the errors of the trees
before it: the tree is fitted to the gradient of the loss (squared error for
regression, logistic loss for two classes, softmax for more), and its leaf
values are Newton steps shrunk by [Config.LearningRate]. Training is
histogram-based like LightGBM and XGBoost's "hist" method: every feature is
cut once into at most [Config.Bins] value ranges, split search only scans
these, and the histogram of one child comes from subtracting the other from
its parent. Trees grow depth-first up to [Config.MaxDepth].

# Configuration

The zero [Config] trains 200 trees of depth 6 with learning rate 0.1. Leaves
need [Config.MinLeaf] samples (20); [Config.L2], [Config.MinGain] and
[Config.MinHessian] regularize leaves and splits; [Config.Subsample] and
[Config.ColSample] draw rows and features per tree. With a
[Config.Validation] set, training stops when its loss has not improved for
[Config.EarlyStopping] rounds (20) and keeps the trees up to the best round.
[Config.Loss] [Quantile] with [Config.Alpha] learns a quantile of a
regression target instead of its mean, for the bounds of an interval.
[Config.Monotone] forces the score to never fall (+1) or never rise (-1)
as a feature grows. On a set with learn.Set.Missing, NaN marks a missing
value and every split learns on which side it goes ([Tree.MissingLeft]).
[Config.Categorical] names features that hold category codes; they split
as sets of categories, ordered by their gradient statistics.

# Determinism and speed

The same data and [Config.Seed] give the same model, bit for bit, on any
machine and with any number of [Config.Workers]. The training data takes one
byte per value. Prediction walks compact flat trees; [Model.ProbabilitiesInto]
and [Model.ScoresInto] predict without allocating, at well under a
microsecond for hundreds of trees.

# Explaining and saving

[Model.Importance] returns the total gain of every feature's splits; for an
importance measured on held-out data, use
[github.com/breskos/gopher-learn/explain]. [Model.Contributions] explains
one prediction with TreeSHAP: the part of every feature, which add up to the
score exactly, from the weight of the training samples in every node
([Tree.Cover]). Models serialize to JSON
([github.com/breskos/gopher-learn/persist]) and export to ONNX as
TreeEnsembleRegressor ([github.com/breskos/gopher-learn/onnx]).
*/
package gbdt
