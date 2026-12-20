/*
Package tune searches for good hyperparameters of networks, gradient-boosted
trees and linear models with k-fold cross-validation.

Describe the values to try in a [Space], turn it into candidates with
[Space.Grid] (every combination) or [Space.Random] (a sample of them) and
evaluate them with [Search]:

	space := tune.Space{
		Hidden:       [][]int{{16}, {32}, {32, 16}},
		LearningRate: []float64{0.003, 0.01, 0.03},
		Dropout:      []float64{0, 0.2},
	}
	res, err := tune.Search(ctx, data, space.Grid(), tune.Config{Metric: evaluation.MacroF1})
	if err != nil {
		return err
	}
	best := res.Best()
	fmt.Printf("%v: %.3f ± %.3f\n", best.Candidate.Hidden, best.Mean, best.Std)
	network, scaler, err := tune.Fit(ctx, data, best.Candidate, tune.Config{})

[SearchTrees] searches gradient-boosted trees ([TreesSpace]) and
[SearchLinear] the L2 penalty of linear and logistic regression
([LinearSpace]) on the same folds as Search, so their scores compare
directly; both return an [Outcome] of [Scored] configurations.

# Fair comparison

All candidates are evaluated on the same folds, stratified by class. The
scaler is fitted on the training part of every fold only, so no information
leaks from the test part, and every training stops early on a held-out part
of its training data ([Config.Patience]). [Trial] holds the score of every
fold, their mean and standard deviation and the epochs trained.

With [Config.Ordered], the records of the set are in time order and the
folds grow: every fold trains on the records before the block it is scored
on, optionally with [Config.Gap] records left out between them.

# Speed and determinism

Trials run in parallel ([Config.Workers]); the result does not depend on the
number of workers. Random search ([Space.Random]) usually finds a good
configuration with far fewer trials than the full grid.

# Related packages

tune searches networks, trees and linear models on a [learn.Set].
[github.com/breskos/gopher-learn/auto] compares networks with
gradient-boosted trees and linear models on raw records and chooses by a goal
such as size or speed, and tunes its winner with the spaces of this
package. [github.com/breskos/gopher-learn/evaluation] defines the metrics.
*/
package tune
