/*
Package tune searches for good network hyperparameters with k-fold
cross-validation.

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

# Fair comparison

All candidates are evaluated on the same folds, stratified by class. The
scaler is fitted on the training part of every fold only, so no information
leaks from the test part, and every training stops early on a held-out part
of its training data ([Config.Patience]). [Trial] holds the score of every
fold, their mean and standard deviation and the epochs trained.

# Speed and determinism

Trials run in parallel ([Config.Workers]); the result does not depend on the
number of workers. Random search ([Space.Random]) usually finds a good
configuration with far fewer trials than the full grid.

# Related packages

tune searches the size and training of networks on a [learn.Set].
[github.com/breskos/gopher-learn/auto] compares networks with
gradient-boosted trees and linear models on raw records and chooses by a goal
such as size or speed; use tune afterwards to refine a network that auto
chose. [github.com/breskos/gopher-learn/evaluation] defines the metrics.
*/
package tune
