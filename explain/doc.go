/*
Package explain measures which inputs a trained model relies on, with
permutation feature importance.

	imp, err := explain.Permutation(network, test, explain.Config{})
	if err != nil {
		return err
	}
	for _, f := range imp { // most important first
		fmt.Printf("%-10s %.3f ± %.3f\n", f.Feature, f.Mean, f.Std)
	}

# Method

Permutation importance shuffles the values of one feature across the samples,
which breaks its relation to the target while keeping its distribution, and
measures how much the model gets worse by a metric ([Config.Metric], default
accuracy or RMSE). A feature the model ignores costs nothing when shuffled;
an important one costs a lot. Every feature is shuffled [Config.Repeats]
times (5); [Importance] reports the mean loss and its standard deviation.

It works for any model and needs no retraining, but compute it on data the
model was not trained on: on training data it also rewards what the model
memorized. Two strongly correlated features share their importance, because
the model can fall back on the other when one is shuffled.

# Any model

[Permutation] explains a network on a [learn.Set]. model.Model.Importance
explains a model on raw records, by column. For any other model, [Permute]
and [PermuteParallel] take a [ScoreFunc] that scores the model with one
feature's values in a given order. Features are evaluated in parallel
([Config.Workers]); the result does not depend on the number of workers.

Gradient-boosted trees also report the gain of their splits
(gbdt.Model.Importance), which is free but measured on the training data.
See the [guide].

[guide]: https://github.com/breskos/gopher-learn/blob/master/docs/explain.md
*/
package explain
