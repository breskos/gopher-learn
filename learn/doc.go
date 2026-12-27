/*
Package learn holds numeric data sets for training and evaluation: samples,
sets, loaders for CSV and LIBSVM files, splits, cross-validation folds and
feature scaling.

A [Set] is the common input of the learners that work on feature vectors:
networks ([github.com/breskos/gopher-learn/nn],
[github.com/breskos/gopher-learn/engine],
[github.com/breskos/gopher-learn/online]), gradient-boosted trees
([github.com/breskos/gopher-learn/gbdt]), linear models
([github.com/breskos/gopher-learn/linear]), the search in
[github.com/breskos/gopher-learn/tune] and the metrics in
[github.com/breskos/gopher-learn/evaluation].

Every feature must already be a number. For raw records with text,
categories, dates or gaps, use [github.com/breskos/gopher-learn/model], which
encodes them, or [github.com/breskos/gopher-learn/auto], which also chooses
the model.

# Quick start

	set := learn.NewSet(nn.Classification)
	err := set.LoadCSV("iris.csv", learn.WithHeader(), learn.WithTarget("species"))
	if err != nil {
		return err
	}
	train, test, _ := set.StratifiedSplit(0.8, rand.New(rand.NewPCG(1, 2)))

	scaler, _ := learn.FitScaler(train, learn.Standardize) // fit on the training part only
	train, _ = scaler.TransformSet(train)
	test, _ = scaler.TransformSet(test)

	e, _ := engine.New(train, []int{16}, engine.DefaultConfig())
	_ = e.Run(ctx, engine.FMeasure)
	network, _ := e.Winner()
	result, _ := evaluation.Evaluate(network, test, 0)
	fmt.Printf("accuracy %.3f\n", result.CorrectRatio())

# Samples and tasks

A [Sample] holds a feature vector and its target. The [nn.Task] of the set
decides what the target is:

  - Classification: a class label. Register the classes with
    [Set.AddClass] (the loaders do it in order of appearance); [Set.Add]
    then fills in the class index and the one-hot target vector, and
    returns [ErrUnknownClass] for a label it does not know. [Set.Labels]
    lists the classes in the order of the network outputs.
  - Regression: a value; the target vector holds just that value.

[Set.Add] checks that every sample has the size of the others and only
finite values, so a set never holds NaN or infinity ([ErrNonFinite]);
with [Set.Missing], NaN in the features marks a missing value for the
learners that handle it (gradient-boosted trees).

# Loading files

[Set.ReadCSV] and [Set.LoadCSV] read CSV with or without a header row
([WithHeader]); by default the last column is the target. Options choose
another delimiter ([WithComma]), the target ([WithTarget],
[WithTargetColumn]) and columns that are not features, such as IDs
([WithIgnore], [WithIgnoreColumns]). Every value must be a number; an empty
field is an error that names the line and the column. [Set.ReadSVM] and
[Set.LoadSVM] read sparse LIBSVM files ("label index:value ..."). All
readers are fuzz-tested and never panic on broken input.

# Splits and cross-validation

[Set.Split] shuffles and divides a set by a ratio; [Set.StratifiedSplit] keeps
the class proportions in both parts. [Set.KFold] returns k stratified
[Fold] values for cross-validation. All take a *rand.Rand, so the same seed
gives the same split.

For data in time order, [Set.TimeFolds] returns growing windows (every fold
trains on the blocks before its test block, with an optional gap) and
[Set.SplitOrdered] holds out the most recent records. [Sample.Weight] gives a
sample a weight; trees, linear models and networks use it.

# Scaling

Networks train best on features of similar size. [FitScaler] fits a [Scaler]
(standardization or min-max) on the training data; apply the same scaler to
validation, test and production data with [Scaler.Transform] or
[Scaler.TransformSet]. Constant features are only shifted, never divided by
zero. A scaler serializes to JSON and is saved with
[github.com/breskos/gopher-learn/persist]. Trees and linear models do not
need scaling.

# Online data

For learning from streams, [Set.Contains] finds a sample with the same
feature vector in constant time, [Set.Replace] overwrites one and
[Set.DropOldest] keeps a sliding window; see
[github.com/breskos/gopher-learn/online].
*/
package learn
