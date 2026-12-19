/*
Package engine trains networks on a fixed data set and keeps the best one.

An [Engine] splits a [learn.Set] into a training and a validation part, trains
one or more independently initialized networks ([Config.Tries]) with
[nn.Fit], evaluates each one on the validation part after every round and
keeps the best network by a [Criterion]: accuracy, balanced accuracy, macro
F1, the share of correct predictions or the distance to the targets.

	cfg := engine.DefaultConfig()
	cfg.Seed = 42 // the same seed gives the same network
	e, err := engine.New(train, []int{16}, cfg) // one hidden layer of 16
	if err != nil {
		return err
	}
	if err := e.Run(ctx, engine.FMeasure); err != nil {
		return err
	}
	network, validation := e.Winner()
	fmt.Println(validation.OverallFMeasure())
	label, _ := network.Classify(features)

# Training schedule

Training starts with a high learning rate ([Config.LearningRate], default
0.4) that drops by [Config.Decay] after every round of [Config.Epochs] epochs
until it reaches zero; with the defaults that is 80 rounds of 100 epochs on
70 % of the samples ([Config.TrainingSplit]). Plain SGD is the default
optimizer; [Config.Optimizer] can return Adam or momentum instead (Adam
needs a lower learning rate, around 0.01). [Config.BatchSize] and
[Config.WeightDecay] are passed on to [nn.Fit].

Run can be cancelled through its context: the best network found so far stays
available through [Engine.Winner].

# Which trainer to use

  - engine: networks on numeric features, with several tries and model
    selection by a criterion.
  - [github.com/breskos/gopher-learn/model]: raw records with text,
    categories and dates, networks with early stopping, trees or linear
    models in one artifact.
  - [github.com/breskos/gopher-learn/tune]: a search over network sizes and
    hyperparameters with cross-validation.
  - [github.com/breskos/gopher-learn/auto]: lets linear models, trees and
    networks compete and picks the best fit for a goal.
  - [github.com/breskos/gopher-learn/online]: keeps training while new
    samples arrive.

Scale the features first ([learn.FitScaler]); networks train poorly on
features of very different size. For regression with targets outside [0, 1],
set [Config.OutputActivation] to [nn.Linear].
*/
package engine
