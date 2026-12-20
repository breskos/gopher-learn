/*
Package nn implements fully connected feed-forward neural networks
(multi-layer perceptrons) for classification and regression, with modern
training, allocation-free prediction and float32 networks for small devices.
It has no dependencies besides the standard library and no cgo.

	net, err := nn.New(nn.Config{
		Inputs:           4,
		Hidden:           []int{16},
		Labels:           []string{"no", "yes"},
		HiddenActivation: nn.ReLU,
		OutputActivation: nn.Softmax,
	})
	if err != nil {
		return err
	}
	history, err := nn.Fit(ctx, net, train, val, nn.FitConfig{Epochs: 200, Patience: 10})
	if err != nil {
		return err
	}
	label, _ := net.Classify([]float64{0.2, 1.4, 3.1, 0.5})

Most programs do not build networks by hand: [github.com/breskos/gopher-learn/model]
trains them on raw records, [github.com/breskos/gopher-learn/engine] and
[github.com/breskos/gopher-learn/tune] on numeric data sets, and
[github.com/breskos/gopher-learn/auto] decides whether a network is the
right model at all. Use this package for full control over the network and
its training.

# Networks

[New] creates a [Network] from a [Config]: the sizes of the input, the hidden
layers and the output, the activations ([Sigmoid], [Tanh], [ReLU], [Linear],
[Softmax]), the weight initialization (He for ReLU, Glorot otherwise),
dropout and layer normalization. [Network.Labels] names the outputs of a
classifier, which [Network.Classify] and [Network.Scores] need. For
classification use [Softmax] outputs, for regression [Linear] (or Sigmoid
for targets in [0, 1]).

# Training

[Fit] trains on [Data] (input and target vectors, for example from
[github.com/breskos/gopher-learn/learn.Set.Data]) in shuffled mini-batches with Adam (the default), momentum
or SGD, an optional learning-rate [Schedule] ([CosineDecay], [StepDecay]),
decoupled weight decay and gradient clipping. With validation data it keeps
the weights of the best epoch, and [FitConfig.Patience] stops early. [History]
records the loss of every epoch and why training stopped;
[FitConfig.OnEpoch] observes or stops training. The zero [FitConfig] is
usable: Adam with learning rate 0.01, mini-batches of 32, at most 100 epochs.

[Network.Train], [Network.TrainBatch] and [Network.TrainBatchWith] run single
steps, for online learning or custom loops. A step whose loss or gradient is
NaN or infinite is skipped and returns [ErrNonFinite], so a bad sample never
destroys a network.

# Determinism and speed

Large layers are trained on all cores ([FitConfig.Workers]), and the result is
bit for bit the same for any number of workers. With the same Config.Rand and
FitConfig.Rand, training is reproducible. The kernels use several
accumulators and fused multiply-add; no BLAS or GPU is needed.

# Prediction

[Network.Predict], [Network.Classify] and [Network.Scores] are safe for
concurrent use while no training runs. A [Predictor] from
[Network.NewPredictor] predicts without allocating memory; use one per
goroutine.

# Weights

[Data.W] gives every training sample a weight in [Fit], and
[Network.TrainBatchWeighted] trains one batch with weights: the error of a
sample counts in proportion to its weight.

# Small devices

[Network.Float32] converts a trained network to a [Network32] with float32
weights, half the size. [Network32.MarshalBinary] writes a compact binary
format of 4 bytes per parameter, and a [Predictor32] predicts without
allocating. A device program needs only this package; CI builds it for ARMv7,
RISC-V and WebAssembly (TinyGo is planned). See the [embedded guide].

# Saving

Networks serialize to JSON directly; [github.com/breskos/gopher-learn/persist]
writes and validates them, and [github.com/breskos/gopher-learn/onnx]
exports them to ONNX.

[embedded guide]: https://github.com/breskos/gopher-learn/blob/master/docs/embedded.md
*/
package nn
