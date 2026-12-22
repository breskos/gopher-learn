# Custom losses and gradients

A network in `nn` learns by descending along the gradient of a loss. Up to v0.14 that loss was fixed: cross-entropy for a softmax output and squared error for everything else. Since v0.15 the caller can define it, in two ways:

- **A loss of the outputs against a target** (`nn.Loss`): squared error, absolute error, Huber or quantiles, given to `nn.Fit` as `FitConfig.Loss`. Nothing else changes: mini-batches, early stopping, weights and the history work as before.
- **A gradient at the outputs** (`nn.Gradient`) for losses that have no target at all, such as the loss of a policy that learns from rewards. `Network.TrainBatchGradient` trains one batch with it.

Two methods complete the set: `Network.InputGradients` computes the gradient with respect to the inputs (how the output reacts to every input, and what a critic says about an action), and `Network.Blend` moves the weights of one network towards those of another (the target networks of DQN and SAC).

This is not an automatic differentiation. The networks are still the dense networks of `nn`; only the first step of the backward pass, the gradient at the output layer, comes from outside. Everything after it is the training that already exists: all cores with the same result for any number of them, Adam, momentum or SGD, weight decay, gradient clipping and the protection against NaN.

The [example](../examples/custom-loss) shows all four on generated data: `go run ./examples/custom-loss`.

## Losses for regression

| Loss | Learns | Gradient | Use it for |
| --- | --- | --- | --- |
| `nn.SquaredError{}` | the mean | y − t | the default; the same network bit for bit as no loss |
| `nn.AbsoluteError{}` | the median | ±1 | targets with heavy outliers |
| `nn.Huber{Delta: d}` | between mean and median | y − t up to d, then ±d | noise plus some outliers |
| `nn.Quantile{Levels: …}` | a quantile per output | −α below the target, 1 − α above | prediction intervals, risk limits |

```go
_, err := nn.Fit(ctx, net, train, val, nn.FitConfig{
	Loss:     nn.Huber{Delta: 0.5}, // squared up to 0.5, linear beyond
	Patience: 10,
})
```

The training loss in `History`, the validation loss and early stopping all use the loss of `FitConfig.Loss`, so the best epoch is the best one for that loss. `Fit` checks the loss before it starts: a negative `Delta`, a quantile level outside (0, 1) or more levels than outputs are an error.

### Outliers

On 800 measurements of a curve where one in ten is 4 to 6 too high, a network trained with squared error moves towards the outliers; the other losses stay with the curve (distance between the trained network and the true curve, from the example):

| Loss | Distance to the curve |
| --- | ---: |
| squared error | 0.504 |
| absolute error | 0.049 |
| Huber, delta 0.5 | 0.091 |

Here the outliers are all on one side, so the median (absolute error) is the best estimate. With noise that is roughly normal and only a few outliers, Huber learns faster and more precisely than absolute error, whose gradient does not shrink near the target. Choose `Delta` about where errors stop being noise, in the units of the target after scaling.

### Intervals

`nn.Quantile` is the pinball loss: an output trained with level α ends up below α of the targets. With one level per output, one network learns several quantiles at once. Give it the target once per output:

```go
train.Y = append(train.Y, []float64{y, y}) // one target per output
net, _ := nn.New(nn.Config{Inputs: 1, Hidden: []int{32}, Outputs: 2, OutputActivation: nn.Linear, HiddenActivation: nn.Tanh})
_, err := nn.Fit(ctx, net, train, val, nn.FitConfig{Loss: nn.Quantile{Levels: []float64{0.1, 0.9}}, Patience: 20})
p, _ := net.Predict(x) // p[0] is the 10 % quantile, p[1] the 90 % quantile
```

In the example the noise of the target grows with x. On 10,000 new records, 78.5 % lie inside the 80 % interval, and the interval is 0.46 wide where the noise is small and 1.96 where it is large (true widths 0.36 and 2.20). The test of this release requires between 75 % and 85 %. A quantile of new data is never exact: check the coverage on data the network has not seen, as the example does.

Quantile networks learn each bound on its own, so in regions with little data the bounds can cross. Sort the outputs if your application needs `low ≤ high`, or train with more data there.

## Training with a gradient

`nn.Gradient` is a function that gets the outputs of the network for one sample of the batch and writes the gradient of the loss into `dz`:

```go
type Gradient func(k int, y, dz []float64) float64
```

- `k` is the index of the sample in the batch, to look up its target, action or reward.
- `y` holds the outputs after the activation (probabilities for softmax).
- `dz` receives the gradient with respect to the logits: the sums of the output layer *before* the activation. It is zero when the function is called.
- The function returns the loss of the sample; `TrainBatchGradient` returns the mean.

The gradient is taken at the logits because that is where the backward pass starts and because many losses are simplest there: for a softmax output, the gradient of the log-probability of class a is `onehot(a) − y`. For a linear output, the logits are the outputs. For a loss written in terms of the outputs, `Activation.Backward` converts the gradient (for softmax through its full Jacobian):

```go
act := net.Layers[len(net.Layers)-1].Activation
grad := func(k int, y, dz []float64) float64 {
	loss := lossOf(y, k, dz) // writes ∂loss/∂y into dz
	act.Backward(y, dz, dz)  // now ∂loss/∂z
	return loss
}
loss, err := net.TrainBatchGradient(xs, grad, nn.Step{Optimizer: opt, LearningRate: 0.01})
```

`TrainBatchGradient` averages the gradient over the batch, as `TrainBatchWith` does. Weights of samples are part of the gradient: multiply `dz` and the loss by the weight. With the gradient of the built-in loss it trains the same network bit for bit as `TrainBatchWith`; the tests check that for every activation, with layer normalization, dropout and weights.

`y` and `dz` belong to the network and are reused for the next sample: read them during the call only. The function runs on the goroutine of the caller, so it may use data that is not safe for concurrent use.

### A policy gradient

A policy is a network whose softmax output gives the probability of every action. It learns from rewards instead of targets: an action that did better than expected (a positive advantage) becomes more likely. The loss is −advantage · log π(action), and its gradient at the logits is −advantage · (onehot(action) − π):

```go
grad := func(k int, y, dz []float64) float64 {
	adv := rewards[k] - baseline
	for o := range dz {
		dz[o] = adv * y[o]
	}
	dz[actions[k]] -= adv
	return -adv * math.Log(y[actions[k]])
}
_, err := policy.TrainBatchGradient(states, grad, step)
```

In the example a policy chooses one of three offers for two kinds of visitors and learns from clicks only. The click rate rises from 0.045 in the first 10 rounds (random offers: 0.047) to 0.086, the best possible rate being 0.085; the policy shows every kind of visitor its best offer. An entropy bonus, which keeps a policy exploring, adds β · (log y + H) · y to `dz` for the entropy H.

[gopher-reward](https://github.com/breskos/gopher-reward) builds PPO, actor-critic, DQN and SAC on this method: their losses are written there, and the networks are trained here.

## Gradients with respect to the inputs

`InputGradients` runs the backward pass one step further, to the inputs, and does not change the network:

```go
grads, loss, err := net.InputGradients(xs, func(_ int, _, dz []float64) float64 {
	dz[0] = 1 // the gradient of the first output itself
	return 0
})
```

- **Saliency:** with a gradient of 1 at an output, `grads[k][j]` says how strongly that output reacts to input j of sample k. In the example the target is 2·x1 + 0.3·x2 and x3 is noise; the mean absolute gradients are 2.02, 0.28 and 0.00. For explanations of whole models, see [explainability](explain.md).
- **Critics:** a critic Q(s, a) takes a state and an action. With a gradient of 1 at its output, the part of the result that belongs to the action is ∂Q/∂a, the direction in which a policy should change its action. Deterministic policy gradients and SAC train the policy along it with `TrainBatchGradient`.

Dropout is off, as in predictions. `InputGradients` uses the training buffers of the network: it must not run at the same time as training, `Loss` or another call of `InputGradients` on the same network. Predictions may run concurrently.

## Soft updates

`Blend(src, tau)` moves every parameter the share tau towards the same parameter of `src`: p = (1 − tau) · p + tau · q. The networks must have the same shape.

```go
target := online.Clone()
// after every training step of online:
if err := target.Blend(online, 0.005); err != nil {
	return err
}
```

- **Target networks:** DQN and SAC compute their targets with a slowly following copy of the network, so the target does not move with every step (Polyak averaging, usually tau = 0.005).
- **Averaged weights:** with tau = 1/t after step t, the network holds the mean of the weights over training, which often generalizes better than the last weights.

`tau = 1` copies the weights, `tau = 0` changes nothing.

## Performance

`TrainBatchGradient` takes the same path as `TrainBatchWith`: no allocation per step, and the same speed within the noise of a benchmark (`BenchmarkTrainBatchGradient32` against `BenchmarkTrainBatch32`). `InputGradients` costs less than a training step (on a batch of 32 inputs of an MNIST-sized network 0.55 ms against 0.77 ms on an Apple M1) and allocates its result.

## Limits

- `model`, `auto` and the command line train networks with the built-in losses; `FitConfig.Loss` is part of `nn` only.
- A loss for a softmax output that is not cross-entropy goes through the Jacobian of softmax. For cross-entropy keep the built-in loss: it is exact for probabilities near 0.
- The losses are summed over the outputs. For outputs on different scales, scale the targets first (as `model` does).
