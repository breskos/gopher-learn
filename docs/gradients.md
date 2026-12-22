# Custom losses and gradients

A network in `nn` learns by descending along the gradient of a loss. Up to v0.14 that loss was fixed: cross-entropy for a softmax output and squared error for everything else. Since v0.15 the caller can define it, in two ways:

- **A loss of the outputs against a target** (`nn.Loss`): squared error, absolute error, Huber, quantiles or the likelihood of a normal distribution, given to `nn.Fit` as `FitConfig.Loss`. Nothing else changes: mini-batches, early stopping, weights and the history work as before.
- **A gradient at the outputs** (`nn.Gradient`) for losses that have no target at all, such as the loss of a policy that learns from rewards. `Network.TrainBatchGradient` trains one batch with it.

Two methods complete the set: `Network.InputGradients` computes the gradient with respect to the inputs (how the output reacts to every input, and what a critic says about an action), and `Network.Blend` moves the weights of one network towards those of another (the target networks of DQN and SAC). For training loops that stop and start again, `nn.MarshalOptimizer` saves the state of the optimizer (see [saving the optimizer](#saving-the-optimizer)). In `model`, `auto` and the command line the losses train regression networks and their prediction intervals (see [below](#in-model-auto-and-the-command-line)).

This is not an automatic differentiation. The networks are still the dense networks of `nn`; only the first step of the backward pass, the gradient at the output layer, comes from outside. Everything after it is the training that already exists: all cores with the same result for any number of them, Adam, momentum or SGD, weight decay, gradient clipping and the protection against NaN.

The [example](../examples/custom-loss) shows all four on generated data: `go run ./examples/custom-loss`.

## Losses for regression

| Loss | Learns | Gradient | Use it for |
| --- | --- | --- | --- |
| `nn.SquaredError{}` | the mean | y − t | the default; the same network bit for bit as no loss |
| `nn.AbsoluteError{}` | the median | ±1 | targets with heavy outliers |
| `nn.Huber{Delta: d}` | between mean and median | y − t up to d, then ±d | noise plus some outliers |
| `nn.Quantile{Levels: …}` | a quantile per output | −α below the target, 1 − α above | prediction intervals, risk limits |
| `nn.Gaussian{Beta: b}` | mean and variance | (μ − t)/σ² and ½(1 − (μ − t)²/σ²) | how sure the network is, per record |

```go
_, err := nn.Fit(ctx, net, train, val, nn.FitConfig{
	Loss:     nn.Huber{Delta: 0.5}, // squared up to 0.5, linear beyond
	Patience: 10,
})
```

The training loss in `History`, the validation loss and early stopping all use the loss of `FitConfig.Loss`, so the best epoch is the best one for that loss. `Fit` checks the loss before it starts: a negative `Delta`, a quantile level outside (0, 1), more levels than outputs or an odd number of outputs for `nn.Gaussian` are an error.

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

### Mean and variance

`nn.Gaussian` is the negative log-likelihood of a normal distribution. A network with 2·k outputs predicts k means and, in the second half, k log-variances s; the target has k values. The predicted standard deviation is exp(s/2), and μ ± 1.28·σ is an 80 % interval. Unlike two quantiles it is one distribution, so the bounds cannot cross, and σ can weight a prediction or decide when to ask a person:

```go
net, _ := nn.New(nn.Config{Inputs: 1, Hidden: []int{32}, Outputs: 2, OutputActivation: nn.Linear, HiddenActivation: nn.Tanh})
_, err := nn.Fit(ctx, net, train, val, nn.FitConfig{Loss: nn.Gaussian{}, Patience: 20}) // train.Y holds one value per record
p, _ := net.Predict(x)
mu, sigma := p[0], math.Exp(p[1]/2)
```

On noise that grows with x from 0.18 to 0.82, the learned σ is 0.180, 0.503 and 0.792 where the true one is 0.180, 0.500 and 0.820, and μ ± 1.28σ covers 79.4 % of new records (the test requires 75 % to 85 %). The log-variance is clamped to ±30, so a target the network fits exactly cannot drive it to −∞.

The plain likelihood divides the error of the mean by σ², so where the noise is large the mean learns slowly. `Beta` between 0 and 1 weights every record by σ^(2β) (β-NLL, Seitzer et al. 2022): 0 is the plain likelihood, 0.5 a common choice, 1 learns the mean like squared error. The mean is then more precise, but the variance tends to come out small (76.3 % coverage at 0.5 in the same test), and the losses `Fit` reports are weighted too. Check the coverage on new data before you trust the intervals.

## In model, auto and the command line

`model` standardizes the target of a regression network, so the losses there are in standard deviations of the target. `model.Config.Fit.Loss` takes the losses with one output:

```go
m, _, err := model.Train(ctx, records, model.Config{
	Target: "price", Task: nn.Regression,
	Fit:       nn.FitConfig{Loss: nn.Huber{Delta: 1}}, // squared up to one standard deviation
	Intervals: []float64{0.1, 0.9},                    // and an 80 % interval
})
p, _ := m.Predict(record) // p.Value, p.Interval.Low, p.Interval.High
```

`Config.Intervals` gives the network two more outputs, trained with the pinball loss of the two levels next to the value, which keeps its own loss. `Prediction.Interval` is in the units of the target, with `Low ≤ High`. On 3,000 records with noise that grows from 0.2 to 1.7, the 80 % interval covers 80.8 % of new records, 0.97 wide where the noise is small and 4.02 where it is large (true 0.77 and 4.10). With 5 % of the targets 20 to 30 too high, a network with Huber lands 0.30 from the true function, one with squared error 1.22.

`model.Train` rejects a loss for classification (cross-entropy), for trees and linear models, and `nn.Gaussian` or several quantile levels, which need more outputs than a model with one value has; use `Intervals` for a range. Models with intervals cannot be exported to ONNX or learn online (`serve -learn`) yet.

`auto.Fit` counts the outliers of a regression target: values more than 4.5 robust standard deviations (1.4826 times the median absolute deviation) from the median. From 1 % on and with the metric MAE, every network also competes with Huber, its delta 1.345 robust standard deviations, as the `+huber` row right after it (see [auto](auto.md#outliers)). On the command line: `gopher-learn train -loss huber=1 -interval 0.8`, and `predict` writes the columns `low` and `high`.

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

## Saving the optimizer

Momentum and Adam learn as they train: velocities, moments and the number of steps per parameter. A training loop that stops and starts again (a service that restarts, an agent that trains for days) loses them with a new optimizer, and Adam then takes the large first steps of a new training on a network that is already trained. `nn.MarshalOptimizer` returns the state of SGD, Momentum and Adam as JSON, `nn.UnmarshalOptimizer` restores and checks it; `persist.SaveOptimizer` and `persist.LoadOptimizer` write it as a file like every other kind. Nothing is saved unless you call them: a network saved alone trains on with a new optimizer, as before. The model files of `model` and the networks on a device never hold an optimizer.

```go
if err := persist.SaveNetwork("policy.json", policy); err != nil {
	return err
}
if err := persist.SaveOptimizer("policy-adam.json", opt); err != nil {
	return err
}
// after the restart
policy, _ := persist.LoadNetwork("policy.json")
opt, _ := persist.LoadOptimizer("policy-adam.json")
```

Saved after 10 of 20 steps and restored, the network trains to the same weights bit for bit as without the break (tested for SGD, Momentum and Adam, with layer normalization).

Why it matters: Adam divides every step by the root of its second moment, and a new Adam has none yet, so its first steps move every parameter by about the learning rate, however small the gradient. On a network trained 3,000 steps (2-32-16-1, sin x · cos y, mean squared error 0.00021, learning rate 0.003), the worst loss of the next 20 steps is:

| Going on with | Worst loss of the next 20 steps |
| --- | ---: |
| the restored Adam | 0.00037 |
| a new Adam | 0.02734 (74 times as high) |

The test requires at least 5 times. Over 9 runs (learning rates 0.001 to 0.01, three seeds each) the worst loss with a new Adam was 4 to 56 times as high as with the restored one, and it took about 100 steps to catch up. SGD has no state, so it makes no difference there.

That target has no noise, which makes the jump as large as it gets. On data of gopher-learn-data, the same network (two hidden layers of 32 and 16, Adam, 20 epochs, then saved to files, loaded and trained 5 more epochs) shows how much it depends on how well the network already fits:

| Data | Learning rate | Loss before | Worst of the first 10 steps, restored | with a new Adam |
| --- | ---: | ---: | ---: | ---: |
| `regression/friedman1.csv` | 0.003 / 0.01 | 0.047 / 0.057 | 0.049 / 0.057 | 0.057 / 0.071 (1.2×) |
| `wine-quality/winequality-red.csv` | 0.003 / 0.01 | 0.610 / 0.579 | 0.600 / 0.565 | 0.589 / 0.564 (1.0×) |
| `classification/spirals.csv` | 0.003 / 0.01 | 0.0044 / 0.0006 | 0.0044 / 0.0006 | 0.0073 / 0.0162 (1.7×, 28×) |
| `classification/activity.csv` | 0.003 / 0.01 | 0.052 / 0.058 | 0.052 / 0.059 | 0.056 / 0.067 (1.1×) |

(Mean squared error of the standardized target, cross-entropy for the classes, on 20 % held-out records.) A network that has learned its data almost perfectly (the spirals) is thrown back far; on noisy data the steps of the new Adam disappear in the noise, and after one epoch both are equally good. On all four sets the training restored from the files gave the same network bit for bit as training without a break. The state of Adam was 31 to 51 KB here, about 2.3 times the file of the network. Save the optimizer together with the network it trains: its state is per parameter, and a parameter whose size does not match starts afresh. Optimizers of your own cannot be saved (an error that wraps `errors.ErrUnsupported`). `service` saves the state with every snapshot if you switch on `Config.SnapshotOptimizer` (see [production online learning](service.md#nfr-03-snapshots-and-auto-rollback)); `online` needs none, since every iteration trains with a new optimizer.

## Performance

`TrainBatchGradient` takes the same path as `TrainBatchWith`: no allocation per step, and the same speed within the noise of a benchmark (`BenchmarkTrainBatchGradient32` against `BenchmarkTrainBatch32`). `InputGradients` costs less than a training step (on a batch of 32 inputs of an MNIST-sized network 0.55 ms against 0.77 ms on an Apple M1) and allocates its result.

## Limits

- `model`, `auto` and the command line use the losses for regression networks only; trees and linear models keep theirs.
- Models with `Intervals` cannot be exported to ONNX, learn online (`serve -learn`) or be members of an ensemble yet.
- Only the built-in optimizers can be saved; `online` starts every iteration with a new one and saves none.
- A loss for a softmax output that is not cross-entropy goes through the Jacobian of softmax. For cross-entropy keep the built-in loss: it is exact for probabilities near 0.
- The losses are summed over the outputs. For outputs on different scales, scale the targets first (as `model` does).
