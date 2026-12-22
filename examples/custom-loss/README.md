# Custom losses and gradients

Trains networks with losses other than squared error, on generated data (no files needed). See [docs/gradients.md](../../docs/gradients.md) for the background.

1. **Outliers:** 800 measurements of a curve, one in ten of them 4 to 6 too high. Squared error is pulled towards the outliers; absolute error (`nn.AbsoluteError`) and Huber (`nn.Huber`) stay with the curve.
2. **Interval:** one network with two outputs learns the quantiles 0.1 and 0.9 (`nn.Quantile`) of a target whose noise grows with x, and is checked on 10,000 new records.
3. **Bandit:** a softmax policy chooses one of three offers for two kinds of visitors and learns from clicks only, with a policy gradient through `Network.TrainBatchGradient`.
4. **Saliency:** `Network.InputGradients` shows how strongly the prediction of a network reacts to each input.

```bash
go run ./examples/custom-loss
```

```
1. Outliers: 10 % of the targets are 4 to 6 too high
   squared error (default)  distance to the true curve 0.504
   absolute error           distance to the true curve 0.049
   Huber, delta 0.5         distance to the true curve 0.091

2. Interval: one network learns the quantiles 0.1 and 0.9
   78.5 % of 10,000 new records lie inside the 80 % interval
   x = 0.1: [ 0.02,  0.48], width 0.46 (true width 0.36)
   x = 1.0: [ 0.77,  1.95], width 1.18 (true width 1.28)
   x = 1.9: [-0.52,  1.44], width 1.96 (true width 2.20)

3. Bandit: a softmax policy learns from clicks (policy gradient)
   rounds   1 to  10: click rate 0.045
   rounds  11 to  30: click rate 0.072
   rounds  31 to 100: click rate 0.085
   rounds 101 to 400: click rate 0.086
   visitor A: offers shown with 0.00, 0.00, 1.00 (best: offer 2)
   visitor B: offers shown with 1.00, 0.00, 0.00 (best: offer 0)
   best possible click rate 0.085, random offers 0.047

4. Saliency: target 2·x1 + 0.3·x2, x3 is noise
   mean |∂prediction/∂x|: x1 2.02, x2 0.28, x3 0.00
```
