# Training doctor and report

A network that trains badly rarely says why. The training doctor looks at the data, the course of the training and the trained network for the typical mistakes, and gives a hint for each. `gopher-learn train` runs it after every network:

```text
network:
layer  inputs  outputs  activation  parameters
1      6       32       tanh        224
2      32      1        linear      33
257 parameters: 2.0 KB as float64, 1.0 KB as float32
19 epochs, the best was epoch 9: validation loss stopped improving
doctor: the training loss jumps: it rose in 10 of 19 epochs and ends at 18.52, 19.6 times its lowest; the learning rate is probably too high; lower it or use a schedule
doctor: 32 of 32 tanh neurons of layer 1 are saturated on almost every sample; they no longer learn; scale the inputs or lower the learning rate
```

That is `regression/unscaled.csv` of gopher-learn-data with `-rate 3`. With the default rate the doctor finds nothing.

## In Go

```go
m, h, err := model.Train(ctx, records, model.Config{Target: "label", Learner: model.Network})
findings, err := m.Diagnose(records, h) // the records as the network sees them
for _, f := range findings {
	fmt.Println(f.Check, f.Problem, f.Hint)
}
fmt.Print(m.Network.Summary())
```

`nn.Diagnose(network, history, data, names...)` does the same on an `nn.Network` and its `nn.Data`. The history may be nil to check before training. `Model.Diagnose` encodes and scales the records like the model and names the features by their column (`price`, `ordered[2]`).

## The checks

| Check | Finds | Hint |
| --- | --- | --- |
| `non-finite` | inputs with NaN or infinite values | fill or drop them (`Config.Impute`) |
| `unscaled` | features far from mean 0 and standard deviation 1 (standard deviation over 10, or a mean over 10 standard deviations) | standardize them (`learn.FitScaler`; `model.Train` does it) |
| `constant` | features that never change | leave them out |
| `imbalanced` | a class with less than half of an even share | measure balanced accuracy or F1, weight the classes |
| `diverged` | a loss that became NaN or infinite | lower the learning rate, scale, clip |
| `unstable` | a training loss that jumps: it ends more than halfway back up, or rises sharply in a third of the epochs | lower the learning rate |
| `stagnant` | a training loss that fell by less than 1 % | raise the learning rate, scale, check the targets |
| `overfitting` | a validation loss that rose by a fifth and a quarter of what it gained, while the training loss kept falling | dropout, a smaller network, more data |
| `not-converged` | training stopped at the epoch limit with the loss still falling by more than 1 % over the last 5 epochs | more epochs |
| `saturated` | a quarter or more of the sigmoid or tanh neurons of a layer near their limits on 95 % of the samples | scale, lower the learning rate |
| `dead` | a quarter or more of the ReLU neurons of a layer output 0 on every sample | lower the learning rate, He initialization |

A rise counts as a jump only if it is large compared with what the training gained, and a validation loss under 5 % of the first training loss counts as no overfitting. So noise on a loss close to 0 does not warn: on `classification/blobs.csv` (accuracy 0.9998) the doctor finds nothing. The neuron checks run on at most 2,000 samples.

No finding means none of these mistakes. It does not mean a good model; that is what the evaluation on test data is for.

## On the catalog

What `gopher-learn train -learner network` with the default settings reports on gopher-learn-data:

| Data set | Findings |
| --- | --- |
| `classification/blobs.csv`, `spirals.csv`, `regression/friedman1.csv`, `run-to-failure.csv` | none |
| `classification/imbalanced.csv` | `imbalanced`: class "pos" has 5.1 % of the samples, always predicting the other scores 94.9 % |
| `classification/high-dim.csv` | `overfitting`: the validation loss is lowest after the first epoch and rises from 0.17 to 0.27; 170 of its 200 features are noise |
| `auto/orders.csv` | `constant`: shop never changes; `overfitting` after epoch 16 |
| `regression/unscaled.csv` with `-rate 3` | `unstable`, `saturated` |

## HTML report

`gopher-learn train -report report.html` writes one HTML file with everything about the run: the model, rows and inputs, the quality on the test rows (a confusion matrix colored by the share of every actual class and the metrics of every class, or for a regression the predictions plotted against the actual values), the loss curves with the best epoch marked, the findings of the doctor and the layers of the network. `gopher-learn evaluate -report` writes the quality of a saved model on other data.

The file has no scripts and loads nothing: the plots are inline SVG, so it opens anywhere and can be attached to a ticket or mail. The loss axis is logarithmic, so that the first epochs do not flatten the rest. In Go, package `report` writes it:

```go
r := report.Report{Title: "orders", Evaluation: e, History: h, Network: m.Network, Findings: findings, Diagnosed: true}
err := r.WriteHTML(f)
```

## Summary

`Network.Summary()` lists the layers with their size, activation, parameters, dropout and layer norm, then the total, its size as float64 and float32, and the labels. `Network.Params()` returns the total.
