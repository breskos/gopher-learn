# Boosted trees

Trains [gradient-boosted trees](../../docs/gbdt.md) on four synthetic data sets of [gopher-learn-data](https://github.com/breskos/gopher-learn-data/tree/main/synthetic) and compares them with linear and logistic regression on the same split. A part of the training data stops the boosting early.

```
go run .                                            # the data is generated in memory
go run . -data path/to/gopher-learn-data/synthetic  # or read from the files
```

Output:

```
classification/spirals.csv      accuracy  trees 0.998  linear 0.356  (300 rounds)
  most important: y 53 % x 47 %
classification/imbalanced.csv   macro-auc trees 0.980  linear 0.987  (33 rounds)
  most important: x1 22 % x2 22 % x5 19 %
regression/friedman1.csv        r2        trees 0.947  linear 0.724  (337 rounds)
  most important: x4 35 % x2 23 % x1 23 %
regression/unscaled.csv         r2        trees 0.967  linear 0.879  (200 rounds)
  most important: tiny 48 % medium 16 % large 13 %
```

The trees separate the spirals, which no linear model can, and find the nonlinear terms of Friedman #1; the most important features are the ones the data was generated from (x1–x5 for Friedman #1).
