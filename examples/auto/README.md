# Automatic model choice

Lets [`auto.Fit`](../../docs/auto.md) choose the encoding and the model for seven differently structured data sets and shows that a different kind of model wins each time, and why. The data is generated in memory, so no data files are needed.

```
go run .          # one line and the reason per data set
go run . -report  # the full report with every candidate
```

Output (latencies depend on the machine):

```
linear relation      linear     linear   rmse 0.3032, 331 bytes, 114ns per prediction
  Chose linear (linear regression, rmse 0.3032): the best score, and no simpler model is within one standard deviation of it.
business rules       trees-s    trees    accuracy 0.9643, 27441 bytes, 400ns per prediction
  column city: string-dictionary (best of 2 encodings), 5 feature(s)
  column job: string-tfidf (best of 5 encodings), 3 feature(s)
  Chose trees-s (up to 50 trees of depth 3, accuracy 0.9643): the best score, and no simpler model is within one standard deviation of it.
spirals              network-l  network  accuracy 0.9993, 47886 bytes, 1.067µs per prediction
  Chose network-l (network, hidden layers of 64 and 32, accuracy 0.9993): the best score, and no simpler model is within one standard deviation of it.
clusters, goal size  linear     linear   accuracy 0.9997, 1317 bytes, 414ns per prediction
  Chose linear (logistic regression, accuracy 0.9997): the best score, and no model within 1 % of it is smaller.
rare class           linear     linear   balanced-accuracy 0.8771, 1143 bytes, 531ns per prediction
  Chose linear (logistic regression, balanced-accuracy 0.8771): the best score, and no simpler model is within one standard deviation of it.
text and numbers     trees-m    trees    accuracy 0.839, 175126 bytes, 3.902µs per prediction
  column text: string-tfidf (best of 4 encodings), 660 feature(s)
  column days: numeric (best of 2 encodings), 1 feature(s)
  trees-l (accuracy 0.8433) is 0.51 % better than trees-m (0.839), within one standard deviation, but more complex and 5.4× larger; chose trees-m, up to 200 trees of depth 5 (goal balanced).
missing values       linear     linear   accuracy 0.974, 790 bytes, 249ns per prediction
  70 missing numbers filled with the median of their column
  network-s (accuracy 0.977) is 0.31 % better than linear (0.974), within one standard deviation, but more complex and 5.7× larger; chose linear, logistic regression (goal balanced).
```

A linear relation goes to linear regression, rules on numbers and categories to small trees, the curved spirals to a network, separable clusters with the goal Size to the 1 KB logistic regression, and a data set with a rare class is scored with balanced accuracy. Free text next to numbers gets a word encoding (TF-IDF) instead of character n-grams, and the missing numbers of `loading/missing-values.csv` are filled with the median of their column.
