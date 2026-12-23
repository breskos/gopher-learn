# Automatic model choice

Lets [`auto.Fit`](../../docs/auto.md) choose the encoding and the model for nine differently structured data sets and shows that a different kind of model wins each time, and why. The data is generated in memory, so no data files are needed; the same records are in the folder [auto](https://github.com/breskos/gopher-learn-data/tree/main/synthetic/auto) of gopher-learn-data for `gopher-learn auto`.

```
go run .          # one line and the reason per data set
go run . -report  # the full report with every candidate
```

Output (latencies depend on the machine):

```
linear relation      linear     linear   rmse 0.3032, 402 bytes, 179ns per prediction
  Chose linear (linear regression, rmse 0.3032): the best score, and no simpler model is within one standard deviation of it.
business rules       trees-s    trees    accuracy 0.9643, 30902 bytes, 443ns per prediction
  column city: string-dictionary (best of 2 encodings), 5 feature(s)
  column job: string-tfidf (best of 5 encodings), 3 feature(s)
  Chose trees-s (up to 50 trees of depth 3, accuracy 0.9643): the best score, and no simpler model is within one standard deviation of it.
spirals              network-l  network  accuracy 0.9993, 47942 bytes, 1.14µs per prediction
  stacking (accuracy 0.9997) is 0.03 % better than network-l (0.9993), within one standard deviation, but more complex and 7.6× larger; chose network-l, network, hidden layers of 64 and 32 (goal balanced).
clusters, goal size  linear     linear   accuracy 0.9997, 1484 bytes, 600ns per prediction
  Chose linear (logistic regression, accuracy 0.9997): the best score, and no model within 1 % of it is smaller.
rare class           linear+w   linear   balanced-accuracy 0.9583, 1355 bytes, 698ns per prediction
  Chose linear+w (logistic regression, balanced class weights, balanced-accuracy 0.9583): the best score, and no simpler model is within one standard deviation of it.
text and numbers     voting     ensemble accuracy 0.8467, 1357658 bytes, 14.314µs per prediction
  column text: string-tfidf (best of 4 encodings), 660 feature(s)
  column days: numeric (best of 2 encodings), 1 feature(s)
  stacking (accuracy 0.8563) is 1.1 % better than voting (0.8467), within one standard deviation, but more complex and 1.0× larger; chose voting, vote of trees-l, network-s, linear (goal balanced).
missing values       linear     linear   accuracy 0.974, 906 bytes, 331ns per prediction
  70 missing values filled with the median of their column
  network-s (accuracy 0.977) is 0.31 % better than linear (0.974), within one standard deviation, but more complex and 5.2× larger; chose linear, logistic regression (goal balanced).
formats in text      trees-s    trees    accuracy 0.9612, 23780 bytes, 2.116µs per prediction
  column discount: numeric (best of 2 encodings), 1 feature(s)
  column discount: read as numeric, decimal comma, unit %
  column express: read as boolean
  column ordered: read as date, D.M.YYYY hh:mm
  column packing: read as duration
  column price: read as numeric, decimal comma, unit €
  column weight: read as numeric, decimal comma, unit kg
  column nr: left out, a running number, like an ID
  column order: left out, every value is different, like an ID
  column shop: left out, a single value
  154 missing values filled with the median of their column
  trees-m (accuracy 0.962) is 0.08 % better than trees-s (0.9612), within one standard deviation, but more complex; chose trees-s, up to 50 trees of depth 3 (goal balanced).
orders, tags, lists  linear     linear   accuracy 0.9367, 2531 bytes, 1.017µs per prediction
  column experience: ordinal (best of 2 encodings), 1 feature(s)
  column priority: ordinal (best of 2 encodings), 1 feature(s)
  column size: ordinal (best of 2 encodings), 1 feature(s)
  column tags: string-tags (best of 5 encodings), 8 feature(s)
  column embedding: read as vector, 8 numbers
  column experience: read as ordinal, beginner < intermediate < advanced < expert
  column priority: read as ordinal, low < medium < high < critical
  column size: read as ordinal, xxs < xs < s < m < l < xl < xxl < xxxl
  column tier: read as ordinal, bronze < silver < gold
  118 missing values filled with the median of their column
  voting (accuracy 0.9387) is 0.21 % better than linear (0.9367), within one standard deviation, but more complex and 77× larger; chose linear, logistic regression (goal balanced).
```

A linear relation goes to linear regression, rules on numbers and categories to small trees, the curved spirals to a network, separable clusters with the goal Size to the 1 KB logistic regression, and a data set with a rare class is scored with balanced accuracy and won by logistic regression with balanced class weights (`+w`). Free text next to numbers gets a word encoding (TF-IDF) instead of character n-grams, and a vote of trees, a network and a linear model wins there. The missing numbers of `loading/missing-values.csv` are filled with the median of their column. In orders of an online shop, the order time, packing time, price, discount, weight and express flag are read from text such as `14.03.2026 08:30`, `35 min`, `€ 12,50`, `12 %`, `2,5 kg` and `ja`, and the order number, a running number and a constant column are left out. In support tickets, the priority, customer size and experience are read as levels of an order, the tier in the order given by `Config.Levels`, the tags as one feature per tag and the embedding as eight numbers.
