# Automatic model choice

Which model fits your data: a linear model, gradient-boosted trees or a network, and how large? And how should text, codes and gaps in the data be turned into features? `auto.Fit` finds out. Give it raw records and a goal: the most accurate model, the smallest or fastest one that is about as good, or the simplest one that is about as good. It chooses the encoding of every column, trains every kind of model in several sizes, compares them fairly and returns the best fit as a normal `model.Model`, encoders included, with a report that explains the choices.

```go
records, err := model.LoadRecords("houses.csv")
if err != nil {
	return err
}
m, report, err := auto.Fit(ctx, records, auto.Config{
	Target:     "price",
	Goal:       auto.Balanced,        // Accuracy, Speed, Size or Balanced (default)
	MaxSize:    64 << 10,             // optional hard limits: bytes of the saved model …
	MaxLatency: 5 * time.Microsecond, // … time per prediction …
	Budget:     time.Minute,          // … and time for the whole search
})
if err != nil {
	return err
}
fmt.Print(report)
err = persist.SaveModel("model.json", m) // serve, export to ONNX or explain it like any model
```

On the command line:

```
gopher-learn auto houses.csv -target price -goal size -budget 1m -max-size 64KB
```

## What competes

| Candidate | Model | Rank |
| --- | --- | ---: |
| `linear` | linear regression (regression) or logistic regression (classification) | 0 |
| `trees-s` | gradient-boosted trees, up to 50 trees of depth 3 | 1 |
| `trees-m` | up to 200 trees of depth 5 | 2 |
| `network-s` | network with one hidden layer of 16 | 3 |
| `network-l` | network with hidden layers of 64 and 32; needs at least 1,000 rows | 4 |
| `trees-l` | up to 800 trees of depth 8, learning rate 0.05; needs at least 300 rows | 5 |

The rank orders the candidates from simple to complex; the goal Balanced prefers a lower rank. Trees and networks stop early on a validation part of their training data. `Config.Learners` restricts the competition, for example to `[]model.Learner{model.Linear, model.Trees}`.

## Formats and IDs

Text columns often hide something else. `auto.Fit` reads them like [`model.Train`](model.md#formats-in-text): dates and times (`14.03.2026 08:30`, `2026-03-14T08:30:00Z`, `08:30`) become the days since the first date, month, day, weekday, weekend and hour, also as points on a circle; durations (`35 min`, `1:30:00`, `PT1H30M`) seconds; yes/no words (`ja`/`nein`, `true`/`false`) 1 or 0; formatted numbers (`1.234,56`, `12 %`, `€ 9,99`, `2,5 kg`) numbers; lists of numbers such as embeddings (`[0.12, -0.5, 0.33]`) one feature per position; levels of a known order (`low`/`medium`/`high`, `S`/`M`/`L`, `never` … `always`) their position, and tag lists (`billing; login`) one feature per tag. A format is taken only when every value that is not missing fits it. `Config.Levels` sets orders that are not known, such as `bronze`, `silver`, `gold`.

Columns that cannot help are left out: a column with a single value or none, text without spaces whose values are almost all different (order numbers, UUIDs, user names), and running numbers (whole numbers, all different, without gaps). Set the kind of such a column in `Config.Kinds`, its levels in `Config.Levels` or its encoder in `Config.Encodings` to keep it. The report says what it read and what it left out:

```
data:   4000 rows, 3 numeric, 1 date, 1 duration and 1 boolean columns, 204 missing values, classification with 2 classes (balanced)
        read as: discount (numeric, decimal comma, unit %), express (boolean), ordered (date, D.M.YYYY hh:mm), packing (duration), price (numeric, decimal comma, unit €), weight (numeric, decimal comma, unit kg)
        left out: nr (a running number, like an ID), order (every value is different, like an ID), shop (a single value)
        204 missing values outside text columns are filled with the median of their column, plus an indicator feature
```

On these orders of an online shop (`synth.OrdersRecords`: late on weekends, at night or when heavy and not express, 3 % of the labels flipped), the chosen model reaches 0.969 on 1,000 held-out orders; with the same columns read as text it reaches 0.900. On support tickets with a priority, a customer size and experience, a tier in a custom order, tag lists and an embedding of 8 numbers (`synth.TicketsRecords`), it reaches 0.932 on 1,000 held-out tickets, and 0.733 with the levels and the embedding read as text and the tags split into words.

## Encoding

Before the models compete, `auto.Fit` decides how every column becomes features. It tries the encodings that suit the column and keeps the one that separates the data best:

| Column | Encodings tried |
| --- | --- |
| text with at most 200 distinct values | `string-dictionary` (one feature per value) |
| text with several words, at most 2,000 distinct words | `string-split-dictionary` (one feature per word) |
| text with several words | `string-tfidf` (words weighted by how rare they are, at most 1,000) |
| text with several words or more than 200 distinct values | `string-hashing` (words hashed into 256 features, no vocabulary) |
| any text | `string-ngrams` (character trigrams, at most 100; robust to typos) |
| tag lists (`go; ml`) | `string-tags` (one feature per tag), besides the encodings above |
| levels of a known order | `ordinal` (one feature, the position) or `categories` (one feature per level) |
| whole numbers with 3 to 30 distinct values | `numeric` or `categories` (one feature per code, like 1 = red, 2 = green) |

Other numeric columns stay numbers, dates, durations, yes/no and lists of numbers have their features, and a column with only one suitable encoding gets it without a comparison. The encodings are compared like the models: cross-validated on the same folds, with up to 3,000 rows, by two quick probes, logistic or linear regression and small trees (`trees-s`). An encoding scores as well as the better probe does with it. The encoding with the best score wins; among those within one standard deviation of it, the one with the fewest features. Columns are decided one after another, text columns first, each with the choices made so far.

**Missing values:** empty fields and the values `NA`, `N/A`, `NaN`, `null`, `None` and `?` (any case) count as missing (`model.IsMissing`). A missing value of a column that is not text is filled with the median of the column (of every position, for a list of numbers) in the training part of each fold; a column with missing values gets an indicator feature (1 if the value was missing), so a model can learn from the gap itself. The final model does the same when it predicts, for every column that is not text (`model.Config.Impute`). Missing text encodes to zeros.

`Config.Encodings` fixes the encoder of a text column (`encoders.Automatic` uses the heuristic of the encoders package), and a column whose kind is set in `Config.Kinds` (other than `model.Categorical`) or whose levels are set in `Config.Levels` keeps it: a numeric or ordinal column is then not tried as categories.

On customer reviews, short texts of random words with a price and a delivery time (`synth.ReviewsRecords`), the words decide the class:

```
data:   4000 rows, 2 numeric and 1 categorical columns, 0 missing values, classification with 2 classes (balanced)
encode: compared with linear and trees-s on 3000 rows

   column  encoding                 features  accuracy         probe   status
*  text    string-split-dictionary  660       0.8293 ± 0.0078  linear  chosen
   text    string-tfidf             660       0.8263 ± 0.012   linear
   text    string-hashing           256       0.738 ± 0.011    linear
   text    string-ngrams            100       0.728 ± 0.016    linear
*  days    numeric                  1         0.8293 ± 0.0078  linear  chosen
   days    categories               10        0.8243 ± 0.0092  linear
```

The chosen model reaches 0.86 on 1,000 held-out reviews; with the heuristic of the encoders package (character n-grams, because the texts have too many distinct words for a dictionary) the model `auto.Fit` chooses reaches 0.69.

## How it decides

1. **Profile the data:** rows, columns by kind and format, missing values, the task (a target whose values are all numbers with more than 20 distinct values is regression; set `Config.Task` to override) and the class balance. The metric is balanced accuracy when the rarest class has less than half of an even share, accuracy for other classification and RMSE for regression; `Config.Metric` overrides it. Candidates that cannot win on so few rows are dropped.
2. **Encode:** read formats, leave out IDs, choose the encoding of every column and fill missing values, as described in [Formats and IDs](#formats-and-ids) and [Encoding](#encoding).
3. **Fair comparison:** every candidate is cross-validated on the same stratified folds (`Config.Folds`, default 5). Each fold trains with `model.Train` on the training part only, so encoders and scalers never see the test part.
4. **Successive halving:** with enough rows, all candidates first train on a third or a ninth of the data (at least 500 rows). After each round, the best third and every candidate close to the best (within twice the tolerance plus the standard deviations) move on; the last round uses all rows. Cheap models that are about as good survive for the goals that prefer them.
5. **Measure:** for every candidate of the last round, the score (mean and standard deviation over the folds), the size of the saved model in bytes, the time to predict one raw record (measured, the fastest of three runs) and the estimated training time on all rows.
6. **Choose by goal:** the hard limits `MaxSize`, `MaxLatency` and `MaxTrainTime` filter first. Then:
   - **Accuracy:** the best score.
   - **Size:** the smallest model whose score is within `Config.Tolerance` (default 1 %, relative to the best score) of the best.
   - **Speed:** the fastest model within the tolerance. Latencies within a factor of 1.5 count as equal, and the smaller of those wins, so timing noise cannot flip the choice.
   - **Balanced:** the model of the lowest rank whose score is within one standard deviation (over the folds) of the best.
7. **Final fit:** the winner is trained on all records with the chosen encodings and returned as a `model.Model`.

## The report

```
data:   3000 rows, 2 numeric and 2 categorical columns, 0 missing values, classification with 2 classes (balanced)
search: metric accuracy, goal balanced, 5 folds, rows per round 1000 → 3000, 691ms

   candidate  model                                accuracy                   size      latency  training  pareto  status
   linear     logistic regression                  0.806 ± 0.028 (1000 rows)  -         -        15.93ms           pruned after 1000 rows
*  trees-s    up to 50 trees of depth 3            0.9717 ± 0.012             26.0 KB   533ns    26.41ms   yes     chosen
   trees-m    up to 200 trees of depth 5           0.9737 ± 0.0076            58.8 KB   510ns    30.33ms   yes
   network-s  network, hidden layer of 16          0.9507 ± 0.011             5.2 KB    664ns    80.85ms   yes
   network-l  network, hidden layers of 64 and 32  0.9527 ± 0.01              57.5 KB   1.96µs   406.67ms
   trees-l    up to 800 trees of depth 8           0.9733 ± 0.0075            135.2 KB  845ns    46.97ms

trees-m (accuracy 0.9737) is 0.21 % better than trees-s (0.9717), within one standard deviation, but more complex and 2.3× larger; chose trees-s, up to 50 trees of depth 3 (goal balanced).
```

A candidate is on the **Pareto front** when no other one is better in score, size and latency at once. The report is also data: `report.Results`, `report.Chosen()`, `report.Reason` and `report.Profile`, and it marshals to JSON.

## Which model wins

The [example](../examples/auto) and the quality tests run `auto.Fit` on differently structured data, all generated in memory:

| Data | Winner (goal Balanced unless noted) | Why |
| --- | --- | --- |
| linear relation with noise | linear regression | nothing is better |
| loan decisions from rules on numbers and categories | small trees | axis-aligned rules are what trees model; larger trees are not clearly better |
| `classification/spirals` | network 64-32 | smooth curved boundaries; 0.9993 against 0.9947 for the best trees |
| `classification/blobs`, goal Size | logistic regression | separable clusters, 1 KB |
| `classification/imbalanced` | logistic regression | metric balanced accuracy, because one class is rare |

On Friedman #1 (`regression/friedman1`), a smooth nonlinear function, the small network wins on a few thousand rows and trees (`trees-m`) on all 20,000.

## On gopher-learn-data

Every file of [gopher-learn-data](https://github.com/breskos/gopher-learn-data) with its full number of rows, goal Balanced, 5 folds, 12 cores (Apple silicon); the time covers the whole of `auto.Fit`:

| Data set | Rows | Encoding chosen | Winner | Score | Time |
| --- | ---: | --- | --- | ---: | ---: |
| classification/blobs | 20,000 | | linear | accuracy 0.9997 | 8.4 s |
| classification/imbalanced | 50,000 | | linear | balanced accuracy 0.889 | 6.9 s |
| classification/spirals | 10,000 | | network-s | 0.9997 | 4.0 s |
| classification/high-dim (200 columns) | 10,000 | | linear | 0.941 | 13.5 s |
| classification/predictive-maintenance | 20,000 | | trees-s | 0.974 | 4.7 s |
| classification/activity | 30,000 | | linear | 0.981 | 6.5 s |
| classification/wifi-localization | 20,000 | | linear | 0.993 | 4.2 s |
| regression/friedman1 | 20,000 | | trees-m | RMSE 0.0306 | 3.8 s |
| regression/unscaled | 20,000 | | network-l | 0.0234 | 3.3 s |
| regression/run-to-failure | 20,000 | | trees-m | 0.0302 | 3.6 s |
| regression/air-quality-calibration | 8,760 | hour, month: numeric | network-s | 0.0095 | 1.4 s |
| regression/smart-meter | 17,520 | hour, month, weekday: numeric | trees-s | 0.0603 | 2.2 s |
| online/* (7 streams, as batch data) | 16,128–100,000 | codes: numeric | linear, trees-s/m, network-s | | 2.3–11.2 s |
| service/offers | 40,000 | codes: numeric | trees-s | accuracy 0.814 | 6.0 s |
| service/deliveries | 40,000 | codes: numeric | trees-m | RMSE 7.91 | 5.8 s |
| text/intents | 10,000 | text: string-ngrams | linear | accuracy 1.0 | 23.2 s |
| loading/semicolon | 1,000 | | linear | 0.962 | 0.1 s |
| loading/missing-values | 1,000 | 70 missing values filled | linear | 0.974 | 0.2 s |
| benchmark/large | 250,000 | | linear | 0.906 | 55.6 s |
| sonar | 208 | | trees-s | 0.827 | 0.1 s |
| wine-quality/red | 1,599 | | trees-s | RMSE 0.063 | 0.3 s |
| wine-quality/white | 4,898 | | trees-l | 0.065 | 0.9 s |
| dictionary (German questions) | 426 | text: string-tfidf (0.77; n-grams 0.71) | linear | accuracy 0.770 | 1.1 s |

The 30 files that load took 3 min 40 s together. `loading/sparse.svm` is a sparse LIBSVM file, which `model.Record` does not read. Hour, weekday and month columns are tried as categories and stay numbers, because the probes are as good with one feature as with up to 24. On the intents every text encoding is perfect, so the smallest wins. The streams are ordered and drift; `auto.Fit` treats them as batch data, which says nothing about online learning ([online](online.md)).


## Reproducibility and budget

The same seed (`Config.Seed`, default 1) gives the same folds, scores and choice on any number of cores (`Config.Workers`). Size and scores do not depend on the machine; latency and training time do, so the goal Speed and the limits `MaxLatency` and `MaxTrainTime` can decide differently on another machine when candidates are close to each other or to a limit.

`Config.Budget` bounds the search: when it runs out, the search stops and chooses among the candidates that finished the round with the most data. The report says so. The final training of the winner comes on top of the budget. Cancelling the context stops `Fit` with the context's error.

The budget also covers the comparison of the encodings; a column whose comparison did not finish gets the heuristic of the encoders package.

If no candidate meets the limits, or every candidate fails (for example on text in a column set to `model.Numeric`), `Fit` returns `auto.ErrNoModel` together with the report, which shows why for every candidate.

## Not included

- Ensembles of several models (stacking, voting) and automatic feature engineering.
- Tuning the winner beyond the predefined sizes: use [`tune`](selection.md) for networks.
- float32 networks: `model.Model` holds float64 networks. Convert the chosen network with `m.Network.Float32()` for small devices ([embedded](embedded.md)).
