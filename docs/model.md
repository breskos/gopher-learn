# Models

A `model.Model` takes you from raw records to predictions. It bundles everything that a trained network needs in production:

- the **columns** it reads and how each one is turned into features,
- the **encoders** for text columns (categories, tags, short phrases),
- the **scaler** for the numeric features (numbers, dates, durations, yes/no, levels and number lists), fitted on the training data,
- for regression, the **target scaler** that maps predictions back to the original units,
- the trained **network** or, with `Config.Learner: model.Trees`, the [gradient-boosted trees](gbdt.md), or with `model.Linear` a [linear or logistic regression](classic.md), or with `model.Forest` a forest of [Hoeffding trees](online-trees.md) that goes on learning record by record with `m.Learn(record)`.

All of it is saved and loaded as one file, so the code that serves predictions never has to repeat the preprocessing.

## Train

```go
records, err := model.LoadRecords("machines.csv") // first row names the columns
if err != nil {
	return err
}
m, history, err := model.Train(ctx, records, model.Config{
	Target: "status",
	Ignore: []string{"machine_id"},
})
if err != nil {
	return err
}
log.Printf("trained %d epochs, stopped: %s", len(history.Epochs), history.Stop)

if err := persist.SaveModel("model.json", m); err != nil {
	return err
}
```

`Train` does the following:

1. **Columns:** every column except the target and the ignored ones becomes an input, with the first kind that fits all its values (see [Formats in text](#formats-in-text)): `Numeric` for numbers, `Boolean` for yes/no, `Date` for dates and times, `Duration` for durations, `Numeric` again for formatted numbers such as `1.234,56` or `12 %`, `Vector` for lists of numbers, `Ordinal` for levels of a known order such as low/medium/high, otherwise `Categorical`. Override this with `Config.Kinds`, for example to treat a numeric postal code as a category, and set orders Train does not know with `Config.Levels`.
2. **Split:** `Config.ValidationRatio` (default 0.2) of the records are held out for validation, stratified by class.
3. **Fit the preprocessing on the training part only:** an encoder per categorical column (the `encoders` package picks tags, dictionary, split dictionary or n-grams from the data, or use `Config.Encodings`) and a scaler for the numeric features (`Config.Scale`, default `learn.Standardize`; `Config.NoScaling` turns it off). Regression targets are standardized as well.
4. **Train** a network with `nn.Fit`: one hidden layer of 32 neurons by default (`Config.Hidden`), Softmax output for classification, Linear output for regression, Adam, and early stopping with a patience of 10 epochs that keeps the weights of the best epoch. `Config.Fit` passes every other `nn.FitConfig` option through.

### Monotone constraints

With trees, `Config.Monotone` names the columns the prediction may only rise (+1) or only fall (-1) with:

```go
m, _, err := model.Train(ctx, records, model.Config{
	Target:   "approved",
	Learner:  model.Trees,
	Monotone: map[string]int{"income": +1, "debt": -1, "rating": +1},
})
```

Numeric, duration, boolean and ordinal columns can be constrained; a formatted number such as `52 000 €` and an ordinal such as `low/medium/high` work as their values. With `Impute`, the indicator of a missing value stays free. The interval trees of `Config.Intervals` get the same constraints. On loans whose approval rises with income and rating and falls with debt, the accuracy goes from 0.917 to 0.913, and no record with a higher income gets a lower probability. The method and more measurements are in [gbdt](gbdt.md#monotone-constraints).

### Categories in the trees

With trees, `Config.Categories: model.TreeCategories` hands every categorical column to the trees as one feature, the code of its category (`Column.Codes`, the 254 most frequent categories; rarer and unseen ones share one code, a blank value is missing), and the trees split by sets of categories ([gbdt](gbdt.md#categorical-splits)) instead of the features of an encoder. A column named in `Config.Encodings` keeps its encoder. It pays off for columns with many values such as machines, shops or users, whose effects have no order:

| gopher-learn-data | encoders | categories in the trees |
| --- | --- | --- |
| `regression/run-to-failure.csv`, 143 machines | RMSE 0.0290 | RMSE 0.0170 |
| `classification/activity.csv`, 30 users | accuracy 0.9937 | 0.9960, half the training time |
| `classification/predictive-maintenance.csv`, 40 machines | accuracy 0.9748 | 0.9735, half the training time |

On 120 machines with an effect each, R² rises from 0.44 to 0.99 with three features instead of 15. `auto.Fit` tries it as `trees-cats` when a text column has more than 10 values; on the command line, `gopher-learn train -learner trees -categories trees`. Such a model cannot be exported to ONNX, as no model with text columns can.

### Trees instead of a network

`Config.Learner: model.Trees` trains [gradient-boosted trees](gbdt.md) in step 4 instead of a network. Categorical columns are encoded as before, but numeric columns and the target are not scaled, because trees don't need it. `Config.Trees` passes the `gbdt.Config` options through, and the validation records stop the training early. On tabular data, trees are usually the stronger and faster choice; `model.ParseLearner("trees")` reads the choice from a flag or a config file.

```go
m, _, err := model.Train(ctx, records, model.Config{
	Target:  "status",
	Learner: model.Trees,
	Trees:   gbdt.Config{Trees: 300, MaxDepth: 6},
})
```

### Linear and logistic regression

`Config.Learner: model.Linear` trains a [linear regression](classic.md) for the task `nn.Regression` and a [logistic regression](classic.md) for `nn.Classification`. They are the fastest and smallest models and a strong baseline: if they come close to a network or trees, the data is mostly linear. The linear models standardize internally, so the features and the target are not scaled and the coefficients in `m.Linear.Weights` or `m.Logistic.Weights` are in the units of the features: first the features of the columns that are not text, in column order (one per number, nine for a date, one per position of a vector, each followed by its missing-value indicator), then the encoded categorical columns; `m.Encode` shows the vector. They have nothing to stop early, so they train on all records in their order: `Config.ValidationRatio` and `Config.Rand` don't change the result. `Config.Linear` and `Config.Logistic` pass the `linear.RegressionConfig` and `linear.LogisticConfig` options through, for example a ridge penalty.

```go
m, _, err := model.Train(ctx, records, model.Config{
	Target:  "price",
	Task:    nn.Regression,
	Learner: model.Linear,
	Linear:  linear.RegressionConfig{L2: 0.01},
})
```

`m.Learner()` tells which learner a trained or loaded model uses.

Set `Config.Task: nn.Regression` to predict a number. `Config.Rand` makes runs reproducible.

### Formats in text

CSV files and requests deliver text. Many columns hide numbers, dates, flags, orders or lists in it; `Train` recognizes them when **every** value that is not missing fits one format, and the model reads the same format when it predicts:

| Kind | Examples | Features |
| --- | --- | --- |
| `Boolean` | `yes`/`no`, `true`/`false`, `y`/`n`, `t`/`f`, `on`/`off`, `ja`/`nein`, `j`/`n`, `wahr`/`falsch` (any case) | 1 or 0 |
| `Date` | `2026-03-14`, `2026-03-14T08:30:00Z` (RFC 3339), `2026-03-14 08:30`, `14.03.2026`, `14.3.26`, `14/03/2026`, `03/14/2026`, `Mar 14, 2026`, `14 March 2026`, `14-Mar-2026`, RFC 1123, with or without time | days since the earliest training date, month, day, weekday (Monday 0), weekend, month and weekday on a circle (sine, cosine); with a time also the hour, on a circle too |
| `Date` (time of day) | `08:30`, `08:30:15`, `8:30 PM` | the hour, on a circle |
| `Duration` | `1:30:00` (hours may exceed 23), `PT1H30M` (ISO 8601), `1h30m` (Go), `2 days`, `36 hours`, `45min`, `1,5 Stunden`, `2 d 1 h` | seconds |
| `Numeric`, formatted | `1.234,56`, `12,5`, `1,200,000.50`, `1'234.50`, `(123)` (negative), `12 %`, `€ 1.234,50`, `$1,200`, `12.50 EUR`, `2,5 kg`, `1.5 GB`, `20 °C`, `230 V` | the number |
| `Vector` | `[0.12, -0.5, 0.33]`, `[1 2 3]`, `(1\|2\|3)`, `0.12;-0.5;0.33`, `52.52,13.40`: plain numbers with a decimal point, all lists of the same length (at least 2) | one feature per position |
| `Ordinal` | `low`/`medium`/`high` (also `very low` … `very high`, `critical`), `S`/`M`/`L`/`XL`, `small`/`medium`/`large`, `poor` … `excellent`, `never` … `always`, `strongly disagree` … `strongly agree`, `beginner` … `expert`, `first` … `tenth`, `niedrig`/`mittel`/`hoch`, `nie` … `immer`, `ungenügend` … `sehr gut` and a few more (any case) | the position in the order |
| `Categorical` with tags | `go; ml; web`, `action\|comedy`, `billing, login`: a separator in at least a tenth of the values, short parts (up to three words) that repeat in different combinations | one feature per tag (`encoders.StringTags`), chosen by the encoders package |
| `Email` | `max@firma.de`, `Anna.B@gmail.com` | the domain and the top-level domain (categories), whether the domain is a free mail provider (gmail.com, web.de, gmx.de, …); the rest of the address is dropped |
| `URL` | `https://shop.example.de/produkte/42?ref=7`, `http://example.com`, `www.test.org/kontakt` | the host (without `www.`), the top-level domain and the first segment of the path (categories), the depth of the path, https or not; the query is dropped |
| `IP` | `192.168.17.42`, `2001:db8::1`, `::ffff:8.8.4.4` | the network, the /24 of IPv4 or the /48 of IPv6 (a category), IPv6 or not, private or public |
| `Phone` | `+49 30 1234567`, `0049 (0)171 2345678`, `+1 (555) 010-0199`; with a name such as `phone`, `telefon`, `mobile` also `030 1234567` | the country calling code (`0` for national numbers) and the first three digits after it, roughly the area or mobile network (categories); the subscriber number is dropped |
| `PostalCode` | `D-10115`, `A-1010`, `CH-8001`; with a name such as `plz`, `zip`, `postal_code` also `10115`, `01067`, `SW1A 1AA` | the code, its first character (the region) and its first two (the area), as categories, so a code is never an amount |
| `Coordinates` | `52.52° N, 13.405° E`, `N 52.52 E 13.405`, `33.87°S, 151.21°E`; with a name such as `location`, `lat_lon`, `geo`, `standort` also `52.52, 13.405`, `[52.52, 13.405]`, `52,52; 13,405` | latitude and longitude in degrees and the point on the unit sphere (x, y, z), on which places on both sides of the date line are near |
| `Date` (Unix time) | with a name such as `created_at`, `timestamp`, `ts`, `updated`: `1773480000` (seconds), `1773480000.5`, `1773480000123` (milliseconds), all between 2000 and 2100 | the features of a date with time |
| `Numeric`, mixed units | `500 g`, `1,2 kg`, `0,8 t`; `250 ml`, `1,5 l`; `512 MB`, `2 GB`; `50 km/h`, `10 m/s`: units of one quantity, every value with its unit | the number in the base unit (g, m, l, bytes, W, Wh, V, A, Hz, m/s), `Column.Family` names the quantity |

- **Gaps:** a format is only taken for a column with empty values when `Config.Impute` is on, because otherwise every gap would be an error; without it such a column stays text, as plain numbers with gaps stay numbers and must be imputed.
- **What was read:** `Column.Format` writes the format for people (`DD.MM.YYYY hh:mm`, `decimal comma, unit €`); `gopher-learn train` prints it next to every input.
- **One format per column.** The date layout (`Column.Layout`), the decimal separator and the unit (`Column.Decimal`, `Column.Unit`) are found from all values and stored in the model; a value in another format is an error (`ErrInvalid`); with `Config.Impute`, `NA` and the like count as missing.
- **Day or month first:** `03/04/2026` is read day first (3 April) unless a value such as `12/31/2026` shows the month comes first.
- **Comma or point:** when every comma is followed by three digits (`1,200`), it separates thousands, unless the column also holds numbers of 1000 or more without separator or the unit is `%` or `‰`; a group of thousands never starts with 0 (`0,500` is a decimal comma).
- **Units** are recognized from a fixed list (currencies, percent, length, mass, volume, data sizes, speed, temperature, electrical units and a few more), currencies also before the number; every value of a column has the same unit or none, or every value has a unit of one quantity (mass, length, volume, data, power, energy, voltage, current, frequency, speed), which is converted to the base unit. So codes such as `A12`, `ID-1001` and versions (`1.2.3`) stay text.
- **Parts:** e-mail addresses, URLs, IP addresses, phone numbers and postal codes become several features: the text parts are encoded as categories, one feature for each of the 50 most frequent values (the others encode to zeros like unknown values), the flags and counts are numbers. A missing value gives zeros, like missing text.
- **Leading zeros:** whole numbers written with a leading zero (`01067`, `00042`, `0301234567`) are codes, not amounts: a column with such a value is text (or a postal code or phone number by its name), so the zero is kept and the codes get no order. Set `Config.Kinds` to `Numeric` to read them as numbers. A column whose zeros were already lost (`1067` next to `10115`, as spreadsheets write them) stays a number; the zeros are not added back, because four digits are a whole postal code in Austria or Switzerland.
- **Names decide** where plain numbers or lists could be something else: `10115` is a postal code only in a column named like one (`plz`, `zip`, `postal`, `postcode`, `postleitzahl`), `1773480000` a Unix time only in a column named like a time (`created_at`, `timestamp`, `ts`, `date`, `updated`, `zeit`, `datum`, …), `0301234567` a phone number only in a column named like one, and `52.52, 13.405` coordinates only in a column named like a place (`location`, `lat`, `lon`, `geo`, `gps`, `position`, `standort`, …) or written with `°` or N, S, E, W. Without such a name they stay numbers or lists; `Config.Kinds` sets the kind for any name.
- **Clock values** such as `1:15:00` are a time of day unless an hour exceeds 23 or the column name says duration (`duration`, `dauer`, `elapsed`, `runtime`, …).
- **Orders:** a column is `Ordinal` when all its values (at least two different ones) are levels of one known order; the whole order is stored in `Column.Levels`, so `very high` works in a prediction even if training only saw `low` to `high`. A level outside the order is an error. For other orders, `Config.Levels: map[string][]string{"tier": {"bronze", "silver", "gold"}}` sets them (lowest first) and makes the column `Ordinal`; setting `Kinds` to `Ordinal` without levels needs a known order.
- **Lists of numbers** are `Vector` columns of `Column.Size` numbers; a list of another length is an error. Text lists (`a; b`) are tags, not vectors.
- **Not recognized automatically:** lists of numbers with decimal commas, and units of different quantities in one column (`5 kg`, `3 m`).

`Config.Kinds` sets the kind; the format is then still detected. A date, duration, boolean, ordinal, vector, coordinates, e-mail, URL, IP, phone or postal code column makes a model that `onnx.Model` cannot export; a column with mixed units can be exported, its input is the number in the base unit.

### Ensembles

An ensemble combines models trained on the same records for the same target. `model.Vote` averages the class probabilities or values of its members, weighted; `model.Stack` feeds them to a meta model, logistic regression for classification and linear regression for regression, that learns how far to trust each member. The meta model must learn from out-of-fold predictions, made by models that did not see the record: members that memorize their training records look perfect on them, and a meta model fitted on those predictions trusts them too much. `model.TrainEnsemble` does it all:

```go
m, err := model.TrainEnsemble(ctx, records, model.EnsembleConfig{
	Method: model.Stacking, // or model.Voting
	Members: []model.Config{
		{Target: "price", Task: nn.Regression, Learner: model.Linear},
		{Target: "price", Task: nn.Regression, Learner: model.Trees},
	},
	Folds: 5, // out-of-fold predictions for the meta model
})
```

The result is a `model.Model` whose `Learner` is `model.Combined`: it predicts, evaluates, saves and loads like any other model, its `Columns` are those of all members, and `Ensemble` holds the members, the weights or the meta model. It is as large and as slow as its members together. `onnx.Model` refuses ensembles; export a member instead. `auto.Fit` builds its ensembles from the out-of-fold predictions of its search and combines them with `Ensemble.Combine` (see [auto](auto.md#ensembles)).

### Weights

`Config.Weight` names a column with the weight of every record: a record of weight 2 counts as two records, one of weight 0 as none. It is not an input, and its values must be numbers of at least 0. `Config.ClassWeights` multiplies the weight of every record by the weight of its class, for a class that is rare in the data but matters; `model.BalancedWeights(records, target)` returns weights inversely proportional to the class frequencies (n / (k · n_c)), so every class counts as much as the others:

```go
cfg := model.Config{Target: "label", Learner: model.Trees}
cfg.ClassWeights = model.BalancedWeights(records, "label") // e.g. fraud 12.5, ok 0.52
m, _, err := model.Train(ctx, records, cfg)
```

All learners use them: trees weight gradients, hessians and the loss, linear and logistic regression the squared errors and the log loss, networks the error of every record (`nn.Data.W`, `nn.TrainBatchWeighted`). Integer weights give the same model as duplicated records (tested, within 1e-9 for linear models). Without weights every model stays bit for bit as before. With 263 of 925 records of the rare class, balanced weights raise its recall from 0.61 to 0.81 and the balanced accuracy from 0.75 to 0.79; with one fraud in 25, `auto` reports that the balanced accuracy of its candidates rises from 0.50 to 0.70–0.79 (see [auto](auto.md#rare-classes)). The probabilities of a weighted model are then too high for the rare class; [calibration](#calibration) corrects them. The metrics in `evaluation` count every record once.

### Losses and intervals

A regression network learns the mean of the target with squared error. `Config.Fit.Loss` changes that: `nn.AbsoluteError{}` learns the median, `nn.Huber{Delta: 1}` keeps a few wrong targets from pulling the network towards them, `nn.Quantile{Levels: []float64{0.9}}` learns a quantile. `model` standardizes the target, so `Delta` is in standard deviations of the target. `Config.Intervals` adds the range that holds the target with the probability between two levels:

```go
cfg := model.Config{Target: "price", Task: nn.Regression, Intervals: []float64{0.1, 0.9}}
m, _, err := model.Train(ctx, records, cfg)
p, _ := m.Predict(record) // p.Value 412000, p.Interval.Low 371000, p.Interval.High 455000
```

A network gets two more outputs, trained with the pinball loss next to the value; trees (`Learner: model.Trees`) get two more tree models trained with the quantile loss of [gbdt](gbdt.md#quantiles) (`Model.Bounds`), with the settings of `Config.Trees`, so the point prediction stays the same as without intervals. An 80 % interval covers 80.8 % (network) and 79.2 % (trees) of new records in the tests and widens where the noise is larger; on `regression/uneven-noise.csv` of gopher-learn-data, whose noise grows sixteen-fold and is known for every row, trees cover 78.1 % and a network 83.1 %, with mean widths within 16 % of the true ones in both halves of the data. The levels are saved with the model (`Model.Intervals`). `Config.Fit.Loss` is for networks only (trees take `Config.Trees.Loss`, but leave it at squared error with intervals); classification and linear models reject both fields, and a model with intervals cannot be an ensemble member, exported to ONNX or learn online yet. `auto.Fit` gives the winner of a regression an 80 % interval and reports its coverage on the folds ([auto](auto.md#prediction-intervals)). The details and measurements for networks are in [custom losses](gradients.md#in-model-auto-and-the-command-line).

### Calibration

The scores of trees and networks are not probabilities: deep trees trained to the noise give 0.99 where 70 % are right, and weighted models overrate the rare class. `model.TrainCalibrated` trains the model and maps its scores to probabilities that match the observed frequencies, learned from out-of-fold predictions (for every fold of `CalibrationConfig.Folds`, default 5, a model trained on the others predicts it; calibrating on predictions of the records a model trained on would make it even more confident):

```go
m, err := model.TrainCalibrated(ctx, records, cfg, model.CalibrationConfig{Method: model.Platt}) // or model.Isotonic
```

| Method | How | When |
| --- | --- | --- |
| `model.Platt` | logistic regression on the log odds of every score, two parameters per class | few records, smooth distortions |
| `model.Isotonic` | non-decreasing step function (pool adjacent violators), linear between the steps | many records, any monotone distortion |

For two classes the second label is calibrated and the first gets the rest; for more, every class is calibrated against the others and the probabilities are scaled to sum to 1. On noisy data with 300 deep trees, calibration lowers the log loss of new records from 0.77 to 0.53 (two classes) and from 1.81 to 1.01 (three classes), and the calibration error of a class from 0.16 to 0.03. The model stores it in `Model.Calibration`, applies it in `Predict` and saves it. By default the label is the most probable class after calibration; with `Calibration.KeepLabels` it stays the label of the model before calibration, and only the scores change. `model.FitCalibration` fits a calibration on out-of-fold predictions you already have, for example those of an ensemble, and `Calibration.Apply` applies it to a prediction.

### Decision threshold

A binary classifier calls a record positive when its score is above 0.5. For a rare class that finds almost nothing, and many decisions need something else: at most 1 % false alarms, or a missed fraud that costs five times a false alarm. `model.ChooseThreshold` chooses the threshold on out-of-fold predictions:

```go
th, err := model.ChooseThreshold(records, oof, "label", m.Labels(), model.ThresholdGoal{
	Objective: model.MaxFalsePositiveRate, Value: 0.01, Positive: "fraud",
})
m.Threshold = th // fraud if its score is at least th.Value
```

| Objective | Threshold |
| --- | --- |
| `MaxF1` (default) | the best F1 of the positive class |
| `MaxBalancedAccuracy` | the best mean recall of both classes |
| `MinPrecision` | the most positives found with a precision of at least `Value` |
| `MaxFalsePositiveRate` | the most positives found with at most `Value` of the negatives called positive |
| `MinCost` | the lowest `CostFalsePositive` · false alarms + `CostFalseNegative` · missed positives |

`Threshold` also holds the precision, recall, false positive rate, F1 and balanced accuracy on the predictions it was chosen on. With a threshold, `Predict` sets the label by it; the scores stay as they are (calibrated, if the model is). Without `Positive` the threshold is for the rarer class. `onnx.Model` exports both calibrations and the threshold.

### Missing values

By default a missing value in a column that is not text (number, date, duration, yes/no, level or list) is an error. With `Config.Impute`, empty fields and the values `NA`, `N/A`, `NaN`, `null`, `None` and `?` (any case, see `model.IsMissing`) count as missing: they are filled with the median of the column in the training data, and every column that has missing values there gets an indicator feature right after its value (1 if the value was missing, 0 otherwise), so the model can learn from the gap itself. A vector gets the median of every position (`Column.Fills`). The model keeps the fill value of every column that is not text (`Column.Fill`, `Column.Fills`, `Column.Indicator`) and applies it when it predicts, also to columns that had no gaps in training. Missing text is always allowed and encodes to zeros. `auto.Fit` always imputes; on the command line, `gopher-learn train -impute`.

With trees, `Config.Gaps: model.TreeGaps` hands missing values to the trees instead: every feature of a missing value is NaN (`Column.Gaps`), and every split learns on which side such values go ([gbdt](gbdt.md#missing-values)). It implies `Impute` and needs no fill values and no indicators, so the model has fewer features, and it can be [exported to ONNX](interop.md#onnx-export), whose graph then takes NaN for a missing value (a model with indicators cannot). The quality is about the same as with the median and indicators, which trees use well too: R² 0.9712 against 0.9715 on sensor records whose temperature is missing mostly when it is hot, 0.9267 against 0.9274 on `regression/missing-values.csv` of gopher-learn-data (mean of three seeds). `auto.Fit` tries both (the candidate `trees-gaps`) when numbers have gaps; on the command line, `gopher-learn train -learner trees -gaps trees`.

### Training doctor

`Model.Diagnose(records, history)` checks a network model for typical mistakes, with the history `Train` returns: unscaled inputs, a learning rate too high, saturated or dead neurons, overfitting, imbalanced classes. `gopher-learn train` prints its findings and the layers of the network. See [Training doctor](doctor.md).

### Time series

`Config.Series` adds features from the past of every record (lags, windows and differences of chosen columns, the target among them), per entity and only from earlier records; the model then predicts with a `History` or `PredictSeries`. See [Time series](time-series.md).

## Predict

```go
m, err := persist.LoadModel("model.json")
if err != nil {
	return err
}
p, err := m.Predict(model.Record{"temperature": "91.5", "vibration": "2.1", "vendor": "acme"})
if err != nil {
	return err
}
fmt.Println(p.Label, p.Scores) // classification
fmt.Println(p.Value)           // regression, in the units of the target
```

A `model.Record` maps column names to raw values, exactly as they appear in the CSV file or arrive in a request. Columns the model does not use, including the target, are ignored.

| Input | Result |
| --- | --- |
| value of a column that is not text missing or empty | error, `errors.Is(err, model.ErrMissing)`, names the column; with `Config.Impute` the median of the column (also for `NA`, `?` and the like) |
| value that does not fit the column: not a number, `NaN` or infinite, another date layout or unit, an unknown level, a list of another length | error, `errors.Is(err, model.ErrInvalid)`, names the column and the expected format |
| categorical value or tag never seen in training | allowed, encodes to zeros |

`m.Encode(record)` returns the feature vector the network sees, which helps when debugging.

`m.Explain(record)` says how much every column contributed to the prediction: Shapley values that add up to it, exact for trees (TreeSHAP) and linear models, against the mean of the training features for networks and ensembles. See [Explainability](explain.md#one-prediction-modelexplain).

## Evaluate

```go
test, _ := model.LoadRecords("test.csv")
eval, err := m.Evaluate(test, 0) // threshold: largest regression error that counts as correct
if err != nil {
	return err
}
_ = eval.WriteSummaries(os.Stdout)
fmt.Printf("macro AUC %.3f\n", eval.MacroAUC())
```

## File format

Models are stored with `persist.SaveModel` / `persist.WriteModel` as a JSON document of kind `model` in format version 2. Version 1 files (networks, data sets, online learners and encoders written by gopher-learn 0.4) stay readable. `persist.LoadModel` validates that encoders, scaler and the learner (network, trees, linear or logistic regression) fit together and rejects inconsistent files. Since v0.15 a model also stores the mean of every encoded feature over its training records (`Model.Means`, for `Explain`) and, with intervals on trees, the quantile trees (`Model.Bounds`); models saved before load and predict as before.
