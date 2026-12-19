# Models

A `model.Model` takes you from raw records to predictions. It bundles everything that a trained network needs in production:

- the **columns** it reads and how each one is turned into features,
- the **encoders** for text columns (categories, tags, short phrases),
- the **scaler** for the numeric features (numbers, dates, durations, yes/no, levels and number lists), fitted on the training data,
- for regression, the **target scaler** that maps predictions back to the original units,
- the trained **network** or, with `Config.Learner: model.Trees`, the [gradient-boosted trees](gbdt.md), or with `model.Linear` a [linear or logistic regression](classic.md).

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

- **Gaps:** a format is only taken for a column with empty values when `Config.Impute` is on, because otherwise every gap would be an error; without it such a column stays text, as plain numbers with gaps stay numbers and must be imputed.
- **What was read:** `Column.Format` writes the format for people (`DD.MM.YYYY hh:mm`, `decimal comma, unit €`); `gopher-learn train` prints it next to every input.
- **One format per column.** The date layout (`Column.Layout`), the decimal separator and the unit (`Column.Decimal`, `Column.Unit`) are found from all values and stored in the model; a value in another format is an error (`ErrInvalid`); with `Config.Impute`, `NA` and the like count as missing.
- **Day or month first:** `03/04/2026` is read day first (3 April) unless a value such as `12/31/2026` shows the month comes first.
- **Comma or point:** when every comma is followed by three digits (`1,200`), it separates thousands, unless the column also holds numbers of 1000 or more without separator or the unit is `%` or `‰`; a group of thousands never starts with 0 (`0,500` is a decimal comma).
- **Units** are recognized from a fixed list (currencies, percent, length, mass, volume, data sizes, speed, temperature, electrical units and a few more), currencies also before the number; every value of a column has the same unit or none. So codes such as `A12`, `ID-1001`, versions (`1.2.3`), IP addresses and phone numbers stay text.
- **Clock values** such as `1:15:00` are a time of day unless an hour exceeds 23 or the column name says duration (`duration`, `dauer`, `elapsed`, `runtime`, …).
- **Orders:** a column is `Ordinal` when all its values (at least two different ones) are levels of one known order; the whole order is stored in `Column.Levels`, so `very high` works in a prediction even if training only saw `low` to `high`. A level outside the order is an error. For other orders, `Config.Levels: map[string][]string{"tier": {"bronze", "silver", "gold"}}` sets them (lowest first) and makes the column `Ordinal`; setting `Kinds` to `Ordinal` without levels needs a known order.
- **Lists of numbers** are `Vector` columns of `Column.Size` numbers; a list of another length is an error. Text lists (`a; b`) are tags, not vectors.
- **Not recognized automatically:** Unix timestamps (they look like any large number and stay numbers), mixed units in one column (`5 kg`, `300 g`) and numbers lists with decimal commas.

`Config.Kinds` sets the kind; the format is then still detected. A date, duration, boolean, ordinal or vector column makes a model that `onnx.Model` cannot export.

### Missing values

By default a missing value in a column that is not text (number, date, duration, yes/no, level or list) is an error. With `Config.Impute`, empty fields and the values `NA`, `N/A`, `NaN`, `null`, `None` and `?` (any case, see `model.IsMissing`) count as missing: they are filled with the median of the column in the training data, and every column that has missing values there gets an indicator feature right after its value (1 if the value was missing, 0 otherwise), so the model can learn from the gap itself. A vector gets the median of every position (`Column.Fills`). The model keeps the fill value of every column that is not text (`Column.Fill`, `Column.Fills`, `Column.Indicator`) and applies it when it predicts, also to columns that had no gaps in training. Missing text is always allowed and encodes to zeros. `auto.Fit` always imputes; on the command line, `gopher-learn train -impute`.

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

Models are stored with `persist.SaveModel` / `persist.WriteModel` as a JSON document of kind `model` in format version 2. Version 1 files (networks, data sets, online learners and encoders written by gopher-learn 0.4) stay readable. `persist.LoadModel` validates that encoders, scaler and the learner (network, trees, linear or logistic regression) fit together and rejects inconsistent files.
