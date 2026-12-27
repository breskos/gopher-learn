# A model in your own HTTP service

Most Go services that want a prediction already have a `net/http` server. This example shows the smallest way to add a model to one: load it once at start, share it between all requests, and answer with the prediction and the columns behind it. There is no sidecar, no second runtime and no model server; the service stays one binary.

```
go run .        # serve on :8080
go run . -demo  # send three payments to the handler and exit
```

```bash
curl -s localhost:8080/score -d '{"amount":"480","hour":"3","country":"ng","new_device":"yes","attempts":"3","account_days":"12"}'
```

Output of `-demo`:

```
POST /score {"amount":"23.50","hour":"14","country":"de","new_device":"no","attempts":"1","account_days":"1800"}
  200 {"risk":0.005,"reasons":[{"column":"hour","effect":-0.299},{"column":"country","effect":-0.292},{"column":"amount","effect":-0.234}]}
POST /score {"amount":"480","hour":"3","country":"ng","new_device":"yes","attempts":"3","account_days":"12"}
  200 {"risk":0.834,"reasons":[{"column":"amount","effect":2.668},{"column":"new_device","effect":0.864},{"column":"hour","effect":0.801}]}
POST /score {"amount":"lots","hour":"3","country":"ng","new_device":"yes","attempts":"3","account_days":"12"}
  422 model: invalid value: column "amount": "lots" is not a number
```

What the code does:

- **Load once.** `persist.LoadModel` reads the model at start. If the file does not exist yet, the example trains gradient-boosted trees on 20,000 generated card payments and saves them, so the next start only loads. In a real service the model comes from `gopher-learn train` or a training job, and the service only loads it.
- **Records are JSON objects of strings.** A `model.Record` is a `map[string]string`, the same as a row of the training CSV, so the request body decodes straight into it. The model reads numbers, dates, yes/no and categories from the strings the way it read them in training.
- **Errors name the column.** A missing or malformed value is an error that wraps `model.ErrInvalid` or `model.ErrMissing` and says which column and which format was expected; the handler returns it as 422.
- **One model, many requests.** `Predict` and `Explain` are safe for concurrent use. The test sends requests in parallel under the race detector.
- **Reasons.** `Explain` splits the prediction into the part of every column (exact TreeSHAP for trees, see [Explainability](../../docs/explain.md)). The handler keeps the three largest. The effects are in log-odds: 2.668 for `amount` means the amount alone raises the odds of fraud about 14-fold against an average payment.

The risk is the score of the class `fraud`. For a decision (block, review, let through), choose a threshold on held-out data with `model.ChooseThreshold`, as the [evaluation](../evaluation) example does; with 3 % fraud, the default label would almost always be `ok`.

For a service that also learns from feedback while it runs, see [online-service](../online-service) and [Production online learning](../../docs/service.md). For a ready-made server without code, `gopher-learn serve model.json` answers `/predict` and `/explain` the same way.
