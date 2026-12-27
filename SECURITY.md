# Security

## Supported versions

gopher-learn is before 1.0. Security fixes go into the latest minor version, released as a patch (for example v0.15.2 after v0.15.1). Upgrade to the latest release to get them.

## Reporting a vulnerability

Please do not open a public issue for a vulnerability. Report it privately through the [Security tab](https://github.com/breskos/gopher-learn/security) of the repository ("Report a vulnerability"). Say which version and which function or command is affected, and how to reproduce it; a file or a few lines of Go that trigger it help most.

You get an answer within a week. Once a fix is released, the advisory names you, unless you prefer not.

## What counts

gopher-learn reads files and requests that may come from others. A vulnerability is, for example:

- a file or request that makes a reader or the server panic, hang, or use memory far beyond its size: `persist`, the ONNX reader, the CSV and SVMlight readers of `learn`, `model.ReadRecords`, and the JSON endpoints of `gopher-learn serve`
- a loaded model that passes validation and then makes `Predict` panic or read out of bounds
- a path or value in a request that makes the server read or write a file it was not given

The readers validate what they read and are fuzz-tested in CI. The size limits are `persist.MaxDocumentSize` and `onnx.MaxFileSize` (1 GiB each by default) and 8 MiB per request body of the server (64 KiB for `/feedback`). Lower the two variables if your service reads files from untrusted sources.

## What does not count

- **Predictions that are wrong.** A model that is fooled by inputs crafted against it, or that learns something bad from poisoned training data or feedback, is a limit of machine learning, not a bug of the library. `service` has a guardrail, an outlier filter and rollback against bad feedback ([Production online learning](docs/service.md)).
- **`gopher-learn serve` on an open network.** The server has no authentication and no TLS. It is meant for a trusted network or to run behind a reverse proxy that adds both. `-learn` lets anyone who can reach it change the model.
- **Models from people you do not trust.** A model file decides what the program predicts. Validation keeps it from crashing the program, not from predicting what its author wants.
