# WebAssembly

gopher-learn builds for WebAssembly with the standard Go compiler, with no cgo and no dependencies. It gives the same results there as natively.

| Where | Build | Use |
| --- | --- | --- |
| WASI runtimes (wasmtime, wazero, Node.js) | `GOOS=wasip1 GOARCH=wasm` | the `gopher-learn` command, or your own program |
| Browser, Node.js | `GOOS=js GOARCH=wasm` | [gopher-learn-ui](https://github.com/breskos/gopher-learn-ui): `predict(record)` from JavaScript |

## WASI

The command line runs in any WASI runtime, for example where only WebAssembly may run:

```bash
GOOS=wasip1 GOARCH=wasm go build -o gopher-learn.wasm ./cmd/gopher-learn
```

```bash
wasmtime --dir . gopher-learn.wasm predict model.json orders.csv
```

`train`, `auto`, `evaluate`, `predict`, `explain`, `export`, `import`, `stream`, `datasets` and `try` work as natively and give the same results: a model trained under WASI, its ONNX file and the model read back from it are byte for byte the files of the native command. `serve` needs network sockets, which WASI preview 1 does not have. Your own programs build the same way.

For example, the predictions of the next two days of `regression/smart-meter.csv` from a series model with lags (see [Time series](time-series.md)) are byte for byte the same under the WASI of Node.js as natively:

```bash
node .github/wasi_exec.mjs gopher-learn.wasm predict -history $PWD/known.csv $PWD/model.json $PWD/next.csv
```

## In the browser

gopher-learn has no JavaScript of its own. [gopher-learn-ui](https://github.com/breskos/gopher-learn-ui) holds everything for the browser:

- a Go package that exposes a saved `model.Model` to JavaScript
- `gopher-learn.js`, with an API such as `gl.load(model).predict({price: "€ 189,11", express: "ja"})`
- a demo page that predicts as you type

It checks that the browser predicts as native Go.

## Sizes

Built with Go 1.27, `-ldflags="-s -w"`:

| Program | `.wasm` | gzip |
| --- | ---: | ---: |
| loads a `model.Model` from JSON and predicts raw records | 5.4 MB | 1.5 MB |
| runs only an `nn.Network32` from its binary format | 2.9 MB | 0.84 MB |
| the `gopher-learn` command (`wasip1`) | 15 MB | 3.9 MB |

The model program carries the record parsing, the encoders, all learners and `encoding/json`. A device that only classifies sensor readings with a float32 network needs a third of that ([Embedded systems](embedded.md)).

## How it is checked

CI runs every test of gopher-learn in WebAssembly, with `-short`:

- `js/wasm`: in Node.js, with the runner of the Go distribution
- `wasip1`: in the WASI of Node.js ([.github/wasi_exec.mjs](../.github/wasi_exec.mjs))

It also builds for both targets. Three tests had to change for this: two no longer assume file permissions, which WASI does not have, and one no longer assumes more than one thread.

TinyGo, for much smaller programs and microcontrollers, is still open (see the [roadmap](../ROADMAP.md)).
