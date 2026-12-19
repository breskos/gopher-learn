# Contributing to gopher-learn

Thanks for your interest in gopher-learn! Contributions of all sizes are welcome: bug reports, documentation fixes, tests and new features.

## Scope

gopher-learn aims to be **the simplest pure-Go library for tabular data and online learning — no cgo, embeddable in any Go service.** Before working on a larger feature, check the [roadmap](ROADMAP.md) and open an issue to discuss it. Features outside this scope (for example deep-learning layers) will likely be declined.

Issues labeled [`good first issue`](https://github.com/breskos/gopher-learn/labels/good%20first%20issue) are a good place to start.

## Ground rules

- **Standard library only.** The library must not add dependencies or require cgo.
- **Errors, not panics.** Library code returns errors and never calls `log.Fatal`, `os.Exit` or `panic` on bad input.
- **Reproducible.** Anything random takes a seed or a `*rand.Rand`.
- **Tested.** New code comes with tests. CI fails if total coverage drops below 90 %.
- **Documented.** Exported identifiers have doc comments. User-visible changes go into [CHANGELOG.md](CHANGELOG.md) under "Unreleased".

## Development

Requires Go 1.24 or newer and, for linting, [golangci-lint](https://golangci-lint.run/).

```
make vet     # go vet
make test    # all tests
make race    # tests with the race detector
make lint    # golangci-lint
make cover   # coverage report
make bench   # benchmarks of nn, drift, model and online
```

The loaders are fuzz tested. To fuzz locally:

```
go test -run='^$' -fuzz='^FuzzReadCSV$' -fuzztime=30s ./learn/
```

Quality tests train real models on synthetic data and take a few seconds; `go test -short ./...` skips them. If a change lowers the measured quality, the test fails with the value it reached.

## CI

- **Every pull request:** vet, tests with the race detector (short tests), all tests with coverage on Go 1.24 and the latest Go, and golangci-lint.
- **Pull requests that change Go code** additionally run every fuzz target for 15 seconds in parallel, the tests on 32-bit with builds for ARM, RISC-V and WebAssembly, a benchmark comparison with the base branch that fails on slowdowns, and the ONNX check (every kind of model is exported and run in ONNX Runtime). Documentation-only pull requests skip these.
- **Nightly** on master: every fuzz target for 3 minutes.

To run the ONNX check locally (needs Python with `onnx`, `onnxruntime` and `numpy`):

```
mkdir -p /tmp/onnx
ONNX_FIXTURES=/tmp/onnx go test -run '^TestFixtures$' ./onnx/
python onnx/testdata/check.py /tmp/onnx
```

On machines with little memory, limit the Go runtime and the parallelism, for example `GOMEMLIMIT=3GiB go test -short -p 2 ./...`, and fuzz with `-parallel=2`.

## Data

Synthetic data sets with known structure come from `internal/synth`. To write them as files, for example for benchmarks:

```
go run ./internal/cmd/gendata -out ../gopher-learn-data/synthetic
```

Example programs live in [examples](examples); their data is in [gopher-learn-data](https://github.com/breskos/gopher-learn-data). Check it out next to this repository (`../gopher-learn-data`): the commands above and in the guides assume that layout. Every feature comes with data and a runnable example, so it can be used right away. When `internal/synth` changes, regenerate the files and commit them to gopher-learn-data in the same step; `diff -r` between a fresh `gendata` run and `../gopher-learn-data/synthetic` must show no differences.

## Pull requests

1. Fork the repository and create a branch from `master`.
2. Keep the change focused: one feature or fix per pull request.
3. Run `make vet test lint` before pushing.
4. Describe what changed and why in the pull request.

Branches are named after the roadmap version, for example `feat/v0.13-auto`, `release/v0.13.0` or `docs/…`. Commit messages start with a [gitmoji](https://gitmoji.dev) and say what the change does: `:sparkles:` new feature, `:zap:` performance, `:bug:` fix, `:memo:` documentation, `:white_check_mark:` tests, `:bookmark:` release.

## Releases

Work follows the [roadmap](ROADMAP.md) one minor version at a time. The section of the next version describes what to build; while it is being built, its row in the overview says "in progress" and the changelog collects the changes under `## [X.Y.0] Unreleased`.

1. Build the version on a feature branch with tests, documentation (a guide in `docs/`, README sections, the roadmap section marked "done"), data and an example. Merge it into `master` with a merge commit once CI passes.
2. Open a release pull request `release/vX.Y.0` with the commit `:bookmark: release vX.Y.0`: replace `Unreleased` in the changelog heading with the date and set the version's row in the roadmap overview to "released".
3. After merging, tag the merge commit with an annotated tag and push it:
   ```
   git tag -a vX.Y.0 -m "vX.Y.0: <theme>" <merge commit>
   git push origin refs/tags/vX.Y.0
   ```
4. Check that the module proxy serves it: `GOPROXY=https://proxy.golang.org go list -m github.com/breskos/gopher-learn@vX.Y.0`.
5. Create the GitHub release from the tag, titled `vX.Y.0 — <theme>`, with the version's changelog section as its notes; the newest version is marked as latest:
   ```
   gh release create vX.Y.0 --verify-tag --title "vX.Y.0 — <theme>" --notes-file notes.md --latest
   ```

If two versions are finished at the same time, release the older one first, so its tag does not contain the newer one. Published tags are not moved: the Go module proxy keeps their content forever.

By contributing, you agree that your contributions are licensed under the [Apache License 2.0](LICENSE).
