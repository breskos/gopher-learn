# Releasing gopher-learn

Every step of a release, in order, with the commands. Work follows the [roadmap](ROADMAP.md) one minor version at a time: while version X.Y.0 is being built, its row in the roadmap overview says "in progress" and the [changelog](CHANGELOG.md) collects the changes under `## [X.Y.0] Unreleased`.

Two repositories take part:

| Repository | Module | Tags |
| --- | --- | --- |
| [gopher-learn](https://github.com/breskos/gopher-learn) | `github.com/breskos/gopher-learn` (the only `go.mod`) | `vX.Y.0` |
| [gopher-learn-data](https://github.com/breskos/gopher-learn-data) | `github.com/breskos/gopher-learn-data/synthetic` (in the folder `synthetic`) | `synthetic/vX.Y.0`, when the data changed in this release |

The guides link to the data on its default branch `main`, so the data goes first.

## 1. Before the release

Check every point on the feature branch (for example `feat/vX.Y-…`):

- [ ] Every requirement of the version's roadmap section is "done" (or moved to "Not in this release" with a reason).
- [ ] The changelog section lists every user-visible change under `### Added`, `### Changed` or `### Fixed`, and its first lines say whether the API changed ("No breaking API changes" or "Small API changes: …").
- [ ] Documentation: a guide in `docs/`, the README sections and the package docs describe the new behavior. Search the docs for statements the release made wrong.
- [ ] Every feature comes with data and a runnable example (`examples/…`, with a README whose output is current).
- [ ] Checks pass locally:
  ```
  gofmt -l .                  # prints nothing
  make vet test lint
  go test -race -short ./...
  go test ./internal/doccheck ./examples/...   # the docs match the code, the examples run
  GOARCH=386 go test -short ./model/ ./persist/
  GOOS=js GOARCH=wasm go build ./...
  ```
- [ ] If `internal/synth` changed: the data is regenerated and the same as in gopher-learn-data:
  ```
  go run ./internal/cmd/gendata -out /tmp/gen
  diff -r /tmp/gen ../gopher-learn-data/synthetic   # prints nothing
  (cd ../gopher-learn-data/synthetic && go test ./...)
  ```
- [ ] Quality on gopher-learn-data did not drop (for model and encoding changes: run `gopher-learn auto` or the benchmark of the guide over every file and compare with the table in the guide).

## 2. Data first (gopher-learn-data)

Only if the data changed:

```
cd ../gopher-learn-data
git switch -c data/vX.Y.0
go run ../gopher-learn/internal/cmd/gendata -out synthetic   # from the gopher-learn checkout
git add -A && git commit -m ":sparkles: <what the data adds>"
git push -u origin data/vX.Y.0
gh pr create --base main --title ":sparkles: <what the data adds>" --body "<files, purpose, how they were generated>"
gh pr merge --merge --delete-branch
git switch main && git pull
```

## 3. Feature pull request (gopher-learn)

```
git push -u origin feat/vX.Y-…
gh pr create --base master --title "vX.Y: <theme>" --body "<what, results, API changes, link to the data PR>"
gh pr checks --watch          # every check must pass
gh pr merge --merge --delete-branch
git switch master && git pull
```

Merge with a merge commit, never squash: the feature commits stay in the history.

## 4. Release pull request

```
git switch -c release/vX.Y.0
```

- `CHANGELOG.md`: `## [X.Y.0] Unreleased` becomes `## [X.Y.0] YYYY-MM-DD` (today).
- `ROADMAP.md`: the version's row in the overview says "released"; the next version, if it starts now, says "in progress".
- `CITATION.cff`: `version` and `date-released` name the release.

```
git commit -am ":bookmark: release vX.Y.0"
git push -u origin release/vX.Y.0
gh pr create --base master --title ":bookmark: release vX.Y.0" --body "Changelog date and roadmap status for vX.Y.0."
gh pr checks --watch
gh pr merge --merge --delete-branch
git switch master && git pull
```

## 5. Tags

Tag the merge commit of the release pull request (the head of `master` after step 4) with an annotated tag and push only that tag:

```
git tag -a vX.Y.0 -m "vX.Y.0: <theme>" <merge commit>
git push origin refs/tags/vX.Y.0
```

If the data changed, tag the head of `main` in gopher-learn-data for its Go module in `synthetic` (the folder is the prefix of the tag):

```
cd ../gopher-learn-data
git tag -a synthetic/vX.Y.0 -m "synthetic/vX.Y.0: data for gopher-learn vX.Y.0" main
git push origin refs/tags/synthetic/vX.Y.0
```

Published tags are never moved or deleted: the Go module proxy and the checksum database keep their content forever. A mistake gets a new patch version (vX.Y.1). If two versions are finished at the same time, release the older one first, so its tag does not contain the newer one.

## 6. Go module proxy and pkg.go.dev

Ask the proxy for the new version; this also makes [pkg.go.dev](https://pkg.go.dev/github.com/breskos/gopher-learn) show it within minutes:

```
GOPROXY=https://proxy.golang.org go list -m github.com/breskos/gopher-learn@vX.Y.0
GOPROXY=https://proxy.golang.org go list -m github.com/breskos/gopher-learn-data/synthetic@vX.Y.0   # if tagged
curl -s https://sum.golang.org/lookup/github.com/breskos/gopher-learn@vX.Y.0 | head -2           # in the checksum database
```

Check that `go install` gets the release and that the command reports it:

```
cd "$(mktemp -d)" && GOBIN=$PWD go install github.com/breskos/gopher-learn/cmd/gopher-learn@vX.Y.0 && ./gopher-learn version
```

`@latest` points to the new version as soon as the proxy has it.

## 7. Announcements

1. **GitHub release** (notifies everyone who watches the repository's releases). Create it from the tag, titled `vX.Y.0 — <theme>`, with the version's changelog section as its notes, marked as the latest release:
   ```
   awk '/^## \[X.Y.0\]/{on=1; next} /^## \[/{on=0} on' CHANGELOG.md > notes.md
   gh release create vX.Y.0 --verify-tag --title "vX.Y.0 — <theme>" --notes-file notes.md --latest
   ```
   The notes start with the sentence that names the theme and links the guide; links are relative to the repository, so they work on the release page.
2. **pkg.go.dev** shows the version and its docs after step 6; open the page and check it.
3. **README and roadmap** on `master`: the feature list names the new features (done in the feature pull request), and the roadmap overview says "released" (done in the release pull request).
4. **Optional, by the maintainer in person:** a post in the Go community (for example r/golang, the Gophers Slack or a submission to Golang Weekly), linking the GitHub release. These posts are not part of the steps above and are never made by tools or agents.

## 8. After the release

- Check the release page, the tag on `master`, pkg.go.dev and `go install …@latest`.
- Delete merged branches locally: `git branch -d feat/vX.Y-… release/vX.Y.0`.
- Start the next version: its roadmap row says "in progress" and the changelog gets a new `## [X.Y+1.0] Unreleased` section with the first change.
