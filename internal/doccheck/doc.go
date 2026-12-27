// Package doccheck holds no code, only tests that keep the documentation in
// line with the code: the local links and anchors of every Markdown file
// resolve, every Go block of the README, the guides and the example READMEs
// compiles against the current API, every flag in a gopher-learn command
// line exists, and every Type.Member in backticks names a real field or
// method. They run with go test ./... and need the go command; -short
// skips them.
package doccheck
