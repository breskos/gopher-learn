package main

import (
	"bytes"
	"errors"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/internal/synth"
)

// TestWriteAtomicErrors checks that a failed write leaves neither the file
// nor a temporary file behind, and that a folder that cannot be made fails.
func TestWriteAtomicErrors(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "out", "f.csv")
	broken := errors.New("broken")
	if _, err := writeAtomic(path, func(io.Writer) error { return broken }); !errors.Is(err, broken) {
		t.Fatalf("got %v, want the error of the writer", err)
	}
	entries, err := os.ReadDir(filepath.Dir(path))
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 0 {
		t.Errorf("left %d files behind", len(entries))
	}
	file := filepath.Join(dir, "file")
	if err := os.WriteFile(file, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := writeAtomic(filepath.Join(file, "f.csv"), func(io.Writer) error { return nil }); err == nil {
		t.Error("a file as the folder: no error")
	}
	if err := writeModule(file, nil, nil, 1, 1); err == nil {
		t.Error("writeModule into a file: no error")
	}
}

// TestWriteAtomicReadOnly writes into a folder without write permission.
func TestWriteAtomicReadOnly(t *testing.T) {
	if runtime.GOOS == "windows" || runtime.GOOS == "wasip1" || runtime.GOOS == "js" || os.Getuid() == 0 {
		t.Skip("needs file permissions that apply to the user")
	}
	dir := filepath.Join(t.TempDir(), "ro")
	if err := os.Mkdir(dir, 0o555); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(dir, 0o755) })
	if _, err := writeAtomic(filepath.Join(dir, "f.csv"), func(io.Writer) error { return nil }); err == nil {
		t.Error("a folder without write permission: no error")
	}
}

// TestReadmeOfSomeSets leaves out the folders without data sets.
func TestReadmeOfSomeSets(t *testing.T) {
	var one []synth.Dataset
	for _, d := range synth.All() {
		if d.Folder() == "classification" {
			one = append(one, d)
			break
		}
	}
	var b bytes.Buffer
	if err := writeReadme(&b, one, []int{100}, 1, 1); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(b.String(), "## classification") || strings.Contains(b.String(), "## regression") {
		t.Errorf("README of one classification set:\n%s", b.String())
	}
}
