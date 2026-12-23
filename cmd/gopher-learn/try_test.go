package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestDatasets(t *testing.T) {
	out, err := cli(t, "datasets")
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"classification/", "auto/", "  orders ", "  smart-meter ", "Try one with"} {
		if !strings.Contains(out, want) {
			t.Errorf("no %q in\n%s", want, out)
		}
	}
	if strings.Contains(out, "loading/sparse") {
		t.Error("lists a LIBSVM file, which try cannot run")
	}
	out, err = cli(t, "datasets", "auto/")
	if err != nil || strings.Contains(out, "classification/") || !strings.Contains(out, "orders") {
		t.Fatalf("datasets auto/: %v\n%s", err, out)
	}
	if _, err := cli(t, "datasets", "nothing"); err == nil {
		t.Error("an unknown folder: no error")
	}
}

func TestTry(t *testing.T) {
	dir := t.TempDir()
	model, data := filepath.Join(dir, "m.json"), filepath.Join(dir, "loans.csv")
	out, err := cli(t, "try", "loans", "-rows", "600", "-seed=3", "-save", data, "-out", model, "-trials", "-1", "-learners", "linear,trees")
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	for _, want := range []string{"auto/loans.csv: 600 rows, seed 3, saved as", "chosen"} {
		if !strings.Contains(out, want) {
			t.Errorf("no %q in\n%s", want, out)
		}
	}
	if b, err := os.ReadFile(data); err != nil || strings.Count(string(b), "\n") != 601 {
		t.Errorf("saved data: %v, %d lines", err, strings.Count(string(b), "\n"))
	}
	if _, err := os.Stat(model); err != nil {
		t.Error(err)
	}
	if _, err := cli(t, "evaluate", model, data); err != nil {
		t.Error(err)
	}
	for _, args := range [][]string{{"try"}, {"try", "drift"}, {"try", "nothing"}, {"try", "loans", "-rows", "0"}, {"try", "loans", "-seed"}, {"try", "a", "b"}} {
		if _, err := cli(t, args...); err == nil {
			t.Errorf("%v: no error", args)
		}
	}
	if _, err := cli(t, "try", "drift"); err == nil || !strings.Contains(err.Error(), "online/abrupt-drift") {
		t.Errorf("ambiguous name: %v", err)
	}
}

func TestSentence(t *testing.T) {
	for in, want := range map[string]string{
		"A sensor (e.g. SDS011) against a reference. More.": "A sensor (e.g. SDS011) against a reference.",
		"One. Two.": "One.",
		"No end":    "No end",
	} {
		if got := sentence(in); got != want {
			t.Errorf("sentence(%q) = %q, want %q", in, got, want)
		}
	}
	if got := sentence(strings.Repeat("word ", 40)); len([]rune(got)) > 90 || !strings.HasSuffix(got, " …") {
		t.Errorf("long: %q", got)
	}
}
