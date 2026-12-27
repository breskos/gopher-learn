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
		"A sensor (e.g. SDS011) against a lab device. More.": "A sensor (e.g. SDS011) against a lab device.",
		"One. Two.": "One.",
		"No end":    "No end",
	} {
		if got := sentence(in); got != want {
			t.Errorf("sentence(%q) = %q, want %q", in, got, want)
		}
	}
	if got := sentence(strings.Repeat("word ", 40)); len([]rune(got)) > 64 || !strings.HasSuffix(got, " …") {
		t.Errorf("long: %q", got)
	}
}

func TestReportFlag(t *testing.T) {
	dir := t.TempDir()
	data := filepath.Join(dir, "loans.csv")
	if _, err := cli(t, "try", "loans", "-rows", "400", "-save", data, "-out", filepath.Join(dir, "x.json"), "-trials", "-1", "-learners", "linear"); err != nil {
		t.Fatal(err)
	}
	m, page := filepath.Join(dir, "m.json"), filepath.Join(dir, "r.html")
	if out, err := cli(t, "train", data, "-target", "decision", "-learner", "network", "-epochs", "5", "-out", m, "-report", page); err != nil || !strings.Contains(out, "wrote the report") {
		t.Fatalf("%v\n%s", err, out)
	}
	b, _ := os.ReadFile(page)
	for _, want := range []string{"Confusion matrix", "Training doctor", "<polyline", "layer  inputs"} {
		if !strings.Contains(string(b), want) {
			t.Errorf("train report: no %q", want)
		}
	}
	if _, err := cli(t, "evaluate", m, data, "-report", page); err != nil {
		t.Fatal(err)
	}
	if b, _ := os.ReadFile(page); !strings.Contains(string(b), "Confusion matrix") || strings.Contains(string(b), "<polyline") {
		t.Error("evaluate report: no matrix, or a loss curve it cannot have")
	}
	if _, err := cli(t, "train", data, "-target", "decision", "-learner", "trees", "-out", m, "-report", filepath.Join(dir, "no", "r.html")); err == nil {
		t.Error("a report in a missing folder: no error")
	}
}
