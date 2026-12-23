package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestStream(t *testing.T) {
	dir := t.TempDir()
	data, page := filepath.Join(dir, "drift.csv"), filepath.Join(dir, "s.html")
	if _, err := cli(t, "try", "abrupt-drift", "-rows", "6000", "-save", data, "-out", filepath.Join(dir, "x.json"), "-trials", "-1", "-learners", "linear"); err != nil {
		t.Fatal(err)
	}
	out, err := cli(t, "stream", data, "-target", "label", "-ignore", "t", "-warmup", "500", "-window", "250", "-retrain", "500", "-report", page)
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	for _, want := range []string{"the concept changes at rows 3001", "up to row", "static", "retrain", "forest", "← the concept changes at row 3001", "accuracy over the 5500 rows", "wrote the report"} {
		if !strings.Contains(out, want) {
			t.Errorf("no %q in\n%s", want, out)
		}
	}
	b, _ := os.ReadFile(page)
	if !strings.Contains(string(b), "Accuracy over the stream") || strings.Count(string(b), "<polyline") != 3 {
		t.Error("report without the three curves")
	}
	for _, args := range [][]string{
		{"stream", data},
		{"stream", data, "-target", "label", "-warmup", "5"},
		{"stream", data, "-target", "label", "-warmup", "6000"},
		{"stream", data, "-target", "label", "-task", "x"},
	} {
		if _, err := cli(t, args...); err == nil {
			t.Errorf("%v: no error", args[2:])
		}
	}
}

func TestStreamRegression(t *testing.T) {
	dir := t.TempDir()
	data := filepath.Join(dir, "inc.csv")
	if _, err := cli(t, "try", "incremental-drift", "-rows", "3000", "-save", data, "-out", filepath.Join(dir, "x.json"), "-trials", "-1", "-learners", "linear"); err != nil {
		t.Fatal(err)
	}
	out, err := cli(t, "stream", data, "-target", "y", "-ignore", "t", "-concept", "-", "-warmup", "500", "-window", "500", "-retrain", "500")
	if err != nil || !strings.Contains(out, "MAE over the 2500 rows") || strings.Contains(out, "concept changes") {
		t.Fatalf("%v\n%s", err, out)
	}
}
