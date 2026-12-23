package main

import (
	"encoding/json"
	"fmt"
	"log/slog"
	"math"
	"math/rand/v2"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/persist"
)

// writeSeries writes hourly demand of two stores with a daily cycle and a
// weekly dip that no column but the lag of a week knows.
func writeSeries(t *testing.T, dir, name string, from, to int) string {
	t.Helper()
	rng := rand.New(rand.NewPCG(uint64(from), 1))
	var b strings.Builder
	b.WriteString("at,hour,store,demand\n")
	start := time.Date(2026, 1, 5, 0, 0, 0, 0, time.UTC)
	for h := from; h < to; h++ {
		for s, level := range []float64{50, 80} {
			v := level + 30*math.Sin(2*math.Pi*float64(h%24)/24) + rng.NormFloat64()*2
			if (h/24)%7 >= 5 {
				v -= 15
			}
			fmt.Fprintf(&b, "%s,%d,s%d,%.2f\n", start.Add(time.Duration(h)*time.Hour).Format("2006-01-02 15:04"), h%24, s, v)
		}
	}
	path := filepath.Join(dir, name)
	if err := os.WriteFile(path, []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestSeriesCommands(t *testing.T) {
	dir := t.TempDir()
	data := writeSeries(t, dir, "train.csv", 0, 24*7*6)
	next := writeSeries(t, dir, "next.csv", 24*7*6, 24*7*6+48)
	m := filepath.Join(dir, "m.json")
	out, err := cli(t, "train", data, "-target", "demand", "-task", "regression", "-learner", "trees", "-ignore", "at",
		"-time", "at", "-entity", "store", "-lags", "demand=24,168", "-windows", "demand=mean:24,max:7d", "-out", m)
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	if !strings.Contains(out, "series features: demand_lag24, demand_lag168, demand_mean24, demand_max_7d") {
		t.Fatalf("train output:\n%s", out)
	}
	// the next two days, with the training rows as their past
	out, err = cli(t, "evaluate", m, next, "-history", data)
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	if !strings.Contains(out, "R²") {
		t.Fatal(out)
	}
	var r2 float64
	_, _ = fmt.Sscanf(out[strings.Index(out, "R²"):], "R² %g", &r2)
	if r2 < 0.9 {
		t.Errorf("R² %v on the next two days\n%s", r2, out)
	}
	if _, err := cli(t, "evaluate", m, next); err == nil || !strings.Contains(err.Error(), "-history") {
		t.Errorf("without -history: %v", err)
	}
	pred := filepath.Join(dir, "p.csv")
	if out, err := cli(t, "predict", m, next, "-history", data, "-out", pred); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	b, _ := os.ReadFile(pred)
	if lines := strings.Count(string(b), "\n"); lines != 97 {
		t.Errorf("%d lines of predictions, want 97", lines)
	}
	if _, err := cli(t, "predict", m, next); err == nil || !strings.Contains(err.Error(), "give earlier rows with -history") {
		t.Errorf("predict without -history: %v", err)
	}
	if _, err := cli(t, "predict", filepath.Join(dir, "m.json"), next, "-history", filepath.Join(dir, "missing.csv")); err == nil {
		t.Error("missing history file")
	}
	for _, bad := range [][]string{
		{"-lags", "demand=24"},
		{"-time", "at"},
		{"-entity", "store", "-lags", "demand=1"},
		{"-time", "at", "-lags", "demand=0"},
		{"-time", "at", "-windows", "demand=median:24"},
		{"-time", "at", "-windows", "demand=mean:soon"},
	} {
		if _, err := cli(t, append([]string{"train", data, "-target", "demand", "-out", filepath.Join(dir, "x.json")}, bad...)...); err == nil {
			t.Errorf("%v accepted", bad)
		}
	}

	// serve: a history from the training rows, observe, predict, forecast
	sm, err := persist.LoadModel(m)
	if err != nil {
		t.Fatal(err)
	}
	past, _ := model.LoadRecords(data)
	if _, err := newServer(sm, options{learn: true, history: past}, slog.New(slog.DiscardHandler)); err == nil {
		t.Error("-learn with a series model")
	}
	h, err := newServer(sm, options{history: past}, slog.New(slog.DiscardHandler))
	if err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(h)
	defer srv.Close()
	code, body := request(t, srv, http.MethodGet, "/model", "")
	if code != http.StatusOK || !strings.Contains(body, `"features":["demand_lag24","demand_lag168","demand_mean24","demand_max_7d"]`) || !strings.Contains(body, `"kept":338`) {
		t.Fatalf("%d %s", code, body)
	}
	code, body = request(t, srv, http.MethodPost, "/predict", `{"at": "2026-02-16 00:00", "hour": 0, "store": "s1"}`)
	if code != http.StatusOK || !strings.Contains(body, `"value"`) {
		t.Fatalf("%d %s", code, body)
	}
	code, body = request(t, srv, http.MethodPost, "/explain", `{"at": "2026-02-16 00:00", "hour": 0, "store": "s1"}`)
	if code != http.StatusOK || !strings.Contains(body, "demand_lag168") {
		t.Fatalf("explain: %d %s", code, body)
	}
	code, body = request(t, srv, http.MethodPost, "/observe", `{"records": [{"at": "2026-02-16 00:00", "hour": 0, "store": "s1", "demand": 70}, {"at": "2026-02-16 00:00", "hour": 0, "store": "s0", "demand": 41}]}`)
	if code != http.StatusOK || !strings.Contains(body, `"added":2`) {
		t.Fatalf("observe: %d %s", code, body)
	}
	code, body = request(t, srv, http.MethodPost, "/observe", `{"hour": 1, "store": "s1", "demand": 70}`)
	if code != http.StatusBadRequest {
		t.Errorf("observe without time: %d %s", code, body)
	}
	var fc struct {
		Predictions []prediction `json:"predictions"`
	}
	code, body = request(t, srv, http.MethodPost, "/forecast", `{"records": [{"at": "2026-02-16 01:00", "hour": 1, "store": "s1"}, {"at": "2026-02-16 02:00", "hour": 2, "store": "s1"}]}`)
	if code != http.StatusOK || json.Unmarshal([]byte(body), &fc) != nil || len(fc.Predictions) != 2 || fc.Predictions[1].Value == nil {
		t.Fatalf("forecast: %d %s", code, body)
	}
	// broken requests
	for _, c := range []struct{ path, body, want string }{
		{"/observe", `{`, "unexpected EOF"},
		{"/observe", `{"records": 5}`, "records must be an array of objects"},
		{"/observe", `{"records": [{"at": [1]}]}`, "record 0"},
		{"/forecast", `{"records": [{"hour": 1, "store": "s1"}]}`, "future record 0"},
		{"/forecast", `{`, "unexpected EOF"},
		{"/predict", `{"hour": 1, "store": "s1"}`, "missing value"},
		{"/explain", `{"hour": 1, "store": "s1"}`, "missing value"},
	} {
		if code, body := request(t, srv, http.MethodPost, c.path, c.body); code != http.StatusBadRequest || !strings.Contains(body, c.want) {
			t.Errorf("%s %s: %d %s, want 400 with %q", c.path, c.body, code, body, c.want)
		}
	}
	broken := slices.Clone(past)
	broken[0] = model.Record{"at": "soon", "hour": "0", "store": "s0", "demand": "1"}
	if _, err := newServer(sm, options{history: broken}, slog.New(slog.DiscardHandler)); err == nil {
		t.Error("a history with a broken time: accepted")
	}
	// a plain model refuses -history
	plain := filepath.Join(dir, "plain.json")
	if out, err := cli(t, "train", data, "-target", "demand", "-task", "regression", "-learner", "linear", "-ignore", "at", "-out", plain); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	pm, _ := persist.LoadModel(plain)
	if _, err := newServer(pm, options{history: past}, slog.New(slog.DiscardHandler)); err == nil {
		t.Error("-history with a plain model")
	}
	if _, err := cli(t, "evaluate", plain, next, "-history", data); err == nil {
		t.Error("evaluate -history with a plain model")
	}
}

func TestWindowFlag(t *testing.T) {
	for in, want := range map[string]model.Window{
		"mean:24":   {Size: 24, Stats: []model.Stat{model.Mean}},
		"max:7d":    {Span: 7 * 24 * time.Hour, Stats: []model.Stat{model.Max}},
		"std:90m":   {Span: 90 * time.Minute, Stats: []model.Stat{model.Std}},
		"min:48t":   {Distance: 48, Stats: []model.Stat{model.Min}},
		"mean:0.5t": {Distance: 0.5, Stats: []model.Stat{model.Mean}},
	} {
		got, err := parseWindow(in)
		if err != nil || fmt.Sprint(got) != fmt.Sprint(want) {
			t.Errorf("%s: %+v %v, want %+v", in, got, err, want)
		}
	}
	for _, bad := range []string{"mean", "avg:24", "mean:0", "mean:-3t", "mean:0d", "mean:x"} {
		if _, err := parseWindow(bad); err == nil {
			t.Errorf("%q accepted", bad)
		}
	}
}
