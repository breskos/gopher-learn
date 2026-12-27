package main

import (
	"bytes"
	"context"
	"fmt"
	"log/slog"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/persist"
)

// syncBuffer is a buffer that a server goroutine and the test share.
type syncBuffer struct {
	mu sync.Mutex
	b  bytes.Buffer
}

func (s *syncBuffer) Write(p []byte) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.Write(p)
}

func (s *syncBuffer) String() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.String()
}

// TestServeUntil starts the server of serve on a free port, stops it like
// Ctrl-C and checks that it wrote its state.
func TestServeUntil(t *testing.T) {
	dir := t.TempDir()
	data := writeCSV(t, dir, 400, true)
	cls := filepath.Join(dir, "c.json")
	if out, err := cli(t, "train", data, "-target", "class", "-ignore", "id,y", "-comma", ";", "-out", cls); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	state := filepath.Join(dir, "state.json")
	ctx, cancel := context.WithCancel(context.Background())
	var out syncBuffer
	done := make(chan error, 1)
	go func() {
		done <- serveUntil(ctx, []string{"-addr", "127.0.0.1:0", "-learn", "-state", state, cls}, &out, &out)
	}()
	for deadline := time.Now().Add(10 * time.Second); !strings.Contains(out.String(), "serving"); {
		if time.Now().After(deadline) {
			t.Fatalf("not serving: %s", out.String())
		}
		time.Sleep(10 * time.Millisecond)
	}
	cancel()
	if err := <-done; err != nil {
		t.Fatalf("%v\n%s", err, out.String())
	}
	if !strings.Contains(out.String(), "stopped") {
		t.Errorf("no stop message: %s", out.String())
	}
	if _, err := os.Stat(state); err != nil {
		t.Errorf("no state file after the stop: %v", err)
	}
	// a restart reads the state
	ctx, cancel = context.WithCancel(context.Background())
	cancel()
	var again syncBuffer
	_ = serveUntil(ctx, []string{"-addr", "127.0.0.1:0", "-learn", "-state", state, cls}, &again, &again)
	if !strings.Contains(again.String(), "predictions waiting for feedback") {
		t.Errorf("the restart did not report the state: %s", again.String())
	}

	for name, args := range map[string][]string{
		"bad address":     {"-addr", "127.0.0.1:99999", cls},
		"missing model":   {filepath.Join(dir, "missing.json")},
		"missing history": {"-history", filepath.Join(dir, "missing.csv"), cls},
		"no model":        {},
	} {
		var b syncBuffer
		if err := serveUntil(context.Background(), args, &b, &b); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
}

// TestFlagErrors runs command lines with flags that do not fit together.
func TestFlagErrors(t *testing.T) {
	dir := t.TempDir()
	data := writeCSV(t, dir, 200, true)
	m := filepath.Join(dir, "m.json")
	if out, err := cli(t, "train", data, "-target", "y", "-ignore", "id,class", "-comma", ";", "-learner", "linear", "-out", m); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	train := func(flags ...string) []string {
		return append([]string{"train", data, "-target", "y", "-ignore", "id,class", "-comma", ";", "-out", filepath.Join(dir, "x.json")}, flags...)
	}
	for _, c := range []struct {
		name string
		args []string
		want string
	}{
		{"monotone without trees", train("-monotone", "a=+1"), "-monotone needs -learner trees"},
		{"entity without time", train("-entity", "city"), "-entity needs -time"},
		{"categories without trees", train("-categories", "trees", "-learner", "linear"), "-categories trees needs -learner trees"},
		{"unknown categories", train("-categories", "codes"), "unknown -categories"},
		{"gaps without trees", train("-gaps", "trees", "-learner", "linear"), "-gaps trees needs -learner trees"},
		{"unknown gaps", train("-gaps", "zero"), "unknown -gaps"},
		{"lags without steps", train("-lags", "y"), "want column=1,24"},
		{"lags twice", train("-time", "id", "-lags", "y=1", "-lags", "y=2"), "given twice"},
		{"windows without steps", train("-windows", "y"), "want column=mean:24"},
		{"windows twice", train("-time", "id", "-windows", "y=mean:3", "-windows", "y=max:2"), "given twice"},
		{"comma of two characters", train("-comma", ";;"), "one character"},
		{"history without series", []string{"predict", m, data, "-comma", ";", "-history", data}, "-history needs a time series model"},
		{"evaluate history without series", []string{"evaluate", m, data, "-comma", ";", "-history", data}, "-history needs a time series model"},
	} {
		t.Run(c.name, func(t *testing.T) {
			out, err := cli(t, c.args...)
			if err == nil || !strings.Contains(err.Error(), c.want) {
				t.Fatalf("got %v, want %q\n%s", err, c.want, out)
			}
		})
	}
}

// TestTrainVariants trains with flags the other tests leave out.
func TestTrainVariants(t *testing.T) {
	dir := t.TempDir()
	data := writeCSV(t, dir, 300, true)
	tabbed := filepath.Join(dir, "tab.csv")
	b, err := os.ReadFile(data)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(tabbed, bytes.ReplaceAll(b, []byte(";"), []byte("\t")), 0o644); err != nil {
		t.Fatal(err)
	}
	page := filepath.Join(dir, "report.html")
	for name, args := range map[string][]string{
		"tab and a regression report": {"train", tabbed, "-target", "y", "-ignore", "id,class", "-comma", "tab", "-learner", "linear", "-report", page},
		"trees with category codes":   {"train", data, "-target", "class", "-ignore", "id,y", "-comma", ";", "-learner", "trees", "-categories", "trees"},
		"trees with gaps":             {"train", data, "-target", "y", "-ignore", "id,class", "-comma", ";", "-learner", "trees", "-gaps", "trees"},
	} {
		t.Run(name, func(t *testing.T) {
			args = append(args, "-out", filepath.Join(dir, strings.ReplaceAll(name, " ", "-")+".json"))
			if out, err := cli(t, args...); err != nil {
				t.Fatalf("%v\n%s", err, out)
			}
		})
	}
	html, err := os.ReadFile(page)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Contains(html, []byte("<svg")) || !bytes.Contains(html, []byte("predicted against actual")) {
		t.Error("the regression report has no chart of predicted against actual values")
	}
}

// TestServerRequests sends values of every JSON type and broken records.
func TestServerRequests(t *testing.T) {
	dir := t.TempDir()
	data := writeCSV(t, dir, 400, true)
	reg := filepath.Join(dir, "r.json")
	if out, err := cli(t, "train", data, "-target", "y", "-ignore", "id,class", "-comma", ";", "-learner", "trees", "-interval", "0.8", "-out", reg); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	m, err := persist.LoadModel(reg)
	if err != nil {
		t.Fatal(err)
	}
	h, err := newServer(m, options{}, slog.New(slog.DiscardHandler))
	if err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(h)
	defer srv.Close()
	for _, c := range []struct {
		name, body string
		code       int
		want       string
	}{
		{"interval", `{"a": 1, "b": 2, "city": "rome"}`, 200, `"low"`},
		{"null is a missing value", `{"a": null, "b": 2, "city": "rome"}`, 400, "missing value"},
		{"a boolean is no number", `{"a": true, "b": 2, "city": "rome"}`, 400, "error"},
		{"an array is no value", `{"a": [1], "b": 2, "city": "rome"}`, 400, "string, number or boolean"},
		{"a broken record in a batch", `{"records": [{"a": 1, "b": 2, "city": "rome"}, {"a": {"x": 1}}]}`, 200, "string, number or boolean"},
	} {
		t.Run(c.name, func(t *testing.T) {
			code, body := request(t, srv, "POST", "/predict", c.body)
			if code != c.code || !strings.Contains(body, c.want) {
				t.Fatalf("%d %s, want %d with %q", code, body, c.code, c.want)
			}
		})
	}
	if _, err := newServer(m, options{learn: true}, slog.New(slog.DiscardHandler)); err == nil {
		t.Error("-learn with intervals: accepted")
	}
	lin := filepath.Join(dir, "l.json")
	if out, err := cli(t, "train", data, "-target", "y", "-ignore", "id,class,city", "-comma", ";", "-learner", "linear", "-out", lin); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	a, err := persist.LoadModel(lin)
	if err != nil {
		t.Fatal(err)
	}
	vote, err := model.Vote([]*model.Model{a, a}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := newServer(vote, options{anomaly: 0.01}, slog.New(slog.DiscardHandler)); err == nil {
		t.Error("-anomaly with an ensemble: accepted")
	}
	net := filepath.Join(dir, "n.json")
	if out, err := cli(t, "train", data, "-target", "class", "-ignore", "id,y", "-comma", ";", "-epochs", "2", "-out", net); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	n, err := persist.LoadModel(net)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := newServer(n, options{learn: true, state: dir}, slog.New(slog.DiscardHandler)); err == nil {
		t.Error("a folder as the state file: accepted")
	}
}

// TestStreamSurprises replays streams with a class the warm-up did not see
// and a target that is no number: they count as misses.
func TestStreamSurprises(t *testing.T) {
	dir := t.TempDir()
	var cls, reg strings.Builder
	cls.WriteString("x,label\n")
	reg.WriteString("x,y\n")
	for i := range 700 {
		x := float64(i%50) / 10
		label := []string{"a", "b"}[i%2]
		if i >= 600 {
			label = "c"
		}
		fmt.Fprintf(&cls, "%g,%s\n", x, label)
		y := fmt.Sprint(2 * x)
		if i == 650 {
			y = "many"
		}
		fmt.Fprintf(&reg, "%g,%s\n", x, y)
	}
	clsPath, regPath := filepath.Join(dir, "c.csv"), filepath.Join(dir, "r.csv")
	_ = os.WriteFile(clsPath, []byte(cls.String()), 0o644)
	_ = os.WriteFile(regPath, []byte(reg.String()), 0o644)
	out, err := cli(t, "stream", clsPath, "-target", "label", "-task", "classification", "-warmup", "300", "-window", "100", "-retrain", "300")
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	if !strings.Contains(out, "accuracy over the 400 rows") {
		t.Errorf("no accuracy in\n%s", out)
	}
	out, err = cli(t, "stream", regPath, "-target", "y", "-task", "regression", "-warmup", "300", "-window", "100", "-retrain", "300")
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	if !strings.Contains(out, "MAE over the 400 rows") || strings.Contains(out, "NaN") {
		t.Errorf("a target that is no number must not make the MAE NaN:\n%s", out)
	}
	if _, err := cli(t, "stream", filepath.Join(dir, "missing.csv"), "-target", "y"); err == nil {
		t.Error("a missing file: no error")
	}
}

func TestDatasetsAndTryErrors(t *testing.T) {
	for name, args := range map[string][]string{
		"two folders":    {"datasets", "classification", "regression"},
		"unknown folder": {"datasets", "nowhere"},
		"no data set":    {"try"},
		"unknown":        {"try", "no-such-data-set"},
	} {
		if _, err := cli(t, args...); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	// without -save the data lives in a temporary folder; the given
	// -ignore, -comma and -task win over those of the catalog
	dir := t.TempDir()
	out, err := cli(t, "try", "blobs", "-rows", "300", "-out", filepath.Join(dir, "m.json"), "-trials", "-1", "-learners", "linear",
		"-task", "classification", "-ignore", "", "-comma", ",")
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	if strings.Contains(out, "saved as") {
		t.Errorf("try without -save saved the data:\n%s", out)
	}
}

// TestFileErrors runs the commands on files that do not exist.
func TestFileErrors(t *testing.T) {
	dir := t.TempDir()
	data := writeCSV(t, dir, 200, true)
	m := filepath.Join(dir, "m.json")
	if out, err := cli(t, "train", data, "-target", "y", "-ignore", "id,class", "-comma", ";", "-learner", "linear", "-out", m); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	missing := filepath.Join(dir, "missing")
	for name, args := range map[string][]string{
		"predict: model":   {"predict", missing, data},
		"predict: data":    {"predict", m, missing},
		"predict: out":     {"predict", m, data, "-comma", ";", "-out", filepath.Join(missing, "p.csv")},
		"evaluate: model":  {"evaluate", missing, data},
		"evaluate: data":   {"evaluate", m, missing},
		"explain: model":   {"explain", missing, data},
		"explain: records": {"explain", m, missing},
		"export: model":    {"export", missing},
		"import: file":     {"import", missing},
		"train: data":      {"train", missing, "-target", "y"},
		"auto: data":       {"auto", missing, "-target", "y"},
	} {
		if _, err := cli(t, args...); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
}

// TestExplainStdin reads the records to explain from standard input.
func TestExplainStdin(t *testing.T) {
	dir := t.TempDir()
	data := writeCSV(t, dir, 300, true)
	m := filepath.Join(dir, "m.json")
	if out, err := cli(t, "train", data, "-target", "y", "-ignore", "id,class", "-comma", ";", "-epochs", "3", "-out", m); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	in := filepath.Join(dir, "in.json")
	if err := os.WriteFile(in, []byte(`{"a": 1, "b": 2, "city": "rome"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(in)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = f.Close() }()
	stdin := os.Stdin
	os.Stdin = f
	defer func() { os.Stdin = stdin }()
	out, err := cli(t, "explain", m, "-")
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	if !strings.Contains(out, "base") {
		t.Errorf("no explanation:\n%s", out)
	}
}

// TestExplainEstimated explains a network with more columns than the
// exact explanation computes.
func TestExplainEstimated(t *testing.T) {
	dir := t.TempDir()
	var b strings.Builder
	cols := 14
	for j := range cols {
		fmt.Fprintf(&b, "x%d,", j)
	}
	b.WriteString("y\n")
	for i := range 200 {
		sum := 0.0
		for j := range cols {
			v := float64((i*(j+3))%17) / 17
			sum += v
			fmt.Fprintf(&b, "%g,", v)
		}
		fmt.Fprintf(&b, "%g\n", sum)
	}
	data, m := filepath.Join(dir, "d.csv"), filepath.Join(dir, "m.json")
	_ = os.WriteFile(data, []byte(b.String()), 0o644)
	if out, err := cli(t, "train", data, "-target", "y", "-task", "regression", "-epochs", "2", "-out", m); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	rec := filepath.Join(dir, "r.json")
	var r strings.Builder
	r.WriteString("{")
	for j := range cols {
		if j > 0 {
			r.WriteString(",")
		}
		fmt.Fprintf(&r, `"x%d": 0.5`, j)
	}
	r.WriteString("}")
	_ = os.WriteFile(rec, []byte(r.String()), 0o644)
	out, err := cli(t, "explain", m, rec)
	if err != nil || !strings.Contains(out, "estimated from 64 orders") {
		t.Fatalf("%v\n%s", err, out)
	}
}

// TestTryDefaults runs try without -out in a temporary folder: the model
// lands in model.json there. A -save into a missing folder fails.
func TestTryDefaults(t *testing.T) {
	dir := t.TempDir()
	t.Chdir(dir)
	out, err := cli(t, "try", "blobs", "-trials", "-1", "-learners", "linear")
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	if _, err := os.Stat(filepath.Join(dir, "model.json")); err != nil {
		t.Errorf("no model.json: %v", err)
	}
	if _, err := cli(t, "try", "blobs", "-save", filepath.Join(dir, "missing", "b.csv")); err == nil {
		t.Error("-save into a missing folder: no error")
	}
}

// TestTrainMissingHint names -impute when a value is missing.
func TestTrainMissingHint(t *testing.T) {
	dir := t.TempDir()
	data := filepath.Join(dir, "gaps.csv")
	var b strings.Builder
	b.WriteString("x,y\n")
	for i := range 50 {
		x := fmt.Sprint(i)
		if i == 7 {
			x = ""
		}
		fmt.Fprintf(&b, "%s,%d\n", x, 2*i)
	}
	_ = os.WriteFile(data, []byte(b.String()), 0o644)
	_, err := cli(t, "train", data, "-target", "y", "-learner", "linear", "-out", filepath.Join(dir, "m.json"))
	if err == nil || !strings.Contains(err.Error(), "-impute") {
		t.Fatalf("got %v, want a hint to -impute", err)
	}
	if out, err := cli(t, "train", data, "-target", "y", "-learner", "linear", "-impute", "-out", filepath.Join(dir, "m.json")); err != nil {
		t.Fatalf("with -impute: %v\n%s", err, out)
	}
}
