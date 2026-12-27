package main

import (
	"bytes"
	"encoding/csv"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"math"
	"math/rand/v2"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/persist"
)

// writeCSV writes a data set: y = 3a - 2b + 5 (regression) and a class
// that depends on a, b and a categorical column.
func writeCSV(t *testing.T, dir string, n int, categorical bool) string {
	t.Helper()
	rng := rand.New(rand.NewPCG(1, 1))
	var b strings.Builder
	b.WriteString("id;a;b;city;y;class\n")
	for i := range n {
		a, bb := rng.NormFloat64(), rng.Float64()*10
		city := []string{"berlin", "paris", "rome"}[rng.IntN(3)]
		if !categorical {
			city = "1"
		}
		class := "low"
		if a+bb/5 > 1 || city == "rome" {
			class = "high"
		}
		fmt.Fprintf(&b, "%d;%g;%g;%s;%g;%s\n", i, a, bb, city, 3*a-2*bb+5+0.1*rng.NormFloat64(), class)
	}
	path := filepath.Join(dir, fmt.Sprintf("data-%v.csv", categorical))
	if err := os.WriteFile(path, []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	return path
}

func cli(t *testing.T, args ...string) (string, error) {
	t.Helper()
	var out, errOut bytes.Buffer
	err := run(args, &out, &errOut)
	return out.String() + errOut.String(), err
}

func TestTrainEvaluatePredictExport(t *testing.T) {
	dir := t.TempDir()
	data := writeCSV(t, dir, 1500, false)
	for _, c := range []struct {
		name, target, task, learner, want string
	}{
		{"reg-trees", "y", "auto", "trees", "R² 0.9"},
		{"reg-net", "y", "regression", "network", "R² 0.99"},
		{"cls-trees", "class", "auto", "trees", "accuracy 0.9"},
		{"cls-net", "class", "classification", "network", "accuracy 0.9"},
		{"reg-linear", "y", "regression", "linear", "R² 0.99"},
		{"cls-linear", "class", "classification", "linear", "accuracy 0.9"},
	} {
		t.Run(c.name, func(t *testing.T) {
			ignore := "id,class,city"
			if c.target == "class" {
				ignore = "id,y,city"
			}
			m := filepath.Join(dir, c.name+".json")
			out, err := cli(t, "train", data, "-target", c.target, "-task", c.task, "-learner", c.learner,
				"-ignore", ignore, "-comma", ";", "-out", m, "-epochs", "200")
			if err != nil {
				t.Fatalf("%v\n%s", err, out)
			}
			t.Log(out)
			if !strings.Contains(out, c.want) {
				t.Fatalf("missing %q in\n%s", c.want, out)
			}
			if out, err = cli(t, "evaluate", m, data, "-comma", ";"); err != nil || !strings.Contains(out, c.want[:3]) {
				t.Fatalf("evaluate: %v\n%s", err, out)
			}
			pred := filepath.Join(dir, c.name+".csv")
			if out, err = cli(t, "predict", m, data, "-comma", ";", "-out", pred); err != nil {
				t.Fatalf("predict: %v\n%s", err, out)
			}
			b, _ := os.ReadFile(pred)
			lines := strings.Split(strings.TrimSpace(string(b)), "\n")
			if len(lines) != 1501 || !strings.HasPrefix(lines[0], "a,b,prediction") {
				t.Fatalf("predictions: %d lines, header %q", len(lines), lines[0])
			}
			onnxFile := filepath.Join(dir, c.name+".onnx")
			if out, err = cli(t, "export", m, "-out", onnxFile); err != nil || !strings.Contains(out, "input: float32 [N, 2]") {
				t.Fatalf("export: %v\n%s", err, out)
			}
			// read the ONNX file back: the model predicts what the original does
			back := filepath.Join(dir, c.name+"-imported.json")
			learner := "(" + c.learner // (network 2-…, (linear
			if c.learner == "trees" {
				learner = " trees)" // (498 trees)
			}
			if out, err = cli(t, "import", onnxFile, "-out", back); err != nil || !strings.Contains(out, "columns: a, b") || !strings.Contains(out, learner) {
				t.Fatalf("import: %v\n%s", err, out)
			}
			t.Log(out)
			if out, err = cli(t, "evaluate", back, data, "-comma", ";"); err != nil || !strings.Contains(out, c.want[:3]) {
				t.Fatalf("evaluate imported: %v\n%s", err, out)
			}
			predBack := filepath.Join(dir, c.name+"-imported.csv")
			if out, err = cli(t, "predict", back, data, "-comma", ";", "-out", predBack); err != nil {
				t.Fatalf("predict imported: %v\n%s", err, out)
			}
			samePredictions(t, pred, predBack)
			// explain needs a background of records
			one := filepath.Join(dir, c.name+"-record.json")
			_ = os.WriteFile(one, []byte(`{"a": 2, "b": 1}`), 0o644)
			if _, err = cli(t, "explain", back, one); err == nil {
				t.Fatal("explain without a background: accepted")
			}
			if out, err = cli(t, "import", onnxFile, "-out", back, "-background", data, "-comma", ";"); err != nil || !strings.Contains(out, "explanations compare with") {
				t.Fatalf("import -background: %v\n%s", err, out)
			}
			if out, err = cli(t, "explain", back, one); err != nil {
				t.Fatalf("explain imported: %v\n%s", err, out)
			}
		})
	}
	// predictions to standard output, without the input columns
	out, err := cli(t, "predict", filepath.Join(dir, "cls-trees.json"), data, "-comma", ";", "-keep=false")
	if err != nil || !strings.HasPrefix(out, "prediction,p_high,p_low\n") {
		t.Fatalf("predict: %v\n%.80s", err, out)
	}

	// missing numbers fail without -impute and are filled with it
	raw, _ := os.ReadFile(data)
	lines := strings.Split(string(raw), "\n")
	for i := 1; i < len(lines); i += 7 {
		if f := strings.Split(lines[i], ";"); len(f) == 6 {
			f[1] = ""
			lines[i] = strings.Join(f, ";")
		}
	}
	gaps := filepath.Join(dir, "gaps.csv")
	if err := os.WriteFile(gaps, []byte(strings.Join(lines, "\n")), 0o644); err != nil {
		t.Fatal(err)
	}
	args := []string{"train", gaps, "-target", "y", "-learner", "linear", "-ignore", "id,class,city", "-comma", ";", "-out", filepath.Join(dir, "gaps.json")}
	if out, err := cli(t, args...); err == nil || !strings.Contains(out+err.Error(), "missing value") {
		t.Fatalf("without -impute: %v\n%s", err, out)
	}
	if out, err := cli(t, append(args, "-impute")...); err != nil || !strings.Contains(out, "R² 0.") {
		t.Fatalf("with -impute: %v\n%s", err, out)
	}
}

func TestErrors(t *testing.T) {
	dir := t.TempDir()
	data := writeCSV(t, dir, 200, true)
	m := filepath.Join(dir, "m.json")
	if out, err := cli(t, "train", data, "-target", "class", "-comma", ";", "-ignore", "id,y", "-out", m, "-epochs", "5", "-test", "0"); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	for name, args := range map[string][]string{
		"no command":       {},
		"unknown command":  {"fly"},
		"no target":        {"train", data},
		"missing target":   {"train", data, "-target", "nope", "-comma", ";"},
		"bad task":         {"train", data, "-target", "y", "-task", "x", "-comma", ";"},
		"bad learner":      {"train", data, "-target", "y", "-learner", "jungle", "-comma", ";"},
		"bad hidden":       {"train", data, "-target", "y", "-hidden", "a", "-comma", ";", "-ignore", "id,class"},
		"bad test":         {"train", data, "-target", "y", "-test", "1"},
		"bad comma":        {"train", data, "-target", "y", "-comma", ";;"},
		"missing file":     {"train", filepath.Join(dir, "none.csv"), "-target", "y"},
		"too many":         {"evaluate", m},
		"missing model":    {"evaluate", filepath.Join(dir, "none.json"), data},
		"categorical onnx": {"export", m, "-out", filepath.Join(dir, "m.onnx")},
		"bad flag":         {"predict", "-x", m, data},
		"learn with trees": {"serve", filepath.Join(dir, "none.json")},
		"bad loss":         {"train", data, "-target", "y", "-comma", ";", "-loss", "cubic"},
		"bad huber":        {"train", data, "-target", "y", "-comma", ";", "-loss", "huber=-1"},
		"loss with args":   {"train", data, "-target", "y", "-comma", ";", "-loss", "absolute=2"},
		"bad interval":     {"train", data, "-target", "y", "-comma", ";", "-interval", "1.5"},
		"interval linear":  {"train", data, "-target", "y", "-comma", ";", "-ignore", "id,class", "-learner", "linear", "-interval", "0.8"},
		"loss class":       {"train", data, "-target", "class", "-comma", ";", "-ignore", "id,y", "-loss", "absolute"},
	} {
		if _, err := cli(t, args...); err == nil {
			t.Errorf("%s: expected error", name)
		}
	}
	if _, err := cli(t); !errors.Is(err, flag.ErrHelp) {
		t.Error("usage")
	}
	if out, err := cli(t, "version"); err != nil || !strings.HasPrefix(out, "gopher-learn ") {
		t.Errorf("version: %q", out)
	}
	if out, err := cli(t, "help"); err != nil || !strings.Contains(out, "Usage") {
		t.Errorf("help: %q", out)
	}
	empty := filepath.Join(dir, "empty.csv")
	_ = os.WriteFile(empty, []byte("a,b\n"), 0o644)
	if _, err := cli(t, "evaluate", m, empty); err == nil {
		t.Error("empty CSV")
	}
	if _, err := cli(t, "predict", m, data, "-out", filepath.Join(dir, "missing", "p.csv"), "-comma", ";"); err == nil {
		t.Error("unwritable output")
	}
}

func request(t *testing.T, srv *httptest.Server, method, path, body string) (int, string) {
	t.Helper()
	req, _ := http.NewRequest(method, srv.URL+path, strings.NewReader(body))
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = resp.Body.Close() }()
	b, _ := io.ReadAll(resp.Body)
	return resp.StatusCode, string(b)
}

func TestServe(t *testing.T) {
	dir := t.TempDir()
	data := writeCSV(t, dir, 800, true)
	cls, reg, trees := filepath.Join(dir, "c.json"), filepath.Join(dir, "r.json"), filepath.Join(dir, "t.json")
	for _, args := range [][]string{
		{"train", data, "-target", "class", "-ignore", "id,y", "-comma", ";", "-out", cls},
		{"train", data, "-target", "y", "-ignore", "id,class", "-comma", ";", "-out", reg},
		{"train", data, "-target", "class", "-ignore", "id,y", "-comma", ";", "-out", trees, "-learner", "trees"},
	} {
		if out, err := cli(t, args...); err != nil {
			t.Fatalf("%v\n%s", err, out)
		}
	}
	start := func(path string, learn bool, save string) *httptest.Server {
		t.Helper()
		m, err := persist.LoadModel(path)
		if err != nil {
			t.Fatal(err)
		}
		h, err := newServer(m, options{learn: learn, save: save, holdout: 50}, slog.New(slog.DiscardHandler))
		if err != nil {
			t.Fatal(err)
		}
		srv := httptest.NewServer(h)
		t.Cleanup(srv.Close)
		return srv
	}

	// prediction only
	srv := start(trees, false, "")
	for _, c := range []struct {
		method, path, body string
		code               int
		contains           string
	}{
		{"GET", "/health", "", 200, `"ok"`},
		{"GET", "/model", "", 200, `"learner":"trees"`},
		{"POST", "/predict", `{"a": 2.5, "b": "3", "city": "rome"}`, 200, `"label":"high"`},
		{"POST", "/predict", `{"records": [{"a": -2, "b": 0, "city": "berlin"}, {"a": 1}]}`, 200, `"label":"low"`},
		{"POST", "/predict", `{"records": [{"a": 1}]}`, 200, `"error"`},
		{"POST", "/predict", `{"records": 5}`, 400, "array"},
		{"POST", "/predict", `{"a": [1]}`, 400, "string, number or boolean"},
		{"POST", "/predict", `{"a": 1, "city": "rome"}`, 400, "missing"},
		{"POST", "/predict", `nope`, 400, "error"},
		{"POST", "/feedback", `{}`, 404, ""},
		{"POST", "/explain", `{"a": 2.5, "b": "3", "city": "rome"}`, 200, `"scale":"log-odds"`},
		{"POST", "/explain", `{"a": 2.5, "b": "3", "city": "rome"}`, 200, `{"column":"city","value":`},
		{"POST", "/explain", `{"records": [{"a": -2, "b": 0, "city": "berlin"}, {"a": 1}]}`, 200, `"error"`},
		{"POST", "/explain", `{"records": [{"a": -2, "b": 0, "city": "berlin"}]}`, 200, `"explanations":[{"label":"low"`},
		{"POST", "/explain", `{"records": 5}`, 400, "array"},
		{"POST", "/explain", `{"a": [1]}`, 400, "string, number or boolean"},
		{"POST", "/explain", `{"a": 1}`, 400, "missing"},
		{"POST", "/explain", `nope`, 400, "error"},
	} {
		code, body := request(t, srv, c.method, c.path, c.body)
		if code != c.code || !strings.Contains(body, c.contains) {
			t.Errorf("%s %s %s: %d %s", c.method, c.path, c.body, code, body)
		}
	}

	// learning classification service that saves new versions
	saved := filepath.Join(dir, "live.json")
	srv = start(cls, true, saved)
	rng := rand.New(rand.NewPCG(5, 5))
	for i := range 300 {
		a, b := rng.NormFloat64(), rng.Float64()*10
		city := []string{"berlin", "paris", "rome"}[rng.IntN(3)]
		label := "low"
		if a+b/5 > 1 || city == "rome" {
			label = "high"
		}
		id := fmt.Sprintf("req-%d", i)
		code, body := request(t, srv, "POST", "/predict", fmt.Sprintf(`{"id": %q, "a": %g, "b": %g, "city": %q}`, id, a, b, city))
		if code != 200 || !strings.Contains(body, id) {
			t.Fatalf("predict: %d %s", code, body)
		}
		if code, body = request(t, srv, "POST", "/feedback", fmt.Sprintf(`{"id": %q, "label": %q}`, id, label)); code != 200 {
			t.Fatalf("feedback: %d %s", code, body)
		}
	}
	code, body := request(t, srv, "GET", "/stats", "")
	if code != 200 || !strings.Contains(body, `"Feedback":300`) {
		t.Fatalf("stats: %d %s", code, body)
	}
	if code, body := request(t, srv, "POST", "/explain", `{"id": "x", "a": 1, "b": 1, "city": "rome"}`); code != 200 || !strings.Contains(body, `"scale":"probability"`) {
		t.Errorf("explain with -learn: %d %s", code, body)
	}
	if _, err := persist.LoadModel(saved); err != nil {
		t.Fatalf("saved model: %v", err)
	}
	for _, c := range []struct {
		path, body string
		code       int
	}{
		{"/feedback", `{"id": "nope", "label": "low"}`, 404},
		{"/feedback", `{"id": `, 400},
		{"/predict", `{"id": 5, "a": 1, "b": 1, "city": "rome"}`, 400},
		{"/predict", `{"id": "req-x", "a": 1, "b": 1, "city": "rome"}`, 200},
		{"/predict", `{"id": "req-x", "a": 1, "b": 1, "city": "rome"}`, 409},
		{"/predict", `{"a": 1, "city": "rome"}`, 400},
		{"/feedback", `{"id": "req-x", "label": "medium"}`, 400},
	} {
		if code, body := request(t, srv, "POST", c.path, c.body); code != c.code {
			t.Errorf("%s %s: %d %s", c.path, c.body, code, body)
		}
	}

	// learning regression service
	srv = start(reg, true, "")
	code, body = request(t, srv, "POST", "/predict", `{"a": 1, "b": 2, "city": "paris"}`)
	if code != 200 || !strings.Contains(body, `"value"`) {
		t.Fatalf("predict: %d %s", code, body)
	}
	id := body[strings.Index(body, `"id":"`)+6:]
	id = id[:strings.Index(id, `"`)]
	for _, c := range []struct {
		body string
		code int
	}{
		{fmt.Sprintf(`{"id": %q}`, id), 400},
		{fmt.Sprintf(`{"id": %q, "value": 1e9}`, id), 200}, // the filter needs a warm-up first
		{fmt.Sprintf(`{"id": %q, "value": 1.0}`, id), 200},
	} {
		if code, body := request(t, srv, "POST", "/feedback", c.body); code != c.code {
			t.Errorf("feedback %s: %d %s", c.body, code, body)
		}
	}

	// trees cannot learn online
	m, _ := persist.LoadModel(trees)
	if _, err := newServer(m, options{learn: true}, slog.New(slog.DiscardHandler)); err == nil {
		t.Fatal("learning trees")
	}
}

func TestAuto(t *testing.T) {
	dir := t.TempDir()
	data := writeCSV(t, dir, 600, true)
	m := filepath.Join(dir, "auto.json")
	out, err := cli(t, "auto", data, "-target", "y", "-ignore", "id,class", "-comma", ";", "-learners", "linear,trees",
		"-folds", "3", "-goal", "size", "-max-size", "64KB", "-max-latency", "1s", "-budget", "1m", "-out", m)
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	t.Log(out)
	for _, want := range []string{"comparing models on 600 rows", "regression", "goal size", "* ", "chosen", "saved " + m + " (linear)"} {
		if !strings.Contains(out, want) {
			t.Fatalf("missing %q in\n%s", want, out)
		}
	}
	if out, err = cli(t, "evaluate", m, data, "-comma", ";"); err != nil || !strings.Contains(out, "R² 0.99") {
		t.Fatalf("evaluate: %v\n%s", err, out)
	}
	// ensembles compete and the winner is tuned
	out, err = cli(t, "auto", data, "-target", "y", "-ignore", "id,class", "-comma", ";", "-learners", "linear,trees,ensemble",
		"-folds", "3", "-trials", "4", "-out", filepath.Join(dir, "e.json"))
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	for _, want := range []string{"voting", "stacking", "vote of", "tune:", "4 configurations", "Before rmse"} {
		if !strings.Contains(out, want) {
			t.Fatalf("missing %q in\n%s", want, out)
		}
	}
	if out, err = cli(t, "auto", data, "-target", "y", "-ignore", "id,class", "-comma", ";", "-learners", "linear", "-folds", "3", "-trials", "-1",
		"-out", filepath.Join(dir, "n.json")); err != nil || strings.Contains(out, "tune:") {
		t.Fatalf("no tuning: %v\n%s", err, out)
	}
	// classification with a chosen metric
	if out, err = cli(t, "auto", data, "-target", "class", "-ignore", "id,y", "-comma", ";", "-learners", "linear", "-folds", "3",
		"-task", "classification", "-metric", "macro-f1", "-out", filepath.Join(dir, "c.json")); err != nil || !strings.Contains(out, "macro-f1") {
		t.Fatalf("classification: %v\n%s", err, out)
	}
	// calibration with Platt scaling only, and a decision threshold
	if out, err = cli(t, "auto", data, "-target", "class", "-ignore", "id,y", "-comma", ";", "-learners", "linear", "-folds", "3",
		"-task", "classification", "-calibration", "platt", "-threshold", "max-f1", "-out", filepath.Join(dir, "p.json")); err != nil ||
		!strings.Contains(out, "with Platt scaling") || strings.Contains(out, "isotonic") || !strings.Contains(out, "threshold:") {
		t.Fatalf("calibration and threshold: %v\n%s", err, out)
	}
	if out, err = cli(t, "auto", data, "-target", "class", "-ignore", "id,y", "-comma", ";", "-learners", "linear", "-folds", "3",
		"-task", "classification", "-calibration", "none", "-out", filepath.Join(dir, "p.json")); err != nil || strings.Contains(out, "calibration:") {
		t.Fatalf("no calibration: %v\n%s", err, out)
	}
	// no model meets the limits: the report is printed anyway
	out, err = cli(t, "auto", data, "-target", "y", "-ignore", "id,class", "-comma", ";", "-learners", "linear", "-folds", "3", "-max-size", "10", "-task", "regression")
	if err == nil || !strings.Contains(out, "larger than MaxSize") {
		t.Fatalf("limit: %v\n%s", err, out)
	}
	for name, args := range map[string][]string{
		"no target":   {"auto", data},
		"goal":        {"auto", data, "-target", "y", "-goal", "cheap"},
		"task":        {"auto", data, "-target", "y", "-task", "ranking"},
		"size":        {"auto", data, "-target", "y", "-max-size", "big"},
		"metric":      {"auto", data, "-target", "y", "-metric", "fun"},
		"learner":     {"auto", data, "-target", "y", "-learners", "forest"},
		"calibration": {"auto", data, "-target", "y", "-calibration", "sigmoid"},
		"threshold":   {"auto", data, "-target", "y", "-threshold", "max-recall"},
		"positive":    {"auto", data, "-target", "y", "-positive", "yes"},
		"no file":     {"auto", filepath.Join(dir, "none.csv"), "-target", "y"},
		"no argument": {"auto", "-target", "y"},
	} {
		if _, err := cli(t, args...); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	for in, want := range map[string]int{"500": 500, "64KB": 65536, "1.5 mb": 3 << 19, "10b": 10} {
		if got, err := parseSize(in); err != nil || got != want {
			t.Errorf("parseSize(%q) = %d, %v", in, got, err)
		}
	}
	if _, err := parseSize("-1KB"); err == nil {
		t.Error("negative size")
	}
}

func TestLevels(t *testing.T) {
	dir := t.TempDir()
	var b strings.Builder
	b.WriteString("tier,spend,churn\n")
	for i := range 300 {
		tier := []string{"bronze", "silver", "gold"}[i%3]
		churn := "no"
		if i%3 == 0 && i%2 == 0 {
			churn = "yes"
		}
		fmt.Fprintf(&b, "%s,%d,%s\n", tier, i%17, churn)
	}
	data := filepath.Join(dir, "tiers.csv")
	if err := os.WriteFile(data, []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
	out, err := cli(t, "train", data, "-target", "churn", "-learner", "linear", "-levels", "tier=bronze,silver,gold", "-out", filepath.Join(dir, "m.json"))
	if err != nil || !strings.Contains(out, "bronze < silver < gold") {
		t.Fatalf("train: %v\n%s", err, out)
	}
	out, err = cli(t, "auto", data, "-target", "churn", "-learners", "linear", "-folds", "3", "-levels", "tier=bronze, silver, gold", "-out", filepath.Join(dir, "a.json"))
	if err != nil || !strings.Contains(out, "tier (ordinal, bronze < silver < gold)") {
		t.Fatalf("auto: %v\n%s", err, out)
	}
	for name, args := range map[string][]string{
		"one level":     {"train", data, "-target", "churn", "-levels", "tier=gold"},
		"no column":     {"train", data, "-target", "churn", "-levels", "=a,b"},
		"twice":         {"auto", data, "-target", "churn", "-levels", "tier=a,b", "-levels", "tier=c,d"},
		"unknown level": {"train", data, "-target", "churn", "-levels", "tier=bronze,gold"},
		"no such":       {"auto", data, "-target", "churn", "-levels", "plan=a,b"},
	} {
		if _, err := cli(t, args...); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

// TestDocumentation checks that the command documentation (doc.go) names
// every command and every flag, so the page on pkg.go.dev stays complete.
func TestDocumentation(t *testing.T) {
	src, err := os.ReadFile("doc.go")
	if err != nil {
		t.Fatal(err)
	}
	doc := string(src)
	for _, cmd := range []string{"train", "auto", "evaluate", "predict", "explain", "export", "import", "serve", "datasets", "try", "stream"} {
		if !strings.Contains(doc, "# "+strings.ToUpper(cmd[:1])+cmd[1:]+"\n") {
			t.Errorf("no section for %s", cmd)
		}
		out, _ := cli(t, cmd, "-h")
		for _, line := range strings.Split(out, "\n") {
			if !strings.HasPrefix(line, "  -") {
				continue
			}
			name, _, _ := strings.Cut(strings.TrimPrefix(line, "  "), " ")
			if !strings.Contains(doc, name+" ") && !strings.Contains(doc, name+",") && !strings.Contains(doc, name+":") {
				t.Errorf("%s: flag %s is not documented", cmd, name)
			}
		}
	}
}

func TestLossAndInterval(t *testing.T) {
	dir := t.TempDir()
	data := writeCSV(t, dir, 600, false)
	m := filepath.Join(dir, "m.json")
	for _, loss := range []string{"absolute", "huber", "huber=0.5", "squared"} {
		if out, err := cli(t, "train", data, "-target", "y", "-comma", ";", "-ignore", "id,class", "-out", m, "-epochs", "20", "-loss", loss, "-interval", "0.8"); err != nil {
			t.Fatalf("%s: %v\n%s", loss, err, out)
		}
	}
	p := filepath.Join(dir, "p.csv")
	if out, err := cli(t, "predict", m, data, "-comma", ";", "-keep=false", "-out", p); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	got, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(string(got)), "\n")
	if lines[0] != "prediction,low,high" || len(lines) != 601 {
		t.Fatalf("header %q, %d lines", lines[0], len(lines))
	}
	var v, lo, hi float64
	if _, err := fmt.Sscanf(strings.ReplaceAll(lines[1], ",", " "), "%g %g %g", &v, &lo, &hi); err != nil || lo > hi {
		t.Errorf("row %q", lines[1])
	}
	if _, err := cli(t, "export", m, "-out", filepath.Join(dir, "m.onnx")); err == nil {
		t.Error("exported a model with intervals")
	}
	if _, err := cli(t, "serve", m, "-learn"); err == nil {
		t.Error("served a model with intervals with -learn")
	}
	if out, err := cli(t, "train", data, "-target", "y", "-comma", ";", "-ignore", "id,class", "-out", m, "-learner", "trees", "-interval", "0.8"); err != nil {
		t.Fatalf("trees: %v\n%s", err, out)
	}
	if out, err := cli(t, "predict", m, data, "-comma", ";", "-keep=false", "-out", p); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	if got, err = os.ReadFile(p); err != nil || !strings.HasPrefix(string(got), "prediction,low,high\n") {
		t.Errorf("trees: %v %q", err, string(got[:min(len(got), 40)]))
	}
}

func TestExplainCommand(t *testing.T) {
	dir := t.TempDir()
	data := writeCSV(t, dir, 600, true)
	m := filepath.Join(dir, "m.json")
	if out, err := cli(t, "train", data, "-target", "y", "-ignore", "id,class", "-comma", ";", "-out", m, "-learner", "trees", "-interval", "0.8"); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	one, many := filepath.Join(dir, "one.json"), filepath.Join(dir, "many.json")
	_ = os.WriteFile(one, []byte(`{"a": 2, "b": 1, "city": "rome"}`), 0o644)
	_ = os.WriteFile(many, []byte(`{"records": [{"a": 2, "b": 1, "city": "rome"}, {"a": -1, "b": 9, "city": "paris"}]}`), 0o644)
	out, err := cli(t, "explain", m, one)
	if err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	t.Logf("\n%s", out)
	// y = 3a - 2b + 5: a and b matter, city not
	lines := strings.Split(out, "\n")
	if !strings.HasPrefix(out, "prediction: value ") || !strings.Contains(out, "(exact)") || len(lines) < 5 ||
		!strings.HasPrefix(strings.TrimSpace(lines[3]), "a ") && !strings.HasPrefix(strings.TrimSpace(lines[3]), "b ") {
		t.Errorf("table:\n%s", out)
	}
	if out, err = cli(t, "explain", m, many, "-top", "1"); err != nil || strings.Count(out, "(2 more)") != 2 {
		t.Errorf("-top 1: %v\n%s", err, out)
	}
	out, err = cli(t, "explain", m, many, "-json")
	if err != nil {
		t.Fatal(err)
	}
	var es []model.Explanation
	if err := json.Unmarshal([]byte(out), &es); err != nil || len(es) != 2 || len(es[0].Contributions) != 3 {
		t.Fatalf("JSON %v:\n%s", err, out)
	}
	if out, err = cli(t, "explain", m, one, "-json"); err != nil || !strings.HasPrefix(out, "{") {
		t.Errorf("one as JSON: %v\n%s", err, out)
	}
	arr := filepath.Join(dir, "arr.json")
	_ = os.WriteFile(arr, []byte(`[{"a": 2, "b": 1, "city": "rome"}]`), 0o644)
	if _, err := cli(t, "explain", m, arr); err != nil {
		t.Errorf("array: %v", err)
	}
	for name, content := range map[string]string{
		"bad.json": "nope", "empty.json": "[]", "invalid.json": `{"a": "x", "b": 1, "city": "rome"}`,
		"nested.json": `{"a": [1]}`, "records.json": `{"records": 1}`, "broken-array.json": "[1",
	} {
		path := filepath.Join(dir, name)
		_ = os.WriteFile(path, []byte(content), 0o644)
		if _, err := cli(t, "explain", m, path); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	if _, err := cli(t, "explain", m, filepath.Join(dir, "missing.json")); err == nil {
		t.Error("missing file")
	}
	if _, err := cli(t, "explain", m, one, "-top", "-1"); err == nil {
		t.Error("-top -1")
	}
	if _, err := cli(t, "explain", filepath.Join(dir, "missing.json"), one); err == nil {
		t.Error("missing model")
	}
}

func TestServeAnomaly(t *testing.T) {
	dir := t.TempDir()
	data := writeCSV(t, dir, 800, true)
	cls, trees := filepath.Join(dir, "c.json"), filepath.Join(dir, "t.json")
	for _, args := range [][]string{
		{"train", data, "-target", "class", "-ignore", "id,y", "-comma", ";", "-out", cls, "-epochs", "5"},
		{"train", data, "-target", "class", "-ignore", "id,y", "-comma", ";", "-out", trees, "-learner", "trees"},
	} {
		if out, err := cli(t, args...); err != nil {
			t.Fatalf("%v\n%s", err, out)
		}
	}
	for _, c := range []struct {
		path  string
		learn bool
	}{{trees, false}, {cls, true}} {
		m, err := persist.LoadModel(c.path)
		if err != nil {
			t.Fatal(err)
		}
		h, err := newServer(m, options{learn: c.learn, holdout: 50, anomaly: 0.01}, slog.New(slog.DiscardHandler))
		if err != nil {
			t.Fatal(err)
		}
		srv := httptest.NewServer(h)
		rng := rand.New(rand.NewPCG(3, 3))
		for i := range 300 {
			body := fmt.Sprintf(`{"a": %g, "b": %g, "city": %q}`, rng.NormFloat64(), rng.Float64()*10, []string{"berlin", "paris", "rome"}[rng.IntN(3)])
			code, out := request(t, srv, "POST", "/predict", body)
			if code != 200 || strings.Contains(out, "anomaly") != (i >= 256) {
				t.Fatalf("learn %v, record %d: %d %s", c.learn, i, code, out)
			}
		}
		code, out := request(t, srv, "POST", "/predict", `{"a": 40, "b": -30, "city": "rome"}`)
		if code != 200 || !strings.Contains(out, `"anomaly":1,"anomalous":true`) {
			t.Errorf("learn %v, far record: %d %s", c.learn, code, out)
		}
		if _, out := request(t, srv, "GET", "/model", ""); !strings.Contains(out, `"anomaly":true`) {
			t.Errorf("/model: %s", out)
		}
		srv.Close()
	}
	m, _ := persist.LoadModel(trees)
	if _, err := newServer(m, options{anomaly: 0.7}, slog.New(slog.DiscardHandler)); err == nil {
		t.Error("-anomaly 0.7")
	}
	old := *m
	old.Means = nil
	if _, err := newServer(&old, options{anomaly: 0.01}, slog.New(slog.DiscardHandler)); err != nil {
		t.Errorf("model without means: %v", err)
	}
}

// samePredictions compares two prediction files: the same labels, and
// numbers within float32 rounding.
func samePredictions(t *testing.T, a, b string) {
	t.Helper()
	read := func(path string) [][]string {
		f, err := os.Open(path)
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = f.Close() }()
		rows, err := csv.NewReader(f).ReadAll()
		if err != nil {
			t.Fatal(err)
		}
		return rows
	}
	x, y := read(a), read(b)
	if len(x) != len(y) || !slices.Equal(x[0], y[0]) {
		t.Fatalf("%d and %d rows, headers %v and %v", len(x), len(y), x[0], y[0])
	}
	for r := 1; r < len(x); r++ {
		for c := range x[r] {
			u, err1 := strconv.ParseFloat(x[r][c], 64)
			v, err2 := strconv.ParseFloat(y[r][c], 64)
			if err1 == nil && err2 == nil {
				if math.Abs(u-v) > 1e-4*max(1, math.Abs(u)) {
					t.Fatalf("row %d %s: %v and %v", r, x[0][c], u, v)
				}
			} else if x[r][c] != y[r][c] {
				t.Fatalf("row %d %s: %q and %q", r, x[0][c], x[r][c], y[r][c])
			}
		}
	}
}

// TestServeState restarts a learning server with -state: feedback for a
// prediction of before the restart is accepted.
func TestServeState(t *testing.T) {
	dir := t.TempDir()
	data := writeCSV(t, dir, 600, true)
	cls := filepath.Join(dir, "c.json")
	if out, err := cli(t, "train", data, "-target", "class", "-ignore", "id,y", "-comma", ";", "-out", cls); err != nil {
		t.Fatalf("%v\n%s", err, out)
	}
	m, err := persist.LoadModel(cls)
	if err != nil {
		t.Fatal(err)
	}
	state := filepath.Join(dir, "state.json")
	start := func() (*server, *httptest.Server) {
		h, err := newServer(m, options{learn: true, state: state, holdout: 50}, slog.New(slog.DiscardHandler))
		if err != nil {
			t.Fatal(err)
		}
		srv := httptest.NewServer(h)
		t.Cleanup(srv.Close)
		return h, srv
	}
	h, srv := start()
	if h.restored != "" {
		t.Fatalf("restored %q from a file that does not exist", h.restored)
	}
	for i := range 40 {
		code, body := request(t, srv, "POST", "/predict", fmt.Sprintf(`{"id": "r%d", "a": 1, "b": 2, "city": "rome"}`, i))
		if code != 200 {
			t.Fatalf("%d %s", code, body)
		}
		if i < 30 {
			if code, body = request(t, srv, "POST", "/feedback", fmt.Sprintf(`{"id": "r%d", "label": "high"}`, i)); code != 200 {
				t.Fatalf("feedback: %d %s", code, body)
			}
		}
	}
	h.saveState()
	srv.Close()

	h, srv = start()
	if !strings.Contains(h.restored, "10 predictions waiting for feedback") {
		t.Fatalf("restored %q", h.restored)
	}
	if code, body := request(t, srv, "POST", "/feedback", `{"id": "r35", "label": "high"}`); code != 200 {
		t.Fatalf("feedback after the restart: %d %s", code, body)
	}
	if code, body := request(t, srv, "POST", "/feedback", `{"id": "r5", "label": "low"}`); code != 200 {
		t.Fatalf("correction after the restart: %d %s", code, body)
	}
	if _, err := newServer(m, options{state: state}, slog.New(slog.DiscardHandler)); err == nil {
		t.Error("-state without -learn: accepted")
	}
	_ = os.WriteFile(state, []byte("{"), 0o644)
	if _, err := newServer(m, options{learn: true, state: state}, slog.New(slog.DiscardHandler)); err == nil {
		t.Error("a broken state file: accepted")
	}
}

func TestWriteAtomic(t *testing.T) {
	path := filepath.Join(t.TempDir(), "f.json")
	if err := writeAtomic(path, func(w io.Writer) error { _, err := io.WriteString(w, "ok"); return err }); err != nil {
		t.Fatal(err)
	}
	if b, _ := os.ReadFile(path); string(b) != "ok" {
		t.Fatalf("%q", b)
	}
	if info, _ := os.Stat(path); runtime.GOOS != "windows" && runtime.GOOS != "wasip1" && info.Mode().Perm()&0o044 == 0 { // WASI has no file permissions
		t.Fatalf("mode %v", info.Mode())
	}
	if err := writeAtomic(path, func(io.Writer) error { return errors.New("broken") }); err == nil {
		t.Fatal("a failing write: accepted")
	}
	if b, _ := os.ReadFile(path); string(b) != "ok" {
		t.Fatalf("a failing write changed the file: %q", b)
	}
	if left, _ := filepath.Glob(path + ".*.tmp"); len(left) != 0 {
		t.Fatalf("temporary files left: %v", left)
	}
}

// TestServeForest serves a forest that keeps learning and saves itself.
func TestServeForest(t *testing.T) {
	dir := t.TempDir()
	data := writeCSV(t, dir, 3000, true)
	path := filepath.Join(dir, "f.json")
	out, err := cli(t, "train", data, "-target", "class", "-ignore", "id,y", "-comma", ";", "-learner", "forest", "-out", path)
	if err != nil || !strings.Contains(out, "forest") {
		t.Fatalf("%v\n%s", err, out)
	}
	m, err := persist.LoadModel(path)
	if err != nil {
		t.Fatal(err)
	}
	saved := filepath.Join(dir, "live.json")
	h, err := newServer(m, options{learn: true, save: saved, holdout: 50}, slog.New(slog.DiscardHandler))
	if err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(h)
	defer srv.Close()
	if code, body := request(t, srv, "GET", "/model", ""); code != 200 || !strings.Contains(body, `"learner":"forest"`) || !strings.Contains(body, `"learning":true`) {
		t.Fatalf("%d %s", code, body)
	}
	rng := rand.New(rand.NewPCG(5, 5))
	for i := range 600 {
		a, b := rng.NormFloat64(), rng.Float64()*10
		city := []string{"berlin", "paris", "rome"}[rng.IntN(3)]
		label := "low"
		if a+b/5 > 1 || city == "rome" {
			label = "high"
		}
		body := fmt.Sprintf(`{"id": "f%d", "a": %g, "b": %g, "city": %q}`, i, a, b, city)
		if code, resp := request(t, srv, "POST", "/predict", body); code != 200 {
			t.Fatalf("%d %s", code, resp)
		}
		if code, resp := request(t, srv, "POST", "/feedback", fmt.Sprintf(`{"id": "f%d", "label": %q}`, i, label)); code != 200 {
			t.Fatalf("feedback: %d %s", code, resp)
		}
	}
	if code, body := request(t, srv, "GET", "/stats", ""); code != 200 || strings.Contains(body, `"Published":0`) {
		t.Fatalf("%d %s", code, body)
	}
	if code, body := request(t, srv, "POST", "/explain", `{"a": 2.5, "b": "3", "city": "rome"}`); code != 200 || !strings.Contains(body, `"scale":"probability"`) {
		t.Fatalf("explain: %d %s", code, body)
	}
	live, err := persist.LoadModel(saved)
	if err != nil {
		t.Fatal(err)
	}
	if live.Forest == nil || live.Forest.Samples <= m.Forest.Samples {
		t.Fatalf("the saved forest did not learn: %v", live.Forest)
	}
	if out, err := cli(t, "export", path, "-out", filepath.Join(dir, "f.onnx")); err == nil || !strings.Contains(out+err.Error(), "forest") {
		t.Errorf("export of a forest: %v %s", err, out)
	}
}

func TestMonotoneFlag(t *testing.T) {
	m := monotone{}
	if err := m.Set("income=+1, debt=-1"); err != nil || m["income"] != 1 || m["debt"] != -1 {
		t.Fatalf("%v %v", m, err)
	}
	if err := m.Set("age=up"); err != nil || m["age"] != 1 {
		t.Fatalf("%v %v", m, err)
	}
	for _, bad := range []string{"income=+1", "x=0", "=1", "y"} {
		if err := m.Set(bad); err == nil {
			t.Errorf("%q accepted", bad)
		}
	}
}
