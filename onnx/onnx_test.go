package onnx

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/gbdt"
	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/linear"
	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/nn"
)

// exported is a model with its ONNX bytes and a Go reference.
type exported struct {
	name   string
	onnx   []byte
	inputs [][]float64
	// want returns the expected outputs of the Go model.
	want func(x []float64) (out []float64, label int)
	// output is the name of the float output.
	output string
}

func rows(n, d int, seed uint64, scale float64) [][]float64 {
	rng := rand.New(rand.NewPCG(seed, seed))
	out := make([][]float64, n)
	for i := range out {
		out[i] = make([]float64, d)
		for j := range out[i] {
			// float32 values, so that tree decisions are exact
			out[i][j] = float64(float32(scale * rng.NormFloat64()))
		}
	}
	return out
}

func classSet(n, d, k int, seed uint64) *learn.Set {
	rng := rand.New(rand.NewPCG(seed, seed))
	s := learn.NewSet(nn.Classification)
	labels := []string{"a", "b", "c", "d"}[:k]
	for _, l := range labels {
		_ = s.AddClass(l)
	}
	for range n {
		x := make([]float64, d)
		for j := range x {
			x[j] = rng.NormFloat64()
		}
		c := 0
		if x[0]*x[1] > 0 {
			c = 1
		}
		if k > 2 && x[2] > 0.8 {
			c = 2
		}
		_ = s.Add(learn.NewClassificationSample(x, labels[c%k]))
	}
	return s
}

func regSet(n, d int, seed uint64) *learn.Set {
	rng := rand.New(rand.NewPCG(seed, seed))
	s := learn.NewSet(nn.Regression)
	for range n {
		x := make([]float64, d)
		for j := range x {
			x[j] = rng.NormFloat64()
		}
		_ = s.Add(learn.NewRegressionSample(x, math.Sin(x[0])+x[1]*x[1]+0.1*rng.NormFloat64()))
	}
	return s
}

func export(t testing.TB, fn func(*bytes.Buffer) error) []byte {
	t.Helper()
	var b bytes.Buffer
	if err := fn(&b); err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}

// cases returns every kind of exported model.
func cases(t testing.TB) []exported {
	var out []exported
	probs := func(p []float64) ([]float64, int) { return p, nn.ArgMax(p) }

	// networks with every activation and layer normalization
	for _, c := range []struct {
		name   string
		cfg    nn.Config
		labels bool
	}{
		{"network-softmax", nn.Config{Inputs: 4, Hidden: []int{8, 6}, Labels: []string{"x", "y", "z"}, HiddenActivation: nn.Tanh, OutputActivation: nn.Softmax}, true},
		{"network-relu-norm", nn.Config{Inputs: 4, Hidden: []int{16}, Outputs: 2, HiddenActivation: nn.ReLU, OutputActivation: nn.Sigmoid, LayerNorm: true}, false},
		{"network-linear", nn.Config{Inputs: 4, Hidden: []int{5}, Outputs: 1, HiddenActivation: nn.Sigmoid, OutputActivation: nn.Linear}, false},
	} {
		c.cfg.Rand = rand.New(rand.NewPCG(1, 1))
		net, err := nn.New(c.cfg)
		if err != nil {
			t.Fatal(err)
		}
		// trained a little, so the biases and norm parameters are not trivial
		xs := rows(64, 4, 2, 1)
		ys := make([][]float64, len(xs))
		for i := range ys {
			ys[i] = make([]float64, net.OutputSize())
			ys[i][i%net.OutputSize()] = 1
		}
		for range 20 {
			_, _ = net.TrainBatch(xs, ys, 0.1)
		}
		out = append(out, exported{
			name: c.name, onnx: export(t, func(b *bytes.Buffer) error { return Network(b, net) }), inputs: rows(50, 4, 3, 1.5), output: "output",
			want: func(x []float64) ([]float64, int) {
				o, _ := net.Predict(x)
				if !c.labels {
					return o, -1
				}
				return o, nn.ArgMax(o)
			},
		})
	}

	reg, _ := linear.FitRegression(regSet(300, 3, 4), linear.RegressionConfig{})
	out = append(out, exported{
		name: "linear-regression", onnx: export(t, func(b *bytes.Buffer) error { return Regression(b, reg) }), inputs: rows(50, 3, 5, 1), output: "value",
		want: func(x []float64) ([]float64, int) { v, _ := reg.Predict(x); return []float64{v}, -1 },
	})
	logi, _ := linear.FitLogistic(classSet(400, 3, 3, 6), linear.LogisticConfig{})
	out = append(out, exported{
		name: "logistic-regression", onnx: export(t, func(b *bytes.Buffer) error { return Logistic(b, logi) }), inputs: rows(50, 3, 7, 1), output: "probabilities",
		want: func(x []float64) ([]float64, int) { p, _ := logi.Probabilities(x); return probs(p) },
	})

	for _, k := range []int{2, 3} {
		m, _ := gbdt.Fit(classSet(800, 4, k, 8), gbdt.Config{Trees: 40, Seed: 1})
		out = append(out, exported{
			name: fmt.Sprintf("gbdt-%d-classes", k), onnx: export(t, func(b *bytes.Buffer) error { return GBDT(b, m) }), inputs: rows(80, 4, 9, 1), output: "probabilities",
			want: func(x []float64) ([]float64, int) { p, _ := m.Probabilities(x); return probs(p) },
		})
	}
	gr, _ := gbdt.Fit(regSet(800, 3, 10), gbdt.Config{Trees: 60})
	out = append(out, exported{
		name: "gbdt-regression", onnx: export(t, func(b *bytes.Buffer) error { return GBDT(b, gr) }), inputs: rows(80, 3, 11, 1), output: "value",
		want: func(x []float64) ([]float64, int) { v, _ := gr.Predict(x); return []float64{v}, -1 },
	})

	// models on raw records: scaling inside the graph
	records := func(n int, seed uint64) []model.Record {
		rng := rand.New(rand.NewPCG(seed, seed))
		var rs []model.Record
		for range n {
			area, rooms := 20+180*rng.Float64(), float64(1+rng.IntN(6))
			price := 50000 + 2500*area + 10000*rooms + 5000*rng.NormFloat64()
			buys := "no"
			if area > 100 {
				buys = "yes"
			}
			rs = append(rs, model.Record{"area": fmt.Sprint(area), "rooms": fmt.Sprint(rooms), "price": fmt.Sprint(price), "buys": buys})
		}
		return rs
	}
	inputs := func(seed uint64) [][]float64 {
		rng := rand.New(rand.NewPCG(seed, seed))
		out := make([][]float64, 40)
		for i := range out {
			out[i] = []float64{float64(float32(20 + 180*rng.Float64())), float64(1 + rng.IntN(6))} // columns: area, rooms
		}
		return out
	}
	ctx := context.Background()
	for _, learner := range []model.Learner{model.Network, model.Trees, model.Linear} {
		for _, task := range []nn.Task{nn.Regression, nn.Classification} {
			target, ignore := "price", "buys"
			if task == nn.Classification {
				target, ignore = "buys", "price"
			}
			m, _, err := model.Train(ctx, records(600, 12), model.Config{
				Target: target, Task: task, Ignore: []string{ignore}, Learner: learner, Hidden: []int{8},
				Fit: nn.FitConfig{Epochs: 20}, Rand: rand.New(rand.NewPCG(13, 13)),
			})
			if err != nil {
				t.Fatal(err)
			}
			name := fmt.Sprintf("model-%v-%v", learner, task)
			e := exported{name: name, onnx: export(t, func(b *bytes.Buffer) error { return Model(b, m) }), inputs: inputs(14), output: "value"}
			e.want = func(x []float64) ([]float64, int) {
				p, err := m.Predict(model.Record{"area": fmt.Sprint(x[0]), "rooms": fmt.Sprint(x[1])})
				if err != nil {
					t.Fatal(err)
				}
				if task == nn.Regression {
					return []float64{p.Value}, -1
				}
				ps := make([]float64, len(m.Labels()))
				for i, l := range m.Labels() {
					ps[i] = p.Scores[l]
				}
				return probs(ps)
			}
			if task == nn.Classification {
				e.output = "probabilities"
			}
			out = append(out, e)
		}
	}
	return out
}

func TestExports(t *testing.T) {
	for _, c := range cases(t) {
		t.Run(c.name, func(t *testing.T) {
			m := decodeModel(t, c.onnx)
			if m.ir != irVersion || m.opsets[""] != opset {
				t.Fatalf("IR %d, opsets %v", m.ir, m.opsets)
			}
			if strings.HasPrefix(c.name, "gbdt") || strings.HasPrefix(c.name, "model-trees") {
				if m.opsets[mlDomain] != mlOpset {
					t.Fatalf("ml opset %v", m.opsets)
				}
			}
			if m.meta["gopher-learn"] == "" || len(m.inputs) != 1 || m.inputs[0] != "input" {
				t.Fatalf("meta %v, inputs %v", m.meta, m.inputs)
			}
			outs := m.run(t, c.inputs)
			got := outs[c.output]
			var worst float64
			for r, x := range c.inputs {
				want, label := c.want(x)
				row := got.row(r)
				if len(row) != len(want) {
					t.Fatalf("row %d: %d outputs, want %d", r, len(row), len(want))
				}
				for j := range want {
					d := math.Abs(row[j]-want[j]) / max(1, math.Abs(want[j]))
					worst = max(worst, d)
				}
				if label >= 0 {
					l, ok := outs["label"]
					if !ok {
						t.Fatal("no label output")
					}
					sorted := append([]float64(nil), want...)
					if l.ints[r] != int64(label) && math.Abs(sorted[l.ints[r]]-sorted[label]) > 1e-5 {
						t.Fatalf("row %d: label %d, want %d (%v)", r, l.ints[r], label, want)
					}
				}
			}
			t.Logf("%s: largest relative difference %.2g", c.name, worst)
			if worst > 1e-4 {
				t.Fatalf("difference %.3g", worst)
			}
		})
	}
}

// TestFixtures writes every exported model with inputs and expected outputs
// to $ONNX_FIXTURES, for the ONNX Runtime check in testdata/check.py.
func TestFixtures(t *testing.T) {
	dir := os.Getenv("ONNX_FIXTURES")
	if dir == "" {
		t.Skip("set ONNX_FIXTURES to write fixtures for testdata/check.py")
	}
	for _, c := range cases(t) {
		if err := os.WriteFile(filepath.Join(dir, c.name+".onnx"), c.onnx, 0o644); err != nil {
			t.Fatal(err)
		}
		type fixture struct {
			Output string      `json:"output"`
			Input  [][]float64 `json:"input"`
			Want   [][]float64 `json:"want"`
			Labels []int       `json:"labels,omitempty"`
		}
		f := fixture{Output: c.output, Input: c.inputs}
		for _, x := range c.inputs {
			w, l := c.want(x)
			f.Want = append(f.Want, w)
			if l >= 0 {
				f.Labels = append(f.Labels, l)
			}
		}
		b, _ := json.Marshal(f)
		if err := os.WriteFile(filepath.Join(dir, c.name+".json"), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

func TestErrors(t *testing.T) {
	var b bytes.Buffer
	if Network(&b, nil) == nil || Regression(&b, nil) == nil || Logistic(&b, nil) == nil || GBDT(&b, nil) == nil || Model(&b, nil) == nil {
		t.Fatal("nil models accepted")
	}
	if GBDT(&b, &gbdt.Model{}) == nil {
		t.Fatal("invalid trees accepted")
	}
	// categorical columns have no ONNX equivalent
	rs := []model.Record{}
	for i := range 40 {
		rs = append(rs, model.Record{"city": []string{"a", "b"}[i%2], "x": fmt.Sprint(i), "y": []string{"no", "yes"}[i%2]})
	}
	m, _, err := model.Train(context.Background(), rs, model.Config{Target: "y", Fit: nn.FitConfig{Epochs: 2}})
	if err != nil {
		t.Fatal(err)
	}
	if err := Model(&b, m); err == nil || !strings.Contains(err.Error(), "categorical") {
		t.Fatalf("categorical model: %v", err)
	}
	dates := make([]model.Record, len(rs))
	for i := range rs {
		dates[i] = model.Record{"day": fmt.Sprintf("2026-03-%02d", 1+i%28), "y": rs[i]["y"]}
	}
	m, _, err = model.Train(context.Background(), dates, model.Config{Target: "y", Learner: model.Linear})
	if err != nil {
		t.Fatal(err)
	}
	if err := Model(&b, m); err == nil || !strings.Contains(err.Error(), "is date") {
		t.Fatalf("date column: %v", err)
	}
	// fill values need no graph, missing-value indicators would
	for i := range rs {
		delete(rs[i], "city")
		if i%4 == 0 {
			rs[i]["x"] = ""
		}
	}
	m, _, err = model.Train(context.Background(), rs, model.Config{Target: "y", Learner: model.Linear, Impute: true})
	if err != nil {
		t.Fatal(err)
	}
	if err := Model(&b, m); err == nil || !strings.Contains(err.Error(), "indicator") {
		t.Fatalf("indicator: %v", err)
	}
	m, _, err = model.Train(context.Background(), rs[1:4], model.Config{Target: "y", Learner: model.Linear, Impute: true})
	if err != nil || m.Columns[0].Fill == nil {
		t.Fatal(err)
	}
	if err := Model(&b, m); err != nil {
		t.Fatalf("fill only: %v", err)
	}
	dir := t.TempDir()
	net, _ := nn.New(nn.Config{Inputs: 2, Outputs: 1})
	if err := SaveNetwork(filepath.Join(dir, "n.onnx"), net); err != nil {
		t.Fatal(err)
	}
	if err := SaveNetwork(filepath.Join(dir, "missing", "n.onnx"), net); err == nil {
		t.Fatal("missing directory")
	}
	g, _ := gbdt.Fit(regSet(100, 2, 1), gbdt.Config{Trees: 3})
	r, _ := linear.FitRegression(regSet(100, 2, 1), linear.RegressionConfig{})
	l, _ := linear.FitLogistic(classSet(100, 2, 2, 1), linear.LogisticConfig{})
	for _, err := range []error{
		SaveGBDT(filepath.Join(dir, "g.onnx"), g),
		SaveRegression(filepath.Join(dir, "r.onnx"), r),
		SaveLogistic(filepath.Join(dir, "l.onnx"), l),
	} {
		if err != nil {
			t.Fatal(err)
		}
	}
	if float32Below(0.1) > 0.1 || float64(float32Below(0.5)) != 0.5 {
		t.Fatal("float32Below")
	}
}

// TestUnitFamily exports a model whose column mixes g and kg: the graph
// takes the weight in grams and predicts what the model predicts from the
// text.
func TestUnitFamily(t *testing.T) {
	var rs []model.Record
	for i := range 60 {
		grams := 100 + 37*i
		w := fmt.Sprintf("%d g", grams)
		if i%2 == 1 {
			w = strings.Replace(fmt.Sprintf("%.3f kg", float64(grams)/1000), ".", ",", 1)
		}
		rs = append(rs, model.Record{"weight": w, "y": fmt.Sprint(3 + 0.002*float64(grams))})
	}
	m, _, err := model.Train(context.Background(), rs, model.Config{Target: "y", Task: nn.Regression, Learner: model.Linear})
	if err != nil {
		t.Fatal(err)
	}
	if c := m.Columns[0]; c.Family != "mass" || c.Unit != "g" {
		t.Fatalf("column %+v", c)
	}
	var b bytes.Buffer
	if err := Model(&b, m); err != nil {
		t.Fatal(err)
	}
	inputs := [][]float64{{250}, {1200}, {800}}
	texts := []string{"250 g", "1,2 kg", "0,8 kg"}
	got := decodeModel(t, b.Bytes()).run(t, inputs)["value"]
	for r, s := range texts {
		p, err := m.Predict(model.Record{"weight": s})
		if err != nil {
			t.Fatal(err)
		}
		if d := math.Abs(got.row(r)[0] - p.Value); d > 1e-4 {
			t.Errorf("%s: onnx %v, model %v", s, got.row(r)[0], p.Value)
		}
		if want := 3 + 0.002*inputs[r][0]; math.Abs(p.Value-want) > 1e-6 {
			t.Errorf("%s: %v, want %v", s, p.Value, want)
		}
	}
	// ensembles are not exported yet
	other, _, err := model.Train(context.Background(), rs, model.Config{Target: "y", Task: nn.Regression, Learner: model.Linear, Linear: linear.RegressionConfig{L2: 1}})
	if err != nil {
		t.Fatal(err)
	}
	vote, err := model.Vote([]*model.Model{m, other}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := Model(&b, vote); err == nil || !strings.Contains(err.Error(), "voting ensembles") {
		t.Fatalf("ensemble: %v", err)
	}
	// the new kinds have no ONNX equivalent
	mails := make([]model.Record, 40)
	for i := range mails {
		mails[i] = model.Record{"mail": fmt.Sprintf("a%d@%s", i, []string{"gmail.com", "firma.de"}[i%2]), "y": []string{"no", "yes"}[i%2]}
	}
	m, _, err = model.Train(context.Background(), mails, model.Config{Target: "y", Learner: model.Linear})
	if err != nil {
		t.Fatal(err)
	}
	if err := Model(&b, m); err == nil || !strings.Contains(err.Error(), "is email") {
		t.Fatalf("e-mail column: %v", err)
	}
}
