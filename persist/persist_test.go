package persist

import (
	"bytes"
	"errors"
	"math/rand/v2"
	"path/filepath"
	"slices"
	"testing"

	"github.com/breskos/gopher-learn/anomaly"
	"github.com/breskos/gopher-learn/encoders"
	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-learn/online"
)

func TestNetworkFile(t *testing.T) {
	n, err := nn.New(nn.Config{Inputs: 3, Hidden: []int{4}, Labels: []string{"a", "b"}, Rand: rand.New(rand.NewPCG(1, 1))})
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "net.json")
	if err := SaveNetwork(path, n); err != nil {
		t.Fatal(err)
	}
	m, err := LoadNetwork(path)
	if err != nil {
		t.Fatal(err)
	}
	x := []float64{0.1, 0.2, 0.3}
	a, _ := n.Predict(x)
	b, _ := m.Predict(x)
	if !slices.Equal(a, b) {
		t.Fatalf("predictions differ: %v vs %v", a, b)
	}
}

func TestWrongKind(t *testing.T) {
	var buf bytes.Buffer
	if err := WriteSet(&buf, learn.NewSet(nn.Regression)); err != nil {
		t.Fatal(err)
	}
	if _, err := ReadNetwork(&buf); !errors.Is(err, ErrFormat) {
		t.Fatalf("want ErrFormat, got %v", err)
	}
}

func TestOnlineRoundTrip(t *testing.T) {
	set := learn.NewSet(nn.Classification)
	_ = set.AddClass("x")
	_ = set.AddClass("y")
	o, err := online.New(set, 2, []int{3}, online.DefaultConfig())
	if err != nil {
		t.Fatal(err)
	}
	if err := o.Inject(learn.NewClassificationSample([]float64{1, 2}, "y"), false); err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	if err := WriteOnline(&buf, o); err != nil {
		t.Fatal(err)
	}
	o2, err := ReadOnline(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if o2.Data.Len() != 1 || !o2.Data.Contains(o.Data.Samples[0]) {
		t.Fatal("data set not restored")
	}
	if err := o2.Inject(learn.NewClassificationSample([]float64{3, 4}, "x"), false); err != nil {
		t.Fatalf("restored learner cannot inject: %v", err)
	}
}

func TestEncoderRoundTrip(t *testing.T) {
	e := encoders.New("enc")
	in := encoders.NewInput(encoders.String)
	in.AddString("red")
	in.AddString("green")
	if err := e.Fit("color", in); err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	if err := WriteEncoder(&buf, e); err != nil {
		t.Fatal(err)
	}
	e2, err := ReadEncoder(&buf)
	if err != nil {
		t.Fatal(err)
	}
	v, err := e2.EncodeString("color", "green")
	if err != nil || !slices.Equal(v, []float64{0, 1}) {
		t.Fatalf("encoded = %v (%v)", v, err)
	}
}

func TestOptimizerFile(t *testing.T) {
	o := nn.DefaultAdam()
	p := []float64{1, 2}
	o.Step(0, p, []float64{0.5, -0.5}, 0.01)
	path := filepath.Join(t.TempDir(), "optimizer.json")
	if err := SaveOptimizer(path, o); err != nil {
		t.Fatal(err)
	}
	r, err := LoadOptimizer(path)
	if err != nil {
		t.Fatal(err)
	}
	a, b := slices.Clone(p), slices.Clone(p)
	o.Step(0, a, []float64{0.1, 0.2}, 0.01)
	r.Step(0, b, []float64{0.1, 0.2}, 0.01)
	if !slices.Equal(a, b) {
		t.Fatalf("restored Adam steps differently: %v vs %v", a, b)
	}
	var buf bytes.Buffer
	if err := WriteSet(&buf, learn.NewSet(nn.Regression)); err != nil {
		t.Fatal(err)
	}
	if _, err := ReadOptimizer(&buf); !errors.Is(err, ErrFormat) {
		t.Errorf("set read as optimizer: %v", err)
	}
	if err := SaveOptimizer(filepath.Join(t.TempDir(), "o.json"), struct{ nn.Optimizer }{o}); !errors.Is(err, errors.ErrUnsupported) {
		t.Errorf("own optimizer: %v", err)
	}
	buf.Reset()
	buf.WriteString(`{"kind":"optimizer","version":2,"data":{"kind":"adam"}}`)
	if _, err := ReadOptimizer(&buf); err == nil {
		t.Error("invalid Adam settings read")
	}
}

func TestAnomalyFile(t *testing.T) {
	d, err := anomaly.New(2, anomaly.Config{Window: 20})
	if err != nil {
		t.Fatal(err)
	}
	for i := range 50 {
		_ = d.Learn([]float64{float64(i % 5), float64(i % 7)})
	}
	path := filepath.Join(t.TempDir(), "anomaly.json")
	if err := SaveAnomaly(path, d); err != nil {
		t.Fatal(err)
	}
	r, err := LoadAnomaly(path)
	if err != nil {
		t.Fatal(err)
	}
	for _, x := range [][]float64{{1, 2}, {40, 3}} {
		a, _ := d.Score(x)
		b, _ := r.Score(x)
		if a != b {
			t.Errorf("score of %v: %v saved, %v loaded", x, a, b)
		}
	}
	var buf bytes.Buffer
	if err := WriteSet(&buf, learn.NewSet(nn.Regression)); err != nil {
		t.Fatal(err)
	}
	if _, err := ReadAnomaly(&buf); !errors.Is(err, ErrFormat) {
		t.Errorf("set read as anomaly detector: %v", err)
	}
	buf.Reset()
	buf.WriteString(`{"kind":"anomaly","version":2,"data":{"trees":1,"depth":1,"window":10,"share":0.01,"seed":1,"dims":0,"seen":0}}`)
	if _, err := ReadAnomaly(&buf); err == nil {
		t.Error("detector without dimensions read")
	}
}
