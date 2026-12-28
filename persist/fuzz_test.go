package persist

import (
	"bytes"
	"context"
	"fmt"
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/anomaly"
	"github.com/breskos/gopher-learn/encoders"
	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/linear"
	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-learn/online"
)

// FuzzRead feeds arbitrary documents to every reader. A document is either
// rejected with an error or yields an object that works without panicking.
func FuzzRead(f *testing.F) {
	MaxDocumentSize = 1 << 20
	n, _ := nn.New(nn.Config{Inputs: 2, Hidden: []int{2}, Labels: []string{"a", "b"}})
	bn, _ := nn.New(nn.Config{Inputs: 2, Hidden: []int{3}, Outputs: 1, BatchNorm: &nn.BatchNorm{Inputs: true, RMax: 3, DMax: 5, Warmup: 2}})
	set := learn.NewSet(nn.Classification)
	_ = set.AddClass("a")
	_ = set.AddClass("b")
	_ = set.Add(learn.NewClassificationSample([]float64{1, 2}, "a"))
	o, _ := online.New(set, 2, []int{2}, online.DefaultConfig())
	enc := encoders.New("e")
	in := encoders.NewInput(encoders.String)
	in.AddString("x y")
	_ = enc.Fit("t", in)
	sc, _ := learn.FitScalerVectors([][]float64{{1}, {2}}, learn.MinMax)
	m := testModel(f)
	// the same model with linear learners
	lm, rm := *m, *m
	lm.Network, rm.Network = nil, nil
	w := m.Network.InputSize()
	lm.Logistic = &linear.Logistic{Labels: []string{"a", "b"}, Weights: [][]float64{make([]float64, w), make([]float64, w)}, Biases: []float64{0, 1}}
	rm.Task, rm.Linear = nn.Regression, &linear.Regression{Weights: make([]float64, w), Bias: 2}
	// a model with every kind of column and imputation
	var rows []model.Record
	for i := range 40 {
		rows = append(rows, model.Record{"d": fmt.Sprintf("2026-03-%02d 08:%02d", 1+i%28, i), "t": fmt.Sprintf("%d min", i), "b": []string{"ja", "nein"}[i%2],
			"p": fmt.Sprintf("%d,5 %%", i), "c": []string{"x", "y"}[i%3%2], "y": []string{"a", "b"}[i%2],
			"o": []string{"low", "medium", "high"}[i%3], "v": fmt.Sprintf("[%d, 1]", i%5), "g": []string{"go;ml", "ml", "go;web"}[i%3]})
	}
	rows[3]["p"] = "NA"
	fm, _, err := model.Train(context.Background(), rows, model.Config{Target: "y", Learner: model.Linear, Impute: true})
	if err != nil {
		f.Fatal(err)
	}
	// calibrated, with a decision threshold
	im, pm := lm, lm
	im.Calibration = &model.Calibration{Method: model.Isotonic, Labels: []string{"a", "b"}, Isotonic: []model.Steps{{X: []float64{0.2, 0.5, 0.5, 0.8}, Y: []float64{0.1, 0.4, 0.6, 0.9}}}}
	im.Threshold = &model.Threshold{Positive: "b", Value: 0.3}
	pm.Calibration = &model.Calibration{Method: model.Platt, Labels: []string{"a", "b"}, Platt: [][2]float64{{1.2, -0.1}}, KeepLabels: true}
	for _, c := range []*model.Model{&lm, &rm, fm, &im, &pm} {
		if err := c.Validate(); err != nil {
			f.Fatal(err)
		}
	}
	for _, write := range []func(*bytes.Buffer) error{
		func(b *bytes.Buffer) error { return WriteModel(b, &lm) },
		func(b *bytes.Buffer) error { return WriteModel(b, &rm) },
		func(b *bytes.Buffer) error { return WriteModel(b, fm) },
		func(b *bytes.Buffer) error { return WriteModel(b, &im) },
		func(b *bytes.Buffer) error { return WriteModel(b, &pm) },
		func(b *bytes.Buffer) error { return WriteNetwork(b, n) },
		func(b *bytes.Buffer) error { return WriteNetwork(b, bn) },
		func(b *bytes.Buffer) error { return WriteSet(b, set) },
		func(b *bytes.Buffer) error { return WriteOnline(b, o) },
		func(b *bytes.Buffer) error { return WriteEncoder(b, enc) },
		func(b *bytes.Buffer) error { return WriteScaler(b, sc) },
		func(b *bytes.Buffer) error { return WriteModel(b, m) },
		func(b *bytes.Buffer) error {
			_, err := b.WriteString(`{"kind":"pca","version":2,"data":{"mean":[1,2],"components":[[1,0]],"variance":[1],"total_variance":1,"whiten":true}}`)
			return err
		},
		func(b *bytes.Buffer) error {
			_, err := b.WriteString(`{"kind":"kmeans","version":2,"data":{"centroids":[[1,2],[3,4]]}}`)
			return err
		},
		func(b *bytes.Buffer) error {
			_, err := b.WriteString(`{"kind":"logistic-regression","version":2,"data":{"labels":["a","b"],"weights":[[1],[2]],"biases":[0,1]}}`)
			return err
		},
		func(b *bytes.Buffer) error {
			_, err := b.WriteString(`{"kind":"gbdt","version":2,"data":{"task":"classification","labels":["a","b"],"inputs":2,"outputs":1,"base":[0],"gain":[1,0],` +
				`"trees":[{"feature":[0,-1,-1],"threshold":[0.5,0,0],"left":[1,0,0],"right":[2,0,0],"value":[0,-1,1]}]}}`)
			return err
		},
		func(b *bytes.Buffer) error {
			_, err := b.WriteString(`{"kind":"linear-regression","version":2,"data":{"weights":[1,2],"bias":3}}`)
			return err
		},
		func(b *bytes.Buffer) error {
			d, _ := anomaly.New(2, anomaly.Config{Trees: 3, Depth: 3, Window: 10})
			for i := range 25 {
				_ = d.Learn([]float64{float64(i % 4), float64(i % 3)})
			}
			return WriteAnomaly(b, d)
		},
	} {
		var b bytes.Buffer
		if err := write(&b); err != nil {
			f.Fatal(err)
		}
		f.Add(b.Bytes())
	}
	f.Fuzz(func(t *testing.T, doc []byte) {
		r := func() *bytes.Reader { return bytes.NewReader(doc) }
		if n, err := ReadNetwork(r()); err == nil {
			x := make([]float64, n.InputSize())
			_, _ = n.Predict(x)
			if n.InputSize() < 1000 && n.OutputSize() < 1000 && n.Params() < 100_000 {
				xs, ys := [][]float64{x, x}, [][]float64{make([]float64, n.OutputSize()), make([]float64, n.OutputSize())}
				_, _ = n.TrainBatch(xs, ys, 0.01)
				_, _, _ = n.BatchInputGradients(xs, func(_, _ [][]float64) float64 { return 0 }, nn.BatchStatistics)
				_ = n.Float32()
			}
		}
		if s, err := ReadSet(r()); err == nil && s.Len() > 0 {
			d := s.Data()
			if s.InputSize() > 0 && s.OutputSize() > 0 && s.InputSize() < 1000 && s.OutputSize() < 1000 {
				net, err := nn.New(nn.Config{Inputs: s.InputSize(), Outputs: s.OutputSize()})
				if err == nil {
					_, _ = net.Loss(d.X, d.Y)
				}
			}
		}
		if o, err := ReadOnline(r()); err == nil {
			sample := &learn.Sample{Vector: make([]float64, o.Network.InputSize())}
			if o.Data.Task == nn.Classification && len(o.Data.Labels) > 0 {
				sample.Label = o.Data.Labels[0]
			}
			if o.Network.InputSize() < 1000 && o.Config.MaxEpochs < 50 && o.Config.HotShots < 50 {
				_, _ = o.Learn(sample)
				_, _ = o.Iterate(context.Background())
			}
		}
		if e, err := ReadEncoder(r()); err == nil {
			for name, d := range e.Dimensions {
				v := encoders.Value{String: "x"}
				if d.InputType == encoders.Floats && d.Model != nil && d.Model.Dimensions() < 1000 {
					v = encoders.Value{Floats: make([]float64, 3)}
				}
				_, _ = e.Encode(name, v)
			}
		}
		if s, err := ReadScaler(r()); err == nil {
			_, _ = s.Transform(make([]float64, s.Size()))
		}
		if d, err := ReadAnomaly(r()); err == nil {
			x := make([]float64, d.Dims())
			_, _ = d.Score(x)
			_ = d.Learn(x)
		}
		if m, err := ReadRegression(r()); err == nil {
			_, _ = m.Predict(make([]float64, len(m.Weights)))
		}
		if m, err := ReadLogistic(r()); err == nil {
			_, _ = m.Classify(make([]float64, len(m.Weights[0])))
		}
		if m, err := ReadKMeans(r()); err == nil {
			_, _ = m.Predict(make([]float64, len(m.Centroids[0])))
		}
		if m, err := ReadGBDT(r()); err == nil {
			x := make([]float64, m.Inputs)
			if m.Inputs < 1000 {
				_, _ = m.Predict(x)
				_, _ = m.Classify(x)
			}
		}
		if m, err := ReadPCA(r()); err == nil {
			z, err := m.Transform(make([]float64, len(m.Mean)))
			if err == nil {
				_, _ = m.Inverse(z)
			}
		}
		if m, err := ReadModel(r()); err == nil {
			rec := model.Record{}
			for _, c := range m.Columns {
				rec[c.Name] = "1"
			}
			_, _ = m.Predict(rec)
		}
	})
}

func TestMaxDocumentSize(t *testing.T) {
	old := MaxDocumentSize
	defer func() { MaxDocumentSize = old }()
	MaxDocumentSize = 10
	_, err := ReadNetwork(strings.NewReader(`{"kind":"network","version":2,"data":{}}`))
	if err == nil || !strings.Contains(err.Error(), ErrTooLarge.Error()) {
		t.Fatalf("want ErrTooLarge, got %v", err)
	}
}
