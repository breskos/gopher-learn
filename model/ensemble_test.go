package model

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/gbdt"
	"github.com/breskos/gopher-learn/linear"
	"github.com/breskos/gopher-learn/nn"
)

// mixedRecords returns records whose target has a linear part in a and a
// step in b, which trees find and a linear model cannot.
func mixedRecords(n int, rng *rand.Rand) []Record {
	records := make([]Record, n)
	for i := range records {
		a, b := rng.Float64()*10, rng.Float64()*10
		y := 2*a + rng.NormFloat64()*0.5
		if b > 5 {
			y += 6
		}
		class := "no"
		if y+rng.NormFloat64() > 16 {
			class = "yes"
		}
		records[i] = Record{"a": fmt.Sprintf("%.4f", a), "b": fmt.Sprintf("%.4f", b), "y": fmt.Sprintf("%.4f", y), "class": class}
	}
	return records
}

func TestVote(t *testing.T) {
	ctx := context.Background()
	records := mixedRecords(300, rand.New(rand.NewPCG(1, 1)))
	for _, task := range []nn.Task{nn.Classification, nn.Regression} {
		target, ignore := "class", "y"
		if task == nn.Regression {
			target, ignore = "y", "class"
		}
		lin, _, err := Train(ctx, records, Config{Target: target, Task: task, Learner: Linear, Ignore: []string{ignore}})
		if err != nil {
			t.Fatal(err)
		}
		trees, _, err := Train(ctx, records, Config{Target: target, Task: task, Learner: Trees, Ignore: []string{ignore}, Trees: gbdt.Config{Trees: 30, MaxDepth: 3}, Rand: rand.New(rand.NewPCG(2, 2))})
		if err != nil {
			t.Fatal(err)
		}
		// weights 3 and 1 become 0.75 and 0.25
		m, err := Vote([]*Model{lin, trees}, []float64{3, 1})
		if err != nil {
			t.Fatal(err)
		}
		if m.Learner() != Combined || !slices.Equal(m.Ensemble.Weights, []float64{0.75, 0.25}) || len(m.Columns) != 2 {
			t.Fatalf("%v: %+v", task, m.Ensemble)
		}
		for _, r := range records[:50] {
			p, err := m.Predict(r)
			if err != nil {
				t.Fatal(err)
			}
			a, _ := lin.Predict(r)
			b, _ := trees.Predict(r)
			if task == nn.Regression {
				if want := 0.75*a.Value + 0.25*b.Value; math.Abs(p.Value-want) > 1e-12 {
					t.Fatalf("value %v, want %v", p.Value, want)
				}
				continue
			}
			best, label := -1.0, ""
			for _, l := range []string{"no", "yes"} {
				want := 0.75*a.Scores[l] + 0.25*b.Scores[l]
				if math.Abs(p.Scores[l]-want) > 1e-12 {
					t.Fatalf("score %s %v, want %v", l, p.Scores[l], want)
				}
				if want > best {
					best, label = want, l
				}
			}
			if p.Label != label {
				t.Fatalf("label %q, want %q", p.Label, label)
			}
		}
		// equal weights without weights
		m, err = Vote([]*Model{lin, trees}, nil)
		if err != nil || !slices.Equal(m.Ensemble.Weights, []float64{0.5, 0.5}) {
			t.Fatalf("equal weights: %v %v", m.Ensemble.Weights, err)
		}
	}
}

func TestStackOutOfFold(t *testing.T) {
	ctx := context.Background()
	records := mixedRecords(200, rand.New(rand.NewPCG(3, 3)))
	for _, task := range []nn.Task{nn.Classification, nn.Regression} {
		target, ignore := "class", "y"
		if task == nn.Regression {
			target, ignore = "y", "class"
		}
		// linear models train deterministically, so the out-of-fold
		// predictions can be computed again by hand
		cfgs := []Config{
			{Target: target, Task: task, Learner: Linear, Ignore: []string{ignore, "b"}},
			{Target: target, Task: task, Learner: Linear, Ignore: []string{ignore, "a"}},
		}
		m, err := TrainEnsemble(ctx, records, EnsembleConfig{Method: Stacking, Members: cfgs, Folds: 4})
		if err != nil {
			t.Fatal(err)
		}
		// the folds: every class dealt in turn, so each holds a quarter
		fs := stratifiedFolds(records, cfgs[0], 4)
		seen := map[int]bool{}
		for _, f := range fs {
			if len(f) < 45 || len(f) > 55 {
				t.Fatalf("fold of %d records", len(f))
			}
			for _, i := range f {
				seen[i] = true
			}
		}
		if len(seen) != len(records) {
			t.Fatalf("folds cover %d of %d records", len(seen), len(records))
		}
		oof := make([][]Prediction, 2)
		for k, c := range cfgs {
			oof[k] = make([]Prediction, len(records))
			for f, test := range fs {
				var train []Record
				for g, idx := range fs {
					if g != f {
						for _, i := range idx {
							train = append(train, records[i])
						}
					}
				}
				fm, _, err := Train(ctx, train, c)
				if err != nil {
					t.Fatal(err)
				}
				for _, i := range test {
					oof[k][i], _ = fm.Predict(records[i])
				}
			}
		}
		members := m.Ensemble.Members
		want, err := Stack(members, oof, records, StackConfig{})
		if err != nil {
			t.Fatal(err)
		}
		got, exp := m.Ensemble, want.Ensemble
		if task == nn.Regression {
			if !slices.Equal(got.Linear.Weights, exp.Linear.Weights) || got.Linear.Bias != exp.Linear.Bias {
				t.Fatalf("meta %v %v, by hand %v %v", got.Linear.Weights, got.Linear.Bias, exp.Linear.Weights, exp.Linear.Bias)
			}
		} else if !slices.EqualFunc(got.Logistic.Weights, exp.Logistic.Weights, slices.Equal) {
			t.Fatalf("meta %v, by hand %v", got.Logistic.Weights, exp.Logistic.Weights)
		}
		// the members are trained on all records
		full, _, _ := Train(ctx, records, cfgs[0])
		a, _ := full.Predict(records[0])
		b, _ := members[0].Predict(records[0])
		if !slices.Equal(outputs(a, full.labels()), outputs(b, full.labels())) {
			t.Fatal("member differs from the model trained on all records")
		}
		// the prediction is the meta model applied to the member outputs
		for _, r := range records[:20] {
			p, err := m.Predict(r)
			if err != nil {
				t.Fatal(err)
			}
			var x []float64
			for _, mm := range members {
				q, _ := mm.Predict(r)
				x = append(x, outputs(q, mm.labels())...)
			}
			if task == nn.Regression {
				v, _ := got.Linear.Predict(x)
				if math.Abs(v-p.Value) > 1e-12 {
					t.Fatalf("%v vs %v", v, p.Value)
				}
				continue
			}
			pr, _ := got.Logistic.Probabilities(x)
			if math.Abs(pr[1]-p.Scores["yes"]) > 1e-12 {
				t.Fatalf("%v vs %v", pr, p.Scores)
			}
		}
	}
}

func TestEnsembleQuality(t *testing.T) {
	ctx := context.Background()
	train := mixedRecords(800, rand.New(rand.NewPCG(4, 4)))
	test := mixedRecords(400, rand.New(rand.NewPCG(5, 5)))
	cfgs := []Config{
		{Target: "y", Task: nn.Regression, Learner: Linear, Ignore: []string{"class"}},
		{Target: "y", Task: nn.Regression, Learner: Trees, Ignore: []string{"class"}, Trees: gbdt.Config{Trees: 40, MaxDepth: 2, LearningRate: 0.1}, Rand: rand.New(rand.NewPCG(6, 6))},
	}
	rmse := func(m *Model) float64 {
		e, err := m.Evaluate(test, 0)
		if err != nil {
			t.Fatal(err)
		}
		return e.RMSE()
	}
	stack, err := TrainEnsemble(ctx, train, EnsembleConfig{Method: Stacking, Members: cfgs})
	if err != nil {
		t.Fatal(err)
	}
	vote, err := TrainEnsemble(ctx, train, EnsembleConfig{Members: cfgs})
	if err != nil {
		t.Fatal(err)
	}
	lin, trees := rmse(stack.Ensemble.Members[0]), rmse(stack.Ensemble.Members[1])
	s, v := rmse(stack), rmse(vote)
	t.Logf("rmse: linear %.3f, trees %.3f, voting %.3f, stacking %.3f, meta weights %.3f", lin, trees, v, s, stack.Ensemble.Linear.Weights)
	if s >= min(lin, trees) || v >= max(lin, trees) {
		t.Errorf("stacking %.3f and voting %.3f vs members %.3f and %.3f", s, v, lin, trees)
	}
}

func TestEnsembleRoundTrip(t *testing.T) {
	ctx := context.Background()
	records := mixedRecords(150, rand.New(rand.NewPCG(7, 7)))
	for _, method := range []Method{Voting, Stacking} {
		cfgs := []Config{
			{Target: "class", Learner: Linear, Ignore: []string{"y"}},
			{Target: "class", Learner: Network, Ignore: []string{"y"}, Hidden: []int{4}, Fit: nn.FitConfig{Epochs: 5}, Rand: rand.New(rand.NewPCG(8, 8))},
		}
		m, err := TrainEnsemble(ctx, records, EnsembleConfig{Method: method, Members: cfgs, Folds: 3})
		if err != nil {
			t.Fatal(err)
		}
		b, err := json.Marshal(m)
		if err != nil {
			t.Fatal(err)
		}
		if !strings.Contains(string(b), `"method":"`+method.String()+`"`) {
			t.Fatalf("json %.200s", b)
		}
		var back Model
		if err := json.Unmarshal(b, &back); err != nil {
			t.Fatal(err)
		}
		if err := back.Validate(); err != nil {
			t.Fatal(err)
		}
		for _, r := range records[:30] {
			p, _ := m.Predict(r)
			q, err := back.Predict(r)
			if err != nil || p.Label != q.Label || math.Abs(p.Scores["yes"]-q.Scores["yes"]) > 1e-12 {
				t.Fatalf("%v: %+v vs %+v (%v)", method, p, q, err)
			}
		}
		if _, err := back.Encode(records[0]); err == nil {
			t.Error("an ensemble encoded a record")
		}
	}
}

func TestEnsembleErrors(t *testing.T) {
	ctx := context.Background()
	records := mixedRecords(60, rand.New(rand.NewPCG(9, 9)))
	cls := func(ignore ...string) *Model {
		m, _, err := Train(ctx, records, Config{Target: "class", Learner: Linear, Ignore: append([]string{"y"}, ignore...)})
		if err != nil {
			t.Fatal(err)
		}
		return m
	}
	a, b := cls("a"), cls("b")
	reg, _, err := Train(ctx, records, Config{Target: "y", Task: nn.Regression, Learner: Linear, Ignore: []string{"class"}})
	if err != nil {
		t.Fatal(err)
	}
	vote, err := Vote([]*Model{a, b}, nil)
	if err != nil {
		t.Fatal(err)
	}
	for name, f := range map[string]func() error{
		"one member":      func() error { _, err := Vote([]*Model{a}, nil); return err },
		"weights":         func() error { _, err := Vote([]*Model{a, b}, []float64{1}); return err },
		"negative weight": func() error { _, err := Vote([]*Model{a, b}, []float64{1, -1}); return err },
		"zero weights":    func() error { _, err := Vote([]*Model{a, b}, []float64{0, 0}); return err },
		"NaN weight":      func() error { _, err := Vote([]*Model{a, b}, []float64{math.NaN(), 1}); return err },
		"other task":      func() error { _, err := Vote([]*Model{a, reg}, nil); return err },
		"nested":          func() error { _, err := Vote([]*Model{vote, b}, nil); return err },
		"oof length": func() error {
			_, err := Stack([]*Model{a, b}, [][]Prediction{{}, {}}, records, StackConfig{})
			return err
		},
		"train combined": func() error {
			_, _, err := Train(ctx, records, Config{Target: "class", Learner: Combined})
			return err
		},
		"members differ": func() error {
			_, err := TrainEnsemble(ctx, records, EnsembleConfig{Members: []Config{{Target: "class", Learner: Linear}, {Target: "y", Learner: Linear}}})
			return err
		},
		"weights not 1": func() error {
			m := *vote
			e := *vote.Ensemble
			e.Weights = []float64{0.5, 0.6}
			m.Ensemble = &e
			return m.Validate()
		},
		"stacking without meta": func() error {
			m := *vote
			m.Ensemble = &Ensemble{Method: Stacking, Members: vote.Ensemble.Members}
			return m.Validate()
		},
		"meta of the wrong size": func() error {
			m := *vote
			m.Ensemble = &Ensemble{Method: Stacking, Members: vote.Ensemble.Members, Logistic: &linear.Logistic{Labels: []string{"no", "yes"}, Weights: [][]float64{{0, 0, 0}, {0, 0, 0}}, Biases: []float64{0, 0}}}
			return m.Validate()
		},
		"columns": func() error {
			m := *vote
			m.Columns = m.Columns[:1]
			return m.Validate()
		},
		"own encoder": func() error {
			m := *vote
			m.Scaler = a.Scaler
			if m.Scaler == nil {
				m.TargetScaler = reg.TargetScaler
				m.Encoder = nil
				m.Network = &nn.Network{}
			}
			return m.Validate()
		},
	} {
		if err := f(); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	if v, err := ParseLearner("ensemble"); err != nil || v != Combined || Combined.String() != "ensemble" {
		t.Errorf("learner %v %v", v, err)
	}
	var mt Method
	if err := mt.UnmarshalText([]byte("stacking")); err != nil || mt != Stacking || Method(5).String() != "Method(5)" {
		t.Errorf("method %v %v", mt, err)
	}
	if _, err := Method(5).MarshalText(); err == nil {
		t.Error("invalid method marshaled")
	}
	var buf bytes.Buffer
	_ = buf
}

// TestStackNeedsOutOfFold shows why Stack learns from out-of-fold
// predictions: deep trees that memorize the training records look perfect
// on them, so a meta model fitted on in-sample predictions trusts them
// almost alone and does worse on new records.
func TestStackNeedsOutOfFold(t *testing.T) {
	ctx := context.Background()
	// a noisy target: memorizing the training records learns the noise
	noisy := func(records []Record, rng *rand.Rand) []Record {
		for _, r := range records {
			var y float64
			_, _ = fmt.Sscan(r["y"], &y)
			r["y"] = fmt.Sprintf("%.4f", y+3*rng.NormFloat64())
		}
		return records
	}
	train := noisy(mixedRecords(300, rand.New(rand.NewPCG(10, 10))), rand.New(rand.NewPCG(13, 13)))
	test := noisy(mixedRecords(400, rand.New(rand.NewPCG(11, 11))), rand.New(rand.NewPCG(14, 14)))
	cfgs := []Config{
		{Target: "y", Task: nn.Regression, Learner: Linear, Ignore: []string{"class"}},
		{Target: "y", Task: nn.Regression, Learner: Trees, Ignore: []string{"class"}, ValidationRatio: -1,
			Trees: gbdt.Config{Trees: 300, MaxDepth: 8, LearningRate: 0.3, MinLeaf: 1}, Rand: rand.New(rand.NewPCG(12, 12))},
	}
	oofModel, err := TrainEnsemble(ctx, train, EnsembleConfig{Method: Stacking, Members: cfgs})
	if err != nil {
		t.Fatal(err)
	}
	members := oofModel.Ensemble.Members
	in := make([][]Prediction, len(members))
	for k, m := range members {
		for _, r := range train {
			p, _ := m.Predict(r)
			in[k] = append(in[k], p)
		}
	}
	inModel, err := Stack(members, in, train, StackConfig{})
	if err != nil {
		t.Fatal(err)
	}
	rmse := func(m *Model) float64 {
		e, err := m.Evaluate(test, 0)
		if err != nil {
			t.Fatal(err)
		}
		return e.RMSE()
	}
	wo, wi := oofModel.Ensemble.Linear.Weights, inModel.Ensemble.Linear.Weights
	ro, ri := rmse(oofModel), rmse(inModel)
	t.Logf("out-of-fold: weights %.3f, rmse %.3f; in-sample: weights %.3f, rmse %.3f", wo, ro, wi, ri)
	if wi[1] <= wo[1] || ro >= ri {
		t.Errorf("out-of-fold %v %.3f vs in-sample %v %.3f", wo, ro, wi, ri)
	}
}
