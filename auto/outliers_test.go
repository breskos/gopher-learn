package auto

import (
	"context"
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/breskos/gopher-learn/evaluation"
	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/nn"
)

// outlierData returns records of a smooth function with normal noise; the
// share outliers of the targets is 20 to 30 too high.
func outlierData(n int, outliers float64, seed uint64) []model.Record {
	rng := rand.New(rand.NewPCG(seed, seed))
	out := make([]model.Record, n)
	for i := range out {
		x1, x2 := rng.Float64()*3, rng.NormFloat64()
		y := 3*math.Sin(x1) + x1 + 0.5*x2 + 0.3*rng.NormFloat64()
		if rng.Float64() < outliers {
			y += 20 + 10*rng.Float64()
		}
		out[i] = model.Record{"x1": fmt.Sprint(x1), "x2": fmt.Sprint(x2), "y": fmt.Sprint(y)}
	}
	return out
}

func TestProfileOutliers(t *testing.T) {
	for _, c := range []struct {
		share float64
		want  bool
	}{{0, false}, {0.005, false}, {0.05, true}} {
		p, _, err := profile(outlierData(2000, c.share, 1), Config{Target: "y", Folds: 5})
		if err != nil {
			t.Fatal(err)
		}
		if p.HasOutliers() != c.want || math.Abs(p.Outliers-c.share) > 0.01 {
			t.Errorf("share %v: Outliers %v, HasOutliers %v", c.share, p.Outliers, p.HasOutliers())
		}
		if c.want && !(p.huber > 0 && p.huber < 1.345) {
			t.Errorf("share %v: Huber delta %v, want below 1.345 standard deviations", c.share, p.huber)
		}
	}
	// most targets equal: no scale, no outliers
	same := outlierData(100, 0, 2)
	for i := range 80 {
		same[i]["y"] = "1"
	}
	same[0]["y"] = "1000"
	p, _, err := profile(same, Config{Target: "y", Folds: 5})
	if err != nil {
		t.Fatal(err)
	}
	if p.Outliers != 0 {
		t.Errorf("constant targets: Outliers %v", p.Outliers)
	}
	// classification has none
	if (Profile{Task: nn.Classification, Outliers: 0.5}).HasOutliers() {
		t.Error("a classification profile has outliers")
	}
}

// TestHuberTwins checks that with outliers in the target networks also
// compete with the Huber loss under MAE, and win there, and that RMSE only
// warns.
func TestHuberTwins(t *testing.T) {
	if testing.Short() {
		t.Skip("trains networks")
	}
	records := outlierData(2000, 0.05, 3)
	learners := []model.Learner{model.Network, model.Linear}
	_, rep, err := Fit(context.Background(), records, Config{Target: "y", Metric: evaluation.MAE, Learners: learners, Seed: 1, Trials: -1})
	if err != nil {
		t.Fatal(err)
	}
	var plain, huber []Result
	for _, r := range rep.Results {
		switch {
		case strings.HasSuffix(r.Name, "+huber"):
			huber = append(huber, r)
		case strings.HasPrefix(r.Name, "network"):
			plain = append(plain, r)
		}
	}
	if len(huber) == 0 || len(huber) != len(plain) {
		t.Fatalf("%d networks and %d Huber twins", len(plain), len(huber))
	}
	w, _ := rep.Chosen()
	if !strings.HasSuffix(w.Name, "+huber") {
		t.Errorf("chose %s under MAE with outliers:\n%v", w.Name, rep)
	}
	if !strings.Contains(rep.String(), "outliers in the target") {
		t.Errorf("the report does not mention the outliers:\n%v", rep)
	}

	_, rep, err = Fit(context.Background(), records, Config{Target: "y", Learners: learners, Seed: 1, Trials: -1})
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range rep.Results {
		if strings.HasSuffix(r.Name, "+huber") {
			t.Errorf("Huber twin %s under RMSE", r.Name)
		}
	}
	if !strings.Contains(strings.Join(rep.Profile.Warnings, "\n"), "outliers") {
		t.Errorf("no warning about the outliers under RMSE: %v", rep.Profile.Warnings)
	}

	_, rep, err = Fit(context.Background(), outlierData(1000, 0, 4), Config{Target: "y", Metric: evaluation.MAE, Learners: learners, Seed: 1, Trials: -1})
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range rep.Results {
		if strings.HasSuffix(r.Name, "+huber") {
			t.Errorf("Huber twin %s without outliers", r.Name)
		}
	}
}
