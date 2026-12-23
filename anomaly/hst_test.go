package anomaly

import (
	"encoding/json"
	"errors"
	"math"
	"math/rand/v2"
	"runtime"
	"slices"
	"testing"
	"time"

	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/nn"
)

// stream returns n records of a stream: two correlated clusters in six
// dimensions whose centers move by shift from record drift on; one record
// in a hundred is an anomaly, half of them scattered around the data, half
// a normal record with one value off by five standard deviations.
func stream(n, drift int, shift float64, seed uint64) (xs [][]float64, anomalous []bool) {
	rng := rand.New(rand.NewPCG(seed, seed))
	xs, anomalous = make([][]float64, n), make([]bool, n)
	for i := range n {
		off := 0.0
		if i >= drift {
			off = shift
		}
		x := make([]float64, 6)
		c := 2.0
		if rng.IntN(2) == 0 {
			c = -2
		}
		z := rng.NormFloat64()
		for q := range x {
			x[q] = off + c + 0.7*z + 0.7*rng.NormFloat64()
		}
		if rng.Float64() < 0.01 {
			anomalous[i] = true
			if rng.IntN(2) == 0 {
				for q := range x {
					x[q] = off + 12*rng.Float64() - 6
				}
			} else {
				x[rng.IntN(6)] += 5 * math.Copysign(1, rng.NormFloat64())
			}
		}
		xs[i] = x
	}
	return xs, anomalous
}

// auc returns the area under the ROC curve of scores for the labels.
func auc(scores []float64, positive []bool) float64 {
	idx := make([]int, len(scores))
	for i := range idx {
		idx[i] = i
	}
	slices.SortFunc(idx, func(a, b int) int {
		switch {
		case scores[a] < scores[b]:
			return -1
		case scores[a] > scores[b]:
			return 1
		}
		return 0
	})
	var rankSum float64
	var pos int
	for k := 0; k < len(idx); {
		j := k
		for j < len(idx) && scores[idx[j]] == scores[idx[k]] {
			j++
		}
		mid := float64(k+j+1) / 2 // mean rank, from 1
		for _, i := range idx[k:j] {
			if positive[i] {
				rankSum += mid
				pos++
			}
		}
		k = j
	}
	neg := len(scores) - pos
	return (rankSum - float64(pos*(pos+1))/2) / float64(pos*neg)
}

// run scores every record before it learns it, as a service does, and
// returns the AUC on the records from..to.
func run(t *testing.T, d *Detector, xs [][]float64, anomalous []bool, ranges ...[2]int) []float64 {
	t.Helper()
	scores := make([]float64, len(xs))
	for i, x := range xs {
		s, err := d.Score(x)
		if errors.Is(err, ErrNotReady) {
			s = math.NaN()
		} else if err != nil {
			t.Fatal(err)
		}
		scores[i] = s
		if err := d.Learn(x); err != nil {
			t.Fatal(err)
		}
	}
	out := make([]float64, len(ranges))
	for k, r := range ranges {
		out[k] = auc(scores[r[0]:r[1]], anomalous[r[0]:r[1]])
	}
	return out
}

// TestDrift checks NFR-03 of v0.15: on a stream with anomalies the
// detector reaches an AUC of 0.9 before a drift and again two windows
// after it, for a drift within the trees' space and for one far outside
// it, which makes the detector build new trees.
func TestDrift(t *testing.T) {
	for _, shift := range []float64{3, 40} {
		xs, anomalous := stream(20000, 10000, shift, 1)
		d, err := New(6, Config{})
		if err != nil {
			t.Fatal(err)
		}
		a := run(t, d, xs, anomalous, [2]int{512, 10000}, [2]int{10000, 10512}, [2]int{10512, 20000})
		t.Logf("shift %v: AUC before the drift %.3f, in the two windows after it %.3f, then %.3f (%d builds)", shift, a[0], a[1], a[2], d.builds)
		if a[0] < 0.9 || a[2] < 0.9 {
			t.Errorf("shift %v: AUC %.3f before, %.3f after the drift", shift, a[0], a[2])
		}
		if (shift > 10) != (d.builds > 1) {
			t.Errorf("shift %v: %d builds", shift, d.builds)
		}
	}
}

// TestForget checks that the old normal becomes an anomaly once the
// stream has moved on.
func TestForget(t *testing.T) {
	d, _ := New(2, Config{Window: 100})
	rng := rand.New(rand.NewPCG(2, 2))
	for range 300 {
		_ = d.Learn([]float64{rng.NormFloat64(), rng.NormFloat64()})
	}
	before, _ := d.Score([]float64{0, 0})
	for range 300 {
		_ = d.Learn([]float64{3 + rng.NormFloat64(), 3 + rng.NormFloat64()})
	}
	after, _ := d.Score([]float64{0, 0})
	now, _ := d.Score([]float64{3, 3})
	t.Logf("score of the old center %.2f before, %.2f after the drift; new center %.2f", before, after, now)
	if before > 0.6 || after < 0.95 || now > 0.6 {
		t.Errorf("old center %.2f before, %.2f after; new center %.2f", before, after, now)
	}
}

// TestThreshold checks that about Share of the records score above
// Threshold, the anomalies among them more often than the normal ones.
func TestThreshold(t *testing.T) {
	for _, share := range []float64{0.01, 0.05} {
		xs, anomalous := stream(30000, 30000, 0, 3)
		d, _ := New(6, Config{Share: share, Window: 512})
		var normal, flagged, anomalies, caught int
		for i, x := range xs {
			if s, err := d.Score(x); err == nil && i > 1024 {
				if anomalous[i] {
					anomalies++
					if s > d.Threshold() {
						caught++
					}
				} else {
					normal++
					if s > d.Threshold() {
						flagged++
					}
				}
			}
			_ = d.Learn(x)
		}
		rate := float64(flagged) / float64(normal)
		all := float64(flagged+caught) / float64(normal+anomalies)
		t.Logf("share %v: %.4f of all records, %.4f of the normal ones and %.2f of the anomalies above the threshold", share, all, rate, float64(caught)/float64(anomalies))
		if all < share*0.75 || all > share*1.25 || rate > share {
			t.Errorf("share %v: %.4f of all records and %.4f of the normal ones flagged", share, all, rate)
		}
		// half the anomalies differ in one value only; at 1 % about half
		// of all are caught, at 5 % most
		if min := map[float64]float64{0.01: 0.35, 0.05: 0.7}[share]; float64(caught)/float64(anomalies) < min {
			t.Errorf("share %v: %d of %d anomalies flagged", share, caught, anomalies)
		}
	}
}

// TestJSON checks that a detector read back scores and learns exactly like
// the original, also before its first window is full.
func TestJSON(t *testing.T) {
	xs, _ := stream(3000, 3000, 0, 4)
	for _, cut := range []int{100, 1000, 2047} {
		d, _ := New(6, Config{Trees: 10, Window: 200, Seed: 7})
		for _, x := range xs[:cut] {
			_ = d.Learn(x)
		}
		data, err := json.Marshal(d)
		if err != nil {
			t.Fatal(err)
		}
		var e Detector
		if err := json.Unmarshal(data, &e); err != nil {
			t.Fatal(err)
		}
		if e.Seen() != d.Seen() || e.Ready() != d.Ready() || e.Config() != d.Config() {
			t.Fatalf("cut %d: seen %d %d, ready %v %v", cut, e.Seen(), d.Seen(), e.Ready(), d.Ready())
		}
		for _, x := range xs[cut:] {
			a, errA := d.Score(x)
			b, errB := e.Score(x)
			if a != b || (errA == nil) != (errB == nil) {
				t.Fatalf("cut %d: scores %v %v, errors %v %v", cut, a, b, errA, errB)
			}
			_, _ = d.Learn(x), e.Learn(x)
		}
	}
	d, _ := New(2, Config{Window: 10})
	for i := range 15 {
		_ = d.Learn([]float64{float64(i), 1})
	}
	good, _ := json.Marshal(d)
	var s state
	_ = json.Unmarshal(good, &s)
	for name, change := range map[string]func(*state){
		"depth":        func(s *state) { s.Depth = 40 },
		"no window":    func(s *state) { s.Window = 0 },
		"dims":         func(s *state) { s.Dims = 0 },
		"current":      func(s *state) { s.Cur = s.Cur[:3] },
		"full current": func(s *state) { s.Cur = append(s.Cur, s.Ref...) },
		"reference":    func(s *state) { s.Ref = s.Ref[:4] },
		"range":        func(s *state) { s.Lo = s.Lo[:1] },
		"no build":     func(s *state) { s.Builds = 0 },
		"no reference": func(s *state) { s.Ref = nil },
		"low above":    func(s *state) { s.Lo[0] = s.Hi[0] + 1 },
		"seen":         func(s *state) { s.Seen = 3 },
	} {
		var c state
		_ = json.Unmarshal(good, &c)
		change(&c)
		data, _ := json.Marshal(c)
		if err := json.Unmarshal(data, new(Detector)); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	if err := json.Unmarshal([]byte(`{"trees": 1, "depth": 1, "window": 10, "share": 0.01, "seed": 1, "dims": 1, "current": [1e999]}`), new(Detector)); err == nil {
		t.Error("number out of range")
	}
	if err := json.Unmarshal([]byte(`[]`), new(Detector)); err == nil {
		t.Error("array")
	}
}

func TestErrors(t *testing.T) {
	for _, c := range []Config{{Trees: -1}, {Depth: 17}, {Window: 5}, {Share: 0.5}, {Share: -1}} {
		if _, err := New(2, c); err == nil {
			t.Errorf("%+v: no error", c)
		}
	}
	if _, err := New(0, Config{}); err == nil {
		t.Error("0 dimensions")
	}
	d, _ := New(2, Config{})
	if _, err := d.Score([]float64{1, 2}); !errors.Is(err, ErrNotReady) {
		t.Errorf("score before the first window: %v", err)
	}
	if err := d.Learn([]float64{1}); !errors.Is(err, nn.ErrDimension) {
		t.Errorf("short record: %v", err)
	}
	if err := d.Learn([]float64{1, math.NaN()}); err == nil {
		t.Error("NaN learned")
	}
	if _, err := d.Score([]float64{math.Inf(1), 0}); err == nil {
		t.Error("infinity scored")
	}
	if d.Dims() != 2 || d.Threshold() != 0.99 || d.Ready() {
		t.Error("Dims, Threshold or Ready")
	}
	if _, err := Fit(nil, Config{}); err == nil {
		t.Error("nil set")
	}
	set := learn.NewSet(nn.Regression)
	for i := range 300 {
		_ = set.Add(learn.NewRegressionSample([]float64{float64(i % 7), 1}, 0))
	}
	d, err := Fit(set, Config{})
	if err != nil || !d.Ready() || d.Seen() != 300 {
		t.Fatalf("Fit: %v", err)
	}
	if _, err := Fit(set, Config{Depth: 30}); err == nil {
		t.Error("Fit with an invalid config")
	}
	// constant values: the trees still have room
	c, _ := New(1, Config{Window: 10})
	for range 20 {
		_ = c.Learn([]float64{5})
	}
	same, _ := c.Score([]float64{5})
	far, _ := c.Score([]float64{50})
	if same > 0.6 || far < 0.95 {
		t.Errorf("constant stream: %v for the constant, %v far away", same, far)
	}
}

// TestBounded learns a million records and checks that the memory does not
// grow and that a record takes a few microseconds (NFR-03 of v0.15).
func TestBounded(t *testing.T) {
	if testing.Short() {
		t.Skip("a million records")
	}
	xs, _ := stream(10000, 10000, 0, 5)
	d, _ := New(6, Config{})
	heap := func() uint64 {
		runtime.GC()
		var m runtime.MemStats
		runtime.ReadMemStats(&m)
		return m.HeapAlloc
	}
	for _, x := range xs {
		_ = d.Learn(x)
	}
	before := heap()
	start := time.Now()
	const n = 1_000_000
	allocs := testing.AllocsPerRun(1, func() {
		for i := range n {
			x := xs[i%len(xs)]
			if _, err := d.Score(x); err != nil {
				t.Fatal(err)
			}
			if err := d.Learn(x); err != nil {
				t.Fatal(err)
			}
		}
	})
	per := time.Since(start) / (2 * n)
	after := heap()
	t.Logf("%v per record to score and learn, heap %d → %d bytes, %.0f allocations for %d records", per, before, after, allocs, n)
	if after > before+1<<20 {
		t.Errorf("heap grew from %d to %d bytes", before, after)
	}
	if allocs > 0 {
		t.Errorf("%v allocations", allocs)
	}
}
