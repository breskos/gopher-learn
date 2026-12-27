package hoeffding

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-learn/drift"
	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/nn"
)

// ForestConfig controls an adaptive random forest.
type ForestConfig struct {
	// Tree configures the trees. Tree.Features 0 means the square root of
	// the inputs, rounded up.
	Tree Config `json:"tree"`
	// Trees is the number of trees. Default 10.
	Trees int `json:"trees"`
	// Lambda is the mean of the Poisson weight every tree gives a sample
	// (online bagging). Default 6.
	Lambda float64 `json:"lambda"`
	// Warning and Drift are the confidences of the two ADWIN detectors on
	// the error of every tree: a warning grows a background tree, a drift
	// replaces the tree with it. Defaults 0.01 and 0.001; a negative Drift
	// switches drift detection off.
	Warning float64 `json:"warning"`
	Drift   float64 `json:"drift"`
	// Clock is how often, in values, the detectors look for a change: 1
	// (the default) reacts soonest; 8 or 32 make learning about a third
	// faster and cost about one point of accuracy on bursty streams.
	Clock int `json:"clock,omitempty"`
	// Seed makes the forest reproducible.
	Seed uint64 `json:"seed"`
}

// DefaultForestConfig returns the default configuration for a task.
func DefaultForestConfig(task nn.Task, inputs int, labels []string) ForestConfig {
	return ForestConfig{Tree: DefaultConfig(task, inputs, labels), Trees: 10, Lambda: 6, Warning: 0.01, Drift: 0.001}
}

// Forest is an adaptive random forest (Gomes et al., 2017): Hoeffding
// trees that each see the stream with Poisson weights and choose their
// splits from a random subset of the features per leaf. Every tree has two
// ADWIN detectors on its own errors; when its error rises, a background
// tree starts learning. Once the rise is confirmed, the background tree
// replaces the tree as soon as it has made fewer errors than the tree on
// the samples since it started (at least Grace of them). Unlike the original, a background tree that
// does not get there is dropped: on streams whose errors come in bursts
// (a fault that lasts a while) a good tree is not replaced by a young one.
// Classes are voted with the probabilities of the trees, weighted by their
// recent accuracy; values are averaged.
type Forest struct {
	// Config is the configuration the forest was made with, defaults
	// filled in.
	Config ForestConfig `json:"config"`
	// Members are the trees, Config.Trees of them.
	Members []*Member `json:"members"`
	// Samples counts the samples learned, Replaced the trees replaced
	// after a drift.
	Samples  int `json:"samples"`
	Replaced int `json:"replaced"`

	pcg *rand.PCG
	rng *rand.Rand
}

// Member is a tree of a forest with its detectors.
type Member struct {
	// Tree is the tree that votes; Background, while a rise of its error
	// is checked, the tree that may replace it.
	Tree       *Tree `json:"tree"`
	Background *Tree `json:"background,omitempty"`
	// Warning watches the errors of the tree and starts the background
	// tree when they rise; Drift then confirms the rise.
	Warning *drift.ADWIN `json:"warning"`
	Drift   *drift.ADWIN `json:"drift,omitempty"`
	// Error is the recent error of the tree: the share of wrong classes,
	// or the mean absolute error, over about the last 500 samples.
	Error float64 `json:"error"`
	Seen  int     `json:"seen"`
	// Pending is set when a drift was confirmed and the background tree
	// replaces the tree once it is as good. BackgroundError and TreeError
	// sum the errors of both on the samples since the background tree
	// started, BackgroundSeen counts them.
	Pending         bool    `json:"pending,omitempty"`
	BackgroundError float64 `json:"background_error,omitempty"`
	TreeError       float64 `json:"tree_error,omitempty"`
	BackgroundSeen  int     `json:"background_seen,omitempty"`
}

// error returns the error of a prediction.
func (f *Forest) error(p []float64, class int, y float64) float64 {
	if f.classification() {
		if argmax(p) != class {
			return 1
		}
		return 0
	}
	return math.Abs(p[0] - y)
}

// startBackground starts a background tree.
func (f *Forest) startBackground(m *Member) error {
	t, err := f.newTree()
	if err != nil {
		return err
	}
	m.Background, m.BackgroundError, m.TreeError, m.BackgroundSeen = t, 0, 0, 0
	return nil
}

// Result is what Forest.Learn reports about a sample.
type Result struct {
	// Output is the prediction before learning the sample.
	Output []float64
	// Replaced is the number of trees replaced after a drift.
	Replaced int
}

// NewForest returns an empty forest.
func NewForest(cfg ForestConfig) (*Forest, error) {
	if cfg.Trees <= 0 {
		cfg.Trees = 10
	}
	if cfg.Lambda <= 0 {
		cfg.Lambda = 6
	}
	if cfg.Warning <= 0 {
		cfg.Warning = 0.01
	}
	if cfg.Drift == 0 {
		cfg.Drift = 0.001
	}
	if cfg.Clock <= 0 {
		cfg.Clock = 1
	}
	if cfg.Tree.Features == 0 {
		cfg.Tree.Features = int(math.Ceil(math.Sqrt(float64(cfg.Tree.Inputs))))
	}
	cfg.Tree.defaults()
	if err := cfg.Tree.validate(); err != nil {
		return nil, err
	}
	if err := cfg.validate(); err != nil {
		return nil, err
	}
	f := &Forest{Config: cfg}
	f.init()
	for range cfg.Trees {
		m := &Member{}
		if err := f.reset(m); err != nil {
			return nil, err
		}
		f.Members = append(f.Members, m)
	}
	return f, nil
}

func (f *Forest) init() {
	f.pcg = rand.NewPCG(f.Config.Seed, f.Config.Seed^0x6a09e667f3bcc909)
	f.rng = rand.New(f.pcg)
}

func (f *Forest) newTree() (*Tree, error) {
	cfg := f.Config.Tree
	cfg.Seed = f.rng.Uint64()
	return New(cfg)
}

// reset gives a member a new tree and new detectors.
func (f *Forest) reset(m *Member) error {
	t, err := f.newTree()
	if err != nil {
		return err
	}
	m.Tree, m.Background, m.Error, m.Seen = t, nil, 0, 0
	m.Pending, m.BackgroundError, m.TreeError, m.BackgroundSeen = false, 0, 0, 0
	m.Warning = drift.NewADWIN(f.Config.Warning)
	m.Warning.Clock = f.Config.Clock
	m.Drift = nil
	if f.Config.Drift > 0 {
		m.Drift = drift.NewADWIN(f.Config.Drift)
		m.Drift.Clock = f.Config.Clock
	}
	return nil
}

// poisson draws from a Poisson distribution (Knuth).
func (f *Forest) poisson() int {
	l, k, p := math.Exp(-f.Config.Lambda), 0, 1.0
	for {
		p *= f.rng.Float64()
		if p <= l {
			return k
		}
		k++
	}
}

func (f *Forest) classification() bool { return f.Config.Tree.Task == nn.Classification }

// Learn trains the forest on one sample with test then train: every tree
// predicts it first, which feeds its detectors and its weight in the vote.
func (f *Forest) Learn(s *learn.Sample) error {
	_, err := f.LearnResult(s)
	return err
}

// LearnResult is Learn that also returns the prediction before learning
// and the trees replaced.
func (f *Forest) LearnResult(s *learn.Sample) (Result, error) {
	first := f.Members[0].Tree
	class, y, err := first.target(s)
	if err != nil {
		return Result{}, err
	}
	w := s.W()
	if !(w > 0) || math.IsInf(w, 0) {
		return Result{}, fmt.Errorf("hoeffding: weight %v", w)
	}
	preds := make([][]float64, len(f.Members))
	for i, m := range f.Members {
		preds[i] = m.Tree.predict(s.Vector)
	}
	res := Result{Output: f.vote(preds)}
	f.Samples++
	grace := f.Config.Tree.Grace
	for i, m := range f.Members {
		e := f.error(preds[i], class, y)
		m.Seen++
		m.Error += (e - m.Error) / float64(min(m.Seen, 500))
		if m.Background != nil {
			m.BackgroundError += f.error(m.Background.predict(s.Vector), class, y)
			m.TreeError += e
			m.BackgroundSeen++
		}
		// only a rising error counts: a falling one means the tree learns
		if m.Warning.Add(e) && m.Warning.Change > 0 && m.Background == nil {
			if err := f.startBackground(m); err != nil {
				return res, err
			}
		}
		if m.Drift != nil && m.Drift.Add(e) && m.Drift.Change > 0 {
			m.Pending = true
			if m.Background == nil {
				if err := f.startBackground(m); err != nil {
					return res, err
				}
			}
		}
		switch {
		case m.Pending && m.BackgroundSeen >= grace && m.BackgroundError < m.TreeError:
			background := m.Background
			if err := f.reset(m); err != nil {
				return res, err
			}
			m.Tree = background
			f.Replaced++
			res.Replaced++
		case m.Background != nil && m.BackgroundSeen >= 20*grace:
			// the background tree did not prove better: keep the tree
			m.Background, m.Pending = nil, false
		}
		if k := f.poisson(); k > 0 {
			m.Tree.learn(s.Vector, class, y, float64(k)*w)
			if m.Background != nil {
				m.Background.learn(s.Vector, class, y, float64(k)*w)
			}
		}
	}
	return res, nil
}

// Predict returns the class probabilities (classification) or the value
// (regression, one element).
func (f *Forest) Predict(x []float64) ([]float64, error) {
	if _, err := f.Members[0].Tree.Predict(x); err != nil {
		return nil, err
	}
	return f.predict(x), nil
}

func (f *Forest) predict(x []float64) []float64 {
	preds := make([][]float64, len(f.Members))
	for i, m := range f.Members {
		preds[i] = m.Tree.predict(x)
	}
	return f.vote(preds)
}

// vote combines the predictions of the members.
func (f *Forest) vote(preds [][]float64) []float64 {
	if !f.classification() {
		v := 0.0
		for _, p := range preds {
			v += p[0]
		}
		return []float64{v / float64(len(preds))}
	}
	out := make([]float64, len(f.Config.Tree.Labels))
	for i, m := range f.Members {
		w := 1.0
		if m.Seen > 0 {
			w = math.Max(1-m.Error, 1e-3)
		}
		for c, p := range preds[i] {
			out[c] += w * p
		}
	}
	normalize(out)
	return out
}

// Size returns the number of floats the forest holds, background trees
// included.
func (f *Forest) Size() int {
	size := 0
	for _, m := range f.Members {
		size += m.Tree.Size()
		if m.Background != nil {
			size += m.Background.Size()
		}
	}
	return size
}

// Leaves returns the number of leaves of all trees, without the
// background trees.
func (f *Forest) Leaves() int {
	n := 0
	for _, m := range f.Members {
		n += m.Tree.NumLeaves
	}
	return n
}

func (c ForestConfig) validate() error {
	switch {
	case c.Trees < 1 || c.Trees > 1000:
		return fmt.Errorf("hoeffding: %d trees, want 1 to 1000", c.Trees)
	case !(c.Lambda > 0 && c.Lambda <= 100):
		return fmt.Errorf("hoeffding: lambda %v, want above 0 and at most 100", c.Lambda)
	case !(c.Warning > 0 && c.Warning < 1) || !(c.Drift < 1) || c.Clock < 1:
		return errors.New("hoeffding: need 0 < Warning < 1, Drift < 1 and Clock >= 1")
	}
	return nil
}

type forestJSON Forest

// MarshalJSON writes the forest with the state of its random numbers.
func (f *Forest) MarshalJSON() ([]byte, error) {
	state, err := f.pcg.MarshalBinary()
	if err != nil {
		return nil, err
	}
	return json.Marshal(struct {
		*forestJSON
		RNG []byte `json:"rng"`
	}{(*forestJSON)(f), state})
}

// UnmarshalJSON reads a forest written by MarshalJSON.
func (f *Forest) UnmarshalJSON(b []byte) error {
	var v struct {
		*forestJSON
		RNG []byte `json:"rng"`
	}
	v.forestJSON = (*forestJSON)(f)
	if err := json.Unmarshal(b, &v); err != nil {
		return err
	}
	if err := f.Config.Tree.validate(); err != nil {
		return err
	}
	if err := f.Config.validate(); err != nil {
		return err
	}
	if len(f.Members) != f.Config.Trees {
		return errors.New("hoeffding: the forest has another number of trees than its configuration")
	}
	for _, m := range f.Members {
		if m == nil || m.Tree == nil || m.Warning == nil || f.Config.Drift > 0 && m.Drift == nil ||
			m.Tree.Config.Inputs != f.Config.Tree.Inputs || m.Tree.Config.Task != f.Config.Tree.Task ||
			len(m.Tree.Config.Labels) != len(f.Config.Tree.Labels) ||
			m.Background != nil && m.Background.Config.Inputs != f.Config.Tree.Inputs {
			return errors.New("hoeffding: broken member of a forest")
		}
	}
	f.init()
	if len(v.RNG) > 0 {
		return f.pcg.UnmarshalBinary(v.RNG)
	}
	return nil
}
