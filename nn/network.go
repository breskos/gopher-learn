package nn

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"sync"
)

var (
	// ErrDimension is returned when a vector does not match the network shape.
	ErrDimension = errors.New("nn: dimension mismatch")
	// ErrNonFinite is returned by training when a loss or gradient is NaN or
	// infinite. The update is skipped, so the network stays usable.
	ErrNonFinite = errors.New("nn: non-finite loss or gradient")
	// ErrNoLabels is returned by Classify and Scores on a network without labels.
	ErrNoLabels = errors.New("nn: network has no labels")
)

// Config describes the shape of a new network.
type Config struct {
	// Inputs is the size of the input vector.
	Inputs int
	// Hidden holds the number of neurons of each hidden layer.
	Hidden []int
	// Outputs is the size of the output vector. If zero, len(Labels) is used.
	Outputs int
	// Labels optionally names the output neurons (used for classification).
	Labels []string
	// HiddenActivation is used for all hidden layers. Defaults to Sigmoid.
	HiddenActivation Activation
	// OutputActivation is used for the output layer. Defaults to Sigmoid.
	OutputActivation Activation
	// Init selects the weight initialization. The default picks He for
	// ReLU layers and Glorot otherwise.
	Init Init
	// Dropout is the share of hidden-layer outputs set to zero during
	// training (e.g. 0.2) to reduce overfitting. Predictions use all.
	Dropout float64
	// LayerNorm normalizes the inputs of every hidden activation per sample
	// (layer normalization), which stabilizes training of deeper networks.
	LayerNorm bool
	// BatchNorm adds batch normalization (see [BatchNorm]); nil leaves it
	// out. It cannot be combined with LayerNorm.
	BatchNorm *BatchNorm
	// Rand is the source for weight initialization. If nil, a randomly
	// seeded source is used.
	Rand *rand.Rand
}

// Init is a weight initialization scheme.
type Init int

const (
	// InitAuto uses HeUniform for ReLU layers and GlorotUniform otherwise.
	InitAuto Init = iota
	// GlorotUniform (Xavier) draws from ±sqrt(6 / (inputs + outputs)).
	GlorotUniform
	// GlorotNormal draws from a normal distribution with variance 2 / (inputs + outputs).
	GlorotNormal
	// HeUniform draws from ±sqrt(6 / inputs), suited for ReLU.
	HeUniform
	// HeNormal draws from a normal distribution with variance 2 / inputs.
	HeNormal
)

// Layer is a dense layer: out = activation(norm(Weights · in + Biases)).
type Layer struct {
	// Inputs is the size of the layer's input.
	Inputs int `json:"inputs"`
	// Outputs is the number of neurons.
	Outputs int `json:"outputs"`
	// Weights holds Outputs × Inputs weights, row-major: the weights of
	// neuron i are Weights[i*Inputs : (i+1)*Inputs].
	Weights []float64 `json:"weights"`
	// Biases holds one bias per neuron.
	Biases []float64 `json:"biases"`
	// Activation is applied to every neuron's output.
	Activation Activation `json:"activation"`
	// Dropout is the share of outputs dropped during training.
	Dropout float64 `json:"dropout,omitempty"`
	// Norm enables layer normalization with the learned Gain and Shift.
	Norm bool `json:"norm,omitempty"`
	// Gain scales the normalized values, one per neuron.
	Gain []float64 `json:"gain,omitempty"`
	// Shift is added to the scaled values, one per neuron.
	Shift []float64 `json:"shift,omitempty"`
	// Batch is the batch normalization of the layer, nil without (see
	// [BatchNorm]): of its inputs, or of its sums before the activation.
	Batch *LayerBatchNorm `json:"batch_norm,omitempty"`
}

// Network is a feed-forward neural network.
type Network struct {
	// Layers holds the hidden layers and the output layer, in order.
	Layers []*Layer `json:"layers"`
	// Labels names the outputs of a classifier; Classify and Scores need them.
	Labels []string `json:"labels,omitempty"`

	state *trainState
	pool  sync.Pool // *Predictor for Predict
}

// New creates a network with randomly initialized weights.
func New(cfg Config) (*Network, error) {
	outputs := cfg.Outputs
	if outputs == 0 {
		outputs = len(cfg.Labels)
	}
	if cfg.Inputs <= 0 {
		return nil, fmt.Errorf("nn: inputs must be positive, got %d", cfg.Inputs)
	}
	if outputs <= 0 {
		return nil, errors.New("nn: outputs must be positive (set Outputs or Labels)")
	}
	if len(cfg.Labels) > 0 && len(cfg.Labels) != outputs {
		return nil, fmt.Errorf("nn: %d labels for %d outputs", len(cfg.Labels), outputs)
	}
	if !cfg.HiddenActivation.valid() || cfg.HiddenActivation == Softmax {
		return nil, fmt.Errorf("nn: invalid hidden activation %v", cfg.HiddenActivation)
	}
	if !cfg.OutputActivation.valid() {
		return nil, fmt.Errorf("nn: invalid output activation %v", cfg.OutputActivation)
	}
	if cfg.Init < InitAuto || cfg.Init > HeNormal {
		return nil, fmt.Errorf("nn: invalid initialization %d", cfg.Init)
	}
	if cfg.Dropout < 0 || cfg.Dropout >= 1 || math.IsNaN(cfg.Dropout) {
		return nil, fmt.Errorf("nn: dropout must be in [0, 1), got %v", cfg.Dropout)
	}
	var bn BatchNorm
	if cfg.BatchNorm != nil {
		if cfg.LayerNorm {
			return nil, errors.New("nn: LayerNorm and BatchNorm cannot be combined")
		}
		bn = cfg.BatchNorm.withDefaults()
		if err := bn.validate(); err != nil {
			return nil, err
		}
	}
	rng := cfg.Rand
	if rng == nil {
		rng = rand.New(rand.NewPCG(rand.Uint64(), rand.Uint64()))
	}

	sizes := append(append([]int{cfg.Inputs}, cfg.Hidden...), outputs)
	n := &Network{Labels: append([]string(nil), cfg.Labels...)}
	for i := 1; i < len(sizes); i++ {
		if sizes[i] <= 0 {
			return nil, fmt.Errorf("nn: hidden layer %d must be positive, got %d", i-1, sizes[i])
		}
		act := cfg.HiddenActivation
		if i == len(sizes)-1 {
			act = cfg.OutputActivation
		}
		l := newLayer(sizes[i-1], sizes[i], act, cfg.Init, rng)
		if cfg.BatchNorm != nil && (bn.Inputs || i < len(sizes)-1) {
			l.Batch = newLayerBatchNorm(bn, l.batchSize0(bn.Inputs))
		}
		if i < len(sizes)-1 {
			l.Dropout = cfg.Dropout
			if cfg.LayerNorm {
				l.Norm = true
				l.Gain = make([]float64, l.Outputs)
				l.Shift = make([]float64, l.Outputs)
				for j := range l.Gain {
					l.Gain[j] = 1
				}
			}
		}
		n.Layers = append(n.Layers, l)
	}
	return n, nil
}

func newLayer(in, out int, act Activation, init Init, rng *rand.Rand) *Layer {
	l := &Layer{
		Inputs:     in,
		Outputs:    out,
		Weights:    make([]float64, in*out),
		Biases:     make([]float64, out),
		Activation: act,
	}
	if init == InitAuto {
		init = GlorotUniform
		if act == ReLU {
			init = HeUniform
		}
	}
	glorot, he := 2/float64(in+out), 2/float64(in) // variances
	for i := range l.Weights {
		switch init {
		case GlorotUniform:
			l.Weights[i] = (2*rng.Float64() - 1) * math.Sqrt(3*glorot)
		case GlorotNormal:
			l.Weights[i] = rng.NormFloat64() * math.Sqrt(glorot)
		case HeUniform:
			l.Weights[i] = (2*rng.Float64() - 1) * math.Sqrt(3*he)
		case HeNormal:
			l.Weights[i] = rng.NormFloat64() * math.Sqrt(he)
		}
	}
	return l
}

// Validate checks the structural consistency of the network,
// e.g. after decoding it from JSON.
func (n *Network) Validate() error {
	if len(n.Layers) == 0 {
		return errors.New("nn: network has no layers")
	}
	for i, l := range n.Layers {
		switch {
		case l == nil:
			return fmt.Errorf("nn: layer %d is nil", i)
		case l.Inputs <= 0 || l.Outputs <= 0:
			return fmt.Errorf("nn: layer %d has invalid shape %dx%d", i, l.Outputs, l.Inputs)
		case len(l.Weights) != l.Inputs*l.Outputs:
			return fmt.Errorf("nn: layer %d has %d weights, want %d", i, len(l.Weights), l.Inputs*l.Outputs)
		case len(l.Biases) != l.Outputs:
			return fmt.Errorf("nn: layer %d has %d biases, want %d", i, len(l.Biases), l.Outputs)
		case !l.Activation.valid():
			return fmt.Errorf("nn: layer %d has invalid activation", i)
		case l.Activation == Softmax && i != len(n.Layers)-1:
			return fmt.Errorf("nn: softmax is only allowed on the output layer (layer %d)", i)
		case i > 0 && l.Inputs != n.Layers[i-1].Outputs:
			return fmt.Errorf("nn: layer %d expects %d inputs, previous layer has %d outputs", i, l.Inputs, n.Layers[i-1].Outputs)
		case l.Dropout < 0 || l.Dropout >= 1 || math.IsNaN(l.Dropout) || l.Dropout > 0 && i == len(n.Layers)-1:
			return fmt.Errorf("nn: layer %d has invalid dropout %v", i, l.Dropout)
		case l.Norm && (i == len(n.Layers)-1 || len(l.Gain) != l.Outputs || len(l.Shift) != l.Outputs):
			return fmt.Errorf("nn: layer %d has invalid layer normalization", i)
		case !l.Norm && (l.Gain != nil || l.Shift != nil):
			return fmt.Errorf("nn: layer %d has normalization parameters without normalization", i)
		}
		if err := l.validateBatch(i, len(n.Layers)); err != nil {
			return err
		}
	}
	if len(n.Labels) > 0 && len(n.Labels) != n.OutputSize() {
		return fmt.Errorf("nn: %d labels for %d outputs", len(n.Labels), n.OutputSize())
	}
	return nil
}

// InputSize returns the expected length of input vectors.
func (n *Network) InputSize() int { return n.Layers[0].Inputs }

// OutputSize returns the length of output vectors.
func (n *Network) OutputSize() int { return n.Layers[len(n.Layers)-1].Outputs }

// Predict runs a forward pass and returns a newly allocated output vector.
// It is safe for concurrent use; the intermediate activations come from a
// pool, so the output vector is the only allocation. Use a Predictor to
// avoid that one too.
func (n *Network) Predict(x []float64) ([]float64, error) {
	if len(x) != n.InputSize() {
		return nil, fmt.Errorf("%w: input has %d values, network expects %d", ErrDimension, len(x), n.InputSize())
	}
	total, scratch := 0, 0
	for _, l := range n.Layers {
		total += l.Outputs
		if l.Batch != nil && l.Batch.Inputs {
			scratch = max(scratch, l.Inputs)
		}
	}
	if total+scratch <= smallPredict {
		// one allocation for all activations is cheaper than the pool
		buf := make([]float64, total+scratch)
		tmp, buf := buf[:scratch], buf[scratch:]
		in := x
		for _, l := range n.Layers {
			out := buf[:l.Outputs:l.Outputs]
			buf = buf[l.Outputs:]
			l.forward(in, out, tmp)
			in = out
		}
		return in, nil
	}
	p, _ := n.pool.Get().(*Predictor)
	if p == nil || !p.fits(n) {
		p = n.NewPredictor()
	}
	out, _ := p.Predict(x)
	out = slices.Clone(out)
	n.pool.Put(p)
	return out, nil
}

// smallPredict is the number of activations up to which Predict allocates
// them directly instead of taking a Predictor from the pool.
const smallPredict = 64

// Predictor runs forward passes of a network without allocating memory.
// It reuses its buffers, so it must not be used by several goroutines at
// the same time; create one per goroutine. If the shape of the network
// changes, create a new Predictor.
type Predictor struct {
	n       *Network
	acts    [][]float64
	scratch []float64 // the normalized inputs of a layer with batch normalization of its inputs
}

// NewPredictor returns a Predictor for the network.
func (n *Network) NewPredictor() *Predictor {
	p := &Predictor{n: n, acts: make([][]float64, len(n.Layers))}
	scratch := 0
	for i, l := range n.Layers {
		p.acts[i] = make([]float64, l.Outputs)
		if l.Batch != nil && l.Batch.Inputs {
			scratch = max(scratch, l.Inputs)
		}
	}
	p.scratch = make([]float64, scratch)
	return p
}

func (p *Predictor) fits(n *Network) bool {
	if p.n != n || len(p.acts) != len(n.Layers) {
		return false
	}
	for i, l := range n.Layers {
		if len(p.acts[i]) != l.Outputs || l.Batch != nil && l.Batch.Inputs && len(p.scratch) < l.Inputs {
			return false
		}
	}
	return true
}

// Predict runs a forward pass. The returned slice belongs to the Predictor
// and is overwritten by the next call; copy it to keep it.
func (p *Predictor) Predict(x []float64) ([]float64, error) {
	n := p.n
	if len(x) != n.InputSize() {
		return nil, fmt.Errorf("%w: input has %d values, network expects %d", ErrDimension, len(x), n.InputSize())
	}
	if !p.fits(n) {
		return nil, fmt.Errorf("%w: the network changed its shape, create a new Predictor", ErrDimension)
	}
	in := x
	for i, l := range n.Layers {
		l.forward(in, p.acts[i], p.scratch)
		in = p.acts[i]
	}
	return in, nil
}

// Classify returns the label of the output neuron with the highest
// activation without allocating.
func (p *Predictor) Classify(x []float64) (string, error) {
	if len(p.n.Labels) == 0 {
		return "", ErrNoLabels
	}
	out, err := p.Predict(x)
	if err != nil {
		return "", err
	}
	return p.n.Labels[ArgMax(out)], nil
}

// Classify returns the label of the output neuron with the highest activation.
func (n *Network) Classify(x []float64) (string, error) {
	if len(n.Labels) == 0 {
		return "", ErrNoLabels
	}
	if len(x) != n.InputSize() {
		return "", fmt.Errorf("%w: input has %d values, network expects %d", ErrDimension, len(x), n.InputSize())
	}
	p, _ := n.pool.Get().(*Predictor)
	if p == nil || !p.fits(n) {
		p = n.NewPredictor()
	}
	label, err := p.Classify(x)
	n.pool.Put(p)
	return label, err
}

// Scores returns the activation of every output neuron keyed by its label.
func (n *Network) Scores(x []float64) (map[string]float64, error) {
	if len(n.Labels) == 0 {
		return nil, ErrNoLabels
	}
	out, err := n.Predict(x)
	if err != nil {
		return nil, err
	}
	m := make(map[string]float64, len(out))
	for i, v := range out {
		m[n.Labels[i]] = v
	}
	return m, nil
}

// Clone returns a deep copy of the network.
func (n *Network) Clone() *Network {
	c := &Network{
		Layers: make([]*Layer, len(n.Layers)),
		Labels: append([]string(nil), n.Labels...),
	}
	for i, l := range n.Layers {
		lc := *l
		lc.Weights = append([]float64(nil), l.Weights...)
		lc.Biases = append([]float64(nil), l.Biases...)
		lc.Gain = slices.Clone(l.Gain)
		lc.Shift = slices.Clone(l.Shift)
		lc.Batch = l.Batch.clone()
		c.Layers[i] = &lc
	}
	return c
}

// forward computes the outputs of the layer for one sample. scratch holds
// at least Inputs values if the layer normalizes its inputs.
func (l *Layer) forward(in, out, scratch []float64) {
	in = in[:l.Inputs]
	out = out[:l.Outputs]
	if l.Batch != nil && l.Batch.Inputs {
		x := scratch[:l.Inputs]
		l.Batch.infer(in, x)
		in = x
	}
	for o := range out {
		row := l.Weights[o*l.Inputs : (o+1)*l.Inputs]
		if len(row) < 8 {
			sum := l.Biases[o]
			for j, w := range row {
				sum += w * in[j]
			}
			out[o] = sum
		} else {
			out[o] = l.Biases[o] + dot(row, in)
		}
	}
	if l.Norm {
		layerNorm(out, l.Gain, l.Shift, nil)
	}
	if l.Batch != nil && !l.Batch.Inputs {
		l.Batch.infer(out, out)
	}
	l.Activation.apply(out, out)
}

// normEpsilon keeps layer normalization stable for constant inputs.
const normEpsilon = 1e-5

// layerNorm normalizes z in place to zero mean and unit variance and applies
// gain and shift. If zhat is not nil, it receives the normalized values.
// It returns the inverse standard deviation.
func layerNorm(z, gain, shift, zhat []float64) float64 {
	var mean float64
	for _, v := range z {
		mean += v
	}
	mean /= float64(len(z))
	var variance float64
	for _, v := range z {
		variance += (v - mean) * (v - mean)
	}
	istd := 1 / math.Sqrt(variance/float64(len(z))+normEpsilon)
	for j, v := range z {
		h := (v - mean) * istd
		if zhat != nil {
			zhat[j] = h
		}
		z[j] = gain[j]*h + shift[j]
	}
	return istd
}

// ArgMax returns the index of the largest value in v, or -1 if v is empty.
func ArgMax(v []float64) int {
	best := -1
	for i, x := range v {
		if best < 0 || x > v[best] {
			best = i
		}
	}
	return best
}
