package nn

import (
	"errors"
	"fmt"
	"math"
	"slices"
)

// ErrBatchTooSmall is returned by training a network with batch
// normalization on fewer than two samples, whose variance is undefined.
var ErrBatchTooSmall = errors.New("nn: batch normalization needs at least two samples per batch")

// Defaults of BatchNorm, from the batch renormalization of CrossQ (Bhatt et
// al., ICLR 2024): a momentum of 0.99 (the paper, table 1 in appendix A.2)
// and an epsilon of 0.001 (the BatchRenorm module of its reference code,
// github.com/adityab/CrossQ, sbx/sac/policies.py).
const (
	DefaultBatchNormMomentum = 0.99
	DefaultBatchNormEps      = 1e-3
)

// BatchNorm configures batch normalization (Ioffe and Szegedy, 2015) and
// optionally batch renormalization (Ioffe, 2017). In training, a value is
// normalized with the mean and variance of its batch, and the gradient
// flows exactly through those statistics, so the samples of a batch depend
// on each other; then the running mean and variance are updated. A
// prediction, Loss and InputGradients normalize with the running statistics
// and change nothing. Every normalized value is then scaled by a learned
// gain and moved by a learned shift.
//
// The statistics are not weighted: TrainBatchWeighted weighs the losses
// and gradients of the samples, not their share of the mean and variance.
// The variance is that of the batch (divided by the number of samples), in
// training and in the running statistics, as in Flax and the reference
// code of CrossQ.
//
// For CrossQ, normalize the inputs of every layer and use batch
// renormalization with the values of its reference code:
//
//	BatchNorm{Inputs: true, RMax: 3, DMax: 5, Warmup: 100_000}
type BatchNorm struct {
	// Inputs normalizes the inputs of every layer: the input of the network
	// and the output of every hidden layer after its activation (and
	// dropout), so the output layer sees normalized values too. This is
	// where the reference code of CrossQ puts it. False normalizes the sums
	// of every hidden layer before their activation, where layer
	// normalization sits; the output layer is not normalized.
	Inputs bool `json:"inputs,omitempty"`
	// Momentum is the share the running statistics keep on every update:
	// running = Momentum·running + (1-Momentum)·batch. Zero means
	// DefaultBatchNormMomentum.
	Momentum float64 `json:"momentum"`
	// Eps is added to the variance before the square root. Zero means
	// DefaultBatchNormEps.
	Eps float64 `json:"eps"`
	// RMax and DMax turn on batch renormalization: after Warmup updates,
	// the normalized batch value is corrected towards the running
	// statistics by r = σ_batch/σ_running, clipped to [1/RMax, RMax], and
	// d = (μ_batch-μ_running)/σ_running, clipped to [-DMax, DMax]; both
	// count as constants in the gradient. Batches of training and the
	// predictions then see the same normalization. RMax of 0 is plain
	// batch normalization; RMax 1 and DMax 0 is the same as plain.
	RMax float64 `json:"r_max,omitempty"`
	DMax float64 `json:"d_max,omitempty"`
	// Warmup is the number of updates in which batch renormalization uses
	// r = 1 and d = 0 (plain batch normalization) while the running
	// statistics settle.
	Warmup int `json:"warmup,omitempty"`
}

// withDefaults returns the settings with the defaults filled in.
func (c BatchNorm) withDefaults() BatchNorm {
	if c.Momentum == 0 {
		c.Momentum = DefaultBatchNormMomentum
	}
	if c.Eps == 0 {
		c.Eps = DefaultBatchNormEps
	}
	return c
}

func (c BatchNorm) validate() error {
	switch {
	case !(c.Momentum >= 0 && c.Momentum < 1):
		return fmt.Errorf("nn: batch norm momentum must be in [0, 1), got %v", c.Momentum)
	case !(c.Eps > 0) || math.IsInf(c.Eps, 0):
		return fmt.Errorf("nn: batch norm epsilon must be positive, got %v", c.Eps)
	case c.RMax != 0 && !(c.RMax >= 1) || math.IsInf(c.RMax, 0):
		return fmt.Errorf("nn: batch renorm r_max must be 0 or at least 1, got %v", c.RMax)
	case !(c.DMax >= 0) || math.IsInf(c.DMax, 0):
		return fmt.Errorf("nn: batch renorm d_max must be finite and not negative, got %v", c.DMax)
	case c.RMax == 0 && c.DMax != 0:
		return errors.New("nn: batch renorm d_max needs r_max")
	case c.Warmup < 0:
		return fmt.Errorf("nn: batch renorm warm-up must not be negative, got %d", c.Warmup)
	}
	return nil
}

// LayerBatchNorm is the batch normalization of one layer: its settings, the
// learned gain and shift and the running statistics, one value per
// normalized unit (the inputs of the layer with BatchNorm.Inputs, its
// outputs otherwise).
type LayerBatchNorm struct {
	BatchNorm
	// Gain scales the normalized values; it starts at 1.
	Gain []float64 `json:"gain"`
	// Shift is added to the scaled values; it starts at 0.
	Shift []float64 `json:"shift"`
	// Mean and Var are the running mean and variance; they start at 0 and 1.
	Mean []float64 `json:"mean"`
	Var  []float64 `json:"var"`
	// Steps counts the updates of the running statistics, for Warmup.
	Steps int `json:"steps"`
}

func newLayerBatchNorm(c BatchNorm, size int) *LayerBatchNorm {
	b := &LayerBatchNorm{BatchNorm: c, Gain: make([]float64, size), Shift: make([]float64, size), Mean: make([]float64, size), Var: make([]float64, size)}
	for j := range size {
		b.Gain[j], b.Var[j] = 1, 1
	}
	return b
}

func (b *LayerBatchNorm) clone() *LayerBatchNorm {
	if b == nil {
		return nil
	}
	c := *b
	c.Gain, c.Shift, c.Mean, c.Var = slices.Clone(b.Gain), slices.Clone(b.Shift), slices.Clone(b.Mean), slices.Clone(b.Var)
	return &c
}

// batchSize returns the number of units the batch normalization of l
// covers.
func (l *Layer) batchSize() int { return l.batchSize0(l.Batch.Inputs) }

func (l *Layer) batchSize0(inputs bool) int {
	if inputs {
		return l.Inputs
	}
	return l.Outputs
}

// validateBatch checks the batch normalization of layer i of n layers.
func (l *Layer) validateBatch(i, layers int) error {
	b := l.Batch
	if b == nil {
		return nil
	}
	if l.Norm {
		return fmt.Errorf("nn: layer %d has layer and batch normalization", i)
	}
	if !b.Inputs && i == layers-1 {
		return fmt.Errorf("nn: layer %d: batch normalization before the activation is only for hidden layers", i)
	}
	if err := b.validate(); err != nil {
		return fmt.Errorf("layer %d: %w", i, err)
	}
	d := l.batchSize()
	if len(b.Gain) != d || len(b.Shift) != d || len(b.Mean) != d || len(b.Var) != d {
		return fmt.Errorf("nn: layer %d: batch normalization needs %d gains, shifts, means and variances", i, d)
	}
	if b.Steps < 0 {
		return fmt.Errorf("nn: layer %d: batch normalization has %d steps", i, b.Steps)
	}
	for j := range d {
		if !isFinite(b.Gain[j]) || !isFinite(b.Shift[j]) || !isFinite(b.Mean[j]) || !(b.Var[j] >= 0) || math.IsInf(b.Var[j], 0) {
			return fmt.Errorf("nn: layer %d: batch normalization has a non-finite or negative value at unit %d", i, j)
		}
	}
	return nil
}

func isFinite(x float64) bool { return !math.IsNaN(x) && !math.IsInf(x, 0) }

// hasBatchNorm reports whether a layer of the network uses batch
// normalization.
func (n *Network) hasBatchNorm() bool {
	for _, l := range n.Layers {
		if l.Batch != nil {
			return true
		}
	}
	return false
}

// infer normalizes x into dst (which may be x) with the running statistics.
func (b *LayerBatchNorm) infer(x, dst []float64) {
	for j, v := range x {
		dst[j] = b.Gain[j]*((v-b.Mean[j])/math.Sqrt(b.Var[j]+b.Eps)) + b.Shift[j]
	}
}

// batchBuffers holds what training needs of the batch normalization of a
// layer: the standardized values u = (x-μ)/σ of every sample, and per unit
// the mean, variance and σ of the batch and the correction r and d of
// batch renormalization. The normalized value is r·u + d.
type batchBuffers struct {
	u                 []float64 // b × d
	mean, vari, sigma []float64
	r, d              []float64
	gradGain          []float64
	gradShift         []float64
	x                 []float64 // b × Inputs: the normalized inputs (BatchNorm.Inputs)
	dx                []float64 // b × Inputs of the first layer: the gradient of its raw inputs
}

func newBatchBuffers(d int) *batchBuffers {
	return &batchBuffers{
		mean: make([]float64, d), vari: make([]float64, d), sigma: make([]float64, d),
		r: make([]float64, d), d: make([]float64, d),
		gradGain: make([]float64, d), gradShift: make([]float64, d),
	}
}

// forward normalizes the b rows of src (b × d) into dst, which may be src.
// With batch it uses and keeps the statistics of the batch, otherwise the
// running ones.
func (bb *batchBuffers) forward(bn *LayerBatchNorm, src, dst []float64, b int, batch bool) {
	d := len(bn.Gain)
	u := bb.u[:b*d]
	if !batch {
		for j := range d {
			bb.mean[j] = bn.Mean[j]
			bb.sigma[j] = math.Sqrt(bn.Var[j] + bn.Eps)
			bb.r[j], bb.d[j] = 1, 0
		}
	} else {
		inv := 1 / float64(b)
		for j := range d {
			var mean float64
			for k := range b {
				mean += src[k*d+j]
			}
			mean *= inv
			var vari float64
			for k := range b {
				v := src[k*d+j] - mean
				vari += v * v
			}
			vari *= inv
			sigma := math.Sqrt(vari + bn.Eps)
			r, dd := 1.0, 0.0
			if bn.RMax > 0 && bn.Steps >= bn.Warmup {
				run := math.Sqrt(bn.Var[j] + bn.Eps)
				r = min(max(sigma/run, 1/bn.RMax), bn.RMax)
				dd = min(max((mean-bn.Mean[j])/run, -bn.DMax), bn.DMax)
			}
			bb.mean[j], bb.vari[j], bb.sigma[j], bb.r[j], bb.d[j] = mean, vari, sigma, r, dd
		}
	}
	for k := range b {
		for j := range d {
			v := (src[k*d+j] - bb.mean[j]) / bb.sigma[j]
			u[k*d+j] = v
			dst[k*d+j] = bn.Gain[j]*(bb.r[j]*v+bb.d[j]) + bn.Shift[j]
		}
	}
}

// backward turns the gradient with respect to the normalized values (b ×
// d, in place) into the gradient with respect to the raw values and sets
// the gradients of gain and shift. With batch the samples are coupled
// through the statistics of the batch: for u = (x-μ)/σ and a gradient g of
// u, the gradient of x is (g - mean(g) - u·mean(g·u)) / σ.
func (bb *batchBuffers) backward(bn *LayerBatchNorm, grad []float64, b int, batch bool) {
	d := len(bn.Gain)
	u := bb.u[:b*d]
	gg, gs := bb.gradGain, bb.gradShift
	clear(gg)
	clear(gs)
	for k := range b {
		for j := range d {
			g := grad[k*d+j]
			gg[j] += g * (bb.r[j]*u[k*d+j] + bb.d[j])
			gs[j] += g
			grad[k*d+j] = g * bn.Gain[j] * bb.r[j] // the gradient of u
		}
	}
	if !batch {
		for k := range b {
			for j := range d {
				grad[k*d+j] /= bb.sigma[j]
			}
		}
		return
	}
	inv := 1 / float64(b)
	for j := range d {
		var m1, m2 float64
		for k := range b {
			g := grad[k*d+j]
			m1 += g
			m2 += g * u[k*d+j]
		}
		m1 *= inv
		m2 *= inv
		for k := range b {
			grad[k*d+j] = (grad[k*d+j] - m1 - u[k*d+j]*m2) / bb.sigma[j]
		}
	}
}

// updateRunning moves the running statistics towards those of the batch.
func (bb *batchBuffers) updateRunning(bn *LayerBatchNorm) {
	m := bn.Momentum
	for j := range bn.Mean {
		bn.Mean[j] = m*bn.Mean[j] + (1-m)*bb.mean[j]
		bn.Var[j] = m*bn.Var[j] + (1-m)*bb.vari[j]
	}
	bn.Steps++
}

// affine returns the batch normalization with the running statistics as an
// affine map per unit: a normalized value is scale[j]·x + offset[j].
func (b *LayerBatchNorm) Affine() (scale, offset []float64) {
	scale, offset = make([]float64, len(b.Gain)), make([]float64, len(b.Gain))
	for j := range b.Gain {
		scale[j] = b.Gain[j] / math.Sqrt(b.Var[j]+b.Eps)
		offset[j] = b.Shift[j] - scale[j]*b.Mean[j]
	}
	return scale, offset
}

// foldBatchNorm returns the weights and biases of the layer with its batch
// normalization in inference mode folded in; without, its own.
func (l *Layer) foldBatchNorm() (weights, biases []float64) {
	if l.Batch == nil {
		return l.Weights, l.Biases
	}
	a, c := l.Batch.Affine()
	weights, biases = slices.Clone(l.Weights), slices.Clone(l.Biases)
	if l.Batch.Inputs {
		// W·(a∘x + c) + b = (W·diag(a))·x + (W·c + b)
		for o := range l.Outputs {
			row := weights[o*l.Inputs : (o+1)*l.Inputs]
			for j := range row {
				biases[o] += row[j] * c[j]
				row[j] *= a[j]
			}
		}
		return weights, biases
	}
	// a∘(W·x + b) + c
	for o := range l.Outputs {
		for j := range l.Inputs {
			weights[o*l.Inputs+j] *= a[o]
		}
		biases[o] = a[o]*biases[o] + c[o]
	}
	return weights, biases
}
