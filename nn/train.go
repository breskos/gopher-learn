package nn

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"runtime"
)

// trainState holds reusable buffers for batched training. Activations and
// deltas of a batch are stored sample after sample in one slice per layer.
type trainState struct {
	batch  int         // capacity in samples
	acts   [][]float64 // acts[0] holds the inputs, acts[i+1] the outputs of layer i
	deltas [][]float64
	gradW  [][]float64
	gradB  [][]float64
	// for layers with dropout: the scale factor of every output (0 if dropped)
	masks [][]float64
	// for layers with normalization: normalized values, inverse standard
	// deviations per sample and the gradients of gain and shift
	zhat      [][]float64
	istd      [][]float64
	gradGain  [][]float64
	gradShift [][]float64
	// weights scales the loss and the output deltas of every sample of the
	// batch; nil weighs every sample 1
	weights []float64
	// job holds the arguments of the parallel call in progress, par its
	// shared state
	job job
	par par
	// ys and dzs hold the rows of the outputs and output deltas for a
	// BatchGradient
	ys, dzs [][]float64
	// bn holds the buffers of batch normalization per layer, nil for
	// layers without; batchStats tells whether the last forward pass
	// normalized with the statistics of the batch
	bn         []*batchBuffers
	batchStats bool
}

func (n *Network) trainState(batch int) *trainState {
	s := n.state
	if s == nil || !s.fits(n) {
		k := len(n.Layers)
		s = &trainState{
			acts: make([][]float64, k+1), deltas: make([][]float64, k),
			gradW: make([][]float64, k), gradB: make([][]float64, k),
			masks: make([][]float64, k), zhat: make([][]float64, k), istd: make([][]float64, k),
			gradGain: make([][]float64, k), gradShift: make([][]float64, k),
			bn: make([]*batchBuffers, k),
		}
		for i, l := range n.Layers {
			if l.Batch != nil {
				s.bn[i] = newBatchBuffers(l.batchSize())
			}
			s.gradW[i] = make([]float64, len(l.Weights))
			s.gradB[i] = make([]float64, l.Outputs)
			if l.Norm {
				s.gradGain[i] = make([]float64, l.Outputs)
				s.gradShift[i] = make([]float64, l.Outputs)
			}
		}
		n.state = s
	}
	if s.batch < batch {
		s.batch = batch
		s.acts[0] = make([]float64, batch*n.InputSize())
		for i, l := range n.Layers {
			s.acts[i+1] = make([]float64, batch*l.Outputs)
			s.deltas[i] = make([]float64, batch*l.Outputs)
			if l.Dropout > 0 {
				s.masks[i] = make([]float64, batch*l.Outputs)
			}
			if l.Norm {
				s.zhat[i] = make([]float64, batch*l.Outputs)
				s.istd[i] = make([]float64, batch)
			}
			if bb := s.bn[i]; bb != nil {
				bb.u = make([]float64, batch*l.batchSize())
				if l.Batch.Inputs {
					bb.x = make([]float64, batch*l.Inputs)
					bb.dx = make([]float64, batch*l.Inputs)
				}
			}
		}
	}
	return s
}

// fits reports whether the buffers match the shape of the network.
func (s *trainState) fits(n *Network) bool {
	if len(s.gradW) != len(n.Layers) {
		return false
	}
	for i, l := range n.Layers {
		if len(s.gradW[i]) != len(l.Weights) || len(s.gradB[i]) != l.Outputs || l.Norm != (s.gradGain[i] != nil) {
			return false
		}
		if (l.Batch != nil) != (s.bn[i] != nil) || s.bn[i] != nil && (len(s.bn[i].mean) != l.batchSize() || l.Batch.Inputs != (s.bn[i].x != nil)) {
			return false
		}
	}
	return true
}

// parallelMinWork is the number of multiply-adds below which a layer is
// computed on one goroutine; starting goroutines costs more than it saves.
var parallelMinWork = 1 << 15

// split returns the number of goroutines for n items and the given work;
// 1 means the caller computes everything itself.
func split(n, workers, work int) int {
	if work < parallelMinWork {
		return 1
	}
	if workers <= 0 {
		workers = runtime.GOMAXPROCS(0)
	}
	return max(min(workers, n), 1)
}

// forwardRows computes the outputs lo to hi of layer l for b samples.
// Every weight row is used for all samples while it is in the cache.
func forwardRows(l *Layer, in, out []float64, b, lo, hi int) {
	for o := lo; o < hi; o++ {
		row, bias := l.Weights[o*l.Inputs:(o+1)*l.Inputs], l.Biases[o]
		for k := range b {
			x := in[k*l.Inputs : (k+1)*l.Inputs]
			if len(row) < 8 { // inline loop: a call costs more than tiny rows
				sum := bias
				for j, w := range row {
					sum += w * x[j]
				}
				out[k*l.Outputs+o] = sum
			} else {
				out[k*l.Outputs+o] = bias + dot(row, x)
			}
		}
	}
}

// gradientRows computes the weight and bias gradients of the outputs lo to
// hi of layer l, summed over b samples.
func gradientRows(l *Layer, in, delta, gw, gb []float64, b, lo, hi int) {
	for o := lo; o < hi; o++ {
		row := gw[o*l.Inputs : (o+1)*l.Inputs]
		clear(row)
		var sum float64
		for k := range b {
			d := delta[k*l.Outputs+o]
			sum += d
			x := in[k*l.Inputs : (k+1)*l.Inputs]
			if len(row) < 8 { // tiny rows: no call, no branch
				for j, a := range x {
					row[j] += d * a
				}
			} else if d != 0 { // skips the zeros of ReLU
				axpy(d, x, row)
			}
		}
		gb[o] = sum
	}
}

// backRows computes the deltas of the previous layer for the samples lo to
// hi: prev = Wᵀ·delta, multiplied by the derivative of its activation. If
// the previous layer used dropout, mask holds its scale factors.
func backRows(l *Layer, prevAct Activation, in, delta, prev, mask []float64, lo, hi int) {
	p := prev[lo*l.Inputs : hi*l.Inputs]
	clear(p)
	for o := range l.Outputs {
		row := l.Weights[o*l.Inputs : (o+1)*l.Inputs]
		for k := lo; k < hi; k++ {
			d := delta[k*l.Outputs+o]
			p := prev[k*l.Inputs : (k+1)*l.Inputs]
			if len(row) < 8 {
				for j, w := range row {
					p[j] += d * w
				}
			} else if d != 0 {
				axpy(d, row, p)
			}
		}
	}
	if mask == nil {
		for j := range p {
			p[j] *= prevAct.derivative(in[lo*l.Inputs+j])
		}
		return
	}
	// in holds the scaled activations; the derivative needs the original ones
	for j := range p {
		if m := mask[lo*l.Inputs+j]; m != 0 {
			p[j] *= prevAct.derivative(in[lo*l.Inputs+j]/m) * m
		} else {
			p[j] = 0
		}
	}
}

// forwardBatch computes the activations of b samples stored in s.acts[0].
// With rng set it trains: dropout is applied and its masks are kept. batch
// normalizes with the statistics of the batch instead of the running ones.
func (n *Network) forwardBatch(s *trainState, b, workers int, rng func() float64, batch bool) {
	s.batchStats = batch
	for i, l := range n.Layers {
		in, out := s.acts[i][:b*l.Inputs], s.acts[i+1][:b*l.Outputs]
		if l.Batch != nil && l.Batch.Inputs {
			x := s.bn[i].x[:b*l.Inputs]
			s.bn[i].forward(l.Batch, in, x, b, batch)
			in = x
		}
		if w := split(l.Outputs, workers, b*l.Inputs*l.Outputs); w > 1 {
			s.job = job{kind: jobForward, l: l, in: in, out: out, b: b}
			runParallel(&s.job, &s.par, l.Outputs, w)
		} else {
			forwardRows(l, in, out, b, 0, l.Outputs)
		}
		if l.Batch != nil && !l.Batch.Inputs {
			s.bn[i].forward(l.Batch, out, out, b, batch)
		}
		for k := range b {
			v := out[k*l.Outputs : (k+1)*l.Outputs]
			if l.Norm {
				s.istd[i][k] = layerNorm(v, l.Gain, l.Shift, s.zhat[i][k*l.Outputs:(k+1)*l.Outputs])
			}
			l.Activation.apply(v, v)
		}
		if l.Dropout > 0 && rng != nil {
			// inverted dropout: kept outputs are scaled up, so predictions
			// need no correction
			if len(s.masks[i]) < b*l.Outputs {
				s.masks[i] = make([]float64, s.batch*l.Outputs)
			}
			mask, keep := s.masks[i][:b*l.Outputs], 1/(1-l.Dropout)
			for j := range out {
				mask[j] = 0
				if rng() >= l.Dropout {
					mask[j] = keep
				}
				out[j] *= mask[j]
			}
		}
	}
}

// normBackward turns the deltas of a normalized layer (with respect to its
// normalized, scaled values) into deltas with respect to the raw sums and
// accumulates the gradients of gain and shift.
func (n *Network) normBackward(s *trainState, i, b int) {
	l := n.Layers[i]
	gg, gs := s.gradGain[i], s.gradShift[i]
	clear(gg)
	clear(gs)
	size := float64(l.Outputs)
	for k := range b {
		d := s.deltas[i][k*l.Outputs : (k+1)*l.Outputs]
		h := s.zhat[i][k*l.Outputs : (k+1)*l.Outputs]
		var m1, m2 float64
		for o, v := range d {
			gg[o] += v * h[o]
			gs[o] += v
			d[o] = v * l.Gain[o] // gradient with respect to the normalized value
			m1 += d[o]
			m2 += d[o] * h[o]
		}
		m1 /= size
		m2 /= size
		istd := s.istd[i][k]
		for o := range d {
			d[o] = istd * (d[o] - m1 - h[o]*m2)
		}
	}
}

// Train performs one step of stochastic gradient descent on a single sample
// and returns the loss before the update. A network with batch
// normalization needs batches: it returns [ErrBatchTooSmall].
func (n *Network) Train(x, target []float64, learningRate float64) (float64, error) {
	return n.TrainBatch([][]float64{x}, [][]float64{target}, learningRate)
}

// TrainBatch performs one step of gradient descent on a mini-batch and
// returns the mean loss before the update. The loss is cross-entropy for
// a Softmax output layer and half squared error otherwise.
func (n *Network) TrainBatch(xs, targets [][]float64, learningRate float64) (float64, error) {
	return n.TrainBatchWith(xs, targets, Step{Optimizer: SGD(), LearningRate: learningRate})
}

// Step configures a single update of TrainBatchWith.
type Step struct {
	// Optimizer updates the weights, for example SGD() or DefaultAdam(); required.
	Optimizer Optimizer
	// LearningRate is the step size.
	LearningRate float64
	// WeightDecay shrinks the weights (not the biases) by
	// LearningRate * WeightDecay * w on every step (decoupled L2 regularization).
	WeightDecay float64
	// Workers is the number of goroutines for large layers. Zero uses
	// GOMAXPROCS, one computes everything on the calling goroutine. The
	// goroutines are started once and shared by all networks, so an
	// update allocates nothing; idle ones use no CPU.
	Workers int
	// Rand drives dropout. Nil uses the global random source.
	Rand *rand.Rand
	// ClipNorm rescales the gradients so that their overall L2 norm is at
	// most ClipNorm, which keeps single outliers from blowing up the
	// weights. Zero disables clipping.
	ClipNorm float64
}

// TrainBatchWith performs one update on a mini-batch with the given
// optimizer and returns the mean loss before the update. If the loss or a
// gradient is not finite, the update is skipped and ErrNonFinite returned.
//
// Large layers are computed on several goroutines (see Step.Workers); the
// result is the same for any number of workers. A network must not be
// trained from several goroutines at the same time.
func (n *Network) TrainBatchWith(xs, targets [][]float64, step Step) (float64, error) {
	return n.trainBatch(xs, targets, nil, step)
}

// TrainBatchWeighted is TrainBatchWith with a weight per sample, which
// scales its loss and its gradient: a sample of weight 2 counts like two
// copies. The loss and the gradient are still averaged over the number of
// samples, so weights with a mean of 1 keep the effect of the learning
// rate; Fit scales them so.
func (n *Network) TrainBatchWeighted(xs, targets [][]float64, weights []float64, step Step) (float64, error) {
	if len(weights) != len(xs) {
		return 0, fmt.Errorf("nn: %d inputs but %d weights", len(xs), len(weights))
	}
	for i, w := range weights {
		if !(w >= 0) || math.IsInf(w, 0) {
			return 0, fmt.Errorf("%w: weight %d is %v", ErrNonFinite, i, w)
		}
	}
	return n.trainBatch(xs, targets, weights, step)
}

func (n *Network) trainBatch(xs, targets [][]float64, weights []float64, step Step) (float64, error) {
	if len(xs) != len(targets) {
		return 0, fmt.Errorf("nn: %d inputs but %d targets", len(xs), len(targets))
	}
	out := n.OutputSize()
	for b, t := range targets {
		if len(t) != out {
			return 0, fmt.Errorf("%w: target %d has %d values, network outputs %d", ErrDimension, b, len(t), out)
		}
	}
	return n.update(xs, step, func(s *trainState, b int) float64 {
		s.weights = weights
		loss := n.outputDeltas(s, b, targets)
		s.weights = nil
		return loss
	})
}

// update performs one step of gradient descent on the batch xs. deltas
// computes the deltas of the output layer from the activations in s and
// returns the summed loss; the mean loss is returned.
func (n *Network) update(xs [][]float64, step Step, deltas func(s *trainState, b int) float64) (float64, error) {
	if len(xs) == 0 {
		return 0, errors.New("nn: empty batch")
	}
	if step.Optimizer == nil {
		return 0, errors.New("nn: no optimizer")
	}
	in := n.InputSize()
	for b, x := range xs {
		if len(x) != in {
			return 0, fmt.Errorf("%w: sample %d has %d values, network expects %d", ErrDimension, b, len(x), in)
		}
	}
	b := len(xs)
	if b < 2 && n.hasBatchNorm() {
		return 0, ErrBatchTooSmall
	}
	s := n.trainState(b)
	for k, x := range xs {
		copy(s.acts[0][k*in:], x)
	}
	var loss float64
	if n.small() {
		loss = n.trainSmall(s, b, deltas)
	} else {
		rng := rand.Float64
		if step.Rand != nil {
			rng = step.Rand.Float64
		}
		n.forwardBatch(s, b, step.Workers, rng, true)
		loss = deltas(s, b)
		n.backwardBatch(s, b, step.Workers, true)
	}

	// Mean gradients, optionally clipped. A non-finite loss or gradient
	// skips the update instead of destroying the weights.
	inv := 1 / float64(b)
	var norm float64
	for i := range n.Layers {
		for _, g := range s.gradW[i] {
			norm += g * g
		}
		for _, g := range s.gradB[i] {
			norm += g * g
		}
		for _, g := range s.gradGain[i] {
			norm += g * g
		}
		for _, g := range s.gradShift[i] {
			norm += g * g
		}
		if bb := s.bn[i]; bb != nil {
			for j := range bb.gradGain {
				norm += bb.gradGain[j]*bb.gradGain[j] + bb.gradShift[j]*bb.gradShift[j]
			}
		}
	}
	norm = math.Sqrt(norm) * inv
	if math.IsNaN(norm) || math.IsInf(norm, 0) || math.IsNaN(loss) || math.IsInf(loss, 0) {
		return loss * inv, ErrNonFinite
	}
	scale := inv
	if step.ClipNorm > 0 && norm > step.ClipNorm {
		scale *= step.ClipNorm / norm
	}
	for i, l := range n.Layers {
		for j := range s.gradW[i] {
			s.gradW[i][j] *= scale
		}
		for j := range s.gradB[i] {
			s.gradB[i][j] *= scale
		}
		if step.WeightDecay > 0 {
			shrink := 1 - step.LearningRate*step.WeightDecay
			for j := range l.Weights {
				l.Weights[j] *= shrink
			}
		}
		step.Optimizer.Step(2*i, l.Weights, s.gradW[i], step.LearningRate)
		step.Optimizer.Step(2*i+1, l.Biases, s.gradB[i], step.LearningRate)
		if l.Norm {
			for j := range s.gradGain[i] {
				s.gradGain[i][j] *= scale
				s.gradShift[i][j] *= scale
			}
			// keys after those of all weights and biases
			step.Optimizer.Step(2*len(n.Layers)+2*i, l.Gain, s.gradGain[i], step.LearningRate)
			step.Optimizer.Step(2*len(n.Layers)+2*i+1, l.Shift, s.gradShift[i], step.LearningRate)
		}
		if bb := s.bn[i]; bb != nil {
			for j := range bb.gradGain {
				bb.gradGain[j] *= scale
				bb.gradShift[j] *= scale
			}
			// keys after those of layer normalization
			step.Optimizer.Step(4*len(n.Layers)+2*i, l.Batch.Gain, bb.gradGain, step.LearningRate)
			step.Optimizer.Step(4*len(n.Layers)+2*i+1, l.Batch.Shift, bb.gradShift, step.LearningRate)
			bb.updateRunning(l.Batch)
		}
	}
	return loss * inv, nil
}

// smallLayer is the size (inputs × outputs) up to which a layer counts as
// small. Networks of small layers train sample by sample: every vector fits
// into a few registers and the batch layout would only add overhead.
const smallLayer = 256

func (n *Network) small() bool {
	for _, l := range n.Layers {
		if l.Inputs*l.Outputs > smallLayer || l.Dropout > 0 || l.Norm || l.Batch != nil {
			return false
		}
	}
	return true
}

// trainSmall computes the gradients of a batch sample by sample and returns
// the summed loss that deltas computes. It gives the same result as the
// batched path.
func (n *Network) trainSmall(s *trainState, b int, deltas func(s *trainState, b int) float64) float64 {
	for i := range n.Layers {
		clear(s.gradW[i])
		clear(s.gradB[i])
	}
	for k := range b {
		for i, l := range n.Layers {
			l.forward(s.acts[i][k*l.Inputs:(k+1)*l.Inputs], s.acts[i+1][k*l.Outputs:(k+1)*l.Outputs], nil)
		}
	}
	loss := deltas(s, b)
	for k := range b {
		for i := len(n.Layers) - 1; i >= 0; i-- {
			l := n.Layers[i]
			in := s.acts[i][k*l.Inputs : (k+1)*l.Inputs]
			delta := s.deltas[i][k*l.Outputs : (k+1)*l.Outputs]
			gw, gb := s.gradW[i], s.gradB[i]
			for o, d := range delta {
				gb[o] += d
				row := gw[o*l.Inputs : (o+1)*l.Inputs]
				for j, a := range in {
					row[j] += d * a
				}
			}
			if i == 0 {
				break
			}
			prev := s.deltas[i-1][k*l.Inputs : (k+1)*l.Inputs]
			prevAct := n.Layers[i-1].Activation
			for j, a := range in {
				var sum float64
				for o, d := range delta {
					sum += l.Weights[o*l.Inputs+j] * d
				}
				prev[j] = sum * prevAct.derivative(a)
			}
		}
	}
	return loss
}

// outputDeltas computes the deltas of the output layer and returns the
// summed loss of the batch.
func (n *Network) outputDeltas(s *trainState, b int, targets [][]float64) float64 {
	last := len(n.Layers) - 1
	size := n.Layers[last].Outputs
	act := n.Layers[last].Activation
	outs, deltas := s.acts[last+1], s.deltas[last]
	var loss float64
	for k := range b {
		target := targets[k]
		var l float64
		for o, y := range outs[k*size : (k+1)*size] {
			diff := y - target[o]
			if act == Softmax {
				deltas[k*size+o] = diff
				if target[o] > 0 {
					l -= target[o] * math.Log(max(y, 1e-15))
				}
			} else {
				deltas[k*size+o] = diff * act.derivative(y)
				l += 0.5 * diff * diff
			}
		}
		if s.weights != nil {
			w := s.weights[k]
			for o := range size {
				deltas[k*size+o] *= w
			}
			l *= w
		}
		loss += l
	}
	return loss
}

// backInputNorm computes the deltas of the inputs of layer i, which
// normalizes its inputs: Wᵀ·delta is the gradient of the normalized inputs,
// batch normalization turns it into that of the raw inputs, and the
// derivative of the previous activation (and its dropout mask) into the
// deltas of the previous layer. For the first layer the gradient of the
// network inputs is left in s.bn[0].dx.
func (n *Network) backInputNorm(s *trainState, i, b, workers int, mask []float64) {
	l, bb := n.Layers[i], s.bn[i]
	dst := bb.dx[:b*l.Inputs]
	if i > 0 {
		dst = s.deltas[i-1][:b*l.Inputs]
	}
	in, delta := bb.x[:b*l.Inputs], s.deltas[i][:b*l.Outputs]
	if w := split(b, workers, b*l.Inputs*l.Outputs); w > 1 {
		s.job = job{kind: jobBack, l: l, act: Linear, in: in, delta: delta, prev: dst}
		runParallel(&s.job, &s.par, b, w)
	} else {
		backRows(l, Linear, in, delta, dst, nil, 0, b)
	}
	bb.backward(l.Batch, dst, b, s.batchStats)
	if i == 0 {
		return
	}
	prevAct, raw := n.Layers[i-1].Activation, s.acts[i][:b*l.Inputs]
	if mask == nil {
		for j := range dst {
			dst[j] *= prevAct.derivative(raw[j])
		}
		return
	}
	for j := range dst {
		if m := mask[j]; m != 0 {
			dst[j] *= prevAct.derivative(raw[j]/m) * m
		} else {
			dst[j] = 0
		}
	}
}

// backwardBatch computes the gradients of all layers from the output deltas.
// dropout tells whether the forward pass applied dropout.
func (n *Network) backwardBatch(s *trainState, b, workers int, dropout bool) {
	for i := len(n.Layers) - 1; i >= 0; i-- {
		l := n.Layers[i]
		if l.Norm {
			n.normBackward(s, i, b)
		}
		if l.Batch != nil && !l.Batch.Inputs {
			s.bn[i].backward(l.Batch, s.deltas[i][:b*l.Outputs], b, s.batchStats)
		}
		in, delta := s.acts[i][:b*l.Inputs], s.deltas[i][:b*l.Outputs]
		if l.Batch != nil && l.Batch.Inputs {
			in = s.bn[i].x[:b*l.Inputs]
		}
		gw, gb := s.gradW[i], s.gradB[i]
		work := b * l.Inputs * l.Outputs
		if w := split(l.Outputs, workers, work); w > 1 {
			s.job = job{kind: jobGradient, l: l, in: in, delta: delta, gw: gw, gb: gb, b: b}
			runParallel(&s.job, &s.par, l.Outputs, w)
		} else {
			gradientRows(l, in, delta, gw, gb, b, 0, l.Outputs)
		}
		var mask []float64
		if i > 0 && dropout && n.Layers[i-1].Dropout > 0 {
			mask = s.masks[i-1][:b*l.Inputs]
		}
		if l.Batch != nil && l.Batch.Inputs {
			n.backInputNorm(s, i, b, workers, mask)
			continue
		}
		if i == 0 {
			break
		}
		prev := s.deltas[i-1][:b*l.Inputs]
		prevAct := n.Layers[i-1].Activation
		if w := split(b, workers, work); w > 1 {
			s.job = job{kind: jobBack, l: l, act: prevAct, in: in, delta: delta, prev: prev, mask: mask}
			runParallel(&s.job, &s.par, b, w)
		} else {
			backRows(l, prevAct, in, delta, prev, mask, 0, b)
		}
	}
}

// lossChunk is the number of samples Loss evaluates at once.
const lossChunk = 64

// Loss returns the mean loss of the network on the given samples without
// changing it: cross-entropy for a Softmax output layer, half squared error
// otherwise.
func (n *Network) Loss(xs, targets [][]float64) (float64, error) {
	return n.loss(xs, targets, nil)
}

// loss is Loss with optional weights per sample; the result is the
// weighted mean, or the plain mean if all weights are 0.
func (n *Network) loss(xs, targets [][]float64, weights []float64) (float64, error) {
	return n.lossWith(xs, targets, weights, nil)
}

// lossWith is loss with a Loss; nil uses the built-in loss.
func (n *Network) lossWith(xs, targets [][]float64, weights []float64, with Loss) (float64, error) {
	if len(xs) != len(targets) {
		return 0, fmt.Errorf("nn: %d inputs but %d targets", len(xs), len(targets))
	}
	if len(xs) == 0 {
		return 0, nil
	}
	in, out := n.InputSize(), n.OutputSize()
	size := out
	if with != nil {
		size = targetSize(with, out)
	}
	for i, x := range xs {
		if len(x) != in {
			return 0, fmt.Errorf("%w: input %d has %d values, network expects %d", ErrDimension, i, len(x), in)
		}
		if len(targets[i]) != size {
			return 0, fmt.Errorf("%w: target %d has %d values, expected %d", ErrDimension, i, len(targets[i]), size)
		}
	}
	var total float64
	for _, w := range weights {
		total += w
	}
	if total == 0 {
		weights = nil
	}
	s := n.trainState(min(len(xs), lossChunk))
	defer func() { s.weights = nil }()
	var loss float64
	var dy []float64
	for lo := 0; lo < len(xs); lo += lossChunk {
		hi := min(lo+lossChunk, len(xs))
		for k, x := range xs[lo:hi] {
			copy(s.acts[0][k*in:], x)
		}
		n.forwardBatch(s, hi-lo, 0, nil, false)
		var w []float64
		if weights != nil {
			w = weights[lo:hi]
		}
		if with != nil {
			if dy == nil {
				dy = make([]float64, out)
			}
			loss += n.outputGradient(s, hi-lo, lossGradient(with, n.Layers[len(n.Layers)-1].Activation, targets[lo:hi], w, dy))
			continue
		}
		s.weights = w
		loss += n.outputDeltas(s, hi-lo, targets[lo:hi])
	}
	if weights != nil {
		return loss / total, nil
	}
	return loss / float64(len(xs)), nil
}
