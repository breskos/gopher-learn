package nn

import (
	"errors"
	"fmt"
	"math"
)

// Gradient computes the loss of sample k of a batch and its gradient. y
// holds the outputs of the network for the sample (after the output
// activation); the function writes the gradient of the loss with respect to
// the sums of the output layer before the activation (the logits) into dz,
// which has the length of y and is zero when the function is called, and
// returns the loss of the sample.
//
// For a Linear output layer the logits are the outputs, so dz is the
// gradient with respect to y. For other activations, compute the gradient
// with respect to y and convert it with [Activation.Backward]. For a softmax
// policy, the gradient with respect to the logits is usually the simpler
// one: for the log-probability of action a it is onehot(a) - y.
//
// y and dz belong to the network and are reused: read them only during the
// call and do not keep them.
type Gradient func(k int, y, dz []float64) float64

// TrainBatchGradient performs one update on a mini-batch with a loss the
// caller defines, given as its gradient: grad is called once for every
// sample with the outputs of the network, in the order of xs, and the
// network then descends along the gradient it returns. The mean of the
// losses grad returns is the result.
//
// Everything else is the same as in [Network.TrainBatchWith]: dropout, the
// optimizer, weight decay, gradient clipping, the workers and the protection
// against NaN (a non-finite loss or gradient skips the update and returns
// [ErrNonFinite]). The gradient is averaged over the batch; weights of
// samples, if any, are part of the gradient grad computes. With the
// gradient of the built-in loss the network is the same bit for bit as with
// TrainBatchWith.
//
// grad is called on the goroutine of the caller, so it may use data that is
// not safe for concurrent use. A network must not be trained from several
// goroutines at the same time.
func (n *Network) TrainBatchGradient(xs [][]float64, grad Gradient, step Step) (float64, error) {
	if grad == nil {
		return 0, errors.New("nn: no gradient")
	}
	return n.update(xs, step, func(s *trainState, b int) float64 {
		return n.outputGradient(s, b, grad)
	})
}

// outputGradient fills the deltas of the output layer by calling grad for
// every sample and returns the summed loss.
func (n *Network) outputGradient(s *trainState, b int, grad Gradient) float64 {
	last := len(n.Layers) - 1
	size := n.Layers[last].Outputs
	outs, deltas := s.acts[last+1], s.deltas[last]
	var loss float64
	for k := range b {
		dz := deltas[k*size : (k+1)*size]
		clear(dz)
		loss += grad(k, outs[k*size:(k+1)*size], dz)
	}
	return loss
}

// BatchGradient computes the loss of a whole batch and its gradient, for
// losses in which the samples of a batch depend on each other. It is
// called once per update, after the forward pass of every sample: ys[k]
// holds the outputs of sample k (after the output activation), and the
// function writes the gradient of the loss with respect to the sums of the
// output layer of sample k (the logits, see [Gradient]) into dzs[k], which
// is zero when the function is called. It returns the summed loss of the
// batch.
//
// The target of one sample may depend on the output of another: in CrossQ
// (Bhatt et al., ICLR 2024) the batch holds (s, a) and (s', a') together, so
// that batch normalization sees both, and the target of row k is computed
// from the output of row B+k. A row whose gradient stays zero gets no
// gradient of its own (a stop-gradient), but it still counts in the
// statistics of batch normalization, and the gradient flows through them
// to every row.
//
// ys and dzs belong to the network and are reused: read them only during
// the call and do not keep them.
type BatchGradient func(ys, dzs [][]float64) float64

// TrainBatchGradients is [Network.TrainBatchGradient] with a gradient of
// the whole batch: grad is called once, after the forward pass of all
// samples, and sees all their outputs. The mean of the loss it returns is
// the result. Everything else is the same: dropout, the optimizer, weight
// decay, gradient clipping, the workers, [ErrNonFinite] and the mean over
// the batch. With a grad that computes every row as a [Gradient] would,
// the network is the same bit for bit as with TrainBatchGradient.
func (n *Network) TrainBatchGradients(xs [][]float64, grad BatchGradient, step Step) (float64, error) {
	if grad == nil {
		return 0, errors.New("nn: no gradient")
	}
	return n.update(xs, step, func(s *trainState, b int) float64 {
		return n.outputBatchGradient(s, b, grad)
	})
}

// outputBatchGradient fills the deltas of the output layer by calling grad
// once for the batch and returns the summed loss.
func (n *Network) outputBatchGradient(s *trainState, b int, grad BatchGradient) float64 {
	last := len(n.Layers) - 1
	size := n.Layers[last].Outputs
	outs, deltas := s.acts[last+1], s.deltas[last]
	if cap(s.ys) < b {
		s.ys, s.dzs = make([][]float64, b), make([][]float64, b)
	}
	ys, dzs := s.ys[:b], s.dzs[:b]
	for k := range b {
		ys[k] = outs[k*size : (k+1)*size : (k+1)*size]
		dzs[k] = deltas[k*size : (k+1)*size : (k+1)*size]
		clear(dzs[k])
	}
	loss := grad(ys, dzs)
	clear(ys)
	clear(dzs)
	return loss
}

// InputGradients returns the gradient of a loss with respect to the inputs
// of every sample, and the mean loss, without changing the network. grad
// defines the loss as in [Network.TrainBatchGradient]; dropout is off, as in
// predictions.
//
// With a gradient of 1 at an output, the result says how strongly that
// output reacts to every input of the sample (saliency). For a critic Q(s,
// a) that takes a state and an action, the part of the result that belongs
// to the action is the gradient of Q with respect to the action, which a
// policy is trained along in deterministic policy gradients and SAC.
//
// InputGradients uses the training buffers of the network: it must not run
// at the same time as training or another call of InputGradients or
// [Network.Loss] on the same network. Predictions may run concurrently.
func (n *Network) InputGradients(xs [][]float64, grad Gradient) ([][]float64, float64, error) {
	if grad == nil {
		return nil, 0, errors.New("nn: no gradient")
	}
	return n.inputGradients(xs, lossChunk, false, func(s *trainState, lo, b int) float64 {
		return n.outputGradient(s, b, func(k int, y, dz []float64) float64 { return grad(lo+k, y, dz) })
	})
}

// BatchInputGradients is [Network.InputGradients] with a gradient of the
// whole batch (see [BatchGradient]): grad is called once with the outputs
// of all samples. With a grad that computes every row as a [Gradient]
// would, the gradients are the same bit for bit as those of
// InputGradients; the loss may differ in the last bits, since
// InputGradients sums it in chunks of 64 samples.
//
// stats selects the statistics of batch normalization, if the network has
// it (see [Config.BatchNorm]); other networks ignore it. Neither choice
// changes the network: the running statistics are not updated.
func (n *Network) BatchInputGradients(xs [][]float64, grad BatchGradient, stats Statistics) ([][]float64, float64, error) {
	if grad == nil {
		return nil, 0, errors.New("nn: no gradient")
	}
	if stats != RunningStatistics && stats != BatchStatistics {
		return nil, 0, fmt.Errorf("nn: invalid statistics %d", stats)
	}
	if stats == BatchStatistics && len(xs) == 1 && n.hasBatchNorm() {
		return nil, 0, ErrBatchTooSmall
	}
	return n.inputGradients(xs, max(len(xs), 1), stats == BatchStatistics, func(s *trainState, _, b int) float64 {
		return n.outputBatchGradient(s, b, grad)
	})
}

// Statistics selects the statistics batch normalization uses outside
// training.
type Statistics int

const (
	// RunningStatistics normalizes with the running mean and variance, as
	// predictions do: every sample is computed on its own. This is the
	// mode of a critic in the actor update of CrossQ.
	RunningStatistics Statistics = iota
	// BatchStatistics normalizes with the mean and variance of the batch,
	// as in training; the gradient of a sample includes its effect on the
	// statistics.
	BatchStatistics
)

// inputGradients computes the input gradients of xs in chunks of the given
// size; deltas fills the output deltas of a chunk starting at lo and
// returns its summed loss.
func (n *Network) inputGradients(xs [][]float64, chunk int, batch bool, deltas func(s *trainState, lo, b int) float64) ([][]float64, float64, error) {
	in := n.InputSize()
	for k, x := range xs {
		if len(x) != in {
			return nil, 0, fmt.Errorf("%w: sample %d has %d values, network expects %d", ErrDimension, k, len(x), in)
		}
	}
	if len(xs) == 0 {
		return nil, 0, nil
	}
	grads := make([][]float64, len(xs))
	flat := make([]float64, len(xs)*in)
	s := n.trainState(min(len(xs), chunk))
	first := n.Layers[0]
	var loss float64
	for lo := 0; lo < len(xs); lo += chunk {
		hi := min(lo+chunk, len(xs))
		b := hi - lo
		for k, x := range xs[lo:hi] {
			copy(s.acts[0][k*in:], x)
		}
		n.forwardBatch(s, b, 0, nil, batch)
		loss += deltas(s, lo, b)
		n.backwardInputs(s, b)
		// the inputs have no activation: their gradient is Wᵀ·delta
		x, delta, dx := s.acts[0][:b*in], s.deltas[0][:b*first.Outputs], flat[lo*in:hi*in]
		if first.Batch != nil && first.Batch.Inputs {
			copy(dx, s.bn[0].dx[:b*in]) // through the normalization of the inputs
		} else if w := split(b, 0, b*in*first.Outputs); w > 1 {
			s.job = job{kind: jobBack, l: first, act: Linear, in: x, delta: delta, prev: dx}
			runParallel(&s.job, &s.par, b, w)
		} else {
			backRows(first, Linear, x, delta, dx, nil, 0, b)
		}
	}
	for k := range grads {
		grads[k] = flat[k*in : (k+1)*in : (k+1)*in]
	}
	loss /= float64(len(xs))
	for _, g := range flat {
		if math.IsNaN(g) || math.IsInf(g, 0) {
			return grads, loss, ErrNonFinite
		}
	}
	if math.IsNaN(loss) || math.IsInf(loss, 0) {
		return grads, loss, ErrNonFinite
	}
	return grads, loss, nil
}

// backwardInputs computes the deltas of every layer from the output deltas,
// without the gradients of the weights.
func (n *Network) backwardInputs(s *trainState, b int) {
	for i := len(n.Layers) - 1; i >= 0; i-- {
		l := n.Layers[i]
		if l.Norm {
			n.normBackward(s, i, b)
		}
		if l.Batch != nil && !l.Batch.Inputs {
			s.bn[i].backward(l.Batch, s.deltas[i][:b*l.Outputs], b, s.batchStats)
		}
		if l.Batch != nil && l.Batch.Inputs {
			n.backInputNorm(s, i, b, 0, nil)
			continue
		}
		if i == 0 {
			return
		}
		in, delta, prev := s.acts[i][:b*l.Inputs], s.deltas[i][:b*l.Outputs], s.deltas[i-1][:b*l.Inputs]
		prevAct := n.Layers[i-1].Activation
		if w := split(b, 0, b*l.Inputs*l.Outputs); w > 1 {
			s.job = job{kind: jobBack, l: l, act: prevAct, in: in, delta: delta, prev: prev}
			runParallel(&s.job, &s.par, b, w)
		} else {
			backRows(l, prevAct, in, delta, prev, nil, 0, b)
		}
	}
}

// Blend moves every parameter of the network (weights, biases and the gain
// and shift of layer normalization) the share tau towards the same
// parameter of src: p = (1-tau)·p + tau·q. tau = 1 copies src, tau = 0
// changes nothing. src must have the same shape. Batch normalization blends
// its gain, shift and running mean and variance the same way; the settings
// and the count of steps stay those of the network.
//
// This is the soft update of the target networks of DQN and SAC (Polyak
// averaging with a small tau such as 0.005), and with a tau of 1/t after
// step t it keeps the average of the weights over training.
func (n *Network) Blend(src *Network, tau float64) error {
	if src == nil {
		return errors.New("nn: no network to blend")
	}
	if !(tau >= 0 && tau <= 1) {
		return fmt.Errorf("nn: tau must be in [0, 1], got %v", tau)
	}
	if len(src.Layers) != len(n.Layers) {
		return fmt.Errorf("%w: %d layers, source has %d", ErrDimension, len(n.Layers), len(src.Layers))
	}
	for i, l := range n.Layers {
		q := src.Layers[i]
		if q.Inputs != l.Inputs || q.Outputs != l.Outputs || q.Norm != l.Norm ||
			len(q.Weights) != len(l.Weights) || len(q.Biases) != len(l.Biases) ||
			len(q.Gain) != len(l.Gain) || len(q.Shift) != len(l.Shift) ||
			(q.Batch == nil) != (l.Batch == nil) {
			return fmt.Errorf("%w: layer %d differs in shape", ErrDimension, i)
		}
		if b, c := l.Batch, q.Batch; b != nil && (b.Inputs != c.Inputs || len(b.Gain) != len(c.Gain) || len(b.Mean) != len(c.Mean) || len(b.Var) != len(c.Var) || len(b.Shift) != len(c.Shift)) {
			return fmt.Errorf("%w: layer %d differs in batch normalization", ErrDimension, i)
		}
	}
	for i, l := range n.Layers {
		q := src.Layers[i]
		blend(l.Weights, q.Weights, tau)
		blend(l.Biases, q.Biases, tau)
		blend(l.Gain, q.Gain, tau)
		blend(l.Shift, q.Shift, tau)
		if b, c := l.Batch, q.Batch; b != nil {
			blend(b.Gain, c.Gain, tau)
			blend(b.Shift, c.Shift, tau)
			blend(b.Mean, c.Mean, tau)
			blend(b.Var, c.Var, tau)
		}
	}
	return nil
}

func blend(p, q []float64, tau float64) {
	switch tau {
	case 0:
	case 1:
		copy(p, q)
	default:
		keep := 1 - tau
		for j, v := range q {
			p[j] = keep*p[j] + tau*v
		}
	}
}

// ParameterGradient returns the gradient of the loss of one sample with
// respect to every trained parameter of the network, as one flat vector
// of [Network.Params] values. grad gives the loss and its gradient at the
// logits, as for [Network.TrainBatchGradient]; it is called with k = 0.
//
// The order is stable: layer by layer from the input, the weights of the
// layer (row by row: all inputs of the first neuron, then of the second,
// as in [Layer.Weights]), its biases, the gain and shift of layer
// normalization and the gain and shift of batch normalization, each only
// if the layer has it.
//
// The network does not change. Dropout is off, and batch normalization uses
// the running statistics, as in a prediction. The result is written into
// dst if it holds enough values, so the call allocates nothing then;
// otherwise a new slice is returned. Uses for a gradient per sample are
// Fisher information, influence functions, the norms of single gradients
// and the natural gradient. ParameterGradient uses the training buffers of
// the network: it must not run at the same time as training, Loss or
// InputGradients on the same network.
func (n *Network) ParameterGradient(x []float64, grad Gradient, dst []float64) ([]float64, error) {
	if grad == nil {
		return nil, errors.New("nn: no gradient")
	}
	in := n.InputSize()
	if len(x) != in {
		return nil, fmt.Errorf("%w: input has %d values, network expects %d", ErrDimension, len(x), in)
	}
	total := n.Params()
	if cap(dst) < total {
		dst = make([]float64, total)
	}
	dst = dst[:total]
	s := n.trainState(1)
	copy(s.acts[0], x)
	n.forwardBatch(s, 1, 0, nil, false)
	n.outputGradient(s, 1, grad)
	n.backwardBatch(s, 1, 0, false)
	at := 0
	for i, l := range n.Layers {
		at += copy(dst[at:], s.gradW[i][:len(l.Weights)])
		at += copy(dst[at:], s.gradB[i][:len(l.Biases)])
		if l.Norm {
			at += copy(dst[at:], s.gradGain[i][:len(l.Gain)])
			at += copy(dst[at:], s.gradShift[i][:len(l.Shift)])
		}
		if bb := s.bn[i]; bb != nil {
			at += copy(dst[at:], bb.gradGain)
			at += copy(dst[at:], bb.gradShift)
		}
	}
	for _, g := range dst {
		if math.IsNaN(g) || math.IsInf(g, 0) {
			return dst, ErrNonFinite
		}
	}
	return dst, nil
}
