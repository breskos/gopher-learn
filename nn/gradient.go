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
	s := n.trainState(min(len(xs), lossChunk))
	first := n.Layers[0]
	var loss float64
	for lo := 0; lo < len(xs); lo += lossChunk {
		hi := min(lo+lossChunk, len(xs))
		b := hi - lo
		for k, x := range xs[lo:hi] {
			copy(s.acts[0][k*in:], x)
		}
		n.forwardBatch(s, b, 0, nil)
		loss += n.outputGradient(s, b, func(k int, y, dz []float64) float64 { return grad(lo+k, y, dz) })
		n.backwardInputs(s, b)
		// the inputs have no activation: their gradient is Wᵀ·delta
		x, delta, dx := s.acts[0][:b*in], s.deltas[0][:b*first.Outputs], flat[lo*in:hi*in]
		if w := split(b, 0, b*in*first.Outputs); w > 1 {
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
// changes nothing. src must have the same shape.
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
			len(q.Gain) != len(l.Gain) || len(q.Shift) != len(l.Shift) {
			return fmt.Errorf("%w: layer %d differs in shape", ErrDimension, i)
		}
	}
	for i, l := range n.Layers {
		q := src.Layers[i]
		blend(l.Weights, q.Weights, tau)
		blend(l.Biases, q.Biases, tau)
		blend(l.Gain, q.Gain, tau)
		blend(l.Shift, q.Shift, tau)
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
