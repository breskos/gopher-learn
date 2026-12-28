package nn

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"time"
)

// Data holds inputs and target vectors for Fit.
type Data struct {
	// X holds the input vectors.
	X [][]float64
	// Y holds the target vectors, one per input.
	Y [][]float64
	// W optionally holds a weight per input (see Network.TrainBatchWeighted);
	// nil weighs every input 1. Fit scales the weights to a mean of 1, and
	// the validation loss is the weighted mean (the plain mean if all
	// validation weights are 0).
	W []float64
}

// Len returns the number of samples.
func (d Data) Len() int { return len(d.X) }

// Schedule returns the learning rate for an epoch (starting at 0) from the
// base learning rate.
type Schedule func(epoch int, base float64) float64

// StepDecay multiplies the learning rate by factor every `every` epochs.
func StepDecay(every int, factor float64) Schedule {
	return func(epoch int, base float64) float64 {
		return base * math.Pow(factor, float64(epoch/max(every, 1)))
	}
}

// CosineDecay lowers the learning rate along a cosine curve from base to
// zero over the given number of epochs.
func CosineDecay(epochs int) Schedule {
	return func(epoch int, base float64) float64 {
		return base * 0.5 * (1 + math.Cos(math.Pi*float64(min(epoch, epochs))/float64(max(epochs, 1))))
	}
}

// FitConfig configures Fit. The zero value is usable: Adam with learning
// rate 0.01, mini-batches of 32 and at most 100 epochs.
type FitConfig struct {
	// Epochs is the maximum number of passes over the training data. Default 100.
	Epochs int
	// BatchSize is the mini-batch size. Default 32.
	BatchSize int
	// Optimizer defaults to DefaultAdam.
	Optimizer Optimizer
	// LearningRate is the base learning rate. Default 0.01.
	LearningRate float64
	// Schedule adjusts the learning rate per epoch. Nil keeps it constant.
	Schedule Schedule
	// WeightDecay is decoupled L2 regularization, e.g. 1e-4.
	WeightDecay float64
	// Patience stops training when the validation loss has not improved for
	// this many epochs and restores the best weights. Zero disables early
	// stopping. It needs validation data.
	Patience int
	// MinDelta is the smallest decrease of the validation loss that counts
	// as an improvement.
	MinDelta float64
	// Rand shuffles the training data. Nil uses a randomly seeded source.
	Rand *rand.Rand
	// ClipNorm limits the L2 norm of every gradient step; zero disables it.
	ClipNorm float64
	// Workers is the number of goroutines for large layers. Zero uses
	// GOMAXPROCS, one trains on the calling goroutine only. The result does
	// not depend on it.
	Workers int
	// OnEpoch is called after every epoch. Returning false stops training.
	OnEpoch func(EpochStats) bool
	// Loss is the loss to train with, for example Huber{} against outliers
	// or Quantile{} for quantiles; the training and validation losses in
	// History and early stopping use it, too. Nil keeps the built-in loss:
	// cross-entropy for a Softmax output layer, half squared error
	// otherwise (the same as SquaredError{}, bit for bit).
	Loss Loss
}

// EpochStats describes one finished epoch.
type EpochStats struct {
	// Epoch counts from 0, as in Schedule: it is the index in History.Epochs.
	Epoch int `json:"epoch"`
	// LearningRate is the rate used in this epoch, after the schedule.
	LearningRate float64 `json:"learning_rate"`
	// TrainLoss is the mean loss on the training data.
	TrainLoss float64 `json:"train_loss"`
	// ValLoss is the mean loss on the validation data, if HasVal.
	ValLoss float64 `json:"val_loss"`
	// HasVal reports whether validation data was given.
	HasVal bool `json:"has_val"`
	// Duration is the wall time of the epoch.
	Duration time.Duration `json:"duration"`
}

// StopReason tells why Fit ended.
type StopReason string

const (
	StopEpochs   StopReason = "max epochs reached"
	StopPatience StopReason = "validation loss stopped improving"
	StopCallback StopReason = "stopped by OnEpoch"
	StopDiverged StopReason = "loss diverged (NaN or infinite)"
)

// History records the course of a training run.
type History struct {
	// Epochs holds the statistics of every epoch that ran.
	Epochs []EpochStats `json:"epochs"`
	// BestEpoch is the epoch with the lowest validation loss (or training
	// loss without validation data), counted from 0: its statistics are
	// Epochs[BestEpoch], and its weights are in the network.
	BestEpoch int `json:"best_epoch"`
	// Stop says why training ended.
	Stop StopReason `json:"stop"`
}

// Fit trains the network on train and returns the training history. If val
// has samples, the validation loss is computed after every epoch and the
// weights of the best epoch are kept. Fit can be cancelled through ctx.
func Fit(ctx context.Context, n *Network, train, val Data, cfg FitConfig) (*History, error) {
	if train.Len() == 0 {
		return nil, errors.New("nn: no training data")
	}
	if len(train.X) != len(train.Y) || len(val.X) != len(val.Y) {
		return nil, errors.New("nn: inputs and targets differ in length")
	}
	if train.W != nil && len(train.W) != train.Len() || val.W != nil && len(val.W) != val.Len() {
		return nil, errors.New("nn: inputs and weights differ in length")
	}
	weights, err := meanOne(train.W)
	if err != nil {
		return nil, err
	}
	for i, v := range val.W {
		if !(v >= 0) || math.IsInf(v, 0) {
			return nil, fmt.Errorf("%w: validation weight %d is %v", ErrNonFinite, i, v)
		}
	}
	if cfg.Loss != nil {
		if err := validateLoss(cfg.Loss, n.OutputSize()); err != nil {
			return nil, err
		}
		size := targetSize(cfg.Loss, n.OutputSize())
		for _, d := range []Data{train, val} {
			for i, y := range d.Y {
				if len(y) != size {
					return nil, fmt.Errorf("%w: target %d has %d values, the loss needs %d", ErrDimension, i, len(y), size)
				}
			}
		}
	}
	if cfg.Patience > 0 && val.Len() == 0 {
		return nil, errors.New("nn: early stopping needs validation data")
	}
	if cfg.Epochs <= 0 {
		cfg.Epochs = 100
	}
	if cfg.BatchSize <= 0 {
		cfg.BatchSize = 32
	}
	if n.hasBatchNorm() && (cfg.BatchSize < 2 || train.Len() < 2) {
		return nil, ErrBatchTooSmall
	}
	if cfg.LearningRate <= 0 {
		cfg.LearningRate = 0.01
	}
	if cfg.Optimizer == nil {
		cfg.Optimizer = DefaultAdam()
	}
	rng := cfg.Rand
	if rng == nil {
		rng = rand.New(rand.NewPCG(rand.Uint64(), rand.Uint64()))
	}

	h := &History{Stop: StopEpochs}
	best := math.Inf(1)
	var bestWeights *Network
	sinceBest := 0
	xs := make([][]float64, 0, cfg.BatchSize)
	ys := make([][]float64, 0, cfg.BatchSize)
	var ws []float64
	if weights != nil {
		ws = make([]float64, 0, cfg.BatchSize)
	}
	var grad Gradient
	if cfg.Loss != nil {
		// one closure for the whole run; xs, ys and ws are the current batch
		dy := make([]float64, n.OutputSize())
		act := n.Layers[len(n.Layers)-1].Activation
		grad = func(k int, y, dz []float64) float64 {
			l := cfg.Loss.Loss(y, ys[k], dy)
			act.Backward(y, dy, dz)
			if weights != nil {
				w := ws[k]
				for o := range dz {
					dz[o] *= w
				}
				l *= w
			}
			return l
		}
	}
	for epoch := range cfg.Epochs {
		start := time.Now()
		lr := cfg.LearningRate
		if cfg.Schedule != nil {
			lr = cfg.Schedule(epoch, cfg.LearningRate)
		}
		step := Step{Optimizer: cfg.Optimizer, LearningRate: lr, WeightDecay: cfg.WeightDecay, Workers: cfg.Workers, ClipNorm: cfg.ClipNorm, Rand: rng}
		var total float64
		diverged := false
		order := rng.Perm(train.Len())
		bn := n.hasBatchNorm()
		for i, idx := range order {
			xs, ys = append(xs, train.X[idx]), append(ys, train.Y[idx])
			if weights != nil {
				ws = append(ws, weights[idx])
			}
			if len(xs) < cfg.BatchSize && i < len(order)-1 {
				continue
			}
			if bn && len(xs) == cfg.BatchSize && i == len(order)-2 {
				// batch normalization needs two samples: the last one
				// joins this batch
				continue
			}
			if err := ctx.Err(); err != nil {
				return h, err
			}
			var loss float64
			var err error
			switch {
			case grad != nil:
				loss, err = n.TrainBatchGradient(xs, grad, step)
				ws = ws[:0]
			case weights != nil:
				loss, err = n.TrainBatchWeighted(xs, ys, ws, step)
				ws = ws[:0]
			default:
				loss, err = n.TrainBatchWith(xs, ys, step)
			}
			if errors.Is(err, ErrNonFinite) {
				diverged = true
				break
			}
			if err != nil {
				return h, err
			}
			total += loss * float64(len(xs))
			xs, ys = xs[:0], ys[:0]
		}
		if diverged {
			h.Epochs = append(h.Epochs, EpochStats{Epoch: epoch, LearningRate: lr, TrainLoss: math.NaN(), Duration: time.Since(start)})
			h.Stop = StopDiverged
			break
		}
		stats := EpochStats{Epoch: epoch, LearningRate: lr, TrainLoss: total / float64(train.Len())}
		if val.Len() > 0 {
			vl, err := n.lossWith(val.X, val.Y, val.W, cfg.Loss)
			if err != nil {
				return h, fmt.Errorf("nn: validation: %w", err)
			}
			stats.ValLoss, stats.HasVal = vl, true
		}
		stats.Duration = time.Since(start)
		h.Epochs = append(h.Epochs, stats)

		monitored := stats.TrainLoss
		if stats.HasVal {
			monitored = stats.ValLoss
		}
		if math.IsNaN(monitored) || math.IsInf(monitored, 0) {
			h.Stop = StopDiverged
			break
		}
		if monitored < best-cfg.MinDelta {
			best, h.BestEpoch, sinceBest = monitored, epoch, 0
			if stats.HasVal {
				bestWeights = n.Clone()
			}
		} else {
			sinceBest++
		}
		if cfg.OnEpoch != nil && !cfg.OnEpoch(stats) {
			h.Stop = StopCallback
			break
		}
		if cfg.Patience > 0 && sinceBest >= cfg.Patience {
			h.Stop = StopPatience
			break
		}
	}
	if bestWeights != nil {
		for i, l := range bestWeights.Layers {
			copy(n.Layers[i].Weights, l.Weights)
			copy(n.Layers[i].Biases, l.Biases)
			copy(n.Layers[i].Gain, l.Gain)
			copy(n.Layers[i].Shift, l.Shift)
			if l.Batch != nil {
				*n.Layers[i].Batch = *l.Batch
			}
		}
	}
	return h, nil
}

// meanOne returns the weights scaled to a mean of 1, nil for nil.
func meanOne(w []float64) ([]float64, error) {
	if w == nil {
		return nil, nil
	}
	var sum float64
	for i, v := range w {
		if !(v >= 0) || math.IsInf(v, 0) {
			return nil, fmt.Errorf("%w: weight %d is %v", ErrNonFinite, i, v)
		}
		sum += v
	}
	if sum == 0 {
		return nil, errors.New("nn: all weights are zero")
	}
	out := make([]float64, len(w))
	for i, v := range w {
		out[i] = v * float64(len(w)) / sum
	}
	return out, nil
}
