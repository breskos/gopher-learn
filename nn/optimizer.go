package nn

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
)

// Optimizer turns gradients into weight updates.
//
// An optimizer keeps state per parameter (e.g. momentum), so use one
// optimizer per network and do not share it between networks.
type Optimizer interface {
	// Step updates params in place from the mean gradients of a batch. key
	// identifies the parameter slice and is stable across calls: for layer
	// i of a network with L layers, 2i are the weights and 2i+1 the biases,
	// 2L+2i and 2L+2i+1 the gain and shift of layer normalization, 4L+2i
	// and 4L+2i+1 those of batch normalization.
	Step(key int, params, grads []float64, learningRate float64)
}

type sgd struct{}

// SGD returns plain stochastic gradient descent: w -= lr * g.
func SGD() Optimizer { return sgd{} }

func (sgd) Step(_ int, params, grads []float64, lr float64) {
	for i, g := range grads {
		params[i] -= lr * g
	}
}

type momentum struct {
	beta     float64
	velocity map[int][]float64
}

// Momentum returns gradient descent with momentum: the update keeps a share
// beta (typically 0.9) of the previous update, which smooths and speeds up
// training.
func Momentum(beta float64) Optimizer {
	return &momentum{beta: beta, velocity: map[int][]float64{}}
}

func (m *momentum) Step(key int, params, grads []float64, lr float64) {
	v := m.velocity[key]
	if len(v) != len(params) {
		v = make([]float64, len(params))
		m.velocity[key] = v
	}
	for i, g := range grads {
		v[i] = m.beta*v[i] - lr*g
		params[i] += v[i]
	}
}

type adam struct {
	beta1, beta2, eps float64
	m, v              map[int][]float64
	t                 map[int]int
}

// Adam returns the Adam optimizer with the given decay rates for the first
// and second moment estimates and a small epsilon for numerical stability.
// DefaultAdam uses the common values.
func Adam(beta1, beta2, eps float64) Optimizer {
	return &adam{beta1: beta1, beta2: beta2, eps: eps, m: map[int][]float64{}, v: map[int][]float64{}, t: map[int]int{}}
}

// DefaultAdam returns Adam with beta1 = 0.9, beta2 = 0.999 and eps = 1e-8.
// It works well with learning rates around 0.001 to 0.01.
func DefaultAdam() Optimizer { return Adam(0.9, 0.999, 1e-8) }

func (a *adam) Step(key int, params, grads []float64, lr float64) {
	m, v := a.m[key], a.v[key]
	if len(m) != len(params) {
		m, v = make([]float64, len(params)), make([]float64, len(params))
		a.m[key], a.v[key], a.t[key] = m, v, 0
	}
	a.t[key]++
	t := float64(a.t[key])
	c1 := 1 - math.Pow(a.beta1, t)
	c2 := 1 - math.Pow(a.beta2, t)
	for i, g := range grads {
		m[i] = a.beta1*m[i] + (1-a.beta1)*g
		v[i] = a.beta2*v[i] + (1-a.beta2)*g*g
		params[i] -= lr * (m[i] / c1) / (math.Sqrt(v[i]/c2) + a.eps)
	}
}

// optimizerState is the saved form of the built-in optimizers.
type optimizerState struct {
	Kind     string            `json:"kind"`
	Beta     float64           `json:"beta,omitempty"`
	Beta1    float64           `json:"beta1,omitempty"`
	Beta2    float64           `json:"beta2,omitempty"`
	Eps      float64           `json:"eps,omitempty"`
	Velocity map[int][]float64 `json:"velocity,omitempty"`
	M        map[int][]float64 `json:"m,omitempty"`
	V        map[int][]float64 `json:"v,omitempty"`
	T        map[int]int       `json:"t,omitempty"`
}

// MarshalOptimizer returns the state of a built-in optimizer (SGD,
// Momentum or Adam) as JSON: its settings and what it has learned per
// parameter, the velocities of Momentum and the moments and step counts of
// Adam. UnmarshalOptimizer restores it, so training goes on after a restart
// exactly as without one. The state of Momentum and Adam is about as large
// as the network once (Momentum) or twice (Adam). Other optimizers return
// an error that wraps errors.ErrUnsupported. Do not call it while the
// optimizer trains.
func MarshalOptimizer(o Optimizer) ([]byte, error) {
	var s optimizerState
	switch o := o.(type) {
	case sgd:
		s.Kind = "sgd"
	case *momentum:
		s = optimizerState{Kind: "momentum", Beta: o.beta, Velocity: o.velocity}
	case *adam:
		s = optimizerState{Kind: "adam", Beta1: o.beta1, Beta2: o.beta2, Eps: o.eps, M: o.m, V: o.v, T: o.t}
	default:
		return nil, fmt.Errorf("nn: the optimizer %T cannot be saved: %w", o, errors.ErrUnsupported)
	}
	return json.Marshal(s)
}

// UnmarshalOptimizer restores an optimizer saved with MarshalOptimizer. It
// checks the settings and that the state of every parameter is complete;
// use it with the network it trained, since a parameter whose size does
// not match starts afresh.
func UnmarshalOptimizer(data []byte) (Optimizer, error) {
	var s optimizerState
	if err := json.Unmarshal(data, &s); err != nil {
		return nil, fmt.Errorf("nn: optimizer: %w", err)
	}
	switch s.Kind {
	case "sgd":
		return sgd{}, nil
	case "momentum":
		if !(s.Beta >= 0 && s.Beta < 1) {
			return nil, fmt.Errorf("nn: optimizer: momentum beta %v outside [0, 1)", s.Beta)
		}
		if s.Velocity == nil {
			s.Velocity = map[int][]float64{}
		}
		return &momentum{beta: s.Beta, velocity: s.Velocity}, nil
	case "adam":
		if !(s.Beta1 >= 0 && s.Beta1 < 1 && s.Beta2 >= 0 && s.Beta2 < 1 && s.Eps > 0) {
			return nil, fmt.Errorf("nn: optimizer: invalid Adam settings beta1 %v, beta2 %v, eps %v", s.Beta1, s.Beta2, s.Eps)
		}
		if len(s.M) != len(s.V) || len(s.M) != len(s.T) {
			return nil, errors.New("nn: optimizer: Adam has moments and step counts for different parameters")
		}
		for k, m := range s.M {
			v, ok := s.V[k]
			if !ok || len(v) != len(m) || s.T[k] < 1 {
				return nil, fmt.Errorf("nn: optimizer: incomplete Adam state of parameter %d", k)
			}
			for _, x := range v {
				if x < 0 {
					return nil, fmt.Errorf("nn: optimizer: negative second moment of parameter %d", k)
				}
			}
		}
		a := &adam{beta1: s.Beta1, beta2: s.Beta2, eps: s.Eps, m: s.M, v: s.V, t: s.T}
		if a.m == nil {
			a.m, a.v, a.t = map[int][]float64{}, map[int][]float64{}, map[int]int{}
		}
		return a, nil
	}
	return nil, fmt.Errorf("nn: optimizer: unknown kind %q", s.Kind)
}
