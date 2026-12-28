package nn

import (
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
	"text/tabwriter"
)

// Summary describes the network: every layer with its size, activation and
// parameter count, the total and the labels.
func (n *Network) Summary() string {
	var b strings.Builder
	tw := tabwriter.NewWriter(&b, 0, 4, 2, ' ', 0)
	_, _ = fmt.Fprintln(tw, "layer\tinputs\toutputs\tactivation\tparameters\t")
	total := 0
	for i, l := range n.Layers {
		p := l.params()
		total += p
		var extra []string
		if l.Dropout > 0 {
			extra = append(extra, "dropout "+strconv.FormatFloat(l.Dropout, 'g', 3, 64))
		}
		if l.Norm {
			extra = append(extra, "layer norm")
		}
		if b := l.Batch; b != nil {
			where := "batch norm"
			if b.Inputs {
				where = "batch norm of inputs"
			}
			if b.RMax > 0 {
				where = "batch renorm" + where[len("batch norm"):]
			}
			extra = append(extra, where)
		}
		_, _ = fmt.Fprintf(tw, "%d\t%d\t%d\t%s\t%d\t%s\n", i+1, l.Inputs, l.Outputs, l.Activation, p, strings.Join(extra, ", "))
	}
	_ = tw.Flush()
	fmt.Fprintf(&b, "%d parameters: %s as float64, %s as float32\n", total, size(8*total), size(4*total))
	if len(n.Labels) > 0 {
		fmt.Fprintf(&b, "labels: %s\n", strings.Join(n.Labels, ", "))
	}
	return b.String()
}

// Params returns the number of trained parameters: weights, biases and the
// gains and shifts of layer and batch normalization. The running statistics
// of batch normalization are not trained and do not count.
func (n *Network) Params() int {
	total := 0
	for _, l := range n.Layers {
		total += l.params()
	}
	return total
}

func (l *Layer) params() int {
	p := len(l.Weights) + len(l.Biases) + len(l.Gain) + len(l.Shift)
	if l.Batch != nil {
		p += len(l.Batch.Gain) + len(l.Batch.Shift)
	}
	return p
}

func size(bytes int) string {
	switch {
	case bytes >= 1<<20:
		return strconv.FormatFloat(float64(bytes)/(1<<20), 'f', 1, 64) + " MB"
	case bytes >= 1<<10:
		return strconv.FormatFloat(float64(bytes)/(1<<10), 'f', 1, 64) + " KB"
	}
	return strconv.Itoa(bytes) + " B"
}

// Finding is a problem the training doctor found, with a hint what to do.
type Finding struct {
	// Check names the check: "non-finite", "unscaled", "constant",
	// "imbalanced", "diverged", "unstable", "stagnant", "overfitting",
	// "not-converged", "saturated" or "dead".
	Check string `json:"check"`
	// Problem describes what was found.
	Problem string `json:"problem"`
	// Hint says what usually helps.
	Hint string `json:"hint"`
}

func (f Finding) String() string { return f.Problem + "; " + f.Hint }

// doctorSamples is the most samples Diagnose runs through the network.
const doctorSamples = 2000

// Diagnose looks for typical mistakes in a training run and returns them
// with hints, the most serious first. It checks the data (non-finite or
// unscaled inputs, constant features, imbalanced classes), the history
// (diverged, unstable or stagnant loss, overfitting, training stopped while
// still improving) and the network on the data (saturated sigmoid and tanh
// neurons, dead ReLU neurons). h may be nil to check before training, and
// data may be empty to check only the history. No finding means none of
// these mistakes, not a good model. names optionally name the features in
// the findings; without them a feature is named by its index.
func Diagnose(n *Network, h *History, data Data, names ...string) []Finding {
	var out []Finding
	if len(data.X) > 0 {
		out = append(out, checkInputs(data.X, names)...)
		out = append(out, checkClasses(n, data.Y)...)
	}
	if h != nil {
		out = append(out, checkHistory(h)...)
	}
	if n != nil && len(data.X) > 0 && len(data.X[0]) == n.InputSize() {
		out = append(out, checkNeurons(n, data.X)...)
	}
	return out
}

func checkInputs(xs [][]float64, names []string) []Finding {
	dims := len(xs[0])
	name := func(j int) string {
		if j < len(names) {
			return names[j]
		}
		return strconv.Itoa(j)
	}
	var bad int
	mean, m2 := make([]float64, dims), make([]float64, dims)
	count := make([]int, dims)
	for _, x := range xs {
		finite := true
		for j, v := range x[:min(len(x), dims)] {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				finite = false
				continue
			}
			count[j]++
			d := v - mean[j]
			mean[j] += d / float64(count[j])
			m2[j] += d * (v - mean[j])
		}
		if !finite {
			bad++
		}
	}
	var out []Finding
	if bad > 0 {
		out = append(out, Finding{"non-finite", fmt.Sprintf("%d of %d inputs hold NaN or infinite values", bad, len(xs)),
			"fill or drop them before training (model.Config.Impute fills missing values)"})
	}
	var unscaled, constant []string
	for j := range dims {
		if count[j] < 2 {
			continue
		}
		std := math.Sqrt(m2[j] / float64(count[j]-1))
		switch {
		case std == 0:
			constant = append(constant, name(j))
		case std > 10 || math.Abs(mean[j]) > 10*max(std, 1):
			unscaled = append(unscaled, fmt.Sprintf("%s (mean %.3g, std %.3g)", name(j), mean[j], std))
		}
	}
	if len(unscaled) > 0 {
		out = append(out, Finding{"unscaled", fmt.Sprintf("%s far from mean 0 and standard deviation 1: %s", plural(len(unscaled), "feature is", "features are"), list(unscaled)),
			"standardize them with learn.FitScaler (model.Train does it for networks); large inputs saturate neurons and slow training"})
	}
	if len(constant) > 0 {
		out = append(out, Finding{"constant", fmt.Sprintf("%s: %s", plural(len(constant), "feature never changes", "features never change"), list(constant)),
			"a feature that never changes carries no information; leave it out"})
	}
	return out
}

func plural(n int, one, many string) string {
	if n == 1 {
		return "1 " + one
	}
	return strconv.Itoa(n) + " " + many
}

func list(s []string) string {
	if len(s) > 5 {
		return strings.Join(s[:5], ", ") + fmt.Sprintf(" and %d more", len(s)-5)
	}
	return strings.Join(s, ", ")
}

func checkClasses(n *Network, ys [][]float64) []Finding {
	if n == nil || len(n.Labels) < 2 || len(ys) == 0 {
		return nil
	}
	counts := make([]int, len(n.Labels))
	for _, y := range ys {
		if len(y) == len(counts) {
			counts[ArgMax(y)]++
		} else if len(y) == 1 && len(counts) == 2 {
			// one output for two classes: above 0.5 is the second; a
			// target of -1 or 0 the first
			if y[0] > 0.5 {
				counts[1]++
			} else {
				counts[0]++
			}
		}
	}
	rare := slices.Index(counts, slices.Min(counts))
	even := float64(len(ys)) / float64(len(counts))
	if float64(counts[rare]) >= even/2 {
		return nil
	}
	share := 100 * float64(counts[rare]) / float64(len(ys))
	return []Finding{{"imbalanced", fmt.Sprintf("class %q has %.1f %% of the samples (%d of %d)", n.Labels[rare], share, counts[rare], len(ys)),
		fmt.Sprintf("accuracy misleads: always predicting the others scores %.1f %%; measure balanced accuracy or F1 and weight the classes (BalancedWeights)", 100-share)}}
}

func checkHistory(h *History) []Finding {
	e := h.Epochs
	if h.Stop == StopDiverged {
		return []Finding{{"diverged", fmt.Sprintf("the loss became NaN or infinite after %d epochs", len(e)),
			"lower the learning rate (by 10), scale the inputs, or clip the gradients"}}
	}
	if len(e) < 3 {
		return nil
	}
	var out []Finding
	first, last := e[0].TrainLoss, e[len(e)-1].TrainLoss
	low := e[0].TrainLoss
	for _, s := range e {
		low = min(low, s.TrainLoss)
	}
	// a rise counts if it is large against what the training gained, so
	// that noise on a loss near its minimum does not
	gain := first - low
	ups := 0
	for i := 1; i < len(e); i++ {
		if e[i].TrainLoss-e[i-1].TrainLoss > 0.1*gain && e[i].TrainLoss > e[i-1].TrainLoss*1.05 {
			ups++
		}
	}
	switch {
	case gain > 0 && last-low > 0.5*gain || ups >= 2 && 3*ups >= len(e):
		out = append(out, Finding{"unstable", fmt.Sprintf("the training loss jumps: it rose in %d of %d epochs and ends at %.4g, %.1f times its lowest", ups, len(e), last, last/low),
			"the learning rate is probably too high; lower it or use a schedule"})
	case len(e) >= 5 && first > 0 && (first-low)/first < 0.01:
		out = append(out, Finding{"stagnant", fmt.Sprintf("the training loss fell by less than 1 %% in %d epochs (%.4g to %.4g)", len(e), first, low),
			"raise the learning rate, scale the inputs, or check that the targets depend on the inputs"})
	}
	if e[0].HasVal && h.BestEpoch >= 0 && h.BestEpoch < len(e) {
		best := e[h.BestEpoch]
		end := e[len(e)-1]
		gained := e[0].ValLoss - best.ValLoss
		// a validation loss near 0 (under 5 % of the first training loss)
		// leaves nothing to lose by overfitting
		if best.ValLoss >= 0.05*e[0].TrainLoss && end.ValLoss > 1.2*best.ValLoss && end.ValLoss-best.ValLoss > 0.25*gained && end.TrainLoss < best.TrainLoss && len(e)-1-h.BestEpoch >= 3 {
			out = append(out, Finding{"overfitting", fmt.Sprintf("the validation loss rose from %.4g (epoch %d) to %.4g while the training loss kept falling", best.ValLoss, best.Epoch+1, end.ValLoss),
				fmt.Sprintf("the network learns the training data by heart; the weights of epoch %d are kept, and dropout, a smaller network or more data help", best.Epoch+1)})
		}
	}
	if h.Stop == StopEpochs && h.BestEpoch == len(e)-1 && len(e) >= 5 {
		prev := e[len(e)-5]
		loss := func(s EpochStats) float64 {
			if s.HasVal {
				return s.ValLoss
			}
			return s.TrainLoss
		}
		if l := loss(prev); l > 0 && (l-loss(e[len(e)-1]))/l > 0.01 {
			out = append(out, Finding{"not-converged", fmt.Sprintf("the loss still fell by %.1f %% in the last 5 of %d epochs", 100*(l-loss(e[len(e)-1]))/l, len(e)),
				"train for more epochs, or raise the learning rate"})
		}
	}
	return out
}

func checkNeurons(n *Network, xs [][]float64) []Finding {
	p := n.NewPredictor()
	step := max(1, len(xs)/doctorSamples)
	hidden := len(n.Layers) - 1
	sat := make([][]int, hidden)
	alive := make([][]bool, hidden)
	for i := range hidden {
		sat[i] = make([]int, n.Layers[i].Outputs)
		alive[i] = make([]bool, n.Layers[i].Outputs)
	}
	samples := 0
	for k := 0; k < len(xs); k += step {
		if _, err := p.Predict(xs[k]); err != nil {
			continue
		}
		samples++
		for i := range hidden {
			act := n.Layers[i].Activation
			for j, a := range p.acts[i] {
				switch act {
				case Sigmoid:
					if a < 0.02 || a > 0.98 {
						sat[i][j]++
					}
				case Tanh:
					if math.Abs(a) > 0.98 {
						sat[i][j]++
					}
				}
				if a != 0 {
					alive[i][j] = true
				}
			}
		}
	}
	if samples == 0 {
		return nil
	}
	var out []Finding
	for i := range hidden {
		l := n.Layers[i]
		units := l.Outputs
		saturated, dead := 0, 0
		for j := range units {
			if float64(sat[i][j]) > 0.95*float64(samples) {
				saturated++
			}
			if !alive[i][j] && l.Activation == ReLU {
				dead++
			}
		}
		if saturated*4 >= units && saturated > 0 {
			out = append(out, Finding{"saturated", fmt.Sprintf("%d of %d %s neurons of layer %d are saturated on almost every sample", saturated, units, l.Activation, i+1),
				"they no longer learn; scale the inputs or lower the learning rate"})
		}
		if dead*4 >= units && dead > 0 {
			out = append(out, Finding{"dead", fmt.Sprintf("%d of %d ReLU neurons of layer %d output 0 on every sample", dead, units, i+1),
				"they no longer learn; lower the learning rate or use He initialization"})
		}
	}
	return out
}
