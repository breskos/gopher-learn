package auto

import (
	"fmt"
	"math"
)

// fastEnough is the factor up to which latencies count as equal for the
// goal Speed, so timing noise cannot flip the choice.
const fastEnough = 1.5

// choose applies the limits, marks the Pareto front and picks the winner
// among the candidates that were evaluated on the most data.
func (s *search) choose(rep *Report) {
	rows := 0
	for i, m := range s.models {
		if m != nil {
			rows = max(rows, s.results[i].Rows)
		}
	}
	var compared, pool []int
	for i, m := range s.models {
		if m == nil || s.results[i].Rows != rows {
			continue
		}
		compared = append(compared, i)
		r := &s.results[i]
		switch {
		case s.cfg.MaxSize > 0 && r.Size > s.cfg.MaxSize:
			r.Status = "larger than MaxSize " + formatBytes(s.cfg.MaxSize)
		case s.cfg.MaxLatency > 0 && r.Latency > s.cfg.MaxLatency:
			r.Status = "slower than MaxLatency " + formatDuration(s.cfg.MaxLatency)
		case s.cfg.MaxTrainTime > 0 && r.TrainTime > s.cfg.MaxTrainTime:
			r.Status = "trains longer than MaxTrainTime " + formatDuration(s.cfg.MaxTrainTime)
		case math.IsNaN(r.Mean):
			r.Status = "no valid score"
		default:
			if r.Status == "stopped by the budget" {
				r.Status = ""
			}
			pool = append(pool, i)
		}
	}
	s.pareto(compared)
	if len(pool) == 0 {
		rep.Reason = "No model meets the requirements."
		if len(compared) == 0 {
			rep.Reason = "No model finished its evaluation."
		}
		return
	}
	// pool is in rank order, so ties go to the simpler model
	best := pool[0]
	for _, i := range pool[1:] {
		if s.better(s.results[i].Mean, s.results[best].Mean) {
			best = i
		}
	}
	b := s.results[best]
	near := func(i int, band float64) bool { return s.gap(s.results[i].Mean, b.Mean) <= band }
	// smaller reports whether candidate i is smaller than j, then simpler
	smaller := func(i, j int) bool {
		ri, rj := s.results[i], s.results[j]
		if ri.Size != rj.Size {
			return ri.Size < rj.Size
		}
		return ri.Rank < rj.Rank
	}
	w := best
	switch s.cfg.Goal {
	case Size:
		for _, i := range pool {
			if near(i, s.cfg.Tolerance) && smaller(i, w) {
				w = i
			}
		}
	case Speed:
		fastest := b.Latency
		for _, i := range pool {
			if near(i, s.cfg.Tolerance) {
				fastest = min(fastest, s.results[i].Latency)
			}
		}
		w = -1
		for _, i := range pool {
			if near(i, s.cfg.Tolerance) && float64(s.results[i].Latency) <= fastEnough*float64(fastest) && (w < 0 || smaller(i, w)) {
				w = i
			}
		}
	case Balanced:
		band := b.Std / max(math.Abs(b.Mean), 1e-12)
		for _, i := range pool {
			if near(i, band) {
				w = i // the first in rank order
				break
			}
		}
	}
	rep.Winner, rep.Best = w, best
	s.results[w].Status = "chosen"
	rep.Reason = s.reason(w, best)
}

// pareto marks the candidates that no other candidate beats in score, size
// and latency at once.
func (s *search) pareto(idx []int) {
	for _, i := range idx {
		a := s.results[i]
		dominated := false
		for _, j := range idx {
			if i == j {
				continue
			}
			o := s.results[j]
			notWorse := !s.better(a.Mean, o.Mean) && o.Size <= a.Size && o.Latency <= a.Latency
			strictly := s.better(o.Mean, a.Mean) || o.Size < a.Size || o.Latency < a.Latency
			if notWorse && strictly {
				dominated = true
				break
			}
		}
		s.results[i].Pareto = !dominated
	}
}

// reason explains the choice in one sentence.
func (s *search) reason(w, best int) string {
	wr, br := s.results[w], s.results[best]
	score := func(r Result) string { return fmt.Sprintf("%s %s", s.metric.Name, formatScore(r.Mean)) }
	if w == best {
		tol := formatPercent(s.cfg.Tolerance)
		why := map[Goal]string{
			Accuracy: "the best score",
			Size:     "the best score, and no model within " + tol + " of it is smaller",
			Speed:    "the best score, and no model within " + tol + " of it is clearly faster",
			Balanced: "the best score, and no simpler model is within one standard deviation of it",
		}[s.cfg.Goal]
		return fmt.Sprintf("Chose %s (%s, %s): %s.", wr.Name, wr.Description, score(wr), why)
	}
	lead := fmt.Sprintf("%s (%s) is %s better than %s (%s)", br.Name, score(br), formatPercent(s.gap(wr.Mean, br.Mean)), wr.Name, formatScore(wr.Mean))
	var but string
	switch s.cfg.Goal {
	case Size:
		but = "but " + ratio(float64(br.Size), float64(wr.Size)) + " larger"
	case Speed:
		but = "but " + ratio(float64(br.Latency), float64(wr.Latency)) + " slower"
	default:
		but = "within one standard deviation, but more complex"
		if br.Size > wr.Size {
			but += " and " + ratio(float64(br.Size), float64(wr.Size)) + " larger"
		}
	}
	return fmt.Sprintf("%s, %s; chose %s, %s (goal %v).", lead, but, wr.Name, wr.Description, s.cfg.Goal)
}

func ratio(a, b float64) string {
	x := a / max(b, 1e-12)
	if x < 10 {
		return fmt.Sprintf("%.1f×", x)
	}
	return fmt.Sprintf("%.0f×", x)
}
