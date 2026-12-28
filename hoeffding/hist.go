package hoeffding

import (
	"encoding/json"
	"math"
	"slices"
	"sort"
)

// Hist counts the samples a leaf has seen in the bins of one feature: the
// classes for classification, the weight, sum and sum of squares of the
// target for regression. Bin b holds the values x with Edges[b-1] < x <=
// Edges[b]; the first and the last bin are open. The edges are the split
// candidates of the feature at this leaf.
type Hist struct {
	Feature int       `json:"feature"`
	Edges   []float64 `json:"edges"`
	// Discrete is set when the edges lie between the few distinct values a
	// feature had, so every value has its own bin.
	Discrete bool `json:"discrete,omitempty"`
	// Min and Max are the smallest and largest value seen, +Inf and -Inf
	// before the first; a file leaves them out then.
	Min float64 `json:"min"`
	Max float64 `json:"max"`
	// Counts holds stride numbers per bin: the weight of every class, or
	// weight, sum and sum of squares of the target.
	Counts []float64 `json:"counts"`
	// Totals holds the weight per class over all bins (classification).
	Totals []float64 `json:"totals,omitempty"`
}

func newHist(feature int, edges []float64, discrete bool, stride, classes int) *Hist {
	h := &Hist{Feature: feature, Edges: edges, Discrete: discrete, Min: math.Inf(1), Max: math.Inf(-1),
		Counts: make([]float64, (len(edges)+1)*stride)}
	if classes > 0 {
		h.Totals = make([]float64, classes)
	}
	return h
}

type histJSON Hist

// MarshalJSON leaves out Min and Max of a histogram that has seen no value:
// JSON has no infinities.
func (h *Hist) MarshalJSON() ([]byte, error) {
	v := struct {
		*histJSON
		Min *float64 `json:"min,omitempty"`
		Max *float64 `json:"max,omitempty"`
	}{histJSON: (*histJSON)(h)}
	if h.Min <= h.Max {
		v.Min, v.Max = &h.Min, &h.Max
	}
	return json.Marshal(v)
}

// UnmarshalJSON reads a histogram; without Min and Max it has seen no value.
func (h *Hist) UnmarshalJSON(b []byte) error {
	v := struct {
		*histJSON
		Min *float64 `json:"min"`
		Max *float64 `json:"max"`
	}{histJSON: (*histJSON)(h)}
	if err := json.Unmarshal(b, &v); err != nil {
		return err
	}
	h.Min, h.Max = math.Inf(1), math.Inf(-1)
	if v.Min != nil && v.Max != nil {
		h.Min, h.Max = *v.Min, *v.Max
	}
	return nil
}

func (h *Hist) bins() int { return len(h.Edges) + 1 }

func (h *Hist) bin(x float64) int { return sort.SearchFloat64s(h.Edges, x) }

func (h *Hist) add(x float64, class int, y, w float64) {
	h.Min, h.Max = math.Min(h.Min, x), math.Max(h.Max, x)
	b := h.bin(x)
	if h.Totals != nil {
		h.Counts[b*len(h.Totals)+class] += w
		h.Totals[class] += w
		return
	}
	h.Counts[b*3] += w
	h.Counts[b*3+1] += w * y
	h.Counts[b*3+2] += w * y * y
}

// quantileEdges returns at most bins-1 edges that split values into bins
// of about equal size. With fewer distinct values than bins every value
// gets its own bin, with the edges halfway between them.
func quantileEdges(values []float64, bins int) (edges []float64, discrete bool) {
	v := slices.Clone(values)
	slices.Sort(v)
	v = slices.Compact(v)
	if len(v) <= 1 {
		return nil, true
	}
	if len(v) <= bins {
		for i := 1; i < len(v); i++ {
			edges = append(edges, v[i-1]+(v[i]-v[i-1])/2)
		}
		return edges, true
	}
	sorted := slices.Clone(values)
	slices.Sort(sorted)
	for i := 1; i < bins; i++ {
		e := sorted[i*len(sorted)/bins]
		if e < sorted[len(sorted)-1] && (len(edges) == 0 || e > edges[len(edges)-1]) {
			edges = append(edges, e)
		}
	}
	return edges, false
}

// childEdges returns the edges of feature h.Feature for a child leaf: of
// the side x <= h.Edges[cut] (left) or the other side, or of all values if
// cut < 0. Discrete edges are kept; continuous ones are spread anew so that
// the bins of the child hold about equal weight, assuming the values are
// uniform within a bin of the parent.
func (h *Hist) childEdges(cut int, left bool, bins, stride int) (edges []float64, discrete bool) {
	from, to := 0, h.bins()-1 // bins of the side
	if cut >= 0 {
		if left {
			to = cut
		} else {
			from = cut + 1
		}
	}
	if h.Discrete {
		if from >= to {
			return nil, true
		}
		return slices.Clone(h.Edges[from:to]), true
	}
	type segment struct{ lo, hi, w float64 }
	var segs []segment
	total := 0.0
	for b := from; b <= to; b++ {
		lo, hi := h.Min, h.Max
		if b > 0 {
			lo = math.Max(lo, h.Edges[b-1])
		}
		if b < len(h.Edges) {
			hi = math.Min(hi, h.Edges[b])
		}
		w := 0.0
		for c := range stride {
			if h.Totals != nil || c == 0 {
				w += h.Counts[b*stride+c]
			}
		}
		if hi < lo || w <= 0 {
			continue
		}
		segs = append(segs, segment{lo, hi, w})
		total += w
	}
	if total <= 0 {
		return nil, false
	}
	k := 0
	acc := 0.0
	for i := 1; i < bins; i++ {
		target := total * float64(i) / float64(bins)
		for k < len(segs)-1 && acc+segs[k].w < target {
			acc += segs[k].w
			k++
		}
		s := segs[k]
		e := s.lo + (s.hi-s.lo)*math.Min(1, math.Max(0, (target-acc)/s.w))
		if len(edges) == 0 || e > edges[len(edges)-1] {
			edges = append(edges, e)
		}
	}
	// the last edge must leave values on both sides
	for len(edges) > 0 && edges[len(edges)-1] >= segs[len(segs)-1].hi {
		edges = edges[:len(edges)-1]
	}
	return edges, false
}

// entropy returns the entropy of class weights in bits and their total.
func entropy(w []float64) (h, n float64) {
	for _, x := range w {
		n += x
	}
	if n <= 0 {
		return 0, 0
	}
	for _, x := range w {
		if x > 0 {
			p := x / n
			h -= p * math.Log2(p)
		}
	}
	return h, n
}

// split is the best split of one feature at a leaf.
type split struct {
	feature int
	cut     int // index into the edges of the histogram
	merit   float64
}

// bestSplit returns the best split of a histogram: the largest information
// gain (classification) or the largest share of the variance removed
// (regression), with at least minBranch of the weight on each side.
func (h *Hist) bestSplit(minBranch float64) (split, bool) {
	best, found := split{feature: h.Feature, merit: math.Inf(-1)}, false
	if h.Totals != nil {
		k := len(h.Totals)
		parent, n := entropy(h.Totals)
		if n <= 0 {
			return best, false
		}
		left := make([]float64, k)
		right := make([]float64, k)
		for cut := range len(h.Edges) {
			for c := range k {
				left[c] += h.Counts[cut*k+c]
			}
			for c := range k {
				right[c] = h.Totals[c] - left[c]
			}
			hl, nl := entropy(left)
			hr, nr := entropy(right)
			if nl < minBranch*n || nr < minBranch*n {
				continue
			}
			if m := parent - (nl*hl+nr*hr)/n; m > best.merit {
				best.cut, best.merit, found = cut, m, true
			}
		}
		return best, found
	}
	var n, s, ss float64
	for b := range h.bins() {
		n += h.Counts[b*3]
		s += h.Counts[b*3+1]
		ss += h.Counts[b*3+2]
	}
	if n <= 0 {
		return best, false
	}
	variance := func(n, s, ss float64) float64 { return math.Max(0, ss/n-(s/n)*(s/n)) }
	parent := variance(n, s, ss)
	if parent <= 1e-12*math.Max(1, ss/n) {
		return best, false
	}
	var nl, sl, ssl float64
	for cut := range len(h.Edges) {
		nl += h.Counts[cut*3]
		sl += h.Counts[cut*3+1]
		ssl += h.Counts[cut*3+2]
		nr := n - nl
		if nl < minBranch*n || nr < minBranch*n {
			continue
		}
		within := (nl*variance(nl, sl, ssl) + nr*variance(nr, s-sl, ss-ssl)) / n
		if m := (parent - within) / parent; m > best.merit {
			best.cut, best.merit, found = cut, m, true
		}
	}
	return best, found
}

// side returns the counts of one side of a cut: class weights, or weight,
// sum and sum of squares.
func (h *Hist) side(cut int, left bool) []float64 {
	stride := 3
	if h.Totals != nil {
		stride = len(h.Totals)
	}
	out := make([]float64, stride)
	for b := range h.bins() {
		if (b <= cut) == left {
			for c := range stride {
				out[c] += h.Counts[b*stride+c]
			}
		}
	}
	return out
}
