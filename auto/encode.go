package auto

import (
	"context"
	"fmt"
	"math"
	"slices"

	"github.com/breskos/gopher-learn/encoders"
	"github.com/breskos/gopher-learn/model"
)

const (
	// probeRows is the largest number of records the encodings are compared on.
	probeRows = 3000
	// Limits of the column profile under which an encoding is tried.
	maxDictionary      = 200  // distinct values for string-dictionary
	maxSplitDictionary = 2000 // distinct words for string-split-dictionary
	maxCodes           = 30   // distinct whole numbers tried as categories
)

// Numeric and Categories name the two encodings of a numeric column: as a
// number, or as category codes (one feature per value, like 1 = red,
// 2 = green). Text columns use the names of the encoders package.
const (
	Numeric    = "numeric"
	Categories = "categories"
	// Ordinal encodes levels such as low/medium/high as their position.
	Ordinal = "ordinal"
)

// option is one way to encode a column.
type option struct {
	name string
	kind model.Kind
	enc  encoders.Type
}

// options returns the encodings worth trying for a column, the cheaper ones
// first; with fewer than two there is nothing to choose.
func options(c ColumnProfile) []option {
	// a format that a plain number, a list or text could also be read as
	// is compared with that reading
	format := option{c.Kind.String(), c.Kind, 0}
	var plain []option
	if c.alt[model.Numeric] {
		plain = append(plain, option{Numeric, model.Numeric, 0})
	}
	if c.alt[model.Vector] {
		plain = append(plain, option{model.Vector.String(), model.Vector, 0})
	}
	switch c.Kind {
	case model.Email, model.URL, model.IP, model.Phone, model.PostalCode:
		out := append([]option{format}, plain...)
		if c.Distinct <= maxDictionary {
			return append(out, option{Categories, model.Categorical, encoders.StringDictionary})
		}
		return append(out, option{encoders.StringHashing.String(), model.Categorical, encoders.StringHashing})
	case model.Coordinates:
		return append([]option{format}, plain...)
	case model.Date:
		if len(plain) > 0 { // Unix time
			return append([]option{format}, plain...)
		}
		return nil
	case model.Duration, model.Boolean, model.Vector:
		return nil // a format was recognized: its features are the encoding
	case model.Ordinal:
		return []option{{Ordinal, model.Ordinal, 0}, {Categories, model.Categorical, encoders.StringDictionary}}
	case model.Numeric:
		if c.Integers && c.Distinct >= 3 && c.Distinct <= maxCodes {
			return []option{{Numeric, model.Numeric, 0}, {Categories, model.Categorical, encoders.StringDictionary}}
		}
		return nil
	}
	text := func(t encoders.Type) option { return option{t.String(), model.Categorical, t} }
	var out []option
	if c.tags {
		out = append(out, text(encoders.StringTags))
	}
	if c.Distinct <= maxDictionary {
		out = append(out, text(encoders.StringDictionary))
	}
	if c.MaxTokens > 1 && c.Tokens <= maxSplitDictionary {
		out = append(out, text(encoders.StringSplitDictionary))
	}
	if c.MaxTokens > 1 {
		out = append(out, text(encoders.StringTFIDF))
	}
	if c.MaxTokens > 1 || c.Distinct > maxDictionary {
		out = append(out, text(encoders.StringHashing))
	}
	return append(out, text(encoders.StringNGrams))
}

// probes are the candidates that score an encoding: a linear model and small
// trees, fast and with different strengths. An encoding scores as well as
// the better of the two can use it.
var probes = []string{"linear", "trees-s"}

// encode chooses the encoding of every column with more than one option: it
// cross-validates the probes with each option on up to probeRows records,
// one column after another (text columns first) with the choices so far,
// and keeps the option
// with the best score, or the one with the fewest features among those
// within one standard deviation of it.
func (s *search) encode(ctx context.Context, rep *Report) {
	var probeIdx []int
	for i, c := range s.cands {
		if slices.Contains(probes, c.name) {
			probeIdx = append(probeIdx, i)
		}
	}
	groups := s.subset(min(s.profile.Rows, probeRows))
	rows := 0
	for _, g := range groups {
		rows += len(g)
	}
	fs := folds(groups, s.cfg.Folds)
	// text first: its encoding matters most for the other choices
	order := make([]int, 0, len(s.profile.Columns))
	for pass := range 2 {
		for i, c := range s.profile.Columns {
			if (c.Kind == model.Numeric) == (pass == 1) {
				order = append(order, i)
			}
		}
	}
	for _, col := range order {
		c := s.profile.Columns[col]
		if _, fixed := s.cfg.Encodings[c.Name]; fixed {
			continue
		}
		if _, fixed := s.cfg.Kinds[c.Name]; fixed && c.Kind != model.Categorical {
			continue
		}
		if _, fixed := s.cfg.Levels[c.Name]; fixed {
			continue
		}
		opts := options(c)
		if len(opts) < 2 {
			continue
		}
		ce := ColumnEncoding{Column: c.Name, Rows: rows, Chosen: -1}
		if ctx.Err() != nil {
			ce.Status = "stopped by the budget"
			rep.Encodings = append(rep.Encodings, ce)
			continue
		}
		type job struct{ opt, probe, fold int }
		var jobs []job
		for o := range opts {
			for p := range probeIdx {
				for f := range fs {
					jobs = append(jobs, job{o, p, f})
				}
			}
		}
		out := make([][][]outcome, len(opts))
		for o := range out {
			out[o] = make([][]outcome, len(probeIdx))
			for p := range out[o] {
				out[o][p] = make([]outcome, len(fs))
			}
		}
		s.parallel(ctx, len(jobs), func(i, workers int) {
			j := jobs[i]
			cand := probeIdx[j.probe]
			mc := s.config(s.cands[cand], s.seed(-2-col, j.opt*len(probeIdx)+j.probe, j.fold), workers)
			apply(mc.Kinds, mc.Encodings, c.Name, opts[j.opt])
			out[j.opt][j.probe][j.fold] = s.trainConfig(ctx, mc, j.fold, fs, true)
		})
		for o, opt := range opts {
			t := EncodingTrial{Encoding: opt.name, Mean: math.NaN()}
			for p, po := range out[o] {
				if err := firstError(po); err != nil {
					t.Status = "failed: " + err.Error()
					break
				}
				if !complete(po) {
					t.Status = "stopped by the budget"
					break
				}
				scores := make([]float64, len(po))
				for f, x := range po {
					scores[f] = x.score
				}
				mean, std := meanStd(scores)
				if math.IsNaN(t.Mean) || s.better(mean, t.Mean) {
					t.Mean, t.Std, t.Probe = mean, std, s.cands[probeIdx[p]].name
				}
				if p == 0 {
					t.Dimensions = dimensions(po[0].model, c.Name)
				}
			}
			if t.Status != "" {
				t.Mean, t.Std, t.Probe = math.NaN(), 0, ""
			}
			ce.Trials = append(ce.Trials, t)
			if s.cfg.OnEncoding != nil {
				s.cfg.OnEncoding(c.Name, t)
			}
		}
		ce.Chosen = s.chooseEncoding(ce.Trials)
		if ce.Chosen < 0 {
			ce.Status = "no encoding finished; the default is used"
		} else {
			ce.Trials[ce.Chosen].Status = "chosen"
			apply(s.kinds, s.encodings, c.Name, opts[ce.Chosen])
		}
		rep.Encodings = append(rep.Encodings, ce)
	}
}

// chooseEncoding returns the trial with the fewest features among those
// within one standard deviation of the best score, or -1 if none has a score.
func (s *search) chooseEncoding(trials []EncodingTrial) int {
	best := -1
	for i, t := range trials {
		if t.Status == "" && (best < 0 || s.better(t.Mean, trials[best].Mean)) {
			best = i
		}
	}
	if best < 0 {
		return -1
	}
	band := trials[best].Std / max(math.Abs(trials[best].Mean), 1e-12)
	chosen := best
	for i, t := range trials {
		if t.Status == "" && s.gap(t.Mean, trials[best].Mean) <= band && t.Dimensions < trials[chosen].Dimensions {
			chosen = i
		}
	}
	return chosen
}

// apply sets the kind and encoding of a column.
func apply(kinds map[string]model.Kind, encs map[string]encoders.Type, column string, o option) {
	kinds[column] = o.kind
	if o.kind == model.Categorical {
		encs[column] = o.enc
	} else {
		delete(encs, column)
	}
}

// dimensions returns the number of features a column is encoded to.
func dimensions(m *model.Model, column string) int {
	if m == nil {
		return 0
	}
	return m.Features(column)
}

// String formats an encoding trial for progress output.
func (t EncodingTrial) String() string {
	if t.Status != "" && t.Status != "chosen" {
		return fmt.Sprintf("%s: %s", t.Encoding, t.Status)
	}
	return fmt.Sprintf("%s: %d features, %.4g ± %.2g (%s)", t.Encoding, t.Dimensions, t.Mean, t.Std, t.Probe)
}
