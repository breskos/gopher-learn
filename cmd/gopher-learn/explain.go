package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"slices"
	"strings"
	"text/tabwriter"

	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/persist"
)

func explainCmd(args []string, stdout, stderr io.Writer) error {
	fs := flags("explain", "<model.json> <record.json>", stderr)
	asJSON := fs.Bool("json", false, "print the explanations as JSON instead of a table")
	top := fs.Int("top", 0, "show only the columns with the largest contributions; 0 shows all")
	pos, err := parse(fs, args, 2)
	if err != nil {
		return err
	}
	if *top < 0 {
		return errors.New("-top must not be negative")
	}
	m, err := persist.LoadModel(pos[0])
	if err != nil {
		return err
	}
	var src []byte
	if pos[1] == "-" {
		src, err = io.ReadAll(os.Stdin)
	} else {
		src, err = os.ReadFile(pos[1])
	}
	if err != nil {
		return err
	}
	records, err := jsonRecords(src)
	if err != nil {
		return fmt.Errorf("%s: %w", pos[1], err)
	}
	explanations := make([]*model.Explanation, len(records))
	for i, r := range records {
		if explanations[i], err = m.Explain(r); err != nil {
			return fmt.Errorf("record %d: %w", i+1, err)
		}
	}
	if *asJSON {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		if len(explanations) == 1 {
			return enc.Encode(explanations[0])
		}
		return enc.Encode(explanations)
	}
	for i, e := range explanations {
		if i > 0 {
			if _, err := fmt.Fprintln(stdout); err != nil {
				return err
			}
		}
		if err := writeExplanation(stdout, e, *top); err != nil {
			return err
		}
	}
	return nil
}

// jsonRecords reads one record (a JSON object), an array of them or
// {"records": [...]}.
func jsonRecords(src []byte) ([]model.Record, error) {
	src = bytes.TrimSpace(src)
	var raws []map[string]json.RawMessage
	if len(src) > 0 && src[0] == '[' {
		if err := json.Unmarshal(src, &raws); err != nil {
			return nil, errors.New("want a JSON object, an array of objects or {\"records\": [...]}")
		}
	} else {
		var one map[string]json.RawMessage
		if err := json.Unmarshal(src, &one); err != nil {
			return nil, errors.New("want a JSON object, an array of objects or {\"records\": [...]}")
		}
		raws = []map[string]json.RawMessage{one}
		if batch, ok := one["records"]; ok && len(one) == 1 {
			// a new slice: decoding into the old one would merge into one
			raws = nil
			if err := json.Unmarshal(batch, &raws); err != nil {
				return nil, errors.New("records must be an array of objects")
			}
		}
	}
	if len(raws) == 0 {
		return nil, errors.New("no records")
	}
	out := make([]model.Record, len(raws))
	for i, raw := range raws {
		var err error
		if out[i], err = record(raw); err != nil {
			return nil, fmt.Errorf("record %d: %w", i+1, err)
		}
	}
	return out, nil
}

// writeExplanation prints an explanation as a table, the largest
// contributions first.
func writeExplanation(w io.Writer, e *model.Explanation, top int) error {
	what := "prediction"
	if e.Label != "" {
		what = e.Label
	}
	how := "exact"
	if !e.Exact {
		how = "estimated from 64 orders of the columns"
	}
	if _, err := fmt.Fprintf(w, "%s: %s %.6g = base %.6g + contributions (%s)\n\n", what, e.Scale, e.Value, e.Base, how); err != nil {
		return err
	}
	cs := slices.Clone(e.Contributions)
	slices.SortStableFunc(cs, func(a, b model.Contribution) int {
		switch x, y := math.Abs(a.Value), math.Abs(b.Value); {
		case x > y:
			return -1
		case x < y:
			return 1
		}
		return 0
	})
	rest, n := 0.0, 0
	if top > 0 && top < len(cs) {
		for _, c := range cs[top:] {
			rest += c.Value
		}
		cs, n = cs[:top], len(cs)-top
	}
	total := 0.0
	for _, c := range e.Contributions {
		total += math.Abs(c.Value)
	}
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
	if _, err := fmt.Fprintln(tw, "  column\tcontribution\t"); err != nil {
		return err
	}
	for _, c := range cs {
		if _, err := fmt.Fprintf(tw, "  %s\t%+.4g\t%s\n", c.Column, c.Value, bar(c.Value, total)); err != nil {
			return err
		}
	}
	if n > 0 {
		if _, err := fmt.Fprintf(tw, "  (%d more)\t%+.4g\t\n", n, rest); err != nil {
			return err
		}
	}
	return tw.Flush()
}

// bar draws the share of a contribution in all of them.
func bar(v, total float64) string {
	if total == 0 {
		return ""
	}
	n := int(math.Round(20 * math.Abs(v) / total))
	if v < 0 {
		return strings.Repeat("-", n)
	}
	return strings.Repeat("+", n)
}
