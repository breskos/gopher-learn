// Command auto lets auto.Fit choose the model for differently structured
// data and shows that a different kind of model wins each time, and why.
// The data is generated in memory.
//
//	go run .          # short summary
//	go run . -report  # with the full report per data set
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"strings"

	"github.com/breskos/gopher-learn/auto"
	"github.com/breskos/gopher-learn/internal/synth"
	"github.com/breskos/gopher-learn/model"
)

func catalog(path string, n int) []model.Record {
	d, err := synth.ByPath(path)
	if err != nil {
		log.Fatal(err)
	}
	records, err := d.Records(n, 1)
	if err != nil {
		log.Fatal(err)
	}
	return records
}

func main() {
	full := flag.Bool("report", false, "print the full report of every data set")
	flag.Parse()
	for _, c := range []struct {
		name    string
		records []model.Record
		cfg     auto.Config
	}{
		{"linear relation", synth.LinearRecords(3000, 1), auto.Config{Target: "y"}},
		{"business rules", synth.RulesRecords(3000, 1), auto.Config{Target: "decision"}},
		{"spirals", catalog("classification/spirals.csv", 3000), auto.Config{Target: "label"}},
		{"clusters, goal size", catalog("classification/blobs.csv", 3000), auto.Config{Target: "label", Goal: auto.Size}},
		{"rare class", catalog("classification/imbalanced.csv", 3000), auto.Config{Target: "label", Ignore: []string{"id"}}},
		{"text and numbers", synth.ReviewsRecords(3000, 1), auto.Config{Target: "label"}},
		{"missing values", catalog("loading/missing-values.csv", 1000), auto.Config{Target: "label"}},
		{"formats in text", synth.OrdersRecords(3000, 1), auto.Config{Target: "late"}},
		{"orders, tags, lists", synth.TicketsRecords(3000, 1), auto.Config{Target: "status", Levels: map[string][]string{"tier": {"bronze", "silver", "gold"}}}},
	} {
		m, report, err := auto.Fit(context.Background(), c.records, c.cfg)
		if err != nil {
			log.Fatal(err)
		}
		w, _ := report.Chosen()
		fmt.Printf("%-20s %-10s %-8s %s %.4g, %d bytes, %v per prediction\n", c.name, w.Name, m.Learner(), report.Metric, w.Mean, w.Size, w.Latency)
		if *full {
			fmt.Printf("\n%s\n", report)
			continue
		}
		for _, e := range report.Encodings {
			if e.Chosen >= 0 {
				t := e.Trials[e.Chosen]
				fmt.Printf("  column %s: %s (best of %d encodings), %d feature(s)\n", e.Column, t.Encoding, len(e.Trials), t.Dimensions)
			}
		}
		for _, col := range report.Profile.Columns {
			if col.Kind != model.Numeric && col.Kind != model.Categorical || col.Format != "" {
				fmt.Printf("  column %s: read as %s\n", col.Name, strings.TrimSuffix(col.Kind.String()+", "+col.Format, ", "))
			}
		}
		for _, col := range report.Profile.Ignored {
			fmt.Printf("  column %s: left out, %s\n", col.Name, col.Reason)
		}
		if n := report.Profile.MissingNumbers; n > 0 {
			fmt.Printf("  %d missing values filled with the median of their column\n", n)
		}
		fmt.Printf("  %s\n", report.Reason)
	}
}
