// Command evaluation shows what honest evaluation changes, on data that is
// generated in memory and checked against records the search never saw:
//
//   - Daily sales with a wandering level: random folds learn from the
//     future and promise an error six times lower than the model has on
//     later days; folds in time order come much closer.
//
//   - Card payments with 3 % fraud: without class weights every model says
//     "ok"; with balanced weights, calibrated scores and a threshold for at
//     most 5 % false alarms, the model finds fraud and keeps its false
//     alarm rate on new payments.
//
//     go run .
package main

import (
	"context"
	"fmt"
	"log"
	"strings"

	"github.com/breskos/gopher-learn/auto"
	"github.com/breskos/gopher-learn/internal/synth"
	"github.com/breskos/gopher-learn/model"
)

func main() {
	demand()
	fmt.Println()
	payments()
}

// demand fits on the first three years of daily sales, once with folds in
// time order (the default for data with one date column) and once with
// random folds, and scores both on the fourth year.
func demand() {
	days := synth.DemandRecords(1460, 1)
	past, later := days[:1095], days[1095:]
	fmt.Println("Daily sales: fitted on three years, scored on the fourth")
	for _, c := range []struct {
		name string
		time string
	}{
		{"folds in time order", ""},
		{"random folds", "-"},
	} {
		m, report, err := auto.Fit(context.Background(), past, auto.Config{Target: "units", TimeColumn: c.time})
		if err != nil {
			log.Fatal(err)
		}
		w, _ := report.Chosen()
		e, err := m.Evaluate(later, 0)
		if err != nil {
			log.Fatal(err)
		}
		fmt.Printf("  %-20s %-9s promised RMSE %5.1f, on the fourth year %5.1f\n", c.name, w.Name, w.Mean, e.RMSE())
	}
}

// payments fits on 20,000 payments with a threshold for at most 5 % false
// alarms and scores the model on 20,000 new payments.
func payments() {
	fmt.Println("Card payments with 3 % fraud: fitted on 20,000, scored on 20,000 new ones")
	m, report, err := auto.Fit(context.Background(), synth.PaymentsRecords(20000, 1), auto.Config{
		Target:    "label",
		Threshold: &model.ThresholdGoal{Objective: model.MaxFalsePositiveRate, Value: 0.05},
	})
	if err != nil {
		log.Fatal(err)
	}
	// the best single model without and with balanced class weights (+w);
	// voting and stacking combine models of both kinds
	var plain, weighted auto.Result
	for _, r := range report.Results {
		if r.Name == "voting" || r.Name == "stacking" {
			continue
		}
		best := &plain
		if strings.HasSuffix(r.Name, "+w") {
			best = &weighted
		}
		if r.Mean > best.Mean {
			*best = r
		}
	}
	fmt.Printf("  best without weights %-10s balanced accuracy %.3f\n", plain.Name, plain.Mean)
	fmt.Printf("  best with weights    %-10s balanced accuracy %.3f\n", weighted.Name, weighted.Mean)
	w, _ := report.Chosen()
	fmt.Printf("  chosen               %-10s balanced accuracy %.3f\n", w.Name, w.Mean)
	if c := report.Calibration; c != nil {
		fmt.Printf("  calibration: out-of-fold log loss %.3f, Platt %.3f, isotonic %.3f: %s\n", c.Before, c.Platt, c.Isotonic, c.Method)
	}
	if t := report.Threshold; t != nil && t.Status == "" {
		fmt.Printf("  threshold: fraud from a score of %.4f, out of fold: false alarms %.1f %%, fraud found %.1f %%\n", t.Value, 100*t.FalsePositiveRate, 100*t.Recall)
	}
	e, err := m.Evaluate(synth.PaymentsRecords(20000, 2), 0)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("  new payments: false alarms %.1f %%, fraud found %.1f %%, precision %.2f, log loss %.3f\n",
		100*e.Fallout("fraud"), 100*e.Recall("fraud"), e.Precision("fraud"), e.LogLoss())
}
