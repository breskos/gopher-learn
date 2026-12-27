// Command forecast trains a model on the daily sales of a shop with
// features from the past (model.Series), keeps a model.History of the
// latest days as a service would, and predicts in two ways: one day ahead
// once the sales of the day before are known, and two weeks ahead at once
// with History.Forecast, where every forecast stands in for the sales of
// its day. The sales are generated in memory: a level that wanders and
// grows, a weekly pattern, promotions, the price and the temperature.
//
//	go run .
package main

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"log"
	"maps"
	"math"
	"os"
	"strconv"

	"github.com/breskos/gopher-learn/internal/synth"
	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-learn/persist"
)

func main() {
	if _, _, err := run(os.Stdout); err != nil {
		log.Fatal(err)
	}
}

// run prints the forecasts and returns the errors one day and two weeks
// ahead.
func run(out io.Writer) (oneDay, twoWeeks float64, err error) {
	var werr error
	printf := func(format string, args ...any) {
		if werr == nil {
			_, werr = fmt.Fprintf(out, format, args...)
		}
	}
	days := synth.DemandRecords(3*365+28, 1)
	train, rest := days[:3*365], days[3*365:] // three years, then four weeks

	// The features of a day: the sales 1 and 7 days before, the mean of the
	// last 7 days and the change from the day before. They only use earlier
	// days, so the target itself is their source.
	series := &model.Series{
		Time:        "date",
		Lags:        map[string][]int{"units": {1, 7}},
		Windows:     map[string][]model.Window{"units": {{Size: 7}}},
		Differences: map[string][]int{"units": {1}},
	}
	// The level grows over the years, beyond anything in training: a
	// linear model extrapolates it, trees would not (docs/time-series.md).
	// The date stays an input: the model reads its weekday, month and the
	// days since the start from it.
	m, _, err := model.Train(context.Background(), train, model.Config{
		Target: "units", Task: nn.Regression, Learner: model.Linear,
		Series: series, Impute: true,
	})
	if err != nil {
		return 0, 0, err
	}
	printf("features: %v\n", m.Series.Names())

	// The series is part of the model and saved with it.
	var buf bytes.Buffer
	if err := persist.WriteModel(&buf, m); err != nil {
		return 0, 0, err
	}
	if m, err = persist.ReadModel(&buf); err != nil {
		return 0, 0, err
	}

	// A service starts its history from known days; it keeps only as many
	// as the longest lag or window needs.
	h, err := m.NewHistory()
	if err != nil {
		return 0, 0, err
	}
	if err := h.Add(train...); err != nil {
		return 0, 0, err
	}

	// Two weeks ahead at once: the records hold what is known in advance
	// (date, price, promotion and temperature), not the sales.
	future := make([]model.Record, 14)
	for i, r := range rest[:14] {
		future[i] = maps.Clone(r)
		delete(future[i], "units")
	}
	forecast, err := h.Forecast(future)
	if err != nil {
		return 0, 0, err
	}

	// One day ahead: predict a day, then add it once its sales are known.
	printf("\n%-10s %5s %6s %8s %8s\n", "date", "promo", "units", "1 day", "14 days")
	var e1, e14 []float64
	for i, r := range rest[:14] {
		p, err := h.Predict(r)
		if err != nil {
			return 0, 0, err
		}
		if err := h.Add(r); err != nil {
			return 0, 0, err
		}
		units, _ := strconv.ParseFloat(r["units"], 64)
		e1 = append(e1, p.Value-units)
		e14 = append(e14, forecast[i].Value-units)
		printf("%-10s %5s %6.0f %8.1f %8.1f\n", r["date"], r["promo"], units, p.Value, forecast[i].Value)
	}
	oneDay, twoWeeks = rmse(e1), rmse(e14)
	printf("\nRMSE one day ahead %.2f, two weeks ahead %.2f\n", oneDay, twoWeeks)
	return oneDay, twoWeeks, werr
}

func rmse(errs []float64) float64 {
	var s float64
	for _, e := range errs {
		s += e * e
	}
	return math.Sqrt(s / float64(len(errs)))
}
