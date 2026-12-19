package auto_test

import (
	"context"
	"fmt"
	"math/rand/v2"
	"strconv"

	"github.com/breskos/gopher-learn/auto"
	"github.com/breskos/gopher-learn/model"
)

// Let linear models and trees compete on house prices that grow linearly
// with area and rooms; the goal Size keeps the smallest model that is about
// as good as the best.
func ExampleFit() {
	rng := rand.New(rand.NewPCG(1, 2))
	var records []model.Record
	for range 600 {
		area, rooms := 20+180*rng.Float64(), 1+rng.IntN(6)
		price := 50000 + 2500*area + 10000*float64(rooms) + 5000*rng.NormFloat64()
		records = append(records, model.Record{
			"area": strconv.FormatFloat(area, 'f', 1, 64), "rooms": strconv.Itoa(rooms), "price": strconv.FormatFloat(price, 'f', 0, 64),
		})
	}
	m, report, err := auto.Fit(context.Background(), records, auto.Config{
		Target:   "price",
		Goal:     auto.Size,
		Learners: []model.Learner{model.Linear, model.Trees},
	})
	if err != nil {
		fmt.Println(err)
		return
	}
	w, _ := report.Chosen()
	fmt.Println(report.Profile.Task, report.Metric, w.Name, m.Learner())
	p, _ := m.Predict(model.Record{"area": "100", "rooms": "3"})
	fmt.Printf("price of 100 m² with 3 rooms: about %.0fk\n", p.Value/1000)
	// Output:
	// regression rmse linear linear
	// price of 100 m² with 3 rooms: about 330k
}
