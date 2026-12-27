package model

import (
	"context"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-learn/nn"
)

func BenchmarkPredict(b *testing.B) {
	rng := rand.New(rand.NewPCG(1, 1))
	m, _, err := Train(context.Background(), shop(rng, 300), Config{Target: "buys", Ignore: []string{"id"}, Fit: nn.FitConfig{Epochs: 2}, Rand: rng})
	if err != nil {
		b.Fatal(err)
	}
	r := Record{"x": "0.4", "income": "52000", "color": "red"}
	b.ReportAllocs()
	for b.Loop() {
		_, _ = m.Predict(r)
	}
}

// benchOrders trains a model on orders with a date, a duration, formatted
// numbers, a flag and a city, and returns it with records to predict.
func benchOrders(b *testing.B, learner Learner) (*Model, []Record) {
	b.Helper()
	records := orders(2000, 1)
	cities := []string{"Berlin", "Hamburg", "München", "Köln", "Leipzig", "Dresden"}
	for i, r := range records {
		r["city"] = cities[i%len(cities)]
	}
	m, _, err := Train(context.Background(), records, Config{Target: "late", Learner: learner, Impute: true,
		Fit: nn.FitConfig{Epochs: 3}, Rand: rand.New(rand.NewPCG(1, 1))})
	if err != nil {
		b.Fatal(err)
	}
	return m, records[:64]
}

// BenchmarkPredictOrders predicts raw records with formats, as a server
// does: parsing, encoding and the model.
func BenchmarkPredictOrders(b *testing.B) {
	for _, l := range []Learner{Trees, Network} {
		b.Run(l.String(), func(b *testing.B) {
			m, rs := benchOrders(b, l)
			b.ReportAllocs()
			i := 0
			for b.Loop() {
				if _, err := m.Predict(rs[i%len(rs)]); err != nil {
					b.Fatal(err)
				}
				i++
			}
		})
	}
}

// BenchmarkTrainOrders trains trees on the orders: formats, encoders and
// the trees.
func BenchmarkTrainOrders(b *testing.B) {
	records := orders(2000, 1)
	b.ReportAllocs()
	for b.Loop() {
		if _, _, err := Train(context.Background(), records, Config{Target: "late", Learner: Trees, Impute: true, Rand: rand.New(rand.NewPCG(1, 1))}); err != nil {
			b.Fatal(err)
		}
	}
}
