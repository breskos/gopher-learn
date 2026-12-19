package synth

import (
	"bytes"
	"fmt"
	"math/rand/v2"
	"strconv"
	"strings"
	"time"

	"github.com/breskos/gopher-learn/model"
)

// Records generates n rows of a CSV data set as raw records.
func (d Dataset) Records(n int, seed uint64) ([]model.Record, error) {
	if d.Format != CSV {
		return nil, fmt.Errorf("synth: %s is not a CSV data set", d.Path)
	}
	var buf bytes.Buffer
	if err := d.Write(&buf, n, seed); err != nil {
		return nil, err
	}
	var opts []model.ReadOption
	if d.Comma != 0 {
		opts = append(opts, model.WithComma(d.Comma))
	}
	return model.ReadRecords(&buf, opts...)
}

// LinearRecords returns records whose target "y" is a linear function of
// the columns a, b and c plus a little noise: a linear model fits them best.
// They are generated in memory and not part of the data catalog.
func LinearRecords(n int, seed uint64) []model.Record {
	rng := rand.New(rand.NewPCG(seed, seed^0x11))
	out := make([]model.Record, n)
	for i := range out {
		a, b, c := rng.NormFloat64(), rng.Float64()*10, rng.NormFloat64()
		y := 3*a - 2*b + 0.5*c + 4 + 0.3*rng.NormFloat64()
		out[i] = model.Record{"a": num(a), "b": num(b), "c": num(c), "y": num(y)}
	}
	return out
}

// RulesRecords returns loan decisions ("approve" or "reject") that follow
// axis-aligned rules on age, income, city and job, with 3 % of the labels
// flipped, as in many business data sets: trees fit them best. They are
// generated in memory and not part of the data catalog.
func RulesRecords(n int, seed uint64) []model.Record {
	rng := rand.New(rand.NewPCG(seed, seed^0x22))
	cities := []string{"berlin", "paris", "rome", "zurich", "oslo"}
	jobs := []string{"employed", "self-employed", "none"}
	out := make([]model.Record, n)
	for i := range out {
		age, income := 18+rng.IntN(63), 10000+rng.Float64()*140000
		city, job := cities[rng.IntN(len(cities))], jobs[rng.IntN(len(jobs))]
		ok := income > 50000 && age < 65 || job == "self-employed" && income > 90000 || city == "zurich" && income > 30000 && job != "none"
		if rng.Float64() < 0.03 {
			ok = !ok
		}
		label := "reject"
		if ok {
			label = "approve"
		}
		out[i] = model.Record{"age": strconv.Itoa(age), "income": strconv.Itoa(int(income)), "city": city, "job": job, "decision": label}
	}
	return out
}

// ReviewsRecords returns customer reviews: a text of 8 to 25 words, mostly
// filler and one to three that are positive or negative, plus the price and
// the delivery time in days. The label ("satisfied" or "unsatisfied")
// depends on the words and on both numbers. The words are random strings,
// so only an encoding of whole words separates the classes, not character
// n-grams. They are generated in memory and not part of the data catalog.
func ReviewsRecords(n int, seed uint64) []model.Record {
	rng := rand.New(rand.NewPCG(seed, seed^0x33))
	vocab := rand.New(rand.NewPCG(0x77, 0x77)) // the same words for every seed
	words := func(k int) []string {
		out := make([]string, k)
		for i := range out {
			b := make([]byte, 4+vocab.IntN(5))
			for j := range b {
				b[j] = byte('a' + vocab.IntN(26))
			}
			out[i] = string(b)
		}
		return out
	}
	pos, neg, filler := words(30), words(30), words(600)
	out := make([]model.Record, n)
	for i := range out {
		var toks []string
		for range 8 + rng.IntN(18) {
			toks = append(toks, filler[rng.IntN(len(filler))])
		}
		s := 0
		for range 1 + rng.IntN(3) {
			if rng.IntN(2) == 0 {
				toks, s = append(toks, pos[rng.IntN(len(pos))]), s+1
			} else {
				toks, s = append(toks, neg[rng.IntN(len(neg))]), s-1
			}
		}
		rng.Shuffle(len(toks), func(a, b int) { toks[a], toks[b] = toks[b], toks[a] })
		price, days := 5+rng.Float64()*95, rng.IntN(10)
		label := "unsatisfied"
		if float64(s)-0.02*(price-50)-0.3*float64(days-5)+0.5*rng.NormFloat64() > 0 {
			label = "satisfied"
		}
		out[i] = model.Record{"text": strings.Join(toks, " "), "price": strconv.FormatFloat(price, 'f', 2, 64),
			"days": strconv.Itoa(days), "label": label}
	}
	return out
}

// OrdersRecords returns orders of an online shop whose columns hide numbers,
// dates and flags in text: an order number (an ID), a running number, a
// constant shop column, the order time (14.03.2026 08:30), the packing time
// (35 min), the price (€ 12,50), the discount (12 %), express (ja/nein) and
// the weight (2,5 kg, sometimes n/a). An order is late ("late" or
// "on time") on weekends, at night, or when it is heavy and not express,
// with 3 % of the labels flipped. They are generated in memory and not part
// of the data catalog.
func OrdersRecords(n int, seed uint64) []model.Record {
	rng := rand.New(rand.NewPCG(seed, seed^0x44))
	start := time.Date(2026, 1, 5, 0, 0, 0, 0, time.UTC)
	comma := func(f float64, digits int) string {
		return strings.Replace(strconv.FormatFloat(f, 'f', digits, 64), ".", ",", 1)
	}
	out := make([]model.Record, n)
	for i := range out {
		at := start.Add(time.Duration(rng.IntN(120*24*60)) * time.Minute)
		weight := 0.5 + rng.Float64()*20
		express := rng.IntN(2) == 0
		late := at.Weekday() == time.Saturday || at.Weekday() == time.Sunday || at.Hour() < 6 || weight > 14 && !express
		if rng.Float64() < 0.03 {
			late = !late
		}
		r := model.Record{
			"order":    fmt.Sprintf("ORD-%06d", 100000+rng.IntN(900000)),
			"nr":       strconv.Itoa(i + 1),
			"shop":     "web",
			"ordered":  at.Format("02.01.2006 15:04"),
			"packing":  strconv.Itoa(5+rng.IntN(55)) + " min",
			"price":    "€ " + comma(5+rng.Float64()*200, 2),
			"discount": strconv.Itoa(rng.IntN(30)) + " %",
			"express":  map[bool]string{true: "ja", false: "nein"}[express],
			"weight":   comma(weight, 1) + " kg",
			"late":     map[bool]string{true: "late", false: "on time"}[late],
		}
		if rng.IntN(20) == 0 {
			r["weight"] = "n/a"
		}
		out[i] = r
	}
	return out
}
