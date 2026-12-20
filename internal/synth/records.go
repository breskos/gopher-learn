package synth

import (
	"bytes"
	"fmt"
	"math"
	"math/rand/v2"
	"strconv"
	"strings"
	"time"

	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/nn"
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
// The catalog holds them as auto/linear.csv.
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
// flipped, as in many business data sets: trees fit them best. The catalog
// holds them as auto/loans.csv.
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
// n-grams. The catalog holds them as auto/reviews.csv.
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
// with 3 % of the labels flipped. The catalog holds them as auto/orders.csv.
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

// TicketsRecords returns support tickets whose columns hide orders, tag
// lists and vectors in text: the priority (low, medium, high, critical),
// the customer size (S to XL), the experience of the customer (beginner
// to expert), tags (billing; login; outage; …), an embedding of the
// ticket text as 8 numbers in brackets (sometimes NA) and a tier in an
// order only the caller knows (bronze, silver, gold). A ticket is
// "escalated" or "resolved" by a score of priority, tier, tags, experience
// and one direction of the embedding, with 3 % of the labels flipped. The
// catalog holds them as auto/tickets.csv.
func TicketsRecords(n int, seed uint64) []model.Record {
	rng := rand.New(rand.NewPCG(seed, seed^0x71))
	priorities := []string{"low", "medium", "high", "critical"}
	sizes := []string{"S", "M", "L", "XL"}
	experience := []string{"beginner", "intermediate", "advanced", "expert"}
	tiers := []string{"bronze", "silver", "gold"}
	tags := []string{"billing", "login", "outage", "mobile", "api", "data export", "invoice", "password reset"}
	out := make([]model.Record, n)
	for i := range out {
		p, sz, ex, tr := rng.IntN(4), rng.IntN(4), rng.IntN(4), rng.IntN(3)
		var chosen []string
		has := map[string]bool{}
		for range 1 + rng.IntN(3) {
			t := tags[rng.IntN(len(tags))]
			if !has[t] {
				has[t] = true
				chosen = append(chosen, t)
			}
		}
		emb := make([]string, 8)
		dir := 0.0
		for k := range emb {
			x := rng.NormFloat64()
			if k < 2 {
				dir += x
			}
			emb[k] = strconv.FormatFloat(x, 'f', 3, 64)
		}
		score := 0.9*float64(p) + 0.6*float64(tr) - 0.4*float64(ex) + 0.8*dir
		if has["outage"] {
			score += 1.5
		}
		if has["billing"] && has["invoice"] {
			score += 1
		}
		late := score > 1.6
		if rng.Float64() < 0.03 {
			late = !late
		}
		r := model.Record{
			"priority":   priorities[p],
			"size":       sizes[sz],
			"experience": experience[ex],
			"tier":       tiers[tr],
			"tags":       strings.Join(chosen, "; "),
			"embedding":  "[" + strings.Join(emb, ", ") + "]",
			"status":     map[bool]string{true: "escalated", false: "resolved"}[late],
		}
		if rng.IntN(25) == 0 {
			r["embedding"] = "NA"
		}
		out[i] = r
	}
	return out
}

// DemandRecords returns the daily sales of a shop, one row per day from 4
// January 2021: the date, the price, a promotion flag (yes/no), the outdoor
// temperature and the units sold. The units follow a level that wanders
// and grows over the years, a weekly pattern, the promotion, the price and
// the temperature, plus noise. Because of the wandering level, random folds
// learn from the future: they report a far lower error than the model has
// on the days after the ones it trained on, which folds in time order by
// the date show. The catalog holds them as auto/demand.csv.
func DemandRecords(n int, seed uint64) []model.Record {
	rng := rand.New(rand.NewPCG(seed, seed^0x81))
	start := time.Date(2021, 1, 4, 0, 0, 0, 0, time.UTC)
	week := []float64{-8, 0, 1, 2, 3, 9, 6} // Sunday to Saturday
	level := 60.0
	out := make([]model.Record, n)
	for i := range out {
		day := start.AddDate(0, 0, i)
		level += 0.03 + 1.2*rng.NormFloat64()
		price := 8 + rng.Float64()*4
		promo := rng.IntN(7) == 0
		temp := 12 - 10*math.Cos(2*math.Pi*float64(day.YearDay())/365) + 3*rng.NormFloat64()
		units := level + week[day.Weekday()] - 4*(price-10) + 0.3*temp + 2*rng.NormFloat64()
		if promo {
			units += 12
		}
		out[i] = model.Record{
			"date":        day.Format("2006-01-02"),
			"price":       strconv.FormatFloat(price, 'f', 2, 64),
			"promo":       map[bool]string{true: "yes", false: "no"}[promo],
			"temperature": strconv.FormatFloat(temp, 'f', 1, 64),
			"units":       strconv.Itoa(max(0, int(math.Round(units)))),
		}
	}
	return out
}

// PaymentsRecords returns card payments of which about 3 % are fraud: the
// amount, the hour, the country of the card, whether the device is new
// (yes/no), the number of attempts and the age of the account in days.
// Fraud is more likely for high amounts, at night, on a new device, after
// several attempts, in two of the countries and on new accounts, but it is
// drawn at random from that risk, so even the riskiest payments are mostly
// fine: plain accuracy is 97 % by always saying "ok", the scores of a model
// trained with balanced class weights are far from probabilities, and the
// decision threshold is a trade-off between false alarms and missed fraud.
// The catalog holds them as auto/payments.csv.
func PaymentsRecords(n int, seed uint64) []model.Record {
	rng := rand.New(rand.NewPCG(seed, seed^0x91))
	countries := []string{"de", "fr", "nl", "it", "us", "br", "ng"}
	out := make([]model.Record, n)
	for i := range out {
		amount := math.Round(rng.ExpFloat64()*6000) / 100
		hour, country := rng.IntN(24), countries[rng.IntN(len(countries))]
		newDevice, attempts, days := rng.IntN(5) == 0, 1, rng.IntN(3000)
		if rng.IntN(10) == 0 {
			attempts += 1 + rng.IntN(3)
		}
		z := -5.9 + 0.012*min(amount, 400)
		if hour < 5 {
			z += 1.2
		}
		if newDevice {
			z += 1.4
		}
		z += 0.5 * float64(attempts-1)
		if country == "br" || country == "ng" {
			z += 1.1
		}
		if days < 30 {
			z += 1.3
		}
		label := "ok"
		if rng.Float64() < 1/(1+math.Exp(-z)) {
			label = "fraud"
		}
		out[i] = model.Record{
			"amount":       strconv.FormatFloat(amount, 'f', 2, 64),
			"hour":         strconv.Itoa(hour),
			"country":      country,
			"new_device":   map[bool]string{true: "yes", false: "no"}[newDevice],
			"attempts":     strconv.Itoa(attempts),
			"account_days": strconv.Itoa(days),
			"label":        label,
		}
	}
	return out
}

// autoSets returns the record generators above as catalog data sets, so
// gopher-learn auto can be tried on files. The columns are written as
// text, exactly as the generators produce them.
func autoSets() []Dataset {
	set := func(path, desc string, task nn.Task, rows int, header []string, target string, gen func(int, uint64) []model.Record) Dataset {
		return Dataset{
			Path: path, Description: desc, Task: task, Rows: rows, Header: header, Target: target,
			generate: func(rng *rand.Rand, n int, emit func([]string) error) error {
				row := make([]string, len(header))
				for _, r := range gen(n, rng.Uint64()) {
					for i, h := range header {
						row[i] = r[h]
					}
					if err := emit(row); err != nil {
						return err
					}
				}
				return nil
			},
		}
	}
	linear := set("auto/linear.csv",
		"y = 3a - 2b + 0.5c + 4 plus a little noise: linear regression fits it best, and auto.Fit chooses it.",
		nn.Regression, 3_000, []string{"a", "b", "c", "y"}, "y", LinearRecords)
	linear.Loadable, linear.RawTarget = true, true
	loans := set("auto/loans.csv",
		"Loan decisions (approve, reject) from axis-aligned rules on age, income, city and job, with 3 % of the labels flipped: small trees fit them best.",
		nn.Classification, 3_000, []string{"age", "income", "city", "job", "decision"}, "decision", RulesRecords)
	reviews := set("auto/reviews.csv",
		"Customer reviews: a text of 8 to 25 made-up words, one to three of them positive or negative, plus price and delivery days. "+
			"Only an encoding of whole words separates satisfied from unsatisfied, so auto.Fit should pick a word encoding for text.",
		nn.Classification, 5_000, []string{"text", "price", "days", "label"}, "label", ReviewsRecords)
	orders := set("auto/orders.csv",
		"Orders of an online shop whose columns hide numbers, dates and flags in text: order number (an ID), running number, a constant shop, "+
			"order time (14.03.2026 08:30), packing time (35 min), price (€ 12,50), discount (12 %), express (ja/nein) and weight (2,5 kg, sometimes n/a). "+
			"An order is late on weekends, at night, or when it is heavy and not express. auto.Fit reads the formats and leaves out order, nr and shop.",
		nn.Classification, 5_000, []string{"order", "nr", "shop", "ordered", "packing", "price", "discount", "express", "weight", "late"}, "late", OrdersRecords)
	tickets := set("auto/tickets.csv",
		"Support tickets with levels, tags and an embedding in text: priority (low to critical), customer size (S to XL), experience (beginner to expert), "+
			"a tier in an order only the caller knows (bronze, silver, gold; pass it as Config.Levels), tags (billing; login; …) and 8 numbers in brackets (sometimes NA). "+
			"The status (escalated, resolved) follows a score of priority, tier, tags, experience and the embedding.",
		nn.Classification, 5_000, []string{"priority", "size", "experience", "tier", "tags", "embedding", "status"}, "status", TicketsRecords)
	demand := set("auto/demand.csv",
		"Daily sales of a shop over four years: date, price, promotion (yes/no), outdoor temperature and the units sold. The units follow a level that wanders "+
			"and grows, a weekly pattern, the promotion, the price and the temperature. auto.Fit puts the days in time order by the date; with random folds "+
			"(-time -) the models learn from the future and report a far lower error than they have on later days.",
		nn.Regression, 1_460, []string{"date", "price", "promo", "temperature", "units"}, "units", DemandRecords)
	demand.RawTarget = true
	payments := set("auto/payments.csv",
		"Card payments with about 3 % fraud: amount, hour, card country, new device (yes/no), attempts and account age in days. Fraud is drawn at random "+
			"from a risk that grows with the amount, at night, on new devices and accounts, after several attempts and in two countries. auto.Fit scores "+
			"balanced accuracy, tries every model with balanced class weights and calibrates the scores; -threshold chooses the trade-off between false "+
			"alarms and missed fraud.",
		nn.Classification, 20_000, []string{"amount", "hour", "country", "new_device", "attempts", "account_days", "label"}, "label", PaymentsRecords)
	for _, d := range []*Dataset{&reviews, &orders, &tickets, &demand, &payments} {
		d.Text = true
	}
	loans.Text = true // city and job are words
	return []Dataset{linear, loans, reviews, orders, tickets, demand, payments}
}
