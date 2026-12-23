package synth

import (
	"math"
	"math/rand/v2"
	"strconv"

	"github.com/breskos/gopher-learn/nn"
)

// transactions returns card transactions with 2 % anomalies that overlap
// with the normal ones.
func transactions() Dataset {
	return Dataset{
		Path: "anomaly/transactions.csv",
		Description: "Card transactions with 2 % anomalies. Normal transactions have a log-normal amount around 20, a time between 08:00 and 22:00, " +
			"a distance of about 5 km and 1 to 5 items. Anomalies are shifted but overlap with normal ones: a larger amount, a time between 00:00 and 05:00 " +
			"in half of the cases, about 15 km distance and 3 to 9 items. Always predicting \"normal\" gives 98 % accuracy; use precision, recall or AUC.",
		Task:     nn.Classification,
		Rows:     20_000,
		Header:   []string{"amount", "hour", "distance_km", "items", "anomaly"},
		Target:   "anomaly",
		Loadable: true,
		generate: func(rng *rand.Rand, n int, emit func([]string) error) error {
			row := make([]string, 5)
			for range n {
				amount := math.Exp(math.Log(20) + 0.45*rng.NormFloat64())
				hour := 8 + 14*rng.Float64()
				distance := max(0, 5+1.5*rng.NormFloat64())
				items := 1 + rng.IntN(5)
				label := "normal"
				if rng.Float64() < 0.02 {
					label = "anomaly"
					amount = math.Exp(math.Log(45) + 0.6*rng.NormFloat64())
					if rng.IntN(2) == 0 {
						hour = 5 * rng.Float64()
					}
					distance = max(0, 15+4*rng.NormFloat64())
					items = 3 + rng.IntN(7)
				}
				row[0], row[1], row[2], row[3], row[4] = num(amount), num(hour), num(distance), strconv.Itoa(items), label
				if err := emit(row); err != nil {
					return err
				}
			}
			return nil
		},
	}
}

// anomalyStream returns a stream of sensor readings with injected
// anomalies and a drift: the input for anomaly detectors.
func anomalyStream() Dataset {
	header := []string{"t", "temperature", "pressure", "vibration", "current", "speed", "flow", "concept", "anomaly"}
	return Dataset{
		Path: "online/anomaly-stream.csv",
		Description: "Readings of a pump for an anomaly detector such as anomaly.Detector, read in order: temperature, pressure, vibration, current, speed " +
			"and flow follow two operating modes (low and high load) and move together. 1 % of the rows are anomalies, marked 1 in anomaly: " +
			"half of them a reading far from both modes, half a normal reading with one sensor off by five standard deviations. From the middle of the " +
			"stream (concept 2) the pump runs hotter and slower, every sensor moves by about three standard deviations, and readings of the old normal " +
			"become anomalies. Ignore t, concept and anomaly when learning; use anomaly to measure the AUC before and after the drift.",
		Task:     nn.Classification,
		Rows:     40_000,
		Header:   header,
		Target:   "anomaly",
		Ignore:   []string{"t", "concept"},
		Loadable: true,
		Ordered:  true,
		Applied:  true,
		generate: func(rng *rand.Rand, n int, emit func([]string) error) error {
			row := make([]string, len(header))
			// the means and spreads of the sensors in the low and high mode,
			// and how they move with the drift
			mean := [2][6]float64{{60, 4, 1.2, 8, 1450, 30}, {75, 6, 2.0, 12, 1480, 42}}
			sd := [6]float64{2, 0.3, 0.15, 0.6, 12, 1.5}
			shift := [6]float64{6, -0.9, 0.45, 1.8, -36, -4.5}
			for t := range n {
				concept := 1
				if t >= n/2 {
					concept = 2
				}
				mode := 0
				if rng.Float64() < 0.4 {
					mode = 1
				}
				load := rng.NormFloat64() // drives all sensors together
				var x [6]float64
				for q := range x {
					x[q] = mean[mode][q] + sd[q]*(0.7*load+0.7*rng.NormFloat64())
					if concept == 2 {
						x[q] += shift[q]
					}
				}
				anomalous := rng.Float64() < 0.01
				if anomalous {
					if rng.IntN(2) == 0 {
						for q := range x {
							lo, hi := min(mean[0][q], mean[1][q])-6*sd[q], max(mean[0][q], mean[1][q])+6*sd[q]
							if concept == 2 {
								lo, hi = lo+shift[q], hi+shift[q]
							}
							x[q] = lo + (hi-lo)*rng.Float64()
						}
					} else {
						q := rng.IntN(len(x))
						x[q] += 5 * sd[q] * math.Copysign(1, rng.NormFloat64())
					}
				}
				row[0] = strconv.Itoa(t)
				for q, v := range x {
					row[1+q] = num(v)
				}
				row[7] = strconv.Itoa(concept)
				row[8] = "0"
				if anomalous {
					row[8] = "1"
				}
				if err := emit(row); err != nil {
					return err
				}
			}
			return nil
		},
	}
}

// unevenNoise returns a regression whose noise grows with x1: the true
// spread is known for every row, to check prediction intervals.
func unevenNoise() Dataset {
	return Dataset{
		Path: "regression/uneven-noise.csv",
		Description: "Regression for prediction intervals: y = 3 sin(x1) + x1 + 0.5 x2 + noise, with x1 uniform in [0, 3], x2 and x3 standard normal and " +
			"x3 irrelevant. The noise is normal with a standard deviation of 0.1 + 0.5 x1 (column noise_sd), so it grows sixteen-fold across the data: " +
			"an 80 % interval must be narrow for small x1 and wide for large x1, and the share of targets inside it can be checked against the truth. " +
			"The target is in raw units. Ignore noise_sd when training.",
		Task:      nn.Regression,
		Rows:      10_000,
		Header:    []string{"x1", "x2", "x3", "noise_sd", "y"},
		Target:    "y",
		Ignore:    []string{"noise_sd"},
		Loadable:  true,
		RawTarget: true,
		generate: func(rng *rand.Rand, n int, emit func([]string) error) error {
			row := make([]string, 5)
			for range n {
				x1, x2, x3 := 3*rng.Float64(), rng.NormFloat64(), rng.NormFloat64()
				s := 0.1 + 0.5*x1
				y := 3*math.Sin(x1) + x1 + 0.5*x2 + s*rng.NormFloat64()
				row[0], row[1], row[2], row[3], row[4] = num(x1), num(x2), num(x3), num(s), num(y)
				if err := emit(row); err != nil {
					return err
				}
			}
			return nil
		},
	}
}
