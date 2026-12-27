package synth

// Reference is what gopher-learn try reports for a data set with its
// defaults: at most 5000 rows, seed 1, auto with the goal balanced. It
// tells a user whether their own setup does about as well.
type Reference struct {
	// Model is the candidate auto chooses, for example "trees-s".
	Model string
	// Metric names the score: accuracy, balanced-accuracy or rmse.
	Metric string
	// Score is the cross-validated score of the chosen candidate.
	Score float64
}

// Reference returns the reference result of the data set, if it has one.
// The values were measured with gopher-learn v0.20 on darwin/arm64; other
// platforms and versions may differ in the last digits, or choose a model
// that scores within one standard deviation of this one.
func (d Dataset) Reference() (Reference, bool) {
	r, ok := references[d.Path]
	return r, ok
}

// references are measured by running gopher-learn try on every data set.
var references = map[string]Reference{
	"anomaly/transactions.csv":                  {"linear", "balanced-accuracy", 0.9643},
	"auto/demand.csv":                           {"trees-s", "rmse", 18.81},
	"auto/linear.csv":                           {"linear", "rmse", 0.3072},
	"auto/loans.csv":                            {"trees-s", "accuracy", 0.9657},
	"auto/orders.csv":                           {"trees-s", "accuracy", 0.9659},
	"auto/payments.csv":                         {"linear+w", "balanced-accuracy", 0.7178},
	"auto/reviews.csv":                          {"trees-m", "accuracy", 0.8798},
	"auto/tickets.csv":                          {"linear", "accuracy", 0.9404},
	"benchmark/large.csv":                       {"linear", "accuracy", 0.9076},
	"classification/activity.csv":               {"linear", "accuracy", 0.9804},
	"classification/blobs.csv":                  {"linear", "accuracy", 0.9996},
	"classification/high-dim.csv":               {"linear", "accuracy", 0.9304},
	"classification/imbalanced.csv":             {"linear+w", "balanced-accuracy", 0.9469},
	"classification/predictive-maintenance.csv": {"trees-s", "accuracy", 0.9724},
	"classification/spirals.csv":                {"network-l", "accuracy", 0.9998},
	"classification/wifi-localization.csv":      {"linear", "accuracy", 0.992},
	"loading/missing-values.csv":                {"linear", "accuracy", 0.974},
	"loading/semicolon.csv":                     {"linear", "accuracy", 0.962},
	"online/abrupt-drift.csv":                   {"linear", "accuracy", 0.7208},
	"online/air-quality-aging.csv":              {"trees-m", "rmse", 0.0126},
	"online/anomaly-stream.csv":                 {"network-s+w", "balanced-accuracy", 0.7545},
	"online/gradual-drift.csv":                  {"linear", "accuracy", 0.7258},
	"online/incremental-drift.csv":              {"linear", "rmse", 0.1524},
	"online/recurring-concepts.csv":             {"linear", "accuracy", 0.7274},
	"online/room-occupancy.csv":                 {"trees-s", "accuracy", 0.9922},
	"online/sensor-health.csv":                  {"linear+w", "balanced-accuracy", 0.9867},
	"regression/air-quality-calibration.csv":    {"network-l", "rmse", 0.008673},
	"regression/friedman1.csv":                  {"voting", "rmse", 0.03101},
	"regression/run-to-failure.csv":             {"trees-m", "rmse", 0.03081},
	"regression/smart-meter.csv":                {"trees-s", "rmse", 0.06136},
	"regression/uneven-noise.csv":               {"trees-s", "rmse", 0.9934},
	"regression/unscaled.csv":                   {"network-l", "rmse", 0.02531},
	"service/deliveries.csv":                    {"linear", "rmse", 8.055},
	"service/offers.csv":                        {"trees-s", "accuracy", 0.8112},
}
