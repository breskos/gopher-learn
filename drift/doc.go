/*
Package drift detects changes in a stream of numbers, such as the error of a
model in production: a detector receives one value at a time and reports when
the recent values differ from the earlier ones.

	d := drift.NewADWIN(0) // default confidence 0.002
	for _, p := range predictions {
		wrong := 0.0
		if p.Predicted != p.Actual {
			wrong = 1
		}
		if d.Add(wrong) {
			fmt.Printf("drift: the error rate changed by %+.2f\n", d.Change)
			// retrain, forget old data, raise the learning rate or alert
		}
	}

Feed a detector the error of every prediction: 0 for correct and 1 for wrong,
or the absolute error for regression. A rising error means the data no longer
looks like the training data (concept drift).

# Detectors

[ADWIN] (adaptive windowing) keeps a window of recent values in exponential
buckets and cuts off the older part as soon as the means of the two parts
differ by more than chance allows at confidence [ADWIN.Delta]. It adapts to
abrupt and gradual changes, needs no threshold for the size of a change, and
uses memory logarithmic in the window size. [ADWIN.Mean] is the mean of the
current window, [ADWIN.Change] the size and direction of the last change.

[PageHinkley] accumulates the deviations of the values from their running mean
and signals when the accumulated rise exceeds [PageHinkley.Threshold]. It is
cheaper and reacts to increases of the mean only, which suits error rates.

Both detectors serialize to JSON, so their state survives a restart.

# Where it is used

[github.com/breskos/gopher-learn/online] and
[github.com/breskos/gopher-learn/service] run a detector on the errors of
their live predictions: a drift makes online forget the samples from before
the change and makes service raise the learning rate for a while and warn.
[github.com/breskos/gopher-learn/evaluation.Prequential] shows the error over
a sliding window alongside.
*/
package drift
