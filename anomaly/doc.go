/*
Package anomaly finds unusual records in a stream with Half-Space Trees
(Tan, Ting and Liu, "Fast Anomaly Detection for Streaming Data", IJCAI
2011): a detector that learns one record at a time, with memory that does
not grow, and follows the stream when what is normal changes.

	d, err := anomaly.New(6, anomaly.Config{})   // records of six numbers
	...
	for x := range records {
		if s, err := d.Score(x); err == nil && s > d.Threshold() {
			log.Printf("anomaly: %v (score %.3f)", x, s)
		}
		_ = d.Learn(x)
	}

# How it works

A half-space tree cuts a random box around the data in half, again and
again, each time in a random dimension, Config.Depth times. The detector
counts how many records of a window land in every node. A record that ends
in nodes few records reached lies in a sparse region: it is unusual. 25
trees with different boxes and cuts (Config.Trees) average out the luck of
any one of them.

The records arrive in windows of Config.Window (256). While one window
fills, the detector scores against the last full window; then the new
window takes its place. So the detector forgets the old normal: after a
drift, at most two windows later it scores against the new normal only, and
records of the old normal become anomalies. If more than half the records
of a window lie far outside the box the trees were built for (by more than
half its width), it builds new trees around the later half of the window.
Until the first window is full, Score returns ErrNotReady.

# Scores and threshold

Score is the share of the records of the last full window that look at
least as normal as the record, between 0 and 1. A record like the others
scores around 0.5; one that looks no more normal than any record of the
window, for example one far outside all of them, scores 1. Threshold is
1 - Config.Share: about Share of the records (1 % by default) score above
it, mostly the anomalies. On a stream of six numbers
with 1 % anomalies, half of them only off in one value, the tests measure an
AUC of 0.97 before a drift and 0.97 to 0.98 from two windows after it, with
47 % of the anomalies above the threshold at Share 0.01 and 83 % at 0.05.

# Size and speed

A detector with the defaults holds two windows of records and 25 trees of
511 nodes: about 130 KB plus 4 KB per number of a record. Scoring a record
takes about 0.3 µs, learning it 0.8 µs (the swap of the windows included),
and neither allocates; a million records leave the memory where it was.

# Saving

A Detector is saved as JSON with encoding/json or package persist
(persist.SaveAnomaly). The file holds the configuration, the range the
trees were built for and both windows; the trees are drawn again from the
seed, so a detector read back scores and learns exactly like the one
saved.

# Use with other packages

Records of numbers can come from a [github.com/breskos/gopher-learn/model.Model]
(Model.Encode turns a raw record into its numbers), from a scaler or
straight from sensors; the scale of the numbers does not matter, every
dimension is cut in its own range. Fit learns the samples of a
[github.com/breskos/gopher-learn/learn.Set] first, for example the history
before a stream. Package service scores every record of /predict with a
detector when service.Config.Anomaly is set, and gopher-learn serve
-anomaly does the same for a served model.
*/
package anomaly
