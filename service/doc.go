/*
Package service runs a network ([New]) or an adaptive random forest of
Hoeffding trees ([NewForest]) as a production online learning service: it
serves live predictions, receives the true labels or values later, and keeps
learning from them without risking the live model.

	s, err := service.New(net, nn.Classification, service.Config{Reference: trusted})
	if err != nil {
		return err
	}
	p, err := s.Predict(features) // live answer and an event ID; never waits for training
	// ... minutes or days later, when the outcome is known:
	u, err := s.Feedback(p.ID, "bought")
	// a second Feedback with the same ID corrects the label

# Data flow

One event goes through these steps:

	Predict(x)               → event ID and live prediction; x is parked
	Feedback(id, label)      → the parked x gets its label (or FeedbackValue for regression)
	  outlier filter         → implausible feedback is rejected
	  replay buffer          → the labeled sample is stored under its ID
	  online update          → the new sample plus a replay mini-batch,
	                           with gradient clipping, on a shadow copy
	  drift check            → the error of the live prediction feeds a drift
	                           detector; a drift raises the learning rate
	                           for a while and reports a warning
	every PublishEvery updates:
	  guardrail              → the shadow copy is scored on a reference set
	  live swap or rollback  → better or equal: it becomes the live model;
	                           worse: the shadow copy is reset to the live one

Feedback for an event that was already labeled is a correction: the stored
sample is replaced and trained on again. Parked inputs expire after
[Config.PendingTTL] and are bounded by [Config.PendingSize]; feedback for an
unknown or expired event returns [ErrUnknownEvent].

# Protection against bad feedback

  - Outlier filter: inputs outside [Config.Inputs], regression values outside
    [Config.Values] or with a robust z-score above [Config.OutlierZ], and
    anything [Config.Check] rejects return [ErrOutlier]; the event stays
    pending, so a corrected feedback can still arrive.
  - Gradient clipping ([Config.ClipNorm]) bounds every update.
  - The guardrail scores the shadow copy on [Config.Reference] or, without
    one, on a rolling holdout set of recent feedback ([Config.Holdout]); a
    version only goes live if it is at least as good as the live one within
    [Config.Tolerance].

# Versions

[Service.Live] is the version that answers predictions, [Service.History] the
last [Config.History] versions; [Service.Rollback] returns to the previous one
by hand. With [Config.SnapshotDir], every published version is saved as a
file; [Config.SnapshotOptimizer] (off by default) saves the state of a
built-in optimizer such as Adam with it, and after a restart [Config.Resume]
lets the shadow network go on with it. [Service.WriteState] saves the
predictions that wait for feedback, the replay buffer and the holdout set,
and [Config.State] restores them, so feedback for events of before a
restart is not lost. [Config.OnPublish],
[Config.OnRollback] and [Config.OnDrift] report what happened, and
[Service.Stats] counts it.

# Anomalies

With [Config.Anomaly], a detector of [github.com/breskos/gopher-learn/anomaly]
scores every input of Predict before it learns it: [Prediction.Anomaly] and
[Prediction.Anomalous] say whether a request looks like the recent ones,
before any feedback exists, and [Stats.Anomalies] counts the flagged ones.

# Concurrency

Predictions never wait for training. The live model is an immutable copy
behind an atomic pointer; training changes only the shadow copy, and a new
version is published by swapping the pointer. Predict is safe to call from any
number of goroutines, also while feedback is processed.

# Raw features and exploration

With [Config.Scaler] (and [Config.TargetScaler] for regression), inputs and
values are given in raw units and scaled inside the service. For
classification, [Config.Epsilon] makes the service sometimes answer another
class than the best one (ε-greedy), so one-sided feedback cannot lock a
decision in; [Prediction.Explored] marks such answers.

On the command line, "gopher-learn serve model.json -learn" runs a service
behind HTTP. See the [guide].

[guide]: https://github.com/breskos/gopher-learn/blob/master/docs/service.md
*/
package service
