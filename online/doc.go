/*
Package online trains a network continuously from a stream of samples, for
data that keeps arriving and changes over time.

	o, err := online.New(set, inputs, []int{16}, online.DefaultConfig())
	if err != nil {
		return err
	}
	for sample := range stream {
		result, err := o.Learn(sample) // predict, score, then train on it
		if err != nil {
			return err
		}
		if result.Drift {
			log.Println("concept drift: forgetting the old samples")
		}
	}
	fmt.Println("accuracy over the last samples:", o.Prequential.Accuracy())

# Test then train

[Online.Learn] handles one sample of a stream with the test-then-train
protocol: it predicts the sample, records the result in a prequential
evaluation ([Online.Prequential]) and a drift detector, then stores the sample
and applies a few quick training steps. Every sample is therefore scored
before the network has seen it, which is the honest measure of a learner on a
stream. [Online.Inject] stores and trains on a sample without scoring it, and
[Online.Iterate] retrains on all stored samples with a random number of
epochs and learning rate within the bounds of [Config].

# Memory and drift

[Config.Memory] decides which samples are stored in [Online.Data]: a sliding
window of the [Config.MemorySize] newest ones (the default), a reservoir, a
uniform sample of the whole stream, or all of them. A detected concept drift ([Config.Drift]:
ADWIN or Page-Hinkley, see [github.com/breskos/gopher-learn/drift]) makes the
learner forget the samples from before the change.

# When to use which

online keeps one network up to date on a stream in a single process. For a
production service with delayed feedback that arrives by event ID, guardrails
against bad updates, versions and rollback, use
[github.com/breskos/gopher-learn/service]. An Online learner serializes to
JSON with its samples and detector state
([github.com/breskos/gopher-learn/persist]), so it continues after a restart.
*/
package online
