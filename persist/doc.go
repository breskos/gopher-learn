/*
Package persist saves and loads everything gopher-learn trains: models,
networks, gradient-boosted trees, linear and logistic regression, k-means,
PCA, online learners, Hoeffding forests, anomaly detectors, encoders,
scalers and data sets,
as versioned JSON documents, and the state of the built-in optimizers, to go on training
after a restart (SaveOptimizer).

	if err := persist.SaveModel("model.json", m); err != nil {
		return err
	}
	m, err := persist.LoadModel("model.json") // validated: a broken file is an error, never a broken model

Every kind has four functions: Save and Load for files, Write and Read for an
[io.Writer] or [io.Reader] (for example an HTTP body or an embedded file).
Save writes to a temporary file and renames it, so an interrupted save never
leaves a half-written file.

# Format

Every document is wrapped in an envelope that records its kind and format
version, so a file of another kind or an incompatible version is rejected
with [ErrFormat] instead of silently producing a broken model. Format version
2 adds models, scalers, the classic models (linear and logistic regression,
k-means, PCA) and gradient-boosted trees. Version 3 ([Version], v0.21.0) adds
batch normalization of networks. Files of every older version stay
readable. A document is written with the oldest version that holds it:
version 3 only for a network with batch normalization (and an online
learner or model with one), version 2 otherwise, so earlier releases still
read every file that needs nothing new.

# Safety

Every reader validates what it decodes (shapes, finite numbers, references
between parts) and is fuzz-tested, so a corrupt or hostile file returns an
error and never panics. [MaxDocumentSize] (1 GiB by default) bounds the size
of a document, which protects services that load files from untrusted
sources; reading a larger one returns [ErrTooLarge]. Lower it on small
devices.

For small devices, nn.Network32 has its own compact binary format
(MarshalBinary, 4 bytes per parameter); for other runtimes, export to ONNX
with [github.com/breskos/gopher-learn/onnx].
*/
package persist
