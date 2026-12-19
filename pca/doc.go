/*
Package pca reduces the number of features with principal component
analysis: it finds the orthogonal directions along which the data varies
most and describes every point by its coordinates along the first few.

	p, err := pca.Fit(points, pca.Config{MinExplained: 0.95})
	if err != nil {
		return err
	}
	z, err := p.Transform(x)    // fewer values, almost the same information
	back, err := p.Inverse(z)   // the reconstruction in the original features
	fmt.Println(p.ExplainedRatio())

Use it to compress correlated features before training, to speed up models
on small devices, to plot high-dimensional data in two dimensions, or to
detect anomalies by their reconstruction error.

# Choosing the components

Keep a fixed number ([Config.Components]) or the fewest components that
explain a share of the variance ([Config.MinExplained], for example 0.95).
[PCA.ExplainedRatio] tells how much every kept component explains.

# Scale

Principal components follow the variance, so a feature in large units
dominates them. Set [Config.Standardize] to scale every feature to unit
variance first. [Config.Whiten] scales the coordinates to unit variance,
which some models prefer.

# Method

[Fit] computes the covariance matrix and its eigen decomposition
(Householder tridiagonalization and implicit QL), in O(n·d² + d³) time for n
points with d features, without any dependency. [PCA.TransformInto]
transforms without allocating, [PCA.TransformSet] a whole [learn.Set] (the
features become pc1, pc2, …). A fitted PCA serializes to JSON; save it with
[github.com/breskos/gopher-learn/persist].
*/
package pca
