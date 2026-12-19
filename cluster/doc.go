/*
Package cluster groups unlabeled data with k-means: it finds k groups whose
members are close to the group's center, for segmenting customers, finding
operating states of a machine or summarizing data.

	m, labels, err := cluster.Fit(points, cluster.Config{K: 4})
	if err != nil {
		return err
	}
	group, err := m.Predict(newPoint) // the nearest center

[Fit] starts from k-means++ centroids and runs Lloyd iterations until no
point changes its cluster, [Config.Restarts] times from different starts
(default 10); the run with the lowest inertia (the sum of squared distances
to the centers) wins. Assigning points runs on all cores, and the result
does not depend on their number. The same [Config.Rand] gives the same
clusters.

# Choosing k

k-means needs the number of clusters. Fit several values and compare their
[Silhouette] coefficient, from -1 (wrong clusters) over 0 (overlapping) to 1
(dense and well separated); see the example. The silhouette compares all
pairs of points, so use a sample of a few thousand points for large data.

# Preparing the data

k-means measures plain Euclidean distances, so a feature in large units
outweighs the others: standardize features first
([github.com/breskos/gopher-learn/learn.FitScalerVectors]). For many correlated features, reduce them with
[github.com/breskos/gopher-learn/pca] before clustering.

A fitted [KMeans] serializes to JSON; save it with
[github.com/breskos/gopher-learn/persist].
*/
package cluster
