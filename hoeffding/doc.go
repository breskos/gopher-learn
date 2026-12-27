// Package hoeffding learns decision trees from a stream, one sample at a
// time and with bounded memory: Hoeffding trees and adaptive random forests
// of them.
//
//	cfg := hoeffding.DefaultForestConfig(nn.Classification, 4, []string{"ok", "fault"})
//	f, err := hoeffding.NewForest(cfg)
//	if err != nil {
//		return err
//	}
//	for s := range stream { // *learn.Sample with Vector and Label
//		r, err := f.LearnResult(s) // predict, then learn
//		if err != nil {
//			return err
//		}
//		_ = r.Output // the class probabilities before learning s
//	}
//
// # Trees
//
// A Tree (VFDT, Domingos and Hulten 2000) starts as one leaf. Every leaf
// counts its samples in Config.Bins bins per feature; every Config.Grace
// samples it compares the best splits, and it splits once the Hoeffding
// bound shows, with confidence 1-Config.Delta, that the best one would also
// be the best on infinite data, or when the two best are too close to tell
// apart (Config.Tie). The bins of the first leaf come from the quantiles of
// the first Grace samples; a new leaf spreads its bins over the values its
// parent saw on its side, so bins stay about equally full. A leaf predicts
// the class distribution or the mean of its samples, or, with Adaptive
// leaves (the default), Naive Bayes on its bins or a linear model on the
// standardized inputs once those have made fewer errors on its samples.
// Inputs need no scaling.
//
// Memory is bounded: at most Config.MaxLeaves leaves, each with Bins numbers
// per feature and class (three per feature for regression). A tree of the
// defaults with ten features and three classes holds at most about 1.3
// million numbers; Tree.Size reports the current count.
//
// # Forests
//
// A Forest is an adaptive random forest (Gomes et al., 2017): every tree
// sees every sample with a Poisson weight (online bagging, ForestConfig.Lambda)
// and chooses its splits from a random subset of the features per leaf.
// Every tree has two ADWIN detectors (github.com/breskos/gopher-learn/drift)
// on its own errors: a warning grows a background tree, a confirmed drift
// lets the background tree replace the tree. Unlike the original, the
// background tree replaces the tree only once it has made fewer errors on
// the samples since it started, and only rising errors count: on streams
// whose classes come in runs, such as faults that last a while, the
// original replaced good trees with young ones thousands of times and lost
// four to six points of accuracy. Classes are voted with the probabilities
// of the trees, weighted by their recent accuracy; values are averaged.
//
// # Where it is used
//
// github.com/breskos/gopher-learn/model trains a forest with the learner
// model.Forest and keeps it learning on raw records with Model.Learn;
// github.com/breskos/gopher-learn/service runs one with NewForest, with
// delayed feedback, guardrail and rollback; gopher-learn train -learner
// forest and serve -learn do it on the command line. Trees and forests save
// as JSON with the state of their random numbers (persist.SaveForest), so
// they go on learning exactly where they stopped.
package hoeffding
