# Online trees

Compares three learners on the drifting streams of [gopher-learn-data](https://github.com/breskos/gopher-learn-data/tree/main/synthetic/online) with the test-then-train protocol: a Hoeffding tree, an adaptive random forest (both from [`hoeffding`](../../hoeffding)) and the online network of [`online`](../../online). Every record is predicted before the learner sees it; the table shows the accuracy or the mean absolute error over the whole stream and the time per record.

```
go run . -data path/to/gopher-learn-data/synthetic/online
```

`-n 20000` limits the records per stream for a quick run. The results and what they mean are in [docs/online-trees.md](../../docs/online-trees.md).
