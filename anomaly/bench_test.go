package anomaly

import "testing"

// BenchmarkScore scores one record with the defaults (NFR-04 of v0.15:
// below 10 µs).
func BenchmarkScore(b *testing.B) {
	xs, _ := stream(2000, 2000, 0, 1)
	d, _ := New(6, Config{})
	for _, x := range xs {
		_ = d.Learn(x)
	}
	b.ReportAllocs()
	i := 0
	for b.Loop() {
		if _, err := d.Score(xs[i%len(xs)]); err != nil {
			b.Fatal(err)
		}
		i++
	}
}

// BenchmarkLearn learns one record, the window swaps included.
func BenchmarkLearn(b *testing.B) {
	xs, _ := stream(2000, 2000, 0, 1)
	d, _ := New(6, Config{})
	b.ReportAllocs()
	i := 0
	for b.Loop() {
		if err := d.Learn(xs[i%len(xs)]); err != nil {
			b.Fatal(err)
		}
		i++
	}
}
