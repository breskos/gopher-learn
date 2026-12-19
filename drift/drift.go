package drift

// Detector watches a stream of values.
type Detector interface {
	// Add records a value and reports whether drift was detected.
	Add(x float64) bool
	// Reset forgets all values.
	Reset()
}
