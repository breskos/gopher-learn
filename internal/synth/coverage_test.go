package synth

import (
	"errors"
	"testing"
)

// TestWriteErrors: a writer that fails stops every generator; the rows of
// one data set fill the buffer of 64 KiB before it is flushed.
func TestWriteErrors(t *testing.T) {
	broken := errors.New("broken")
	for _, d := range All() {
		if err := d.Write(failing{broken}, 20_000, 1); !errors.Is(err, broken) {
			t.Errorf("%s: err %v", d.Path, err)
		}
	}
}

type failing struct{ err error }

func (f failing) Write([]byte) (int, error) { return 0, f.err }

func TestSetAndRecordsErrors(t *testing.T) {
	var csv, lines, semicolon Dataset
	for _, d := range All() {
		switch {
		case d.Format == Lines:
			lines = d
		case d.Comma == ';':
			semicolon = d
		case d.Loadable:
			csv = d
		}
	}
	if _, err := csv.Set(0, 1); err == nil {
		t.Error("a set of no rows")
	}
	if _, err := lines.Records(10, 1); err == nil {
		t.Error("records of a data set of lines")
	}
	if _, err := csv.Records(0, 1); err == nil {
		t.Error("records of no rows")
	}
	if recs, err := semicolon.Records(5, 1); err != nil || len(recs) != 5 {
		t.Errorf("records of a semicolon file: %d, %v", len(recs), err)
	}
}
