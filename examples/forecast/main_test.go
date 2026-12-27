package main

import (
	"io"
	"testing"
)

func TestForecast(t *testing.T) {
	oneDay, twoWeeks, err := run(io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	// The sales move by a random level of 1.2 a day and a noise of 2, so
	// neither can be much better than about 2.5.
	if oneDay > 4.5 || twoWeeks > 6 {
		t.Fatalf("RMSE %.2f one day ahead, %.2f two weeks ahead", oneDay, twoWeeks)
	}
}
