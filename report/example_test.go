package report_test

import (
	"fmt"
	"os"
	"path/filepath"

	"github.com/breskos/gopher-learn/evaluation"
	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-learn/report"
)

// Example writes the report of a classifier's evaluation as one HTML file.
func Example() {
	e := evaluation.New(nn.Classification, []string{"fault", "ok"})
	e.Add("fault", "fault")
	e.Add("ok", "ok")
	e.Add("ok", "fault")
	r := report.Report{Title: "motor faults", Facts: []report.Fact{{Name: "data", Value: "test.csv"}}, Evaluation: e}
	path := filepath.Join(os.TempDir(), "report.html")
	f, err := os.Create(path)
	if err != nil {
		fmt.Println(err)
		return
	}
	defer func() { _ = os.Remove(path) }()
	if err := r.WriteHTML(f); err != nil {
		fmt.Println(err)
	}
	if err := f.Close(); err != nil {
		fmt.Println(err)
	}
	fmt.Println("wrote", filepath.Base(path))
	// Output: wrote report.html
}
