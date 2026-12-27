// Command http-handler embeds a model in an ordinary net/http service:
// it loads the model once at start (or trains and saves it the first
// time), and one handler scores card payments as JSON and says which
// columns raised the risk. Nothing but the standard library and
// gopher-learn is needed; the binary carries the model with it.
//
//	go run .                  # serve on :8080
//	go run . -demo            # send three payments to the handler and exit
//
//	curl -s localhost:8080/score -d '{"amount":"480","hour":"3","country":"ng",
//	    "new_device":"yes","attempts":"3","account_days":"12"}'
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"log"
	"math"
	"math/rand/v2"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/breskos/gopher-learn/internal/synth"
	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/persist"
)

func main() {
	addr := flag.String("addr", ":8080", "address to listen on")
	path := flag.String("model", filepath.Join(os.TempDir(), "gopher-learn-payments.json"), "model file; trained and saved there if it does not exist")
	demo := flag.Bool("demo", false, "send three payments to the handler and exit instead of serving")
	flag.Parse()

	m, err := loadOrTrain(*path)
	if err != nil {
		log.Fatal(err)
	}
	h := newHandler(m)
	if *demo {
		if err := runDemo(os.Stdout, h); err != nil {
			log.Fatal(err)
		}
		return
	}
	srv := &http.Server{Addr: *addr, Handler: h, ReadHeaderTimeout: 5 * time.Second}
	log.Printf("scoring payments on %s", *addr)
	log.Fatal(srv.ListenAndServe())
}

// loadOrTrain loads the model from path. If the file does not exist it
// trains one on generated payments and saves it there, so the next start
// takes milliseconds. A real service trains elsewhere (gopher-learn train,
// a job) and only loads.
func loadOrTrain(path string) (*model.Model, error) {
	m, err := persist.LoadModel(path)
	if err == nil || !errors.Is(err, fs.ErrNotExist) {
		return m, err
	}
	m, _, err = model.Train(context.Background(), synth.PaymentsRecords(20_000, 1), model.Config{
		Target:  "label",
		Learner: model.Trees,
		Rand:    rand.New(rand.NewPCG(1, 1)),
	})
	if err != nil {
		return nil, err
	}
	return m, persist.SaveModel(path, m)
}

// score is the answer of the handler.
type score struct {
	Risk    float64  `json:"risk"`    // the score of the class fraud, 0 to 1
	Reasons []reason `json:"reasons"` // the columns that moved the risk most
}

type reason struct {
	Column string  `json:"column"`
	Effect float64 `json:"effect"` // on the scale of the explanation; positive raises the risk
}

// newHandler returns the routes of the service. The model is shared by all
// requests: Predict and Explain are safe for concurrent use.
func newHandler(m *model.Model) http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /score", func(w http.ResponseWriter, r *http.Request) {
		var rec model.Record // a JSON object of strings, like a row of a CSV file
		if err := json.NewDecoder(io.LimitReader(r.Body, 1<<16)).Decode(&rec); err != nil {
			http.Error(w, "the body must be a JSON object of strings: "+err.Error(), http.StatusBadRequest)
			return
		}
		p, err := m.Predict(rec)
		if err != nil {
			// a missing or malformed column: the error names it
			http.Error(w, err.Error(), http.StatusUnprocessableEntity)
			return
		}
		e, err := m.Explain(rec)
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		// Explain explains the class Predict returns; turn the effects
		// around when that is "ok", so that positive always means riskier.
		sign := 1.0
		if e.Label != "fraud" {
			sign = -1
		}
		out := score{Risk: round(p.Scores["fraud"])}
		for _, c := range e.Contributions {
			out.Reasons = append(out.Reasons, reason{c.Column, round(sign * c.Value)})
		}
		slices.SortFunc(out.Reasons, func(a, b reason) int {
			switch {
			case abs(a.Effect) > abs(b.Effect):
				return -1
			case abs(a.Effect) < abs(b.Effect):
				return 1
			}
			return strings.Compare(a.Column, b.Column)
		})
		out.Reasons = out.Reasons[:min(3, len(out.Reasons))]
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(out)
	})
	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, _ *http.Request) {
		_, _ = io.WriteString(w, "ok\n")
	})
	return mux
}

func abs(x float64) float64 { return max(x, -x) }

func round(x float64) float64 { return math.Round(x*1000) / 1000 }

// runDemo sends three payments to the handler through a test server.
func runDemo(out io.Writer, h http.Handler) error {
	srv := httptest.NewServer(h)
	defer srv.Close()
	for _, body := range []string{
		`{"amount":"23.50","hour":"14","country":"de","new_device":"no","attempts":"1","account_days":"1800"}`,
		`{"amount":"480","hour":"3","country":"ng","new_device":"yes","attempts":"3","account_days":"12"}`,
		`{"amount":"lots","hour":"3","country":"ng","new_device":"yes","attempts":"3","account_days":"12"}`,
	} {
		resp, err := http.Post(srv.URL+"/score", "application/json", strings.NewReader(body))
		if err != nil {
			return err
		}
		b, err := io.ReadAll(resp.Body)
		if cerr := resp.Body.Close(); err == nil {
			err = cerr
		}
		if err != nil {
			return err
		}
		if _, err := fmt.Fprintf(out, "POST /score %s\n  %d %s\n", body, resp.StatusCode, strings.TrimSpace(string(b))); err != nil {
			return err
		}
	}
	return nil
}
