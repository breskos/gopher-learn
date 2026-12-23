package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"sync"
	"syscall"
	"time"

	"github.com/breskos/gopher-learn/anomaly"
	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-learn/persist"
	"github.com/breskos/gopher-learn/service"
)

func serve(args []string, stdout, stderr io.Writer) error {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	return serveUntil(ctx, args, stdout, stderr)
}

// serveUntil serves until ctx is done (Ctrl-C or SIGTERM for serve) or
// the server fails.
func serveUntil(ctx context.Context, args []string, stdout, stderr io.Writer) error {
	fs := flags("serve", "<model.json>", stderr)
	addr := fs.String("addr", ":8080", "address to listen on")
	learn := fs.Bool("learn", false, "keep learning from feedback (POST /feedback); needs a network or forest model")
	save := fs.String("save", "", "with -learn: file to write every new version of the model to")
	state := fs.String("state", "", "with -learn: file that keeps the predictions waiting for feedback, the replay buffer and the holdout set across restarts; read at the start if it exists, written every 30 s, after every new version and when the server stops")
	holdout := fs.Int("holdout", 500, "with -learn: size of the rolling holdout set that guards each new version")
	anomalies := fs.Float64("anomaly", 0, "score every record for anomalies and flag the most unusual share of them, e.g. 0.01; the answer gets \"anomaly\" (0 to 1) and \"anomalous\" once 256 records have been seen; 0 means off")
	history := fs.String("history", "", "time series model: CSV file with the latest known rows, the start of the history that POST /observe extends")
	pos, err := parse(fs, args, 1)
	if err != nil {
		return err
	}
	m, err := persist.LoadModel(pos[0])
	if err != nil {
		return err
	}
	logger := slog.New(slog.NewTextHandler(stderr, nil))
	o := options{learn: *learn, save: *save, state: *state, holdout: *holdout, anomaly: *anomalies}
	if *history != "" {
		if o.history, err = load(*history, ","); err != nil {
			return err
		}
	}
	h, err := newServer(m, o, logger)
	if err != nil {
		return err
	}
	_, _ = fmt.Fprintf(stdout, "serving %s (%v, target %q) on %s\n", pos[0], m.Task, m.Target, *addr)
	if h.restored != "" {
		_, _ = fmt.Fprintln(stdout, h.restored)
	}
	srv := &http.Server{Addr: *addr, Handler: h, ReadHeaderTimeout: 5 * time.Second, ReadTimeout: 30 * time.Second}
	done := make(chan error, 1)
	go func() { done <- srv.ListenAndServe() }()
	tick := time.NewTicker(30 * time.Second)
	defer tick.Stop()
	for {
		select {
		case err := <-done:
			return err
		case <-tick.C:
			h.saveState()
		case <-ctx.Done():
			// stop taking requests, let the running ones finish, keep the state
			shut, cancel := context.WithTimeout(context.Background(), 10*time.Second)
			err := srv.Shutdown(shut)
			cancel()
			h.saveState()
			_, _ = fmt.Fprintln(stdout, "stopped")
			return err
		}
	}
}

// server answers predictions for raw records and, with a service, learns
// from feedback.
type server struct {
	m    *model.Model
	svc  *service.Service
	hist *model.History    // the past of a time series model
	det  *anomaly.Detector // with -learn the service scores with it
	mux  *http.ServeMux

	state    string     // -state: the file of the service state
	smu      sync.Mutex // one write of the state at a time
	logger   *slog.Logger
	restored string // what was read from the state file at the start
}

func (s *server) ServeHTTP(w http.ResponseWriter, r *http.Request) { s.mux.ServeHTTP(w, r) }

// saveState writes the service state to the -state file, through a
// temporary file so that a crash never leaves half a file.
func (s *server) saveState() {
	if s.svc == nil || s.state == "" {
		return
	}
	s.smu.Lock()
	defer s.smu.Unlock()
	if err := writeAtomic(s.state, s.svc.WriteState); err != nil {
		s.logger.Error("saving the state failed", "error", err)
	}
}

// writeAtomic writes a file with write, through a temporary file in the
// same folder that is renamed when it is complete.
func writeAtomic(path string, write func(io.Writer) error) error {
	f, err := os.CreateTemp(filepath.Dir(path), filepath.Base(path)+".*.tmp")
	if err != nil {
		return err
	}
	tmp := f.Name()
	_ = f.Chmod(0o644) // as os.Create, not the 0600 of a temporary file
	if err := write(f); err != nil {
		_ = f.Close()
		_ = os.Remove(tmp)
		return err
	}
	if err := f.Close(); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	return os.Rename(tmp, path)
}

// options are the flags of serve.
type options struct {
	learn   bool
	save    string
	state   string
	holdout int
	anomaly float64        // the share of anomalies, 0 for none
	history []model.Record // the first records of the history of a series model
}

func newServer(m *model.Model, o options, logger *slog.Logger) (*server, error) {
	s := &server{m: m, state: o.state, logger: logger}
	if o.state != "" && !o.learn {
		return nil, errors.New("-state needs -learn: only a learning server has a state")
	}
	switch {
	case m.Series != nil && o.learn:
		return nil, errors.New("-learn does not support time series models yet")
	case m.Series != nil:
		var err error
		if s.hist, err = m.NewHistory(); err != nil {
			return nil, err
		}
		if err := s.hist.Add(o.history...); err != nil {
			return nil, fmt.Errorf("history: %w", err)
		}
	case o.history != nil:
		return nil, errors.New("-history needs a time series model")
	}
	var det *anomaly.Detector
	if o.anomaly != 0 {
		if m.Ensemble != nil {
			return nil, errors.New("-anomaly needs a model with one encoding; ensembles have one per member")
		}
		if !(o.anomaly > 0 && o.anomaly < 0.5) {
			return nil, errors.New("-anomaly must be in (0, 0.5)")
		}
		w := 0
		for _, c := range m.Columns {
			w += m.Features(c.Name)
		}
		var err error
		if det, err = anomaly.New(w, anomaly.Config{Share: o.anomaly}); err != nil {
			return nil, err
		}
	}
	s.det = det
	learn, save, holdout := o.learn, o.save, o.holdout
	if learn {
		if m.Network == nil && m.Forest == nil {
			return nil, fmt.Errorf("-learn needs a network or forest model; %v models cannot learn online", m.Learner())
		}
		if m.Intervals != nil {
			return nil, errors.New("-learn does not support models with intervals yet")
		}
		cfg := service.DefaultConfig()
		cfg.TargetScaler = m.TargetScaler
		cfg.Anomaly = det
		cfg.Holdout = holdout
		cfg.Logger = logger
		if save != "" || o.state != "" {
			cfg.OnPublish = func(v service.Version) {
				if save != "" {
					c := *m
					c.Network, c.Forest = v.Network, v.Forest
					if err := writeAtomic(save, func(w io.Writer) error { return persist.WriteModel(w, &c) }); err != nil {
						logger.Error("saving the model failed", "error", err)
					}
				}
				// OnPublish runs inside an update, which State waits for
				go s.saveState()
			}
		}
		if o.state != "" {
			f, err := os.Open(o.state)
			switch {
			case err == nil:
				st, rerr := service.ReadState(f)
				_ = f.Close()
				if rerr != nil {
					return nil, fmt.Errorf("%s: %w", o.state, rerr)
				}
				cfg.State = st
				s.restored = fmt.Sprintf("state of %s: %d predictions waiting for feedback, %d samples to replay, %d in the holdout set", o.state, len(st.Pending), len(st.Replay), len(st.Holdout))
			case !errors.Is(err, os.ErrNotExist):
				return nil, err
			}
		}
		var err error
		if m.Forest != nil {
			s.svc, err = service.NewForest(m.Forest, cfg)
		} else {
			s.svc, err = service.New(m.Network, m.Task, cfg)
		}
		if err != nil {
			return nil, err
		}
	}
	mux := http.NewServeMux()
	s.mux = mux
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, _ *http.Request) {
		reply(w, http.StatusOK, map[string]string{"status": "ok"})
	})
	mux.HandleFunc("GET /model", s.info)
	mux.HandleFunc("POST /predict", s.predict)
	mux.HandleFunc("POST /explain", s.explain)
	if s.hist != nil {
		mux.HandleFunc("POST /observe", s.observe)
		mux.HandleFunc("POST /forecast", s.forecast)
	}
	if s.svc != nil {
		mux.HandleFunc("POST /feedback", s.feedback)
		mux.HandleFunc("GET /stats", func(w http.ResponseWriter, _ *http.Request) { reply(w, http.StatusOK, s.svc.Stats()) })
	}
	return s, nil
}

func (s *server) info(w http.ResponseWriter, _ *http.Request) {
	reply(w, http.StatusOK, map[string]any{
		"task": s.m.Task.String(), "target": s.m.Target, "columns": s.m.Columns,
		"labels": s.m.Labels(), "learner": s.m.Learner().String(), "learning": s.svc != nil, "anomaly": s.det != nil,
		"series": s.series(),
	})
}

// prediction is the answer for one record.
type prediction struct {
	ID      string             `json:"id,omitempty"`
	Label   string             `json:"label,omitempty"`
	Scores  map[string]float64 `json:"scores,omitempty"`
	Value   *float64           `json:"value,omitempty"`
	Low     *float64           `json:"low,omitempty"`
	High    *float64           `json:"high,omitempty"`
	Version int                `json:"version,omitempty"`
	// Anomaly and Anomalous are there with -anomaly once the detector has
	// learned its first window.
	Anomaly   *float64 `json:"anomaly,omitempty"`
	Anomalous *bool    `json:"anomalous,omitempty"`
	Error     string   `json:"error,omitempty"`
}

// record turns JSON values (strings, numbers, booleans) into a record.
func record(raw map[string]json.RawMessage) (model.Record, error) {
	r := make(model.Record, len(raw))
	for k, v := range raw {
		var x any
		dec := json.NewDecoder(bytes.NewReader(v))
		dec.UseNumber()
		if err := dec.Decode(&x); err != nil {
			return nil, err
		}
		switch t := x.(type) {
		case string:
			r[k] = t
		case json.Number:
			r[k] = t.String()
		case bool:
			r[k] = fmt.Sprint(t)
		case nil:
			r[k] = ""
		default:
			return nil, fmt.Errorf("column %q: value must be a string, number or boolean", k)
		}
	}
	return r, nil
}

func (s *server) one(r model.Record, id string) (prediction, int) {
	if s.svc != nil {
		x, err := s.m.Encode(r)
		if err != nil {
			return prediction{Error: err.Error()}, http.StatusBadRequest
		}
		var p service.Prediction
		if id != "" {
			p, err = s.svc.PredictID(id, x)
		} else {
			p, err = s.svc.Predict(x)
		}
		if err != nil {
			code := http.StatusBadRequest
			if errors.Is(err, service.ErrDuplicateEvent) {
				code = http.StatusConflict
			}
			return prediction{Error: err.Error()}, code
		}
		out := prediction{ID: p.ID, Version: p.Version}
		// the service scored the record before it learned it: it had a full
		// window if it has seen more than one now
		if d := s.det; d != nil && d.Seen() > int64(d.Config().Window) {
			out.Anomaly, out.Anomalous = &p.Anomaly, &p.Anomalous
		}
		if s.m.Task == nn.Regression {
			out.Value = &p.Value
		} else {
			out.Label = p.Label
			out.Scores = map[string]float64{}
			for i, l := range s.m.Labels() {
				out.Scores[l] = p.Output[i]
			}
		}
		return out, http.StatusOK
	}
	if s.hist != nil {
		var err error
		if r, err = s.hist.Features(r); err != nil {
			return prediction{Error: err.Error()}, http.StatusBadRequest
		}
	}
	p, err := s.m.Predict(r)
	if err != nil {
		return prediction{Error: err.Error()}, http.StatusBadRequest
	}
	out := s.toPrediction(p)
	if s.det != nil {
		x, err := s.m.Encode(r)
		if err != nil {
			return prediction{Error: err.Error()}, http.StatusBadRequest
		}
		if a, err := s.det.Score(x); err == nil {
			anomalous := a > s.det.Threshold()
			out.Anomaly, out.Anomalous = &a, &anomalous
		}
		if err := s.det.Learn(x); err != nil {
			return prediction{Error: err.Error()}, http.StatusBadRequest
		}
	}
	return out, http.StatusOK
}

// current returns the model as it answers now: with -learn, with the live
// network or forest.
func (s *server) current() *model.Model {
	if s.svc == nil {
		return s.m
	}
	c := *s.m
	live := s.svc.Live()
	c.Network, c.Forest = live.Network, live.Forest
	return &c
}

// explanation is the answer of /explain for one record.
type explanation struct {
	*model.Explanation
	Error string `json:"error,omitempty"`
}

// explain answers {"column": value, ...} or {"records": [...]} with the
// contribution of every column to the prediction (model.Model.Explain).
func (s *server) explain(w http.ResponseWriter, req *http.Request) {
	var body map[string]json.RawMessage
	if err := json.NewDecoder(http.MaxBytesReader(w, req.Body, 8<<20)).Decode(&body); err != nil {
		reply(w, http.StatusBadRequest, map[string]string{"error": err.Error()})
		return
	}
	m := s.current()
	one := func(raw map[string]json.RawMessage) (explanation, error) {
		r, err := record(raw)
		if err != nil {
			return explanation{Error: err.Error()}, err
		}
		if s.hist != nil {
			if r, err = s.hist.Features(r); err != nil {
				return explanation{Error: err.Error()}, err
			}
		}
		e, err := m.Explain(r)
		if err != nil {
			return explanation{Error: err.Error()}, err
		}
		return explanation{Explanation: e}, nil
	}
	if batch, ok := body["records"]; ok && len(body) == 1 {
		var raws []map[string]json.RawMessage
		if err := json.Unmarshal(batch, &raws); err != nil {
			reply(w, http.StatusBadRequest, map[string]string{"error": "records must be an array of objects"})
			return
		}
		out := make([]explanation, len(raws))
		for i, raw := range raws {
			out[i], _ = one(raw)
		}
		reply(w, http.StatusOK, map[string]any{"explanations": out})
		return
	}
	delete(body, "id")
	e, err := one(body)
	if err != nil {
		reply(w, http.StatusBadRequest, map[string]string{"error": err.Error()})
		return
	}
	reply(w, http.StatusOK, e)
}

// predict answers {"column": value, ...} or {"records": [...]}. With
// -learn, an optional "id" names the event for its feedback.
func (s *server) predict(w http.ResponseWriter, req *http.Request) {
	var body map[string]json.RawMessage
	if err := json.NewDecoder(http.MaxBytesReader(w, req.Body, 8<<20)).Decode(&body); err != nil {
		reply(w, http.StatusBadRequest, map[string]string{"error": err.Error()})
		return
	}
	if batch, ok := body["records"]; ok && len(body) == 1 {
		var raws []map[string]json.RawMessage
		if err := json.Unmarshal(batch, &raws); err != nil {
			reply(w, http.StatusBadRequest, map[string]string{"error": "records must be an array of objects"})
			return
		}
		out := make([]prediction, len(raws))
		for i, raw := range raws {
			r, err := record(raw)
			if err != nil {
				out[i] = prediction{Error: err.Error()}
				continue
			}
			out[i], _ = s.one(r, "")
		}
		reply(w, http.StatusOK, map[string]any{"predictions": out})
		return
	}
	var id string
	if raw, ok := body["id"]; ok && s.svc != nil {
		if err := json.Unmarshal(raw, &id); err != nil {
			reply(w, http.StatusBadRequest, map[string]string{"error": "id must be a string"})
			return
		}
		delete(body, "id")
	}
	r, err := record(body)
	if err != nil {
		reply(w, http.StatusBadRequest, map[string]string{"error": err.Error()})
		return
	}
	p, code := s.one(r, id)
	reply(w, code, p)
}

// feedback takes {"id": "...", "label": "..."} or {"id": "...", "value": 1.5}.
func (s *server) feedback(w http.ResponseWriter, req *http.Request) {
	var body struct {
		ID    string   `json:"id"`
		Label string   `json:"label"`
		Value *float64 `json:"value"`
	}
	if err := json.NewDecoder(http.MaxBytesReader(w, req.Body, 1<<16)).Decode(&body); err != nil {
		reply(w, http.StatusBadRequest, map[string]string{"error": err.Error()})
		return
	}
	var u service.Update
	var err error
	switch {
	case s.m.Task == nn.Classification:
		u, err = s.svc.Feedback(body.ID, body.Label)
	case body.Value == nil:
		err = errors.New("value missing")
	default:
		u, err = s.svc.FeedbackValue(body.ID, *body.Value)
	}
	switch {
	case errors.Is(err, service.ErrUnknownEvent):
		reply(w, http.StatusNotFound, map[string]string{"error": err.Error()})
	case errors.Is(err, service.ErrOutlier):
		reply(w, http.StatusUnprocessableEntity, map[string]string{"error": err.Error()})
	case err != nil:
		reply(w, http.StatusBadRequest, map[string]string{"error": err.Error()})
	default:
		reply(w, http.StatusOK, u)
	}
}

func reply(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(v)
}

// toPrediction turns a prediction of the model into the answer.
func (s *server) toPrediction(p model.Prediction) prediction {
	var out prediction
	if s.m.Task == nn.Regression {
		out.Value = &p.Value
		if p.Interval != nil {
			out.Low, out.High = &p.Interval.Low, &p.Interval.High
		}
	} else {
		out.Label, out.Scores = p.Label, p.Scores
	}
	return out
}

// records reads a body of one record or {"records": [...]}.
func records(w http.ResponseWriter, req *http.Request) ([]model.Record, bool) {
	var body map[string]json.RawMessage
	if err := json.NewDecoder(http.MaxBytesReader(w, req.Body, 8<<20)).Decode(&body); err != nil {
		reply(w, http.StatusBadRequest, map[string]string{"error": err.Error()})
		return nil, false
	}
	raws := []map[string]json.RawMessage{body}
	if batch, ok := body["records"]; ok && len(body) == 1 {
		raws = nil // Unmarshal would decode into the map of body
		if err := json.Unmarshal(batch, &raws); err != nil {
			reply(w, http.StatusBadRequest, map[string]string{"error": "records must be an array of objects"})
			return nil, false
		}
	}
	out := make([]model.Record, len(raws))
	for i, raw := range raws {
		r, err := record(raw)
		if err != nil {
			reply(w, http.StatusBadRequest, map[string]string{"error": fmt.Sprintf("record %d: %v", i, err)})
			return nil, false
		}
		out[i] = r
	}
	return out, true
}

// observe adds records whose values are known, the target among them, to
// the history of a series model: {"t": ..., "demand": 12} or
// {"records": [...]}.
func (s *server) observe(w http.ResponseWriter, req *http.Request) {
	rs, ok := records(w, req)
	if !ok {
		return
	}
	if err := s.hist.Add(rs...); err != nil {
		reply(w, http.StatusBadRequest, map[string]string{"error": err.Error()})
		return
	}
	reply(w, http.StatusOK, map[string]int{"added": len(rs), "kept": s.hist.Len()})
}

// forecast predicts future records of a series model in time order, every
// prediction the target of its record for the ones after it:
// {"records": [{"t": ..., "store": "s1"}, ...]}. The history stays as it is.
func (s *server) forecast(w http.ResponseWriter, req *http.Request) {
	rs, ok := records(w, req)
	if !ok {
		return
	}
	ps, err := s.hist.Forecast(rs)
	if err != nil {
		reply(w, http.StatusBadRequest, map[string]string{"error": err.Error()})
		return
	}
	out := make([]prediction, len(ps))
	for i, p := range ps {
		out[i] = s.toPrediction(p)
	}
	reply(w, http.StatusOK, map[string]any{"predictions": out})
}

// series describes the time series of the model for GET /model: its
// columns and features and the records the history keeps; nil without.
func (s *server) series() map[string]any {
	if s.hist == nil {
		return nil
	}
	return map[string]any{"time": s.m.Series.Time, "entity": s.m.Series.Entity, "features": s.m.Series.Names(), "kept": s.hist.Len()}
}
