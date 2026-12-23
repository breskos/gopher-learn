package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"time"

	"github.com/breskos/gopher-learn/anomaly"
	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-learn/persist"
	"github.com/breskos/gopher-learn/service"
)

func serve(args []string, stdout, stderr io.Writer) error {
	fs := flags("serve", "<model.json>", stderr)
	addr := fs.String("addr", ":8080", "address to listen on")
	learn := fs.Bool("learn", false, "keep learning from feedback (POST /feedback); needs a network model")
	save := fs.String("save", "", "with -learn: file to write every new version of the model to")
	holdout := fs.Int("holdout", 500, "with -learn: size of the rolling holdout set that guards each new version")
	anomalies := fs.Float64("anomaly", 0, "score every record for anomalies and flag the most unusual share of them, e.g. 0.01; the answer gets \"anomaly\" (0 to 1) and \"anomalous\" once 256 records have been seen; 0 means off")
	pos, err := parse(fs, args, 1)
	if err != nil {
		return err
	}
	m, err := persist.LoadModel(pos[0])
	if err != nil {
		return err
	}
	h, err := newServer(m, options{learn: *learn, save: *save, holdout: *holdout, anomaly: *anomalies}, slog.New(slog.NewTextHandler(stderr, nil)))
	if err != nil {
		return err
	}
	_, _ = fmt.Fprintf(stdout, "serving %s (%v, target %q) on %s\n", pos[0], m.Task, m.Target, *addr)
	srv := &http.Server{Addr: *addr, Handler: h, ReadHeaderTimeout: 5 * time.Second, ReadTimeout: 30 * time.Second}
	return srv.ListenAndServe()
}

// server answers predictions for raw records and, with a service, learns
// from feedback.
type server struct {
	m   *model.Model
	svc *service.Service
	det *anomaly.Detector // with -learn the service scores with it
}

// options are the flags of serve.
type options struct {
	learn   bool
	save    string
	holdout int
	anomaly float64 // the share of anomalies, 0 for none
}

func newServer(m *model.Model, o options, logger *slog.Logger) (http.Handler, error) {
	s := &server{m: m}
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
		if m.Network == nil {
			return nil, fmt.Errorf("-learn needs a network model; %v models cannot learn online", m.Learner())
		}
		if m.Intervals != nil {
			return nil, errors.New("-learn does not support models with intervals yet")
		}
		cfg := service.DefaultConfig()
		cfg.TargetScaler = m.TargetScaler
		cfg.Anomaly = det
		cfg.Holdout = holdout
		cfg.Logger = logger
		if save != "" {
			cfg.OnPublish = func(v service.Version) {
				c := *m
				c.Network = v.Network
				if err := persist.SaveModel(save, &c); err != nil {
					logger.Error("saving the model failed", "error", err)
				}
			}
		}
		var err error
		if s.svc, err = service.New(m.Network, m.Task, cfg); err != nil {
			return nil, err
		}
	}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, _ *http.Request) {
		reply(w, http.StatusOK, map[string]string{"status": "ok"})
	})
	mux.HandleFunc("GET /model", s.info)
	mux.HandleFunc("POST /predict", s.predict)
	mux.HandleFunc("POST /explain", s.explain)
	if s.svc != nil {
		mux.HandleFunc("POST /feedback", s.feedback)
		mux.HandleFunc("GET /stats", func(w http.ResponseWriter, _ *http.Request) { reply(w, http.StatusOK, s.svc.Stats()) })
	}
	return mux, nil
}

func (s *server) info(w http.ResponseWriter, _ *http.Request) {
	reply(w, http.StatusOK, map[string]any{
		"task": s.m.Task.String(), "target": s.m.Target, "columns": s.m.Columns,
		"labels": s.m.Labels(), "learner": s.m.Learner().String(), "learning": s.svc != nil, "anomaly": s.det != nil,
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
	p, err := s.m.Predict(r)
	if err != nil {
		return prediction{Error: err.Error()}, http.StatusBadRequest
	}
	var out prediction
	if s.m.Task == nn.Regression {
		out.Value = &p.Value
		if p.Interval != nil {
			out.Low, out.High = &p.Interval.Low, &p.Interval.High
		}
	} else {
		out.Label, out.Scores = p.Label, p.Scores
	}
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
// network.
func (s *server) current() *model.Model {
	if s.svc == nil {
		return s.m
	}
	c := *s.m
	c.Network = s.svc.Live().Network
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
