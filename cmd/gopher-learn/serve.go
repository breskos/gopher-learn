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
	pos, err := parse(fs, args, 1)
	if err != nil {
		return err
	}
	m, err := persist.LoadModel(pos[0])
	if err != nil {
		return err
	}
	h, err := newServer(m, *learn, *save, *holdout, slog.New(slog.NewTextHandler(stderr, nil)))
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
}

func newServer(m *model.Model, learn bool, save string, holdout int, logger *slog.Logger) (http.Handler, error) {
	s := &server{m: m}
	if learn {
		if m.Network == nil {
			return nil, fmt.Errorf("-learn needs a network model; %v models cannot learn online", m.Learner())
		}
		if m.Intervals != nil {
			return nil, errors.New("-learn does not support models with intervals yet")
		}
		cfg := service.DefaultConfig()
		cfg.TargetScaler = m.TargetScaler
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
	if s.svc != nil {
		mux.HandleFunc("POST /feedback", s.feedback)
		mux.HandleFunc("GET /stats", func(w http.ResponseWriter, _ *http.Request) { reply(w, http.StatusOK, s.svc.Stats()) })
	}
	return mux, nil
}

func (s *server) info(w http.ResponseWriter, _ *http.Request) {
	reply(w, http.StatusOK, map[string]any{
		"task": s.m.Task.String(), "target": s.m.Target, "columns": s.m.Columns,
		"labels": s.m.Labels(), "learner": s.m.Learner().String(), "learning": s.svc != nil,
	})
}

// prediction is the answer for one record.
type prediction struct {
	ID      string             `json:"id,omitempty"`
	Label   string             `json:"label,omitempty"`
	Scores  map[string]float64 `json:"scores,omitempty"`
	Value   *float64           `json:"value,omitempty"`
	Version int                `json:"version,omitempty"`
	Error   string             `json:"error,omitempty"`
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
	if s.m.Task == nn.Regression {
		return prediction{Value: &p.Value}, http.StatusOK
	}
	return prediction{Label: p.Label, Scores: p.Scores}, http.StatusOK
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
