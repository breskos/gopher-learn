package main

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

func TestScore(t *testing.T) {
	path := filepath.Join(t.TempDir(), "m.json")
	m, err := loadOrTrain(path)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := loadOrTrain(path); err != nil { // the second start loads the saved model
		t.Fatal(err)
	}
	h := newHandler(m)
	post := func(body string) *httptest.ResponseRecorder {
		w := httptest.NewRecorder()
		h.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/score", strings.NewReader(body)))
		return w
	}
	risk := func(body string) score {
		t.Helper()
		w := post(body)
		if w.Code != http.StatusOK {
			t.Fatalf("%d %s", w.Code, w.Body)
		}
		var s score
		if err := json.Unmarshal(w.Body.Bytes(), &s); err != nil {
			t.Fatal(err)
		}
		return s
	}
	safe := risk(`{"amount":"23.50","hour":"14","country":"de","new_device":"no","attempts":"1","account_days":"1800"}`)
	risky := risk(`{"amount":"480","hour":"3","country":"ng","new_device":"yes","attempts":"3","account_days":"12"}`)
	if safe.Risk >= risky.Risk || risky.Risk < 0.2 {
		t.Fatalf("risk %v for the safe payment, %v for the risky one", safe.Risk, risky.Risk)
	}
	if len(risky.Reasons) != 3 || risky.Reasons[0].Effect <= 0 {
		t.Fatalf("reasons %+v", risky.Reasons)
	}
	if w := post(`{"amount":"lots"}`); w.Code != http.StatusUnprocessableEntity {
		t.Fatalf("bad value: %d", w.Code)
	}
	if w := post(`[1,2]`); w.Code != http.StatusBadRequest {
		t.Fatalf("bad body: %d", w.Code)
	}
	// the handler serves requests at the same time; run with -race
	var wg sync.WaitGroup
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if w := post(`{"amount":"480","hour":"3","country":"ng","new_device":"yes","attempts":"3","account_days":"12"}`); w.Code != http.StatusOK {
				t.Errorf("%d %s", w.Code, w.Body)
			}
		}()
	}
	wg.Wait()
	var out strings.Builder
	if err := runDemo(&out, h); err != nil || strings.Count(out.String(), "POST") != 3 {
		t.Fatalf("%v\n%s", err, out.String())
	}
}
