package encoders

import (
	"encoding/json"
	"fmt"
	"testing"
)

func TestTags(t *testing.T) {
	in := NewInput(String)
	for _, s := range []string{"Machine Learning; Go", "go;web", "web", "", "go ; ; machine-learning"} {
		in.AddString(s)
	}
	m := &TagsModel{}
	if err := m.Fit(in, DefaultConfig()); err != nil {
		t.Fatal(err)
	}
	if m.Separator != ";" || fmt.Sprint(m.Tags) != "[machine learning go web]" {
		t.Fatalf("fitted %q %v", m.Separator, m.Tags)
	}
	got, _ := m.Encode(Value{String: "WEB; machine learning; rust"})
	if fmt.Sprint(got) != "[1 0 1]" {
		t.Fatalf("encode %v", got)
	}
	b, _ := json.Marshal(m)
	var back TagsModel
	if err := json.Unmarshal(b, &back); err != nil {
		t.Fatal(err)
	}
	if got, _ := back.Encode(Value{String: "go"}); fmt.Sprint(got) != "[0 1 0]" {
		t.Fatalf("decoded %v", got)
	}
	if _, err := (&TagsModel{}).Encode(Value{String: "x"}); err == nil {
		t.Error("unfitted model encoded")
	}
	if err := (&TagsModel{}).Fit(NewInput(String), DefaultConfig()); err == nil {
		t.Error("fit without values")
	}
	// a column without separators still fits, with one tag per value
	plain := NewInput(String)
	plain.AddString("a b")
	if err := m.Fit(plain, DefaultConfig()); err != nil || m.Separator != ";" || m.Dimensions() != 1 {
		t.Fatalf("plain: %v %q %d", err, m.Separator, m.Dimensions())
	}
	bad := TagsModel{}
	if err := json.Unmarshal([]byte(`{"tags":3}`), &bad); err == nil {
		t.Error("bad JSON decoded")
	}
}

func TestLooksLikeTags(t *testing.T) {
	for _, c := range []struct {
		values []string
		want   bool
	}{
		{[]string{"go;ml", "ml", "go;web", "web;ml", "go"}, true},
		{[]string{"go|ml", "ml", "go|web", "web|ml"}, true},
		{[]string{"action, comedy", "drama", "comedy, drama", "action"}, true},
		{[]string{"machine learning; data science", "data science", "machine learning", "statistics; data science"}, true},
		// one value with a separator, all different parts, long phrases,
		// no separator at all
		{[]string{"go;ml", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k"}, false},
		{[]string{"Berlin, Germany", "Paris, France"}, false},
		{[]string{"great product, fast shipping and very friendly support", "bad, would not buy again from this shop"}, false},
		{[]string{"red", "blue"}, false},
		{[]string{"", " "}, false},
	} {
		if got := LooksLikeTags(c.values); got != c.want {
			t.Errorf("%q: %v", c.values, got)
		}
	}
	in := NewInput(String)
	for _, s := range []string{"go;ml", "ml", "go;web", "web;ml"} {
		in.AddString(s)
	}
	e := New("t")
	if err := e.Scan("x", in, Automatic); err != nil || e.Dimensions["x"].Type != StringTags {
		t.Fatalf("scan picked %v, %v", e.Dimensions["x"].Type, err)
	}
}
