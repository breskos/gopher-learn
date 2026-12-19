package encoders

import (
	"encoding/json"
	"errors"
	"strings"
	"unicode/utf8"
)

// tagSeparators are the characters that separate tags, in the order they
// are preferred when a value holds several of them.
var tagSeparators = []string{";", "|", ","}

// TagsModel multi-hot encodes the tags of a string such as "go; ml; web":
// the string is split at Separator, every tag is normalized (lower case,
// runs of other characters than letters and digits collapsed to one space)
// and gets one dimension. Unknown tags are ignored. Unlike
// StringSplitDictionary, a tag of several words ("machine learning") stays
// one feature.
type TagsModel struct {
	// Separator splits a value into tags: ";", "|" or ",".
	Separator string `json:"separator"`
	// Tags holds the distinct normalized tags, one feature each.
	Tags []string `json:"tags"`

	lookup map[string]int
}

// tagSeparator returns the separator that occurs in the most values, or ""
// if none occurs.
func tagSeparator(in *Input) string {
	best, count := "", 0
	for _, sep := range tagSeparators {
		n := 0
		for _, v := range in.Values {
			if strings.Contains(v.String, sep) {
				n++
			}
		}
		if n > count {
			best, count = sep, n
		}
	}
	return best
}

// splitTags returns the normalized, non-empty tags of s.
func splitTags(s, sep string) []string {
	var out []string
	for _, t := range strings.Split(s, sep) {
		if t = normalize(t); t != "" {
			out = append(out, t)
		}
	}
	return out
}

// Fit implements Model.
func (m *TagsModel) Fit(in *Input, _ Config) error {
	if err := requireStrings(in); err != nil {
		return err
	}
	m.Separator = tagSeparator(in)
	if m.Separator == "" {
		m.Separator = tagSeparators[0]
	}
	m.Tags, m.lookup = nil, map[string]int{}
	for _, v := range in.Values {
		for _, t := range splitTags(v.String, m.Separator) {
			if _, ok := m.lookup[t]; !ok {
				m.lookup[t] = len(m.Tags)
				m.Tags = append(m.Tags, t)
			}
		}
	}
	return nil
}

// Encode implements Model.
func (m *TagsModel) Encode(v Value) ([]float64, error) {
	if m.Separator == "" {
		return nil, errors.New("tags model is not fitted")
	}
	out := make([]float64, len(m.Tags))
	for _, t := range splitTags(v.String, m.Separator) {
		if i, ok := m.lookup[t]; ok {
			out[i] = 1
		}
	}
	return out, nil
}

// Dimensions implements Model.
func (m *TagsModel) Dimensions() int { return len(m.Tags) }

// UnmarshalJSON decodes the model and rebuilds its lookup table.
func (m *TagsModel) UnmarshalJSON(b []byte) error {
	type plain TagsModel
	if err := json.Unmarshal(b, (*plain)(m)); err != nil {
		return err
	}
	m.lookup = indexOf(m.Tags)
	return nil
}

// maxTagWords and maxTagLength bound a tag: longer parts are phrases.
const (
	maxTagWords  = 3
	maxTagLength = 40
)

// LooksLikeTags reports whether the strings are lists of tags: at least a
// tenth of them (and two) hold a separator (; | or ,), every part is short
// (up to three words and 40 characters), and there are fewer distinct tags
// than distinct strings, so the tags repeat in different combinations.
func LooksLikeTags(values []string) bool {
	in := NewInput(String)
	for _, v := range values {
		if strings.TrimSpace(v) != "" {
			in.AddString(v)
		}
	}
	sep := tagSeparator(in)
	if sep == "" {
		return false
	}
	with := 0
	tags, uniques := map[string]bool{}, map[string]bool{}
	for _, v := range in.Values {
		if strings.Contains(v.String, sep) {
			with++
		}
		parts := splitTags(v.String, sep)
		uniques[strings.Join(parts, sep)] = true
		for _, t := range parts {
			if len(strings.Fields(t)) > maxTagWords || utf8.RuneCountInString(t) > maxTagLength {
				return false
			}
			tags[t] = true
		}
	}
	return with >= 2 && with*10 >= len(in.Values) && len(tags) < len(uniques)
}
