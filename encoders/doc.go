/*
Package encoders turns raw inputs, strings and float slices, into feature
vectors: dictionaries, words, tags, character n-grams, TF-IDF, the hashing
trick, category codes and the reduction of redundant measurements.

An [Encoder] holds one fitted encoding per named input, so a text field, a
tag list and a list of measurements can share one encoder. Collect sample
values in an [Input], let [Encoder.Fit] choose and learn the encoding, then
encode new values:

	enc := encoders.New("tickets")
	in := encoders.NewInput(encoders.String)
	for _, q := range questions {
		in.AddString(q)
	}
	if err := enc.Fit("question", in); err != nil { // chooses the encoding from the data
		return err
	}
	_ = enc.Explain(os.Stdout) // which encoding every input got, and how many features

	vector, err := enc.EncodeString("question", "Wie wird das Wetter morgen?")

[github.com/breskos/gopher-learn/model] and [github.com/breskos/gopher-learn/auto]
use this package for the text columns of raw records; use it directly when
you build feature vectors yourself.

# Encodings

	Type                   Input   Features
	StringDictionary       string  one-hot over the distinct strings
	StringSplitDictionary  string  multi-hot over the distinct words
	StringTags             string  multi-hot over the tags of lists such as "go; machine learning"
	StringNGrams           string  multi-hot over the most frequent character n-grams
	StringTFIDF            string  word counts weighted by rarity, unit length
	StringHashing          string  the hashing trick: a fixed number of features, no vocabulary
	FloatExact             floats  the values unchanged
	FloatCategories        floats  one-hot per position for numbers that are category codes
	FloatReducer           floats  drops constant and strongly correlated positions

Strings are normalized first: lowercased, and every run of characters that are
not letters or digits becomes one space; umlauts and other letters are kept.
A string, word, tag or n-gram that was not seen in fitting encodes to zeros,
so an encoder never fails on new values.

# Choosing an encoding

[Encoder.Scan] fixes the encoding of an input: a [Type], or [Automatic] to
decide from the data. [Encoder.Fit] scans automatically when the input was
not scanned. For floats, Automatic takes [FloatExact]. For strings it takes,
in this order, [StringTags] when the values look like tag lists
([LooksLikeTags]), [StringDictionary] for few short distinct values,
[StringSplitDictionary] for a small vocabulary, [StringNGrams] for short
strings and [Config.DefaultStringEncoder] otherwise. The limits are fields of
[Config]; change them on Encoder.Config before Scan and Fit.

Automatic never picks [StringHashing], [StringTFIDF] or [FloatCategories];
choose them with Scan. [github.com/breskos/gopher-learn/auto] compares the
string encodings by cross-validation instead of using the heuristic.

# Streams

[StringHashing] suits data that keeps arriving: its size never changes and new
words are encoded without refitting. The vocabulary of the other encodings is
fixed by Fit.

# Saving

Encoders, including the fitted models, serialize to JSON; save them with
persist.SaveEncoder (see [github.com/breskos/gopher-learn/persist]). [NewModel]
creates an empty model of a type, for example to fit one outside an Encoder.
*/
package encoders
