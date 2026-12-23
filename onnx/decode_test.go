package onnx

import (
	"encoding/binary"
	"math"
	"slices"
	"testing"
)

// TestTensorValues decodes tensors of every element type in every
// encoding the readers accept.
func TestTensorValues(t *testing.T) {
	enc := func(fn func(b *buf)) []byte {
		var b buf
		fn(&b)
		return b
	}
	raw := func(elem int64, dims []int64, data []byte) []byte {
		return enc(func(b *buf) { b.packedInts(1, dims); b.int(2, elem); b.bytes(9, data) })
	}
	le := binary.LittleEndian
	for _, c := range []struct {
		name string
		b    []byte
		want []float64
	}{
		{"float unpacked", enc(func(b *buf) {
			b.int(1, 2)
			b.int(2, typeFloat)
			b.float32(4, 1.5)
			b.float32(4, -2)
		}), []float64{1.5, -2}},
		{"double unpacked", enc(func(b *buf) {
			b.int(1, 2)
			b.int(2, typeDouble)
			for _, v := range []float64{0.1, -3} {
				b.tag(10, 1)
				*b = le.AppendUint64(*b, math.Float64bits(v))
			}
		}), []float64{0.1, -3}},
		{"int64 unpacked", enc(func(b *buf) { b.int(1, 3); b.int(2, typeInt64); b.int(7, 4); b.int(7, -5); b.int(7, 6) }), []float64{4, -5, 6}},
		{"int32 negative", enc(func(b *buf) { b.int(1, 1); b.int(2, typeInt32); b.int(5, -7) }), []float64{-7}},
		{"float16 in int32_data", enc(func(b *buf) { b.int(1, 2); b.int(2, typeFloat16); b.packedInts(5, []int64{0x3c00, 0xc000}) }), []float64{1, -2}},
		{"bfloat16 in int32_data", enc(func(b *buf) { b.int(1, 1); b.int(2, typeBfloat16); b.packedInts(5, []int64{0x3f80}) }), []float64{1}},
		{"bool", enc(func(b *buf) { b.int(1, 2); b.int(2, typeBool); b.packedInts(5, []int64{1, 0}) }), []float64{1, 0}},
		{"scalar", enc(func(b *buf) { b.int(2, typeFloat); b.packedFloats(4, []float32{3}) }), []float64{3}},
		{"empty", enc(func(b *buf) { b.int(1, 0); b.int(2, typeFloat) }), []float64{}},
		{"raw int8", raw(typeInt8, []int64{2}, []byte{0xff, 3}), []float64{-1, 3}},
		{"raw uint8", raw(typeUint8, []int64{2}, []byte{0xff, 3}), []float64{255, 3}},
		{"raw int16", raw(typeInt16, []int64{1}, le.AppendUint16(nil, 0xfffe)), []float64{-2}},
		{"raw uint16", raw(typeUint16, []int64{1}, le.AppendUint16(nil, 0xfffe)), []float64{65534}},
		{"raw int32", raw(typeInt32, []int64{1}, le.AppendUint32(nil, 0xfffffffd)), []float64{-3}},
		{"raw uint32", raw(typeUint32, []int64{1}, le.AppendUint32(nil, 7)), []float64{7}},
		{"raw int64", raw(typeInt64, []int64{1}, le.AppendUint64(nil, math.MaxUint64)), []float64{-1}},
		{"raw uint64", raw(typeUint64, []int64{1}, le.AppendUint64(nil, 9)), []float64{9}},
		{"raw bool", raw(typeBool, []int64{1}, []byte{1}), []float64{1}},
		{"raw bfloat16", raw(typeBfloat16, []int64{1}, le.AppendUint16(nil, 0xc000)), []float64{-2}},
		{"raw float16", raw(typeFloat16, []int64{3}, le.AppendUint16(le.AppendUint16(le.AppendUint16(nil, 0x0001), 0x7c00), 0x3555)), []float64{math.Ldexp(1, -24), math.Inf(1), 0.333251953125}},
	} {
		t.Run(c.name, func(t *testing.T) {
			tp, err := pbTensor(c.b)
			if err != nil {
				t.Fatal(err)
			}
			got, err := tp.values()
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(got, c.want) {
				t.Fatalf("got %v, want %v", got, c.want)
			}
		})
	}
	for _, c := range []struct {
		name string
		b    []byte
	}{
		{"wrong count", enc(func(b *buf) { b.packedInts(1, []int64{3}); b.int(2, typeFloat); b.packedFloats(4, []float32{1}) })},
		{"raw too short", raw(typeFloat, []int64{2}, []byte{0, 0, 0, 0})},
		{"string", enc(func(b *buf) { b.int(1, 1); b.int(2, typeString); b.string(6, "a") })},
		{"raw string", raw(typeString, []int64{1}, []byte{1})},
		{"negative dims", enc(func(b *buf) { b.packedInts(1, []int64{-1}); b.int(2, typeFloat) })},
		{"huge dims", enc(func(b *buf) { b.packedInts(1, []int64{1 << 30, 1 << 30}); b.int(2, typeFloat) })},
		{"segment", enc(func(b *buf) { b.bytes(3, nil); b.int(2, typeFloat) })},
	} {
		t.Run(c.name, func(t *testing.T) {
			tp, err := pbTensor(c.b)
			if err != nil {
				return // refused when decoding
			}
			if _, err := tp.values(); err == nil {
				t.Fatal("accepted")
			}
		})
	}
	if !math.IsNaN(half(0x7e00)) || half(0x8000) != 0 || !math.Signbit(half(0x8000)) || half(0xfc00) != math.Inf(-1) {
		t.Fatal("half: NaN, -0 or -Inf")
	}
	if typeName(99) != "type 99" || typeName(typeDouble) != "double" {
		t.Fatal("typeName")
	}
}

// TestUnpackedAttributes decodes attributes with repeated fields that are
// not packed, as some writers store them.
func TestUnpackedAttributes(t *testing.T) {
	var a buf
	a.string(1, "nodes_values")
	a.float32(7, 0.5)
	a.float32(7, 1.5)
	a.int(8, 3)
	a.int(8, -4)
	a.int(20, attrFloats)
	got, err := pbAttr(a)
	if err != nil || !slices.Equal(got.floats, []float64{0.5, 1.5}) || !slices.Equal(got.ints, []int64{3, -4}) {
		t.Fatalf("%+v, %v", got, err)
	}
	for _, b := range [][]byte{
		{0x0a, 0x05, 'a'},     // string longer than the message
		{0x3d, 0x00},          // fixed32 cut off
		{0x39, 0x00},          // fixed64 cut off
		{0x42, 0x01, 0x80},    // packed varint cut off
		{0x3a, 0x03, 0, 0, 0}, // packed floats not a multiple of 4
		{0x10, 0x01, 0x1b},    // group (wire type 3)
		{0x00},                // field 0
	} {
		if _, err := pbAttr(b); err == nil {
			t.Errorf("% x: accepted", b)
		}
	}
}
