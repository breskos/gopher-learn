package onnx

import (
	"encoding/binary"
	"math"
)

// A minimal protocol buffers encoder for the ONNX messages, so the package
// needs no dependency. Field numbers follow onnx.proto (IR version 8).

type buf []byte

func (b *buf) varint(v uint64) {
	*b = binary.AppendUvarint(*b, v)
}

func (b *buf) tag(field, wire int) { b.varint(uint64(field<<3 | wire)) }

// int writes a varint field (wire type 0).
func (b *buf) int(field int, v int64) {
	b.tag(field, 0)
	b.varint(uint64(v))
}

// bytes writes a length-delimited field (wire type 2).
func (b *buf) bytes(field int, v []byte) {
	b.tag(field, 2)
	b.varint(uint64(len(v)))
	*b = append(*b, v...)
}

func (b *buf) string(field int, s string) { b.bytes(field, []byte(s)) }

// message writes a nested message.
func (b *buf) message(field int, m buf) { b.bytes(field, m) }

// float32 writes a fixed32 field (wire type 5).
func (b *buf) float32(field int, v float32) {
	b.tag(field, 5)
	*b = binary.LittleEndian.AppendUint32(*b, math.Float32bits(v))
}

// packedInts writes a packed repeated int64 field.
func (b *buf) packedInts(field int, vs []int64) {
	var p buf
	for _, v := range vs {
		p.varint(uint64(v))
	}
	b.bytes(field, p)
}

// packedFloats writes a packed repeated float field.
func (b *buf) packedFloats(field int, vs []float32) {
	p := make([]byte, 0, 4*len(vs))
	for _, v := range vs {
		p = binary.LittleEndian.AppendUint32(p, math.Float32bits(v))
	}
	b.bytes(field, p)
}

// ONNX enums.
const (
	typeFloat = 1 // TensorProto.FLOAT
	typeInt64 = 7 // TensorProto.INT64

	attrFloat   = 1
	attrInt     = 2
	attrString  = 3
	attrFloats  = 6
	attrInts    = 7
	attrStrings = 8
)

// tensor is a constant float or int64 tensor (an initializer).
type tensor struct {
	name   string
	dims   []int64
	floats []float32
	ints   []int64
}

func (t tensor) encode() buf {
	var b buf
	b.packedInts(1, t.dims)
	if t.ints != nil {
		b.int(2, typeInt64)
		b.packedInts(7, t.ints)
	} else {
		b.int(2, typeFloat)
		b.packedFloats(4, t.floats)
	}
	b.string(8, t.name)
	return b
}

// attr is a node attribute.
type attr struct {
	name    string
	kind    int
	f       float32
	i       int64
	s       string
	floats  []float32
	ints    []int64
	strings []string
}

func (a attr) encode() buf {
	var b buf
	b.string(1, a.name)
	switch a.kind {
	case attrFloat:
		b.float32(2, a.f)
	case attrInt:
		b.int(3, a.i)
	case attrString:
		b.string(4, a.s)
	case attrFloats:
		b.packedFloats(7, a.floats)
	case attrInts:
		b.packedInts(8, a.ints)
	case attrStrings:
		for _, s := range a.strings {
			b.string(9, s)
		}
	}
	b.int(20, int64(a.kind))
	return b
}

// node is an operator in the graph.
type node struct {
	op      string
	domain  string
	inputs  []string
	outputs []string
	attrs   []attr
}

func (n node) encode(name string) buf {
	var b buf
	for _, in := range n.inputs {
		b.string(1, in)
	}
	for _, out := range n.outputs {
		b.string(2, out)
	}
	b.string(3, name)
	b.string(4, n.op)
	for _, a := range n.attrs {
		b.message(5, a.encode())
	}
	if n.domain != "" {
		b.string(7, n.domain)
	}
	return b
}

// valueInfo describes a graph input or output: a tensor with a dynamic
// batch dimension "N" and fixed other dimensions.
type valueInfo struct {
	name  string
	elem  int
	width int64 // 0: one-dimensional [N]
}

func (v valueInfo) encode() buf {
	var shape buf
	var batch buf
	batch.string(2, "N")
	shape.message(1, batch)
	if v.width > 0 {
		var dim buf
		dim.int(1, v.width)
		shape.message(1, dim)
	}
	var tt buf
	tt.int(1, int64(v.elem))
	tt.message(2, shape)
	var tp buf
	tp.message(1, tt)
	var b buf
	b.string(1, v.name)
	b.message(2, tp)
	return b
}
