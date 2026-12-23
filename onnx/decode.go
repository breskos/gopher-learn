package onnx

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
)

// A minimal protocol buffers decoder for the parts of the ONNX messages the
// reader needs. Unknown fields are skipped, as protocol buffers require, so
// files from newer ONNX versions decode as long as the fields used here keep
// their meaning. Field numbers follow onnx.proto.

// wire is a protocol buffers message being decoded.
type wire struct {
	b   []byte
	err error
}

var errTruncated = errors.New("truncated or malformed protocol buffer")

func (w *wire) fail(err error) {
	if w.err == nil {
		w.err = err
	}
	w.b = nil
}

func (w *wire) uvarint() uint64 {
	v, n := binary.Uvarint(w.b)
	if n <= 0 {
		w.fail(errTruncated)
		return 0
	}
	w.b = w.b[n:]
	return v
}

// next returns the next field number and wire type; ok is false at the end
// of the message or after an error.
func (w *wire) next() (field int, typ int, ok bool) {
	if len(w.b) == 0 || w.err != nil {
		return 0, 0, false
	}
	t := w.uvarint()
	if w.err != nil {
		return 0, 0, false
	}
	field, typ = int(t>>3), int(t&7)
	if field <= 0 || t>>3 > math.MaxInt32 {
		w.fail(errTruncated)
		return 0, 0, false
	}
	return field, typ, true
}

// bytes reads a length-delimited value.
func (w *wire) bytes() []byte {
	n := w.uvarint()
	if w.err != nil {
		return nil
	}
	if n > uint64(len(w.b)) {
		w.fail(errTruncated)
		return nil
	}
	v := w.b[:n:n]
	w.b = w.b[n:]
	return v
}

func (w *wire) fixed32() uint32 {
	if len(w.b) < 4 {
		w.fail(errTruncated)
		return 0
	}
	v := binary.LittleEndian.Uint32(w.b)
	w.b = w.b[4:]
	return v
}

func (w *wire) fixed64() uint64 {
	if len(w.b) < 8 {
		w.fail(errTruncated)
		return 0
	}
	v := binary.LittleEndian.Uint64(w.b)
	w.b = w.b[8:]
	return v
}

// skip skips a value of the given wire type.
func (w *wire) skip(typ int) {
	switch typ {
	case 0:
		w.uvarint()
	case 1:
		w.fixed64()
	case 2:
		w.bytes()
	case 5:
		w.fixed32()
	default: // groups (3, 4) are not used by ONNX
		w.fail(errTruncated)
	}
}

// expect checks the wire type of a field; on a mismatch the message is
// malformed.
func (w *wire) expect(typ, want int) bool {
	if typ != want {
		w.fail(errTruncated)
		return false
	}
	return true
}

func (w *wire) str(typ int) string {
	if !w.expect(typ, 2) {
		return ""
	}
	return string(w.bytes())
}

func (w *wire) int(typ int) int64 {
	if !w.expect(typ, 0) {
		return 0
	}
	return int64(w.uvarint())
}

// ints appends a repeated int64 field, packed or not.
func (w *wire) ints(typ int, to []int64) []int64 {
	switch typ {
	case 0:
		return append(to, int64(w.uvarint()))
	case 2:
		p := wire{b: w.bytes()}
		for len(p.b) > 0 && p.err == nil {
			to = append(to, int64(p.uvarint()))
		}
		if p.err != nil {
			w.fail(p.err)
		}
		return to
	}
	w.fail(errTruncated)
	return to
}

// floats appends a repeated float field, packed or not.
func (w *wire) floats(typ int, to []float64) []float64 {
	switch typ {
	case 5:
		return append(to, float64(math.Float32frombits(w.fixed32())))
	case 2:
		p := w.bytes()
		if len(p)%4 != 0 {
			w.fail(errTruncated)
			return to
		}
		for i := 0; i < len(p); i += 4 {
			to = append(to, float64(math.Float32frombits(binary.LittleEndian.Uint32(p[i:]))))
		}
		return to
	}
	w.fail(errTruncated)
	return to
}

// doubles appends a repeated double field, packed or not.
func (w *wire) doubles(typ int, to []float64) []float64 {
	switch typ {
	case 1:
		return append(to, math.Float64frombits(w.fixed64()))
	case 2:
		p := w.bytes()
		if len(p)%8 != 0 {
			w.fail(errTruncated)
			return to
		}
		for i := 0; i < len(p); i += 8 {
			to = append(to, math.Float64frombits(binary.LittleEndian.Uint64(p[i:])))
		}
		return to
	}
	w.fail(errTruncated)
	return to
}

// The decoded messages.

type modelProto struct {
	irVersion int64
	producer  string
	version   string // producer version
	opsets    map[string]int64
	graph     *graphProto
	meta      map[string]string
}

type graphProto struct {
	name    string
	nodes   []*nodeProto
	inits   []*tensorProto
	inputs  []valueInfoProto
	outputs []valueInfoProto
	sparse  bool // the graph has sparse initializers
}

type nodeProto struct {
	name    string
	op      string
	domain  string
	inputs  []string
	outputs []string
	attrs   map[string]*attrProto
}

// attrProto is a node attribute. The float lists are float64 so that the
// float and double variants of an attribute read alike.
type attrProto struct {
	name    string
	typ     int64
	f       float64
	i       int64
	s       string
	t       *tensorProto
	floats  []float64
	ints    []int64
	strings []string
	graph   bool // the attribute holds a subgraph
}

type tensorProto struct {
	name     string
	dims     []int64
	dataType int64
	floats   []float64 // float, double and half-precision values
	ints     []int64   // integer and boolean values
	strings  []string
	raw      []byte
	external bool
	segment  bool
}

type valueInfoProto struct {
	name  string
	elem  int64   // element type of a tensor; 0 for other types
	shape []int64 // -1 for a symbolic or unknown dimension; nil if unknown
	kind  string  // "tensor", "sequence", "map" or "other"
}

// Tensor element types (TensorProto.DataType).
const (
	typeUint8    = 2
	typeInt8     = 3
	typeUint16   = 4
	typeInt16    = 5
	typeInt32    = 6
	typeString   = 8
	typeBool     = 9
	typeFloat16  = 10
	typeDouble   = 11
	typeUint32   = 12
	typeUint64   = 13
	typeBfloat16 = 16
)

var typeNames = map[int64]string{
	typeFloat: "float", typeUint8: "uint8", typeInt8: "int8", typeUint16: "uint16", typeInt16: "int16",
	typeInt32: "int32", typeInt64: "int64", typeString: "string", typeBool: "bool", typeFloat16: "float16",
	typeDouble: "double", typeUint32: "uint32", typeUint64: "uint64", typeBfloat16: "bfloat16",
}

func typeName(t int64) string {
	if s, ok := typeNames[t]; ok {
		return s
	}
	return fmt.Sprintf("type %d", t)
}

func pbModel(b []byte) (*modelProto, error) {
	w := wire{b: b}
	m := &modelProto{opsets: map[string]int64{}, meta: map[string]string{}}
	for {
		f, t, ok := w.next()
		if !ok {
			break
		}
		switch f {
		case 1:
			m.irVersion = w.int(t)
		case 2:
			m.producer = w.str(t)
		case 3:
			m.version = w.str(t)
		case 7:
			if w.expect(t, 2) {
				g, err := pbGraph(w.bytes())
				if err != nil {
					return nil, err
				}
				m.graph = g
			}
		case 8:
			if !w.expect(t, 2) {
				break
			}
			o := wire{b: w.bytes()}
			domain, version := "", int64(0)
			for {
				f, t, ok := o.next()
				if !ok {
					break
				}
				switch f {
				case 1:
					domain = o.str(t)
				case 2:
					version = o.int(t)
				default:
					o.skip(t)
				}
			}
			if o.err != nil {
				return nil, o.err
			}
			if domain == "ai.onnx" {
				domain = ""
			}
			m.opsets[domain] = version
		case 14:
			if !w.expect(t, 2) {
				break
			}
			e := wire{b: w.bytes()}
			var key, value string
			for {
				f, t, ok := e.next()
				if !ok {
					break
				}
				switch f {
				case 1:
					key = e.str(t)
				case 2:
					value = e.str(t)
				default:
					e.skip(t)
				}
			}
			if e.err != nil {
				return nil, e.err
			}
			m.meta[key] = value
		default:
			w.skip(t)
		}
	}
	if w.err != nil {
		return nil, w.err
	}
	return m, nil
}

func pbGraph(b []byte) (*graphProto, error) {
	w := wire{b: b}
	g := &graphProto{}
	for {
		f, t, ok := w.next()
		if !ok {
			break
		}
		switch f {
		case 1:
			if w.expect(t, 2) {
				n, err := pbNode(w.bytes())
				if err != nil {
					return nil, err
				}
				g.nodes = append(g.nodes, n)
			}
		case 2:
			g.name = w.str(t)
		case 5:
			if w.expect(t, 2) {
				tp, err := pbTensor(w.bytes())
				if err != nil {
					return nil, err
				}
				g.inits = append(g.inits, tp)
			}
		case 11, 12:
			if w.expect(t, 2) {
				v, err := pbValueInfo(w.bytes())
				if err != nil {
					return nil, err
				}
				if f == 11 {
					g.inputs = append(g.inputs, v)
				} else {
					g.outputs = append(g.outputs, v)
				}
			}
		case 15:
			g.sparse = true
			w.skip(t)
		default:
			w.skip(t)
		}
	}
	return g, w.err
}

func pbNode(b []byte) (*nodeProto, error) {
	w := wire{b: b}
	n := &nodeProto{attrs: map[string]*attrProto{}}
	for {
		f, t, ok := w.next()
		if !ok {
			break
		}
		switch f {
		case 1:
			n.inputs = append(n.inputs, w.str(t))
		case 2:
			n.outputs = append(n.outputs, w.str(t))
		case 3:
			n.name = w.str(t)
		case 4:
			n.op = w.str(t)
		case 5:
			if w.expect(t, 2) {
				a, err := pbAttr(w.bytes())
				if err != nil {
					return nil, err
				}
				n.attrs[a.name] = a
			}
		case 7:
			n.domain = w.str(t)
		default:
			w.skip(t)
		}
	}
	if n.domain == "ai.onnx" {
		n.domain = ""
	}
	return n, w.err
}

func pbAttr(b []byte) (*attrProto, error) {
	w := wire{b: b}
	a := &attrProto{}
	for {
		f, t, ok := w.next()
		if !ok {
			break
		}
		switch f {
		case 1:
			a.name = w.str(t)
		case 2:
			if w.expect(t, 5) {
				a.f = float64(math.Float32frombits(w.fixed32()))
			}
		case 3:
			a.i = w.int(t)
		case 4:
			if w.expect(t, 2) {
				a.s = string(w.bytes())
			}
		case 5:
			if w.expect(t, 2) {
				tp, err := pbTensor(w.bytes())
				if err != nil {
					return nil, err
				}
				a.t = tp
			}
		case 6, 11:
			a.graph = true
			w.skip(t)
		case 7:
			a.floats = w.floats(t, a.floats)
		case 8:
			a.ints = w.ints(t, a.ints)
		case 9:
			if w.expect(t, 2) {
				a.strings = append(a.strings, string(w.bytes()))
			}
		case 20:
			a.typ = w.int(t)
		default:
			w.skip(t)
		}
	}
	return a, w.err
}

func pbTensor(b []byte) (*tensorProto, error) {
	w := wire{b: b}
	tp := &tensorProto{dataType: typeFloat}
	for {
		f, t, ok := w.next()
		if !ok {
			break
		}
		switch f {
		case 1:
			tp.dims = w.ints(t, tp.dims)
		case 2:
			tp.dataType = w.int(t)
		case 3:
			tp.segment = true
			w.skip(t)
		case 4:
			tp.floats = w.floats(t, tp.floats)
		case 5, 7, 11: // int32_data, int64_data, uint64_data
			tp.ints = w.ints(t, tp.ints)
		case 6:
			if w.expect(t, 2) {
				tp.strings = append(tp.strings, string(w.bytes()))
			}
		case 8:
			tp.name = w.str(t)
		case 9:
			if w.expect(t, 2) {
				tp.raw = w.bytes()
			}
		case 10:
			tp.floats = w.doubles(t, tp.floats)
		case 13:
			tp.external = true
			w.skip(t)
		case 14:
			if w.int(t) == 1 {
				tp.external = true
			}
		default:
			w.skip(t)
		}
	}
	return tp, w.err
}

func pbValueInfo(b []byte) (valueInfoProto, error) {
	w := wire{b: b}
	v := valueInfoProto{kind: "other"}
	for {
		f, t, ok := w.next()
		if !ok {
			break
		}
		switch f {
		case 1:
			v.name = w.str(t)
		case 2:
			if !w.expect(t, 2) {
				break
			}
			tw := wire{b: w.bytes()}
			for {
				f, t, ok := tw.next()
				if !ok {
					break
				}
				switch f {
				case 1:
					v.kind = "tensor"
					if tw.expect(t, 2) {
						pbTensorType(&tw, tw.bytes(), &v)
					}
				case 4:
					v.kind = "sequence"
					tw.skip(t)
				case 5:
					v.kind = "map"
					tw.skip(t)
				default:
					tw.skip(t)
				}
			}
			if tw.err != nil {
				return v, tw.err
			}
		default:
			w.skip(t)
		}
	}
	return v, w.err
}

func pbTensorType(parent *wire, b []byte, v *valueInfoProto) {
	w := wire{b: b}
	for {
		f, t, ok := w.next()
		if !ok {
			break
		}
		switch f {
		case 1:
			v.elem = w.int(t)
		case 2:
			if !w.expect(t, 2) {
				break
			}
			v.shape = []int64{}
			s := wire{b: w.bytes()}
			for {
				f, t, ok := s.next()
				if !ok {
					break
				}
				if f != 1 || !s.expect(t, 2) {
					s.skip(t)
					continue
				}
				d := wire{b: s.bytes()}
				size := int64(-1)
				for {
					f, t, ok := d.next()
					if !ok {
						break
					}
					if f == 1 {
						size = d.int(t)
					} else {
						d.skip(t)
					}
				}
				if d.err != nil {
					s.fail(d.err)
				}
				v.shape = append(v.shape, size)
			}
			if s.err != nil {
				w.fail(s.err)
			}
		default:
			w.skip(t)
		}
	}
	if w.err != nil {
		parent.fail(w.err)
	}
}

// values returns the elements of a numeric tensor as float64, checking
// that their number matches the dimensions.
func (tp *tensorProto) values() ([]float64, error) {
	if tp.external {
		return nil, fmt.Errorf("tensor %q is stored in an external file; save the model with all tensors inside the file", tp.name)
	}
	if tp.segment {
		return nil, fmt.Errorf("tensor %q is segmented", tp.name)
	}
	n := int64(1)
	for _, d := range tp.dims {
		if d < 0 || d > 1<<40 || n > (1<<40)/max(d, 1) {
			return nil, fmt.Errorf("tensor %q has invalid dimensions %v", tp.name, tp.dims)
		}
		n *= d
	}
	var out []float64
	switch {
	case tp.raw != nil:
		size := map[int64]int{typeFloat: 4, typeDouble: 8, typeFloat16: 2, typeBfloat16: 2,
			typeInt64: 8, typeInt32: 4, typeInt16: 2, typeInt8: 1, typeUint8: 1, typeUint16: 2, typeUint32: 4, typeUint64: 8, typeBool: 1}[tp.dataType]
		if size == 0 {
			return nil, fmt.Errorf("tensor %q has unsupported element type %s", tp.name, typeName(tp.dataType))
		}
		if int64(len(tp.raw)) != n*int64(size) {
			return nil, fmt.Errorf("tensor %q holds %d bytes for %d values of %s", tp.name, len(tp.raw), n, typeName(tp.dataType))
		}
		out = make([]float64, n)
		r := tp.raw
		for i := range out {
			p := r[i*size:]
			switch tp.dataType {
			case typeFloat:
				out[i] = float64(math.Float32frombits(binary.LittleEndian.Uint32(p)))
			case typeDouble:
				out[i] = math.Float64frombits(binary.LittleEndian.Uint64(p))
			case typeFloat16:
				out[i] = half(binary.LittleEndian.Uint16(p))
			case typeBfloat16:
				out[i] = float64(math.Float32frombits(uint32(binary.LittleEndian.Uint16(p)) << 16))
			case typeInt64:
				out[i] = float64(int64(binary.LittleEndian.Uint64(p)))
			case typeUint64:
				out[i] = float64(binary.LittleEndian.Uint64(p))
			case typeInt32:
				out[i] = float64(int32(binary.LittleEndian.Uint32(p)))
			case typeUint32:
				out[i] = float64(binary.LittleEndian.Uint32(p))
			case typeInt16:
				out[i] = float64(int16(binary.LittleEndian.Uint16(p)))
			case typeUint16:
				out[i] = float64(binary.LittleEndian.Uint16(p))
			case typeInt8:
				out[i] = float64(int8(p[0]))
			case typeUint8, typeBool:
				out[i] = float64(p[0])
			}
		}
	case tp.dataType == typeFloat || tp.dataType == typeDouble:
		out = tp.floats
	case tp.dataType == typeFloat16 || tp.dataType == typeBfloat16:
		// Half-precision values are stored in int32_data, one per element.
		out = make([]float64, len(tp.ints))
		for i, v := range tp.ints {
			if tp.dataType == typeFloat16 {
				out[i] = half(uint16(v))
			} else {
				out[i] = float64(math.Float32frombits(uint32(uint16(v)) << 16))
			}
		}
	case tp.dataType == typeInt64 || tp.dataType == typeInt32 || tp.dataType == typeInt16 || tp.dataType == typeInt8 ||
		tp.dataType == typeUint8 || tp.dataType == typeUint16 || tp.dataType == typeUint32 || tp.dataType == typeUint64 || tp.dataType == typeBool:
		out = make([]float64, len(tp.ints))
		for i, v := range tp.ints {
			if tp.dataType == typeInt32 {
				v = int64(int32(v)) // int32_data holds negative values as 64-bit varints, too
			}
			out[i] = float64(v)
		}
	default:
		return nil, fmt.Errorf("tensor %q has unsupported element type %s", tp.name, typeName(tp.dataType))
	}
	if int64(len(out)) != n {
		return nil, fmt.Errorf("tensor %q holds %d values for the dimensions %v", tp.name, len(out), tp.dims)
	}
	if out == nil {
		out = []float64{}
	}
	return out, nil
}

// half converts an IEEE 754 half-precision number.
func half(h uint16) float64 {
	sign := 1.0
	if h&0x8000 != 0 {
		sign = -1
	}
	exp := int(h>>10) & 0x1f
	frac := float64(h & 0x3ff)
	switch exp {
	case 0:
		return sign * math.Ldexp(frac, -24)
	case 0x1f:
		if frac == 0 {
			return math.Inf(int(sign))
		}
		return math.NaN()
	}
	return sign * math.Ldexp(1+frac/1024, exp-15)
}
