package persist

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/breskos/gopher-learn/anomaly"
	"github.com/breskos/gopher-learn/cluster"
	"github.com/breskos/gopher-learn/encoders"
	"github.com/breskos/gopher-learn/gbdt"
	"github.com/breskos/gopher-learn/hoeffding"
	"github.com/breskos/gopher-learn/learn"
	"github.com/breskos/gopher-learn/linear"
	"github.com/breskos/gopher-learn/model"
	"github.com/breskos/gopher-learn/nn"
	"github.com/breskos/gopher-learn/online"
	"github.com/breskos/gopher-learn/pca"
)

// Version is the current format version. Documents are written with the
// oldest version that holds them: version 3 only for networks with batch
// normalization (and the online learners and models that contain them),
// version 2 otherwise, so older releases of gopher-learn read every file
// that does not need the new version.
const Version = 3

// versionBatchNorm is the first version with batch normalization.
const versionBatchNorm = 3

const (
	kindNetwork = "network"
	kindSet     = "set"
	kindOnline  = "online"
	kindEncoder = "encoder"
	kindModel   = "model"
	kindScaler  = "scaler"

	kindRegression = "linear-regression"
	kindLogistic   = "logistic-regression"
	kindKMeans     = "kmeans"
	kindPCA        = "pca"
	kindGBDT       = "gbdt"
	kindOptimizer  = "optimizer"
	kindAnomaly    = "anomaly"
	kindForest     = "forest"
)

// minVersion is the oldest format version that can be read per kind.
var minVersion = map[string]int{
	kindNetwork: 1,
	kindSet:     1,
	kindOnline:  1,
	kindEncoder: 1,
	kindModel:   2,
	kindScaler:  2,

	kindRegression: 2,
	kindLogistic:   2,
	kindKMeans:     2,
	kindPCA:        2,
	kindGBDT:       2,
	kindOptimizer:  2,
	kindAnomaly:    2,
	kindForest:     2,
}

// ErrFormat is returned for documents of the wrong kind or an unsupported version.
var ErrFormat = errors.New("persist: unsupported format")

// ErrTooLarge is returned for documents larger than MaxDocumentSize.
var ErrTooLarge = errors.New("persist: document too large")

// MaxDocumentSize is the largest document the Read and Load functions
// accept, in bytes. It protects services that load files from untrusted
// sources from running out of memory; lower it on small devices.
var MaxDocumentSize int64 = 1 << 30

// limitedReader fails with ErrTooLarge after MaxDocumentSize bytes.
type limitedReader struct {
	r    io.Reader
	left int64
}

func (l *limitedReader) Read(p []byte) (int, error) {
	if l.left <= 0 {
		return 0, ErrTooLarge
	}
	if int64(len(p)) > l.left {
		p = p[:l.left]
	}
	n, err := l.r.Read(p)
	l.left -= int64(n)
	return n, err
}

type envelope struct {
	Kind    string          `json:"kind"`
	Version int             `json:"version"`
	Data    json.RawMessage `json:"data"`
}

func write(w io.Writer, kind string, v any) error { return writeVersion(w, kind, 2, v) }

func writeVersion(w io.Writer, kind string, version int, v any) error {
	data, err := json.Marshal(v)
	if err != nil {
		return err
	}
	return json.NewEncoder(w).Encode(envelope{Kind: kind, Version: version, Data: data})
}

// networkVersion is the format version a document with the network needs.
func networkVersion(n *nn.Network) int {
	if n != nil {
		for _, l := range n.Layers {
			if l != nil && l.Batch != nil {
				return versionBatchNorm
			}
		}
	}
	return 2
}

// read decodes a document of the kind and returns its version.
func read(r io.Reader, kind string, v any) (int, error) {
	var env envelope
	if err := json.NewDecoder(&limitedReader{r: r, left: MaxDocumentSize}).Decode(&env); err != nil {
		return 0, err
	}
	if env.Kind != kind {
		return 0, fmt.Errorf("%w: got kind %q, want %q", ErrFormat, env.Kind, kind)
	}
	if lo := minVersion[kind]; env.Version < lo || env.Version > Version {
		return 0, fmt.Errorf("%w: %s version %d (supported: %d to %d)", ErrFormat, kind, env.Version, lo, Version)
	}
	return env.Version, json.Unmarshal(env.Data, v)
}

// checkNetworkVersion rejects batch normalization in a document of an
// older version, which did not have it.
func checkNetworkVersion(n *nn.Network, version int) error {
	if networkVersion(n) == versionBatchNorm && version < versionBatchNorm {
		return fmt.Errorf("%w: batch normalization needs format version %d, the document has %d", ErrFormat, versionBatchNorm, version)
	}
	return nil
}

// save writes atomically by writing to a temporary file, flushing it to the
// disk and renaming it.
func save(path string, fn func(io.Writer) error) (err error) {
	f, err := os.CreateTemp(filepath.Dir(path), filepath.Base(path)+".tmp*")
	if err != nil {
		return err
	}
	defer func() {
		if err != nil {
			_ = f.Close()
			_ = os.Remove(f.Name())
		}
	}()
	if err = f.Chmod(0o644); err != nil {
		return err
	}
	if err = fn(f); err != nil {
		return err
	}
	// flush to the disk before the rename, so a power loss leaves either the
	// old or the new file, never a partial one
	if err = f.Sync(); err != nil {
		return err
	}
	if err = f.Close(); err != nil {
		return err
	}
	return os.Rename(f.Name(), path)
}

func load[T any](path string, fn func(io.Reader) (T, error)) (T, error) {
	f, err := os.Open(path)
	if err != nil {
		var zero T
		return zero, err
	}
	defer func() { _ = f.Close() }()
	return fn(f)
}

// WriteNetwork writes a network to w.
func WriteNetwork(w io.Writer, n *nn.Network) error {
	return writeVersion(w, kindNetwork, networkVersion(n), n)
}

// ReadNetwork reads and validates a network from r.
func ReadNetwork(r io.Reader) (*nn.Network, error) {
	n := &nn.Network{}
	version, err := read(r, kindNetwork, n)
	if err != nil {
		return nil, err
	}
	if err := checkNetworkVersion(n, version); err != nil {
		return nil, err
	}
	if err := n.Validate(); err != nil {
		return nil, err
	}
	return n, nil
}

// WriteOptimizer writes the state of a built-in optimizer (see
// nn.MarshalOptimizer) to w.
func WriteOptimizer(w io.Writer, o nn.Optimizer) error {
	data, err := nn.MarshalOptimizer(o)
	if err != nil {
		return err
	}
	return write(w, kindOptimizer, json.RawMessage(data))
}

// ReadOptimizer reads and checks an optimizer from r.
func ReadOptimizer(r io.Reader) (nn.Optimizer, error) {
	var data json.RawMessage
	if _, err := read(r, kindOptimizer, &data); err != nil {
		return nil, err
	}
	return nn.UnmarshalOptimizer(data)
}

// SaveOptimizer writes the state of an optimizer to a file, to go on
// training after a restart exactly where it stopped.
func SaveOptimizer(path string, o nn.Optimizer) error {
	return save(path, func(w io.Writer) error { return WriteOptimizer(w, o) })
}

// LoadOptimizer reads an optimizer from a file.
func LoadOptimizer(path string) (nn.Optimizer, error) { return load(path, ReadOptimizer) }

// SaveNetwork writes a network to a file.
func SaveNetwork(path string, n *nn.Network) error {
	return save(path, func(w io.Writer) error { return WriteNetwork(w, n) })
}

// LoadNetwork reads a network from a file.
func LoadNetwork(path string) (*nn.Network, error) { return load(path, ReadNetwork) }

// WriteSet writes a data set to w.
func WriteSet(w io.Writer, s *learn.Set) error { return write(w, kindSet, s) }

// ReadSet reads a data set from r.
func ReadSet(r io.Reader) (*learn.Set, error) {
	s := &learn.Set{}
	if _, err := read(r, kindSet, s); err != nil {
		return nil, err
	}
	if err := s.Validate(0, 0); err != nil {
		return nil, err
	}
	return s, nil
}

// SaveSet writes a data set to a file.
func SaveSet(path string, s *learn.Set) error {
	return save(path, func(w io.Writer) error { return WriteSet(w, s) })
}

// LoadSet reads a data set from a file.
func LoadSet(path string) (*learn.Set, error) { return load(path, ReadSet) }

// WriteOnline writes an online learner including its data set to w.
func WriteOnline(w io.Writer, o *online.Online) error {
	return writeVersion(w, kindOnline, networkVersion(o.Network), o)
}

// ReadOnline reads an online learner from r. The logger is not persisted.
func ReadOnline(r io.Reader) (*online.Online, error) {
	o := &online.Online{}
	version, err := read(r, kindOnline, o)
	if err != nil {
		return nil, err
	}
	if o.Network == nil || o.Data == nil {
		return nil, fmt.Errorf("%w: online learner without network or data", ErrFormat)
	}
	if err := checkNetworkVersion(o.Network, version); err != nil {
		return nil, err
	}
	if err := o.Network.Validate(); err != nil {
		return nil, err
	}
	if o.Config.PrequentialWindow == 0 { // written before v0.6
		o.Config.PrequentialWindow = 500
	}
	if err := o.Config.Validate(); err != nil {
		return nil, err
	}
	if err := o.Data.Validate(o.Network.InputSize(), o.Network.OutputSize()); err != nil {
		return nil, err
	}
	return o, nil
}

// SaveOnline writes an online learner to a file.
func SaveOnline(path string, o *online.Online) error {
	return save(path, func(w io.Writer) error { return WriteOnline(w, o) })
}

// LoadOnline reads an online learner from a file.
func LoadOnline(path string) (*online.Online, error) { return load(path, ReadOnline) }

// WriteEncoder writes an encoder to w.
func WriteEncoder(w io.Writer, e *encoders.Encoder) error { return write(w, kindEncoder, e) }

// ReadEncoder reads an encoder from r.
func ReadEncoder(r io.Reader) (*encoders.Encoder, error) {
	e := &encoders.Encoder{}
	if _, err := read(r, kindEncoder, e); err != nil {
		return nil, err
	}
	return e, nil
}

// SaveEncoder writes an encoder to a file.
func SaveEncoder(path string, e *encoders.Encoder) error {
	return save(path, func(w io.Writer) error { return WriteEncoder(w, e) })
}

// LoadEncoder reads an encoder from a file.
func LoadEncoder(path string) (*encoders.Encoder, error) { return load(path, ReadEncoder) }

// WriteModel writes a model with its encoders, scaler and network to w.
func WriteModel(w io.Writer, m *model.Model) error {
	return writeVersion(w, kindModel, networkVersion(m.Network), m)
}

// ReadModel reads and validates a model from r.
func ReadModel(r io.Reader) (*model.Model, error) {
	m := &model.Model{}
	version, err := read(r, kindModel, m)
	if err != nil {
		return nil, err
	}
	if err := checkNetworkVersion(m.Network, version); err != nil {
		return nil, err
	}
	if err := m.Validate(); err != nil {
		return nil, err
	}
	return m, nil
}

// SaveModel writes a model to a file.
func SaveModel(path string, m *model.Model) error {
	return save(path, func(w io.Writer) error { return WriteModel(w, m) })
}

// LoadModel reads a model from a file.
func LoadModel(path string) (*model.Model, error) { return load(path, ReadModel) }

// WriteScaler writes a scaler to w.
func WriteScaler(w io.Writer, sc *learn.Scaler) error { return write(w, kindScaler, sc) }

// ReadScaler reads and validates a scaler from r.
func ReadScaler(r io.Reader) (*learn.Scaler, error) {
	sc := &learn.Scaler{}
	if _, err := read(r, kindScaler, sc); err != nil {
		return nil, err
	}
	if err := sc.Validate(); err != nil {
		return nil, err
	}
	return sc, nil
}

// SaveScaler writes a scaler to a file.
func SaveScaler(path string, sc *learn.Scaler) error {
	return save(path, func(w io.Writer) error { return WriteScaler(w, sc) })
}

// LoadScaler reads a scaler from a file.
func LoadScaler(path string) (*learn.Scaler, error) { return load(path, ReadScaler) }

// validator is implemented by every type that checks itself after decoding.
type validator interface{ Validate() error }

// readValid decodes a document of the given kind into v and validates it.
func readValid[T validator](r io.Reader, kind string, v T) (T, error) {
	var zero T
	if _, err := read(r, kind, v); err != nil {
		return zero, err
	}
	if err := v.Validate(); err != nil {
		return zero, err
	}
	return v, nil
}

// WriteRegression writes a linear regression to w.
func WriteRegression(w io.Writer, m *linear.Regression) error { return write(w, kindRegression, m) }

// ReadRegression reads and validates a linear regression from r.
func ReadRegression(r io.Reader) (*linear.Regression, error) {
	return readValid(r, kindRegression, &linear.Regression{})
}

// SaveRegression writes a linear regression to a file.
func SaveRegression(path string, m *linear.Regression) error {
	return save(path, func(w io.Writer) error { return WriteRegression(w, m) })
}

// LoadRegression reads a linear regression from a file.
func LoadRegression(path string) (*linear.Regression, error) { return load(path, ReadRegression) }

// WriteLogistic writes a logistic regression to w.
func WriteLogistic(w io.Writer, m *linear.Logistic) error { return write(w, kindLogistic, m) }

// ReadLogistic reads and validates a logistic regression from r.
func ReadLogistic(r io.Reader) (*linear.Logistic, error) {
	return readValid(r, kindLogistic, &linear.Logistic{})
}

// SaveLogistic writes a logistic regression to a file.
func SaveLogistic(path string, m *linear.Logistic) error {
	return save(path, func(w io.Writer) error { return WriteLogistic(w, m) })
}

// LoadLogistic reads a logistic regression from a file.
func LoadLogistic(path string) (*linear.Logistic, error) { return load(path, ReadLogistic) }

// WriteKMeans writes a k-means model to w.
func WriteKMeans(w io.Writer, m *cluster.KMeans) error { return write(w, kindKMeans, m) }

// ReadKMeans reads and validates a k-means model from r.
func ReadKMeans(r io.Reader) (*cluster.KMeans, error) {
	return readValid(r, kindKMeans, &cluster.KMeans{})
}

// SaveKMeans writes a k-means model to a file.
func SaveKMeans(path string, m *cluster.KMeans) error {
	return save(path, func(w io.Writer) error { return WriteKMeans(w, m) })
}

// LoadKMeans reads a k-means model from a file.
func LoadKMeans(path string) (*cluster.KMeans, error) { return load(path, ReadKMeans) }

// WritePCA writes a principal component analysis to w.
func WritePCA(w io.Writer, m *pca.PCA) error { return write(w, kindPCA, m) }

// ReadPCA reads and validates a principal component analysis from r.
func ReadPCA(r io.Reader) (*pca.PCA, error) { return readValid(r, kindPCA, &pca.PCA{}) }

// SavePCA writes a principal component analysis to a file.
func SavePCA(path string, m *pca.PCA) error {
	return save(path, func(w io.Writer) error { return WritePCA(w, m) })
}

// LoadPCA reads a principal component analysis from a file.
func LoadPCA(path string) (*pca.PCA, error) { return load(path, ReadPCA) }

// WriteGBDT writes gradient-boosted trees to w.
func WriteGBDT(w io.Writer, m *gbdt.Model) error { return write(w, kindGBDT, m) }

// ReadGBDT reads and validates gradient-boosted trees from r.
func ReadGBDT(r io.Reader) (*gbdt.Model, error) { return readValid(r, kindGBDT, &gbdt.Model{}) }

// SaveGBDT writes gradient-boosted trees to a file.
func SaveGBDT(path string, m *gbdt.Model) error {
	return save(path, func(w io.Writer) error { return WriteGBDT(w, m) })
}

// LoadGBDT reads gradient-boosted trees from a file.
func LoadGBDT(path string) (*gbdt.Model, error) { return load(path, ReadGBDT) }

// WriteForest writes a forest of Hoeffding trees to w, with everything it
// needs to go on learning.
func WriteForest(w io.Writer, f *hoeffding.Forest) error { return write(w, kindForest, f) }

// ReadForest reads and checks a forest of Hoeffding trees from r.
func ReadForest(r io.Reader) (*hoeffding.Forest, error) {
	f := &hoeffding.Forest{}
	if _, err := read(r, kindForest, f); err != nil {
		return nil, err
	}
	return f, nil
}

// SaveForest writes a forest of Hoeffding trees to a file.
func SaveForest(path string, f *hoeffding.Forest) error {
	return save(path, func(w io.Writer) error { return WriteForest(w, f) })
}

// LoadForest reads a forest of Hoeffding trees from a file.
func LoadForest(path string) (*hoeffding.Forest, error) { return load(path, ReadForest) }

// WriteAnomaly writes an anomaly detector to w.
func WriteAnomaly(w io.Writer, d *anomaly.Detector) error { return write(w, kindAnomaly, d) }

// ReadAnomaly reads and checks an anomaly detector from r.
func ReadAnomaly(r io.Reader) (*anomaly.Detector, error) {
	d := &anomaly.Detector{}
	if _, err := read(r, kindAnomaly, d); err != nil {
		return nil, err
	}
	return d, nil
}

// SaveAnomaly writes an anomaly detector to a file.
func SaveAnomaly(path string, d *anomaly.Detector) error {
	return save(path, func(w io.Writer) error { return WriteAnomaly(w, d) })
}

// LoadAnomaly reads an anomaly detector from a file.
func LoadAnomaly(path string) (*anomaly.Detector, error) { return load(path, ReadAnomaly) }
