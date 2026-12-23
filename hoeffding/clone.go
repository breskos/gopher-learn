package hoeffding

import (
	"slices"

	"github.com/breskos/gopher-learn/drift"
)

// Clone returns a deep copy of the tree that learns on independently,
// with the same random numbers.
func (t *Tree) Clone() *Tree {
	c := *t
	c.Config.Labels = slices.Clone(t.Config.Labels)
	c.Inputs = slices.Clone(t.Inputs)
	if t.Edges != nil {
		c.Edges = make([][]float64, len(t.Edges))
		for i, e := range t.Edges {
			c.Edges[i] = slices.Clone(e)
		}
	}
	c.Discrete = slices.Clone(t.Discrete)
	c.Buffer = make([]Stored, len(t.Buffer))
	for i, s := range t.Buffer {
		s.X = slices.Clone(s.X)
		c.Buffer[i] = s
	}
	if len(t.Buffer) == 0 {
		c.Buffer = nil
	}
	c.Root = cloneNode(t.Root)
	c.init()
	state, _ := t.pcg.MarshalBinary() // a PCG always marshals
	_ = c.pcg.UnmarshalBinary(state)
	return &c
}

func cloneNode(n *Node) *Node {
	c := *n
	if n.Leaf != nil {
		l := *n.Leaf
		l.Classes = slices.Clone(l.Classes)
		l.W = slices.Clone(l.W)
		l.Hists = make([]*Hist, len(n.Leaf.Hists))
		for i, h := range n.Leaf.Hists {
			hc := *h
			hc.Edges = slices.Clone(h.Edges)
			hc.Counts = slices.Clone(h.Counts)
			hc.Totals = slices.Clone(h.Totals)
			l.Hists[i] = &hc
		}
		if n.Leaf.Hists == nil {
			l.Hists = nil
		}
		c.Leaf = &l
		return &c
	}
	c.Left, c.Right = cloneNode(n.Left), cloneNode(n.Right)
	return &c
}

func cloneADWIN(a *drift.ADWIN) *drift.ADWIN {
	if a == nil {
		return nil
	}
	c := *a
	c.Levels = make([][]drift.Bucket, len(a.Levels))
	for i, l := range a.Levels {
		c.Levels[i] = slices.Clone(l)
	}
	return &c
}

// Clone returns a deep copy of the forest that learns on independently,
// with the same random numbers.
func (f *Forest) Clone() *Forest {
	c := *f
	c.Config.Tree.Labels = slices.Clone(f.Config.Tree.Labels)
	c.Members = make([]*Member, len(f.Members))
	for i, m := range f.Members {
		mc := *m
		mc.Tree = m.Tree.Clone()
		if m.Background != nil {
			mc.Background = m.Background.Clone()
		}
		mc.Warning, mc.Drift = cloneADWIN(m.Warning), cloneADWIN(m.Drift)
		c.Members[i] = &mc
	}
	c.init()
	state, _ := f.pcg.MarshalBinary()
	_ = c.pcg.UnmarshalBinary(state)
	return &c
}
