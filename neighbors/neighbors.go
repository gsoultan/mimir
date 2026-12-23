// Copyright (c) 2026 Gembit Soultan Shirazi
// SPDX-License-Identifier: Apache-2.0
//
// This file is part of mimir, a pure-Go machine learning framework,
// created and owned by Gembit Soultan Shirazi.
// It is licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License in the LICENSE file at the root
// of this repository or at http://www.apache.org/licenses/LICENSE-2.0.
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.

// Package neighbors answers each row from the rows of the table nearest
// it, like scikit-learn's KNeighborsClassifier and KNeighborsRegressor:
// the share of each class among the k nearest, or their mean answer.
//
//	m, err := neighbors.Fit(ctx, d, tabular.Classification, neighbors.K(7), neighbors.ByDistance())
//	if err != nil { ... }
//	p := m.Predict(rows) // a probability for each class of each row
//
// Fitting keeps the rows; Predict compares each row with every one of
// them, in parallel, which suits tables of up to a few hundred thousand
// rows. Each feature is standardized first unless Raw is given, so no
// feature counts more for its units; a missing value, NaN, counts as the
// feature's mean. A Model holds only exported fields, so encoding/json
// saves and loads it; Module serves it as an nn.Module.
package neighbors

import (
	"context"
	"fmt"
	"math"
	"runtime"
	"slices"

	"github.com/gsoultan/mimir/internal/par"
	"github.com/gsoultan/mimir/tabular"
	"github.com/gsoultan/mimir/tensor"
)

// The distances, by the names Model.Metric holds.
const (
	Euclidean = "euclidean"
	Manhattan = "manhattan"
	Cosine    = "cosine" // 1 - the cosine of the angle between the rows
)

// Model is a fitted nearest-neighbours model.
type Model struct {
	Task     tabular.Task
	Features int
	// Classes is the number of classes of a Classification model, and 0
	// for Regression.
	Classes int
	K       int
	// Distance weighs each neighbour by 1/distance instead of alike.
	Distance bool
	Metric   string
	// Mean and Std standardize each feature; Std is all ones when Raw.
	Mean, Std []float32
	// X holds the rows, standardized, and Y their answers.
	X, Y []float32
}

// Option configures Fit.
type Option func(*config)

type config struct {
	k        int
	distance bool
	metric   string
	raw      bool
	classes  int
}

// K sets how many neighbours answer. The default is 5.
func K(k int) Option { return func(c *config) { c.k = k } }

// ByDistance weighs each neighbour by the inverse of its distance, so
// nearer ones count more, as scikit-learn's weights="distance".
func ByDistance() Option { return func(c *config) { c.distance = true } }

// Metric sets the distance: Euclidean (the default), Manhattan or Cosine.
func Metric(m string) Option { return func(c *config) { c.metric = m } }

// Raw compares the features in their own units, without standardizing.
func Raw() Option { return func(c *config) { c.raw = true } }

// Classes sets the number of classes, for when the last ones are missing
// from the training rows. The default counts them in d.Y.
func Classes(k int) Option { return func(c *config) { c.classes = k } }

// Fit keeps the rows of d to answer task.
func Fit(ctx context.Context, d tabular.Data, task tabular.Task, opts ...Option) (*Model, error) {
	c := config{k: 5, metric: Euclidean}
	for _, o := range opts {
		o(&c)
	}
	if err := d.Check(task); err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if c.k < 1 || !slices.Contains([]string{Euclidean, Manhattan, Cosine}, c.metric) {
		return nil, fmt.Errorf("neighbors: k %d, metric %q: %w", c.k, c.metric, tensor.ErrShape)
	}
	n, f := d.Rows(), d.Features
	m := &Model{Task: task, Features: f, K: min(c.k, n), Distance: c.distance, Metric: c.metric, Y: slices.Clone(d.Y)}
	if task == tabular.Classification {
		m.Classes = d.Classes()
		if c.classes > 0 {
			if c.classes < m.Classes || c.classes > tabular.MaxClasses {
				return nil, fmt.Errorf("neighbors: %d classes for answers up to %d: %w", c.classes, m.Classes-1, tensor.ErrShape)
			}
			m.Classes = c.classes
		}
	}
	m.Mean, m.Std = make([]float32, f), make([]float32, f)
	sum, sq, cnt := make([]float64, f), make([]float64, f), make([]float64, f)
	for i := range n {
		for j, v := range d.Row(i) {
			if v == v {
				sum[j] += float64(v)
				sq[j] += float64(v) * float64(v)
				cnt[j]++
			}
		}
	}
	for j := range f {
		mean := sum[j] / max(cnt[j], 1)
		std := math.Sqrt(max(sq[j]/max(cnt[j], 1)-mean*mean, 0))
		if c.raw || std == 0 {
			std = 1
		}
		m.Mean[j], m.Std[j] = float32(mean), float32(std)
	}
	m.X = make([]float32, len(d.X))
	m.scale(d.X, m.X)
	return m, nil
}

// scale writes src standardized to dst, a missing value 0.
func (m *Model) scale(src, dst []float32) {
	f := m.Features
	for i, v := range src {
		j := i % f
		if v != v {
			dst[i] = 0
		} else {
			dst[i] = (v - m.Mean[j]) / m.Std[j]
		}
	}
}

// within returns the distance between a and b as m.Metric ranks it:
// squared for Euclidean, so no square root is taken per row. It stops
// adding up once the sum is past bound, as the row can't be nearer than
// the ones kept, and returns more than bound then.
func (m *Model) within(a, b []float32, bound float64) float64 {
	b = b[:len(a)]
	switch m.Metric {
	case Manhattan:
		var s float64
		j := 0
		for ; j+8 <= len(a); j += 8 {
			x, y := a[j:j+8], b[j:j+8]
			for i := range x {
				s += math.Abs(float64(x[i]) - float64(y[i]))
			}
			if s > bound {
				return s
			}
		}
		for ; j < len(a); j++ {
			s += math.Abs(float64(a[j]) - float64(b[j]))
		}
		return s
	case Cosine:
		var dot, na, nb float64
		for j, v := range a {
			dot += float64(v) * float64(b[j])
			na += float64(v) * float64(v)
			nb += float64(b[j]) * float64(b[j])
		}
		if na == 0 || nb == 0 {
			return 1
		}
		return 1 - dot/math.Sqrt(na*nb)
	}
	var s float64
	j := 0
	for ; j+8 <= len(a); j += 8 {
		x, y := a[j:j+8], b[j:j+8]
		for i := range x {
			t := float64(x[i]) - float64(y[i])
			s += t * t
		}
		if s > bound {
			return s
		}
	}
	for ; j < len(a); j++ {
		t := float64(a[j]) - float64(b[j])
		s += t * t
	}
	return s
}

// distance turns a ranking distance from within into the distance.
func (m *Model) distance(d float64) float64 {
	if m.Metric == Euclidean {
		return math.Sqrt(d)
	}
	return d
}

// Neighbor is one of the rows nearest a row.
type Neighbor struct {
	Row      int
	Distance float64
}

// farther says a is farther than b, or as far and a later row.
func farther(a, b Neighbor) bool {
	if a.Distance != b.Distance {
		return a.Distance > b.Distance
	}
	return a.Row > b.Row
}

// worst is a max-heap of the nearest so far, the farthest on top. Its
// own methods keep it free of the boxing container/heap needs.
type worst []Neighbor

func (h worst) down(i int) {
	for {
		c := 2*i + 1
		if c >= len(h) {
			return
		}
		if r := c + 1; r < len(h) && farther(h[r], h[c]) {
			c = r
		}
		if !farther(h[c], h[i]) {
			return
		}
		h[i], h[c] = h[c], h[i]
		i = c
	}
}

func (h worst) up(i int) {
	for i > 0 {
		p := (i - 1) / 2
		if !farther(h[i], h[p]) {
			return
		}
		h[i], h[p] = h[p], h[i]
		i = p
	}
}

// offer keeps nb if it is among the k nearest so far.
func (h *worst) offer(nb Neighbor, k int) {
	if len(*h) < k {
		*h = append(*h, nb)
		h.up(len(*h) - 1)
	} else if farther((*h)[0], nb) {
		(*h)[0] = nb
		h.down(0)
	}
}

// bound is the ranking distance a row must not pass to be kept.
func (h worst) bound(k int) float64 {
	if len(h) < k {
		return math.Inf(1)
	}
	return h[0].Distance
}

// scan offers rows lo to hi of m.X to h, by their ranking distance from
// the standardized row z.
func (m *Model) scan(z []float32, lo, hi int, h *worst) {
	f := m.Features
	for i := lo; i < hi; i++ {
		bound := h.bound(m.K)
		d := m.within(z, m.X[i*f:(i+1)*f], bound)
		if d <= bound {
			h.offer(Neighbor{i, d}, m.K)
		}
	}
}

// sorted returns h's rows nearest first, ties to the earlier row, with
// their distances.
func (m *Model) sorted(h worst) []Neighbor {
	out := slices.Clone(h)
	slices.SortFunc(out, func(a, b Neighbor) int {
		if farther(a, b) {
			return 1
		}
		if farther(b, a) {
			return -1
		}
		return 0
	})
	for i := range out {
		out[i].Distance = m.distance(out[i].Distance)
	}
	return out
}

// splitRows is the fewest training rows a worker searches when one row
// is shared between workers.
const splitRows = 4096

// Neighbors returns the K training rows nearest each row of x, nearest
// first.
func (m *Model) Neighbors(x []float32) [][]Neighbor {
	f := m.Features
	if f <= 0 || len(x)%f != 0 {
		panic(fmt.Sprintf("neighbors: %d numbers for rows of %d features", len(x), f))
	}
	n := len(x) / f
	z := make([]float32, len(x))
	m.scale(x, z)
	out := make([][]Neighbor, n)
	procs := runtime.GOMAXPROCS(0)
	rows := len(m.Y)
	if n >= procs || rows < 2*splitRows {
		workers := min(procs, max(n, 1))
		var wg par.Group
		for w := range workers {
			wg.Go(func() {
				var h worst
				for i := w; i < n; i += workers {
					h = h[:0]
					m.scan(z[i*f:(i+1)*f], 0, rows, &h)
					out[i] = m.sorted(h)
				}
			})
		}
		wg.Wait()
		return out
	}
	// Fewer rows asked than workers, as for one answer: each row's search
	// is split between workers, and their nearest are merged.
	parts := min(procs, rows/splitRows)
	heaps := make([]worst, parts)
	for i := range n {
		row := z[i*f : (i+1)*f]
		var wg par.Group
		for p := range parts {
			wg.Go(func() {
				heaps[p] = heaps[p][:0]
				m.scan(row, p*rows/parts, (p+1)*rows/parts, &heaps[p])
			})
		}
		wg.Wait()
		h := heaps[0]
		for _, o := range heaps[1:] {
			for _, nb := range o {
				h.offer(nb, m.K)
			}
		}
		heaps[0] = h
		out[i] = m.sorted(h)
	}
	return out
}

// weight is a neighbour's weight.
func (m *Model) weight(d float64) float64 {
	if !m.Distance {
		return 1
	}
	return 1 / max(d, 1e-9)
}

// Predict answers each row of x, rows of m.Features numbers one after
// another: for Classification m.Classes probabilities per row, the
// weighted share of each class among the neighbours, for Regression their
// weighted mean answer. It panics if x is not a whole number of rows.
func (m *Model) Predict(x []float32) []float32 {
	near := m.Neighbors(x)
	k := max(m.Classes, 1)
	out := make([]float32, len(near)*k)
	acc := make([]float64, k)
	for i, ns := range near {
		var total float64
		clear(acc)
		for _, nb := range ns {
			w := m.weight(nb.Distance)
			total += w
			if m.Task == tabular.Classification {
				acc[int(m.Y[nb.Row])] += w
			} else {
				acc[0] += w * float64(m.Y[nb.Row])
			}
		}
		for c := range k {
			out[i*k+c] = float32(acc[c] / total)
		}
	}
	return out
}

var _ tabular.Model = (*Model)(nil)
