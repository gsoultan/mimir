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

package tree

import (
	"context"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"

	"github.com/gsoultan/mimir/tabular"
	"github.com/gsoultan/mimir/tensor"
)

// GradientBoosting grows trees one after another, each fit to the
// gradients of the loss of the trees before it, as XGBoost and LightGBM
// do: squared error for Regression, log loss for Classification, with a
// sigmoid for two classes and a softmax for more.
func GradientBoosting(ctx context.Context, d tabular.Data, task tabular.Task, opts ...Option) (*Model, error) {
	c := &config{trees: 100, rate: 0.1, maxDepth: 6, minLeaf: 1, minWeight: 1, l2: 1,
		subsample: 1, colsample: 1, colLevel: 1, colNode: 1, posWeight: 1, bins: 255, seed: 1}
	for _, o := range opts {
		o(c)
	}
	if err := d.Check(task); err != nil {
		return nil, err
	}
	if err := c.check(d); err != nil {
		return nil, err
	}
	if c.val != nil {
		if err := c.val.Check(task); err != nil {
			return nil, fmt.Errorf("tree: validation: %w", err)
		}
	}
	if c.loss.Name != "" && task != tabular.Regression {
		return nil, fmt.Errorf("tree: %s loss for a Classification model: %w", c.loss.Name, tensor.ErrShape)
	}
	if err := c.loss.checkAnswers(d.Y); err != nil {
		return nil, err
	}
	if err := c.checkShared(); err != nil {
		return nil, err
	}
	sh := &shared{g: c.group, ctx: ctx}
	d, cats, err := coded(d, c.cats)
	if err != nil {
		return nil, err
	}
	if c.val != nil && len(c.cats) > 0 {
		v := *c.val
		v.X = slices.Clone(v.X)
		for i := range v.Rows() {
			codes(v.Row(i), c.cats)
		}
		c.val = &v
	}
	rng := rand.New(rand.NewPCG(c.seed, 0x6d696d6972))
	n, f := d.Rows(), d.Features
	m := &Model{Task: task, Features: f, Outputs: 1, Link: Identity, Scale: float32(c.rate),
		Categories: slices.Clone(c.cats), Loss: c.loss.String()}
	if c.loss.logLinked() {
		m.Link = Exp
	}
	if task == tabular.Classification {
		m.Classes = sh.classes(c.numClasses(d))
		if c.val != nil {
			for _, y := range c.val.Y {
				if int(y) >= m.Classes {
					return nil, fmt.Errorf("tree: validation class %v of %d: %w", y, m.Classes, tensor.ErrShape)
				}
			}
		}
		m.Link = Sigmoid
		if m.Classes > 2 {
			m.Link, m.Outputs = Softmax, m.Classes
		}
	}
	k := m.Outputs
	if m.Base, err = sh.base(m, c.loss, d.Y); err != nil {
		return nil, err
	}
	if c.posWeight != 1 && m.Link != Sigmoid {
		return nil, fmt.Errorf("tree: positive class weight for a model of %d classes: %w", m.Classes, tensor.ErrShape)
	}
	mono := c.monoRules(f)
	if mono != nil && k > 1 {
		return nil, fmt.Errorf("tree: monotone rules for a model of %d classes: %w", m.Classes, tensor.ErrShape)
	}

	var b *binned
	if sh.on() {
		// Every member bins alike, by member 0's edges.
		b = binWith(d, cats, sh.shareEdges(binEdges(d, cats, c.bins, rng, c.workers)), c.workers)
	} else {
		b = bin(d, cats, c.bins, rng, c.workers)
	}
	gr := &grower{b: b, k: k, rng: rng, workers: c.workers, cfg: c, gain: make([]float64, f), mono: mono,
		l1: c.l1, maxDelta: c.maxDelta, colLevel: c.colLevel, colNode: c.colNode, sh: sh}
	colRng := rng
	if sh.on() {
		// The features to split on are drawn alike on every member; the
		// rows each draws are its own.
		colRng = rand.New(rand.NewPCG(c.seed, 0x636f6c73))
		gr.colRng = colRng
	}
	sz := gr.stride()
	gr.gh = interleave(make([]float32, n*k), make([]float32, n*k), k, sz)
	// Each grown row learns its leaf as the tree grows, so the
	// predictions move on without walking the tree; only the rows a
	// subsample left out walk it.
	gr.leafOf = make([]int32, n)
	raw := start(m, n)
	var vraw []float32
	if c.val != nil {
		vraw = start(m, c.val.Rows())
	}
	all := make([]int32, n)
	for i := range all {
		all[i] = int32(i)
	}
	rows := make([]int32, n)
	feats := splittable(f, c.cats)
	nf := len(feats)
	bestLoss, bestRound := math.Inf(1), 0
	gains := [][]float64{}
	for round := range c.trees {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if c.loss.Name != "" {
			objGradients(c.loss, raw, d.Y, gr.gh, sz, c.workers)
		} else {
			gradients(m, raw, d.Y, gr.gh, sz, c.workers)
		}
		if c.posWeight != 1 {
			weighPositives(d.Y, gr.gh, sz, float32(c.posWeight))
		}
		rows = rows[:0]
		if c.subsample < 1 {
			for _, r := range all {
				if rng.Float64() < c.subsample {
					rows = append(rows, r)
				}
			}
			if len(rows) == 0 {
				rows = append(rows, int32(rng.IntN(n)))
			}
		} else {
			rows = append(rows, all...)
		}
		gr.feats = feats
		if c.colsample < 1 {
			colRng.Shuffle(nf, func(a, b int) { feats[a], feats[b] = feats[b], feats[a] })
			gr.feats = feats[:max(1, int(math.Round(c.colsample*float64(nf))))]
		}
		before := append([]float64(nil), gr.gain...)
		if len(rows) < n {
			parallel(n, c.workers, 65536, func(lo, hi int) {
				for i := lo; i < hi; i++ {
					gr.leafOf[i] = -1
				}
			})
		}
		t := gr.grow(rows)
		if sh.err != nil {
			return nil, sh.err
		}
		if c.loss.Name == "quantile" {
			leafOf := func(r int32) int32 { return t.leaf(d.Row(int(r))) }
			if gr.leafOf != nil {
				leafOf = func(r int32) int32 { return gr.leafOf[r] }
			}
			var bounds [][2]float64
			if mono != nil {
				bounds = gr.bounds
			}
			renewQuantiles(&t, rows, leafOf, raw, d.Y, c.loss.Alpha, bounds)
		}
		m.Trees = append(m.Trees, t)
		{
			// A grown row knows its leaf; one a subsample left out walks
			// the tree.
			parallel(n, c.workers, 16384, func(lo, hi int) {
				for i := lo; i < hi; i++ {
					l := gr.leafOf[i]
					if l < 0 {
						l = t.leaf(d.X[i*f : (i+1)*f])
					}
					v := t.Value[int(l)*k : int(l)*k+k]
					for j, vj := range v {
						raw[i*k+j] += m.Scale * vj
					}
				}
			})
		}
		delta := make([]float64, f)
		for j := range delta {
			delta[j] = gr.gain[j] - before[j]
		}
		gains = append(gains, delta)
		if c.progress != nil {
			c.progress(round+1, c.trees)
		}
		if c.val == nil {
			continue
		}
		add(m, &t, c.val.X, vraw, c.workers)
		l := 0.0
		switch {
		case c.val.Rows() == 0:
			// A member of a group may hold none of the held-out rows.
		case c.loss.Name != "":
			l = objLoss(c.loss, vraw, c.val.Y)
		default:
			l = logLoss(m, vraw, c.val.Y)
		}
		// In a group, every member stops at the same round: the loss is
		// of every member's held-out rows.
		if l = sh.meanLoss(l, c.val.Rows()); sh.err != nil {
			return nil, sh.err
		}
		if l < bestLoss-1e-12 {
			bestLoss, bestRound = l, round
		} else if round-bestRound >= c.patience {
			break
		}
	}
	if c.val != nil {
		m.Trees = m.Trees[:bestRound+1]
		gains = gains[:bestRound+1]
	}
	m.Importance = importance(gains, f)
	return m, nil
}

// base returns the constant answer that best fits y: the mean for
// Regression, the log-odds or log prior of each class otherwise.
func base(m *Model, y []float32) []float32 {
	switch m.Link {
	case Identity:
		var s float64
		for _, v := range y {
			s += float64(v)
		}
		return []float32{float32(s / float64(len(y)))}
	case Sigmoid:
		var p float64
		for _, v := range y {
			p += float64(v)
		}
		p = math.Min(math.Max(p/float64(len(y)), 1e-6), 1-1e-6)
		return []float32{float32(math.Log(p / (1 - p)))}
	}
	count := make([]float64, m.Outputs)
	for _, v := range y {
		count[int(v)]++
	}
	b := make([]float32, m.Outputs)
	for j, c := range count {
		b[j] = float32(math.Log(math.Max(c/float64(len(y)), 1e-6)))
	}
	return b
}

// start returns n rows of m's base values.
func start(m *Model, n int) []float32 {
	raw := make([]float32, n*m.Outputs)
	for i := range n {
		copy(raw[i*m.Outputs:], m.Base)
	}
	return raw
}

// add adds t's scaled answer for each row of x to raw.
func add(m *Model, t *Tree, x []float32, raw []float32, workers int) {
	k, f := m.Outputs, m.Features
	parallel(len(x)/f, workers, 256, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			v := t.Value[int(t.leaf(x[i*f:(i+1)*f]))*k:]
			for j := range k {
				raw[i*k+j] += m.Scale * v[j]
			}
		}
	})
}

// gradients sets the gradients and hessians of m's loss at raw in gh, as
// interleave lays them out with stride sz, on up to workers goroutines.
func gradients(m *Model, raw, y, gh []float32, sz, workers int) {
	k := m.Outputs
	parallel(len(y), workers, 16384, func(lo, hi int) {
		switch m.Link {
		case Identity:
			for i := lo; i < hi; i++ {
				gh[i*sz], gh[i*sz+1] = raw[i]-y[i], 1
			}
		case Sigmoid:
			for i := lo; i < hi; i++ {
				p := sigmoid(raw[i])
				gh[i*sz], gh[i*sz+1] = p-y[i], max(p*(1-p), 1e-6)
			}
		case Softmax:
			p := make([]float32, k)
			for i := lo; i < hi; i++ {
				copy(p, raw[i*k:(i+1)*k])
				softmax(p)
				for j, pj := range p {
					t := float32(0)
					if int(y[i]) == j {
						t = 1
					}
					gh[i*sz+j], gh[i*sz+k+j] = pj-t, max(pj*(1-pj), 1e-6)
				}
			}
		}
	})
}

// weighPositives scales the gradient and hessian of each row of class 1
// by w, as XGBoost's scale_pos_weight.
func weighPositives(y, gh []float32, sz int, w float32) {
	for i, v := range y {
		if v == 1 {
			gh[i*sz] *= w
			gh[i*sz+1] *= w
		}
	}
}

// logLoss returns m's mean loss at raw for answers y: squared error for
// Regression, log loss for Classification.
func logLoss(m *Model, raw, y []float32) float64 {
	var s float64
	switch m.Link {
	case Identity:
		for i, v := range raw {
			e := float64(v - y[i])
			s += e * e
		}
	default:
		p := m.answer(append([]float32(nil), raw...), len(y))
		for i, c := range y {
			s -= math.Log(math.Max(float64(p[i*m.Classes+int(c)]), 1e-15))
		}
	}
	return s / float64(len(y))
}

// importance sums the gain of every kept tree on each feature, as shares
// of the whole.
func importance(gains [][]float64, f int) []float64 {
	imp := make([]float64, f)
	var total float64
	for _, g := range gains {
		for j, v := range g {
			imp[j] += v
			total += v
		}
	}
	if total > 0 {
		for j := range imp {
			imp[j] /= total
		}
	}
	return imp
}
