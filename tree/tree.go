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

// Package tree trains decision trees, random forests and gradient-boosted
// trees on tables of numbers, like scikit-learn's trees and XGBoost.
//
//	d := tabular.Data{X: x, Features: 8, Y: y} // x holds len(y) rows of 8 numbers
//	m, err := tree.GradientBoosting(ctx, d, tabular.Classification,
//		tree.Trees(300), tree.LearningRate(0.05), tree.Validation(val, 20))
//	if err != nil { ... }
//	p := m.Predict(row) // a probability for each class
//
// Every model sorts each feature into at most 255 bins by its quantiles
// before it learns, as LightGBM and XGBoost's hist method do, so a split
// costs the same however many distinct values a feature has. A NaN is a
// missing value: each split learns which side missing values go to.
//
// A Model holds only exported fields, so encoding/json saves and loads
// it, and it is a tabular.Model.
package tree

import (
	"fmt"
	"math"
	"runtime"

	"github.com/gsoultan/mimir/internal/par"
	"github.com/gsoultan/mimir/tabular"
)

// Link turns a model's summed tree outputs into its answer.
type Link string

const (
	Identity Link = "identity" // the sum is the answer
	Sigmoid  Link = "sigmoid"  // the sum is the log-odds of class 1
	Softmax  Link = "softmax"  // the sums are each class's logit
	Exp      Link = "exp"      // the sum is the log of the answer, as Poisson and Tweedie losses fit
	// Isolation is declared with IsolationForest.
)

// Model is a trained forest or boosted ensemble: Base plus Scale times the
// sum of every tree's leaf values, passed through Link.
type Model struct {
	Task     tabular.Task
	Features int
	// Classes is the number of classes of a Classification model, and 0
	// for Regression.
	Classes int
	// Outputs is the number of values each leaf holds: 1 for Regression
	// and a boosted two-class model, Classes otherwise.
	Outputs int
	Link    Link
	Base    []float32 // Outputs starting values
	Scale   float32   // the weight of each tree
	Trees   []Tree
	// Importance is the share of the gain from all splits on each
	// feature; it sums to 1 unless no tree split.
	Importance []float64
	// Categories are the columns read as categories rather than amounts,
	// as Categorical set them. A tree splits one on a set of its
	// categories, at the column's first feature.
	Categories []Category `json:",omitempty"`
	// Loss is the loss the trees were fit to, as Objective set it, or
	// empty for squared error or log loss.
	Loss string `json:",omitempty"`
}

// Tree is one tree, its nodes in flat slices. Node 0 is the root.
type Tree struct {
	// Feature is the column a node splits on, or -1 for a leaf.
	Feature []int32
	// Threshold sends a row left when its feature is at most it.
	Threshold []float32
	// MissingLeft sends a row whose feature is NaN left, and right if false.
	MissingLeft []bool
	Left, Right []int32
	// Value holds Outputs numbers for each node, the leaves' answers.
	Value []float32
	// Cats, when not nil, holds for each node that splits on a category
	// the set of category codes sent left, a bit each; a node splitting
	// on an amount holds nil. A code outside the set goes right.
	Cats [][]uint64 `json:",omitempty"`
}

// inSet reports whether code v is in the bit set s.
func inSet(s []uint64, v float32) bool {
	if !(v >= 0) || v >= float32(64*len(s)) {
		return false
	}
	c := int(v)
	return s[c>>6]&(1<<(c&63)) != 0
}

// Nodes returns the number of nodes in t.
func (t *Tree) Nodes() int { return len(t.Feature) }

// leaf returns the leaf that row reaches.
func (t *Tree) leaf(row []float32) int32 {
	n := int32(0)
	for t.Feature[n] >= 0 {
		v := row[t.Feature[n]]
		switch {
		case v != v:
			if t.MissingLeft[n] {
				n = t.Left[n]
			} else {
				n = t.Right[n]
			}
		case t.Cats != nil && t.Cats[n] != nil:
			if inSet(t.Cats[n], v) {
				n = t.Left[n]
			} else {
				n = t.Right[n]
			}
		case v <= t.Threshold[n]:
			n = t.Left[n]
		default:
			n = t.Right[n]
		}
	}
	return n
}

// predictBlock is how many rows Predict takes through each tree at a time.
const predictBlock = 64

// leafAmounts is leaf for a tree with no category splits.
func (t *Tree) leafAmounts(row []float32) int32 {
	n := int32(0)
	for t.Feature[n] >= 0 {
		v := row[t.Feature[n]]
		switch {
		case v != v:
			if t.MissingLeft[n] {
				n = t.Left[n]
			} else {
				n = t.Right[n]
			}
		case v <= t.Threshold[n]:
			n = t.Left[n]
		default:
			n = t.Right[n]
		}
	}
	return n
}

// Predict answers each row of x, which holds rows of m.Features numbers
// one after another. For Classification it returns m.Classes
// probabilities per row; for Regression, one value per row. It panics if
// x is not a whole number of rows.
func (m *Model) Predict(x []float32) []float32 {
	return m.answer(m.sums(x, nil), len(x)/max(m.Features, 1))
}

// sums returns the sums of the trees' scaled values for each row of x,
// before m's link: Outputs per row, from Base. ff, when not nil, is m's
// trees laid out flat, else they are laid out here when x has enough rows
// to pay for it.
func (m *Model) sums(x []float32, ff *flatForest) []float32 {
	if m.Features <= 0 || len(x)%m.Features != 0 {
		panic(fmt.Sprintf("tree: %d numbers for rows of %d features", len(x), m.Features))
	}
	n := len(x) / m.Features
	k := m.Outputs
	raw := make([]float32, n*k)
	f := m.Features
	// Each tree's scaled value is rounded before it is added, by the
	// float32 conversions below, so no CPU fuses the multiply into the
	// add: answers are the same on every architecture, and the same as a
	// Model whose leaves hold the scaled values, as Module.Model makes.
	// Enough rows pay for laying the trees out flat first.
	if ff == nil && n >= 16 {
		ff = flatten(m)
	}
	parallel(n, 0, 256, func(lo, hi int) {
		var buf []float32
		if len(m.Categories) > 0 {
			buf = make([]float32, min(hi-lo, predictBlock)*f)
		}
		// Rows go a block at a time through one tree after another, so
		// a tree's nodes stay in cache for the block. Each row still adds
		// up its trees in order.
		var leafAt [predictBlock]int32
		for b := lo; b < hi; b += predictBlock {
			e := min(b+predictBlock, hi)
			rows := x[b*f : e*f]
			if buf != nil {
				rows = buf[:len(rows)]
				copy(rows, x[b*f:e*f])
				for i := 0; i < len(rows); i += f {
					codes(rows[i:i+f], m.Categories)
				}
			}
			for i := b; i < e; i++ {
				copy(raw[i*k:i*k+k], m.Base)
			}
			for t := range m.Trees {
				if ff != nil && ff.root[t] >= 0 {
					out, sc := ff.out[t], m.Scale
					ats := leafAt[:e-b]
					ff.leaves(t, rows, f, ats)
					for i := b; i < e; i++ {
						at := ats[i-b]
						if out >= 0 {
							raw[i*k+int(out)] += float32(sc * ff.values[at])
							continue
						}
						v := ff.values[at : at+int32(k)]
						r := raw[i*k : i*k+k]
						for j := range r {
							r[j] += float32(sc * v[j])
						}
					}
					continue
				}
				tr := &m.Trees[t]
				for i := b; i < e; i++ {
					row := rows[(i-b)*f : (i-b+1)*f]
					var leaf int32
					if tr.Cats == nil {
						leaf = tr.leafAmounts(row)
					} else {
						leaf = tr.leaf(row)
					}
					v := tr.Value[int(leaf)*k : int(leaf)*k+k]
					r := raw[i*k : i*k+k]
					for j := range r {
						r[j] += float32(m.Scale * v[j])
					}
				}
			}
		}
	})
	return raw
}

// answer applies m's link to raw, n rows of Outputs sums.
func (m *Model) answer(raw []float32, n int) []float32 {
	switch m.Link {
	case Sigmoid:
		out := make([]float32, 2*n)
		for i, v := range raw {
			p := sigmoid(v)
			out[2*i], out[2*i+1] = 1-p, p
		}
		return out
	case Softmax:
		for i := range n {
			softmax(raw[i*m.Outputs : (i+1)*m.Outputs])
		}
	case Isolation:
		for i, v := range raw {
			raw[i] = float32(math.Exp2(-float64(v)))
		}
	case Exp:
		for i, v := range raw {
			raw[i] = float32(math.Exp(float64(v)))
		}
	}
	return raw
}

// Class returns the most likely class of each row of a Classification
// model's Predict output p.
func (m *Model) Class(p []float32) []int {
	c := make([]int, len(p)/max(m.Classes, 1))
	for i := range c {
		row := p[i*m.Classes : (i+1)*m.Classes]
		for j, v := range row {
			if v > row[c[i]] {
				c[i] = j
			}
		}
	}
	return c
}

func sigmoid(v float32) float32 { return float32(1 / (1 + math.Exp(-float64(v)))) }

func softmax(r []float32) {
	hi := r[0]
	for _, v := range r {
		hi = max(hi, v)
	}
	var sum float64
	for j, v := range r {
		e := math.Exp(float64(v - hi))
		r[j] = float32(e)
		sum += e
	}
	for j := range r {
		r[j] = float32(float64(r[j]) / sum)
	}
}

// parallel calls f over [0, n) in contiguous chunks of at least grain on
// up to workers goroutines, or GOMAXPROCS when workers is 0.
func parallel(n, workers, grain int, f func(lo, hi int)) {
	if workers <= 0 {
		workers = runtime.GOMAXPROCS(0)
	}
	workers = min(workers, max(n/grain, 1))
	if workers <= 1 {
		f(0, n)
		return
	}
	var wg par.Group
	step := (n + workers - 1) / workers
	for lo := 0; lo < n; lo += step {
		wg.Go(func() { f(lo, min(lo+step, n)) })
	}
	wg.Wait()
}
