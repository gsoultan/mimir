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
	"fmt"
	"math"
	"slices"
	"sync"

	"github.com/gsoultan/mimir/tabular"
	"github.com/gsoultan/mimir/tensor"
)

// MaxCategories is the most categories a categorical column may have.
const MaxCategories = 254

// Category marks a column that holds categories, such as a region or a
// plan, rather than an amount. A tree splits it on a set of its
// categories, as LightGBM does, rather than on a threshold, which finds in
// one split what one-hot columns take many to find.
type Category struct {
	// Feature is the column of whole-number codes 0, 1, 2 and so on, or
	// the first of Width one-hot columns. NaN, or no one-hot column set,
	// is a missing value.
	Feature int `json:"feature"`
	// Width, when above 0, is the number of one-hot columns from Feature
	// on, column Feature+c set (above 0.5) for category c.
	Width int `json:"width,omitempty"`
}

// Categorical reads the columns of cats as categories. A tree model reads
// rows as they are given, so the columns of a one-hot run stay where they
// are; only the first is split on.
func Categorical(cats ...Category) Option {
	return func(c *config) { c.cats = append(c.cats, cats...) }
}

// checkCategories reports an error unless cats name distinct columns of
// rows of f features.
func checkCategories(cats []Category, f int) error {
	used := make([]bool, f)
	for _, ct := range cats {
		w := max(ct.Width, 1)
		if ct.Feature < 0 || ct.Width < 0 || ct.Width > MaxCategories || ct.Feature+w > f {
			return fmt.Errorf("tree: category column %d of width %d for rows of %d features: %w", ct.Feature, ct.Width, f, tensor.ErrShape)
		}
		for j := ct.Feature; j < ct.Feature+w; j++ {
			if used[j] {
				return fmt.Errorf("tree: feature %d is in two category columns: %w", j, tensor.ErrShape)
			}
			used[j] = true
		}
	}
	return nil
}

// codes sets the first column of each one-hot run of cats in row to its
// category's code, or NaN when none is set, and returns row.
func codes(row []float32, cats []Category) []float32 {
	for _, ct := range cats {
		if ct.Width == 0 {
			continue
		}
		code := float32(math.NaN())
		for c, v := range row[ct.Feature : ct.Feature+ct.Width] {
			if v > 0.5 {
				code = float32(c)
				break
			}
		}
		row[ct.Feature] = code
	}
	return row
}

// coded returns d with its one-hot runs read as codes, as codes does,
// and how many categories each feature has: 0 for an amount. It reports
// an error if a code column holds anything but whole numbers 0 to
// MaxCategories-1, or NaN.
func coded(d tabular.Data, cats []Category) (tabular.Data, []int, error) {
	if len(cats) == 0 {
		return d, nil, nil
	}
	if err := checkCategories(cats, d.Features); err != nil {
		return d, nil, err
	}
	f := d.Features
	n := d.Rows()
	x := slices.Clone(d.X)
	for i := range n {
		codes(x[i*f:(i+1)*f], cats)
	}
	count := make([]int, f)
	for _, ct := range cats {
		if ct.Width > 0 {
			count[ct.Feature] = ct.Width
			continue
		}
		top := 0
		for i := range n {
			v := x[i*f+ct.Feature]
			if v != v {
				continue
			}
			if v < 0 || v >= MaxCategories || v != float32(math.Trunc(float64(v))) {
				return d, nil, fmt.Errorf("tree: category column %d holds %v; codes are whole numbers 0 to %d: %w", ct.Feature, v, MaxCategories-1, tensor.ErrShape)
			}
			top = max(top, int(v)+1)
		}
		count[ct.Feature] = max(top, 1)
	}
	d.X = x
	return d, count, nil
}

// splittable returns the features a tree may split on: all of f but the
// one-hot columns after the first of each run, which codes leaves unread.
func splittable(f int, cats []Category) []int {
	skip := make([]bool, f)
	for _, ct := range cats {
		for j := ct.Feature + 1; j < ct.Feature+ct.Width; j++ {
			skip[j] = true
		}
	}
	feats := make([]int, 0, f)
	for j := range f {
		if !skip[j] {
			feats = append(feats, j)
		}
	}
	return feats
}

// catSmooth is added to each category's hessian before the categories are
// ordered by their gradients, so a rare one does not sort to an end on a
// few rows, as LightGBM's cat_smooth does.
const catSmooth = 10

// bestCat returns the best split of categorical feature j into a set of
// categories and the rest. It orders the categories by gradient over
// hessian and tries every cut of that order, which for one output finds
// the best of all sets (Fisher, 1958); for several, it does so for each
// output's order.
func (gr *grower) bestCat(h []float64, j int, total []float64, parent float64) split {
	k, s := gr.k, gr.stride()
	sc := catScratches.Get().(*catScratch)
	defer catScratches.Put(sc)
	*sc = catScratch{gr: gr, h: h, k: k, s: s, total: total, parent: parent,
		present: sc.present[:0], ord: sc.ord, bestSet: sc.bestSet[:0], bestLeft: sc.bestLeft[:0],
		left: grow(sc.left, s), right: grow(sc.right, s), cum: grow(sc.cum, s)}
	sc.miss = h[:s:s]
	for c := range len(h)/s - 1 {
		if h[(c+1)*s+2*k] > 0 {
			sc.present = append(sc.present, c)
		}
	}
	sc.best = split{feature: j}
	if len(sc.present) < 2 && sc.miss[2*k] == 0 {
		return sc.best
	}
	for o := range k {
		ord := sc.order(o)
		clear(sc.cum)
		for i, c := range ord[:max(len(ord)-1, 0)] {
			for q, v := range sc.cat(c) {
				sc.cum[q] += v
			}
			sc.both(ord[:i+1])
		}
	}
	if len(sc.present) > 0 && sc.miss[2*k] > 0 {
		// Every present category left, the missing rows right.
		clear(sc.cum)
		for _, c := range sc.present {
			for q, v := range sc.cat(c) {
				sc.cum[q] += v
			}
		}
		sc.try(sc.present, false)
	}
	best := sc.best
	if best.gain > 0 {
		best.left = slices.Clone(sc.bestLeft)
		best.cats = make([]uint64, (len(h)/s-1+63)/64)
		for _, c := range sc.bestSet {
			best.cats[c>>6] |= 1 << (c & 63)
		}
	}
	return best
}

// catScratch is one bestCat search: its feature's bins and the slices it
// works in, kept between searches so a search allocates only the split it
// returns.
type catScratch struct {
	gr               *grower
	h, miss, total   []float64
	k, s             int
	parent           float64
	present, ord     []int
	left, right, cum []float64
	best             split
	bestLeft         []float64
	bestSet          []int
}

var catScratches = sync.Pool{New: func() any { return new(catScratch) }}

// grow returns b with length n, reusing its memory when it is enough.
func grow(b []float64, n int) []float64 {
	if cap(b) < n {
		return make([]float64, n)
	}
	return b[:n]
}

// cat is category c's bin.
func (sc *catScratch) cat(c int) []float64 { return sc.h[(c+1)*sc.s : (c+2)*sc.s] }

// order sorts the present categories by output o's gradient over hessian.
func (sc *catScratch) order(o int) []int {
	sc.ord = append(sc.ord[:0], sc.present...)
	k := sc.k
	slices.SortStableFunc(sc.ord, func(a, b int) int {
		ea, eb := sc.cat(a), sc.cat(b)
		ra, rb := ea[o]/(ea[k+o]+catSmooth), eb[o]/(eb[k+o]+catSmooth)
		switch {
		case ra < rb:
			return -1
		case ra > rb:
			return 1
		}
		return 0
	})
	return sc.ord
}

// both tries set, whose sums are in cum, with the missing rows on either
// side, or on the right when there are none.
func (sc *catScratch) both(set []int) {
	if sc.miss[2*sc.k] > 0 {
		sc.try(set, true)
		sc.try(set, false)
	} else {
		sc.try(set, false)
	}
}

// try keeps set as the best split so far if it is.
func (sc *catScratch) try(set []int, missLeft bool) {
	gr, k, s := sc.gr, sc.k, sc.s
	cfg := gr.cfg
	left, right := sc.left, sc.right
	for i := range s {
		left[i] = sc.cum[i]
		if missLeft {
			left[i] += sc.miss[i]
		}
		right[i] = sc.total[i] - left[i]
	}
	if left[2*k] < float64(cfg.minLeaf) || right[2*k] < float64(cfg.minLeaf) {
		return
	}
	var wl, wr, score float64
	for o := range k {
		wl += left[k+o]
		wr += right[k+o]
		score += left[o]*left[o]/(left[k+o]+cfg.l2) + right[o]*right[o]/(right[k+o]+cfg.l2)
	}
	if gr.regularized() {
		score = gr.sides(left) + gr.sides(right)
	}
	if wl < cfg.minWeight || wr < cfg.minWeight {
		return
	}
	if g := score - sc.parent; g > sc.best.gain {
		sc.best = split{gain: g, feature: sc.best.feature, missLeft: missLeft}
		sc.bestLeft = append(sc.bestLeft[:0], left[:2*k]...)
		sc.bestSet = append(sc.bestSet[:0], set...)
	}
}
