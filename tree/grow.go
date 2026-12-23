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
	"math"
	"math/rand/v2"
	"runtime"
	"slices"
	"sync"
	"sync/atomic"

	"github.com/gsoultan/mimir/internal/par"
)

// A grower grows one tree from gradients, the way XGBoost does: each row i
// has a gradient g and a hessian h for each of k outputs, a leaf answers
// -G/(H+lambda) per output, from the sums G and H of its rows, and a split
// gains G²/(H+lambda) summed over its two sides less the same for the
// node it splits. With g = -y and h = 1 a leaf is the mean answer and the
// gain is the fall in squared error, as in a regression tree; with y a
// row's class one-hot, the fall in Gini impurity, as in a classification
// tree.
type grower struct {
	b *binned
	k int
	// gh holds each row's gradients, hessians and a count of one, a
	// histogram bin's stride apart, as interleave lays them out.
	gh      []float32
	feats   []int // the features the tree may split on
	perNode int   // features to draw at each node, or 0 for all of feats
	rng     *rand.Rand
	workers int
	cfg     *config
	gain    []float64 // the gain of the splits on each feature
	t       Tree
	free    [][]float64
	spare   []levelNode // a level's memory, for the one after next
	// leafOf, when not nil, is set to the leaf each grown row ends in.
	leafOf []int32
	tmp    []int32
	// mono, when not nil, holds each feature's monotone rule: +1 if the
	// answer may only rise with it, -1 if only fall, 0 if free. bounds
	// then holds each node's least and greatest allowed value.
	mono   []int8
	bounds [][2]float64
	// l1 and maxDelta, when either is above 0, regularize the leaves as
	// XGBoost's alpha and max_delta_step do; see weight and score.
	l1, maxDelta float64
	// colLevel and colNode, when between 0 and 1, are the fractions of
	// the tree's features each level, and of a level's each node, may
	// split on, as XGBoost's colsample_bylevel and colsample_bynode; 0
	// and 1 are every feature.
	colLevel, colNode float64
	// slab holds the sums of G and H of the nodes of the tree being
	// grown, carved out by floats so a node's sums are no allocation of
	// their own.
	slab []float64
	// offs, featBuf and parts are scratch that histogram, levelHistograms
	// and node reuse from one node to the next.
	offs    []int
	featBuf []int
	parts   [][]float64
	// sh, when on, shares the tree's sums with a Group: every member
	// grows the same tree from all the members' rows. colRng then draws
	// the features to split on, the same on every member, and counts
	// holds the level's nodes' rows on all of them.
	sh     *shared
	colRng *rand.Rand
	counts []float64
}

// floats returns n zeroed float64s that stay the grower's for as long as
// it lives, cut from a slab of many so that each node's sums cost no
// allocation of their own. It is not safe for concurrent use.
func (gr *grower) floats(n int) []float64 {
	if len(gr.slab)+n > cap(gr.slab) {
		gr.slab = make([]float64, 0, max(4096, n))
	}
	l := len(gr.slab)
	gr.slab = gr.slab[:l+n]
	return gr.slab[l : l+n : l+n]
}

// regularized reports whether leaves take an L1 penalty or a step cap,
// so values and gains are found by weight and score.
func (gr *grower) regularized() bool { return gr.l1 > 0 || gr.maxDelta > 0 }

// weight returns the value of a leaf whose rows' gradients and hessians
// sum to g and h, held within lo and hi: -T(g)/(h+lambda), where T pulls g
// toward 0 by the L1 penalty, capped at the max delta step, as XGBoost's
// CalcWeight.
func (gr *grower) weight(g, h, lo, hi float64) float64 {
	t := g
	if a := gr.l1; a > 0 {
		switch {
		case g > a:
			t = g - a
		case g < -a:
			t = g + a
		default:
			t = 0
		}
	}
	w := -t / (h + gr.cfg.l2)
	if d := gr.maxDelta; d > 0 {
		w = min(max(w, -d), d)
	}
	return min(max(w, lo), hi)
}

// score returns twice the fall in regularized loss that value w brings to
// rows whose gradients and hessians sum to g and h. At w = weight(g, h)
// and no cap it is T(g)²/(h+lambda), XGBoost's gain of a side.
func (gr *grower) score(g, h, w float64) float64 {
	return -(2*g*w + (h+gr.cfg.l2)*w*w) - 2*gr.l1*math.Abs(w)
}

// sides is the score of sums, G for each of k outputs then H for each,
// at each output's weight.
func (gr *grower) sides(v []float64) float64 {
	k := gr.k
	var sc float64
	inf := math.Inf(1)
	for o := range k {
		sc += gr.score(v[o], v[k+o], gr.weight(v[o], v[k+o], -inf, inf))
	}
	return sc
}

// draw returns a random fraction frac of feats, at least one, in a new
// slice; for frac 0 or 1, feats itself.
func (gr *grower) draw(feats []int, frac float64) []int {
	if frac <= 0 || frac >= 1 {
		return feats
	}
	d := slices.Clone(feats)
	rng := gr.rng
	if gr.colRng != nil {
		rng = gr.colRng
	}
	rng.Shuffle(len(d), func(a, b int) { d[a], d[b] = d[b], d[a] })
	return d[:max(1, int(math.Round(frac*float64(len(d)))))]
}

func (gr *grower) workerCount() int {
	if gr.workers <= 0 {
		return runtime.GOMAXPROCS(0)
	}
	return gr.workers
}

// stride is the length of one bin's sums: G and H for each output, then
// the row count, padded to a multiple of four so a bin is whole vector
// registers and, for up to three outputs, one 32- or 64-byte line.
func (gr *grower) stride() int { return (2*gr.k + 1 + 3) &^ 3 }

type split struct {
	gain     float64
	feature  int
	bin      int // rows in bins 1..bin go left
	missLeft bool
	left     []float64 // the left side's sums of G and H
	// l holds the left side's sums instead of left, which is then nil,
	// for up to three outputs, so a better split found costs no
	// allocation.
	l [6]float64
	// cats, for a split on a category, holds the codes sent left, a bit
	// each.
	cats []uint64
	// wl and wr are the two sides' values, under a monotone rule.
	wl, wr float64
}

// grow grows a tree from rows, which it reorders.
func (gr *grower) grow(rows []int32) Tree {
	gr.t = Tree{}
	k, sz := gr.k, gr.stride()
	sums := make([]float64, 2*k)
	for _, r := range rows {
		for j := range k {
			sums[j] += float64(gr.gh[int(r)*sz+j])
			sums[k+j] += float64(gr.gh[int(r)*sz+k+j])
		}
	}
	gr.sh.sum(sums)
	gr.bounds = gr.bounds[:0]
	inf := math.Inf(1)
	if gr.perNode == 0 || gr.sh.on() {
		gr.levels(rows, sums)
	} else {
		gr.node(rows, nil, sums, 0, -inf, inf)
	}
	return gr.t
}

// newNode adds a leaf whose rows' sums of G and H are sums, and returns
// its id.
func (gr *grower) newNode(sums []float64, lo, hi float64) int32 {
	k := gr.k
	id := int32(len(gr.t.Feature))
	gr.t.Feature = append(gr.t.Feature, -1)
	gr.t.Threshold = append(gr.t.Threshold, 0)
	gr.t.MissingLeft = append(gr.t.MissingLeft, false)
	gr.t.Left = append(gr.t.Left, -1)
	gr.t.Right = append(gr.t.Right, -1)
	if gr.t.Cats != nil {
		gr.t.Cats = append(gr.t.Cats, nil)
	}
	if gr.mono != nil {
		gr.bounds = append(gr.bounds, [2]float64{lo, hi})
	}
	for j := range k {
		if gr.regularized() {
			gr.t.Value = append(gr.t.Value, float32(gr.weight(sums[j], sums[k+j], lo, hi)))
			continue
		}
		gr.t.Value = append(gr.t.Value, float32(min(max(-sums[j]/(sums[k+j]+gr.cfg.l2), lo), hi)))
	}
	return id
}

// setSplit makes node id split as sp does.
func (gr *grower) setSplit(id int32, sp split) {
	gr.gain[sp.feature] += sp.gain
	gr.t.Feature[id] = int32(sp.feature)
	gr.t.MissingLeft[id] = sp.missLeft
	if sp.cats != nil {
		if gr.t.Cats == nil {
			gr.t.Cats = make([][]uint64, len(gr.t.Feature))
		}
		gr.t.Cats[id] = sp.cats
		return
	}
	gr.t.Threshold[id] = gr.b.edges[sp.feature][sp.bin-1]
}

// childBounds returns the bounds on the values of the two sides of sp,
// of a node bounded by lo and hi: a monotone rule caps the side that must
// stay lower at the middle of the two, and floors the other there, so no
// split below can turn the rule around.
func (gr *grower) childBounds(sp split, lo, hi float64) (llo, lhi, rlo, rhi float64) {
	llo, lhi, rlo, rhi = lo, hi, lo, hi
	if gr.mono == nil {
		return
	}
	mid := (sp.wl + sp.wr) / 2
	switch gr.mono[sp.feature] {
	case 1:
		lhi, rlo = mid, mid
	case -1:
		llo, rhi = mid, mid
	}
	return
}

// A level node is a node of the level levels is growing: its rows are
// rows[lo:hi] of the tree's rows.
type levelNode struct {
	lo, hi int
	id     int32
	sums   []float64
	hist   []float64
	// parent, when not nil, is the parent's histogram, from which this
	// node's is found by taking away its sibling's.
	parent  []float64
	sibling int // the index of the sibling in the level
	sp      split
	// vlo and vhi bound the node's value, under a monotone rule.
	vlo, vhi float64
}

// levelBytes bounds the histograms a level grown at once may hold.
var levelBytes = 64 << 20

// levels grows the tree from rows a level at a time, the way XGBoost's
// depthwise growth does, and gives the same tree node grows: every node
// of a level that may split has its histogram summed in one pass over
// the level's rows, shared evenly among the workers whatever the size of
// each node, and the nodes find and make their splits side by side. As
// in node, the larger child's histogram is its parent's less the smaller
// child's.
func (gr *grower) levels(rows []int32, sums []float64) {
	cfg, workers := gr.cfg, gr.workerCount()
	inf := math.Inf(1)
	level := []levelNode{{lo: 0, hi: len(rows), id: gr.newNode(sums, -inf, inf), sums: sums, vlo: -inf, vhi: inf}}
	for depth := 0; len(level) > 0; depth++ {
		if gr.sh.failed() {
			return // the group failed: the run ends with its error
		}
		// Each node's rows: this member's, or every member's in a group.
		gr.counts = gr.counts[:0]
		for i := range level {
			gr.counts = append(gr.counts, float64(level[i].hi-level[i].lo))
		}
		gr.sh.sum(gr.counts)
		count := func(i int) int { return int(math.Round(gr.counts[i])) }
		// The nodes that may split.
		var open []int
		isOpen := make([]bool, len(level))
		for i := range level {
			n := &level[i]
			if depth >= cfg.maxDepth || count(i) < 2*cfg.minLeaf {
				gr.leaf(rows[n.lo:n.hi], n.id)
				continue
			}
			open = append(open, i)
			isOpen[i] = true
		}
		// A level of many open nodes would hold a histogram for each at
		// once, which for deep trees, such as a forest's, is more memory
		// than the table itself: they are grown one at a time instead,
		// depth first, holding a histogram per depth.
		if len(open) > 1 && len(open)*gr.b.total*gr.stride()*8 > levelBytes && !gr.sh.on() {
			for i := range level {
				if n := &level[i]; n.parent != nil && i < n.sibling {
					gr.release(n.parent)
				}
			}
			for _, i := range open {
				n := &level[i]
				gr.nodeAt(n.id, rows[n.lo:n.hi], nil, n.sums, depth, n.vlo, n.vhi)
			}
			return
		}
		// Sum the histograms of the open nodes that have no parent's to
		// take theirs from, or are the smaller of two open siblings; the
		// others' are their parent's less their sibling's.
		var need []int
		for _, i := range open {
			n := &level[i]
			if n.parent == nil || !isOpen[n.sibling] {
				need = append(need, i)
				continue
			}
			mine, theirs := count(i), count(n.sibling)
			if mine < theirs || (mine == theirs && i < n.sibling) {
				need = append(need, i)
			}
		}
		gr.levelHistograms(rows, level, need)
		gr.shareHistograms(level, need)
		taken := make([]bool, len(level))
		var derive []int
		for _, i := range open {
			if level[i].hist == nil {
				derive = append(derive, i)
				taken[i] = true
			}
		}
		parallel(len(derive), workers, 1, func(lo, hi int) {
			for _, i := range derive[lo:hi] {
				n := &level[i]
				for j, v := range level[n.sibling].hist {
					n.parent[j] -= v
				}
				n.hist = n.parent
			}
		})
		for i := range level {
			// Release each parent's histogram that no child took over,
			// once for the pair.
			if n := &level[i]; n.parent != nil && i < n.sibling && !taken[i] && !taken[n.sibling] {
				gr.release(n.parent)
			}
		}
		for i := range level {
			level[i].parent = nil
		}
		// Find each open node's best split, and send its rows left or right.
		inner := 1
		if len(open) < workers {
			inner = workers
		}
		// The features each open node may split on: all the tree's, or
		// a draw for the level and then for each node.
		var nodeFeats [][]int
		if (gr.colLevel > 0 && gr.colLevel < 1) || (gr.colNode > 0 && gr.colNode < 1) {
			lf := gr.draw(gr.feats, gr.colLevel)
			nodeFeats = make([][]int, len(level))
			for _, i := range open {
				nodeFeats[i] = gr.draw(lf, gr.colNode)
			}
		}
		// Each open node's left sums, cut here as floats may not be cut
		// side by side.
		k := gr.k
		lefts := gr.floats(2 * k * len(open))
		parallel(len(open), workers/inner, 1, func(lo, hi int) {
			for oi := lo; oi < hi; oi++ {
				n := &level[open[oi]]
				feats := gr.feats
				if nodeFeats != nil {
					feats = nodeFeats[open[oi]]
				}
				n.sp = gr.best(n.hist, feats, n.sums, count(open[oi]), inner, n.vlo, n.vhi, lefts[2*k*oi:2*k*(oi+1):2*k*(oi+1)])
			}
		})
		var split []int
		for _, i := range open {
			n := &level[i]
			if n.sp.gain <= cfg.minGain {
				gr.leaf(rows[n.lo:n.hi], n.id)
				gr.release(n.hist)
				n.hist = nil
				continue
			}
			split = append(split, i)
		}
		mid := gr.partitionLevel(rows, level, split)
		// The next level: each split node's two children, in order.
		// The next level is laid out in the last but one's memory.
		next := slices.Grow(gr.spare[:0], 2*len(split))
		for _, i := range split {
			n := &level[i]
			sp := n.sp
			gr.setSplit(n.id, sp)
			rs := gr.floats(2 * k)
			for j := range rs {
				rs[j] = n.sums[j] - sp.left[j]
			}
			llo, lhi, rlo, rhi := gr.childBounds(sp, n.vlo, n.vhi)
			l, r := gr.newNode(sp.left, llo, lhi), gr.newNode(rs, rlo, rhi)
			gr.t.Left[n.id], gr.t.Right[n.id] = l, r
			li := len(next)
			next = append(next,
				levelNode{lo: n.lo, hi: mid[i], id: l, sums: sp.left, parent: n.hist, sibling: li + 1, vlo: llo, vhi: lhi},
				levelNode{lo: mid[i], hi: n.hi, id: r, sums: rs, parent: n.hist, sibling: li, vlo: rlo, vhi: rhi})
		}
		for _, i := range open {
			level[i].hist = nil
		}
		gr.spare, level = level[:0], next
	}
}

// shareHistograms adds up the histograms of the nodes need of level
// across the group, in one sum: each member summed its own rows'. The
// others' are then their parent's, already shared, less their sibling's.
func (gr *grower) shareHistograms(level []levelNode, need []int) {
	if !gr.sh.on() || len(need) == 0 {
		return
	}
	// Only each bin's sums and count travel, not the padding of its
	// stride.
	sz, used := gr.stride(), 2*gr.k+1
	bins := len(level[need[0]].hist) / sz
	all := slices.Grow(gr.sh.buf[:0], bins*used*len(need))
	for _, i := range need {
		h := level[i].hist
		for b := range bins {
			all = append(all, h[b*sz:b*sz+used]...)
		}
	}
	gr.sh.buf = all
	gr.sh.sum(all)
	at := 0
	for _, i := range need {
		h := level[i].hist
		for b := range bins {
			copy(h[b*sz:b*sz+used], all[at:at+used])
			at += used
		}
	}
}

// partitionLevel partitions the rows of each node split of level, as
// partition does, the workers sharing all the nodes' rows evenly whatever
// each node's size, and returns where each node's right side starts.
func (gr *grower) partitionLevel(rows []int32, level []levelNode, split []int) []int {
	mid := make([]int, len(level))
	workers := gr.workerCount()
	total := 0
	for _, i := range split {
		total += level[i].hi - level[i].lo
		// A node with no rows here, as one of a group's can be, has
		// none on either side.
		mid[i] = level[i].lo
	}
	const grain = 16384
	if workers == 1 || total < 2*grain {
		for _, i := range split {
			n := &level[i]
			mid[i] = n.lo + partitionSerial(gr.b, rows[n.lo:n.hi], n.sp)
		}
		return mid
	}
	// Pieces of at most step rows, none across two nodes, a few for each
	// worker so that they finish together.
	step := max(grain/4, (total+4*workers-1)/(4*workers))
	type piece struct {
		node, lo, hi, left int
	}
	var pieces []piece
	for _, i := range split {
		n := &level[i]
		for lo := n.lo; lo < n.hi; lo += step {
			pieces = append(pieces, piece{node: i, lo: lo, hi: min(lo+step, n.hi)})
		}
	}
	var next atomic.Int64
	run := func(f func(j int)) {
		next.Store(0)
		var wg par.Group
		for range min(workers, len(pieces)) {
			wg.Go(func() {
				for {
					j := int(next.Add(1)) - 1
					if j >= len(pieces) {
						return
					}
					f(j)
				}
			})
		}
		wg.Wait()
	}
	run(func(j int) {
		p := &pieces[j]
		p.left = partitionSerial(gr.b, rows[p.lo:p.hi], level[p.node].sp)
	})
	// Each piece's lefts and rights go to their places in its node, the
	// pieces' lefts in order, then their rights.
	gr.tmp = slices.Grow(gr.tmp[:0], len(rows))[:len(rows)]
	type place struct{ l, r int }
	places := make([]place, len(pieces))
	for j := 0; j < len(pieces); {
		node := pieces[j].node
		e, lefts := j, 0
		for ; e < len(pieces) && pieces[e].node == node; e++ {
			lefts += pieces[e].left
		}
		l, r := level[node].lo, level[node].lo+lefts
		mid[node] = r
		for ; j < e; j++ {
			places[j] = place{l, r}
			l += pieces[j].left
			r += pieces[j].hi - pieces[j].lo - pieces[j].left
		}
	}
	run(func(j int) {
		p, pl := &pieces[j], places[j]
		copy(gr.tmp[pl.l:], rows[p.lo:p.lo+p.left])
		copy(gr.tmp[pl.r:], rows[p.lo+p.left:p.hi])
	})
	run(func(j int) { copy(rows[pieces[j].lo:pieces[j].hi], gr.tmp[pieces[j].lo:pieces[j].hi]) })
	return mid
}

// levelHistograms sums the histograms of the nodes need of level, over
// their rows, in one pass that the workers share evenly.
func (gr *grower) levelHistograms(rows []int32, level []levelNode, need []int) {
	if len(need) == 0 {
		return
	}
	sz, workers := gr.stride(), gr.workerCount()
	total := 0
	for _, i := range need {
		total += level[i].hi - level[i].lo
	}
	offs := gr.offsets(gr.feats)
	const grain = 8192
	work := min(workers, max(total/grain, 1))
	// Each worker takes an equal run of the nodes' rows, laid end to end.
	// A piece is the part of one node's rows that one worker sums: the
	// first piece of a node sums into the node's histogram, the others
	// into histograms of their own, added in afterwards.
	type piece struct {
		node   int // index into need
		lo, hi int // rows of the node, from rows' start
		at     int // where the piece starts end to end
		hist   []float64
	}
	pieces := make([][]piece, work)
	step := (total + work - 1) / work
	var extra []piece
	at := 0
	for ni, i := range need {
		n := &level[i]
		n.hist = gr.allocDirty()
		if n.lo == n.hi {
			clear(n.hist) // none of a group's node's rows are this member's
		}
		for lo := n.lo; lo < n.hi; {
			w := at / step
			hi := min(n.hi, lo+(w+1)*step-at)
			p := piece{node: ni, lo: lo, hi: hi, at: at, hist: n.hist}
			if lo != n.lo {
				p.hist = gr.allocDirty()
				extra = append(extra, p)
			}
			pieces[w] = append(pieces[w], p)
			at += hi - lo
			lo = hi
		}
	}
	parallel(work, work, 1, func(wlo, whi int) {
		for w := wlo; w < whi; w++ {
			for _, p := range pieces[w] {
				clear(p.hist)
				addRows(p.hist, gr.b, gr.feats, offs, rows[p.lo:p.hi], gr.gh, sz)
			}
		}
	})
	// Add the extra pieces in, each node's in order, the nodes side by side.
	var groups [][]piece
	for i, p := range extra {
		if i == 0 || p.node != extra[i-1].node {
			groups = append(groups, nil)
		}
		groups[len(groups)-1] = append(groups[len(groups)-1], p)
	}
	parallel(len(groups), workers, 1, func(lo, hi int) {
		for _, g := range groups[lo:hi] {
			dst := level[need[g[0].node]].hist
			for _, p := range g {
				for j, v := range p.hist {
					dst[j] += v
				}
			}
		}
	})
	for _, p := range extra {
		gr.release(p.hist)
	}
}

// node grows the subtree of rows at depth, whose sums of G and H are
// sums, and returns its root. hist, when not nil, is rows' histogram over
// gr.feats, which node takes over.
func (gr *grower) node(rows []int32, hist, sums []float64, depth int, vlo, vhi float64) int32 {
	return gr.nodeAt(gr.newNode(sums, vlo, vhi), rows, hist, sums, depth, vlo, vhi)
}

// nodeAt is node for the node id, already made.
func (gr *grower) nodeAt(id int32, rows []int32, hist, sums []float64, depth int, vlo, vhi float64) int32 {
	k := gr.k
	cfg := gr.cfg
	if depth >= cfg.maxDepth || len(rows) < 2*cfg.minLeaf {
		gr.release(hist)
		gr.leaf(rows, id)
		return id
	}
	feats := gr.feats
	if gr.perNode > 0 && gr.perNode < len(feats) {
		gr.featBuf = append(gr.featBuf[:0], feats...)
		feats = gr.featBuf
		gr.rng.Shuffle(len(feats), func(a, b int) { feats[a], feats[b] = feats[b], feats[a] })
		feats = feats[:gr.perNode]
		gr.release(hist)
		hist = nil
	}
	if hist == nil {
		hist = gr.histogram(rows, feats)
	}
	best := gr.best(hist, feats, sums, len(rows), gr.workers, vlo, vhi, gr.floats(2*k))
	if best.gain <= cfg.minGain {
		gr.release(hist)
		gr.leaf(rows, id)
		return id
	}
	lo := gr.partition(rows, best)
	left, right := rows[:lo], rows[lo:]
	gr.setSplit(id, best)
	var hl, hr []float64
	if gr.perNode == 0 {
		// The larger side's histogram is the parent's less the smaller's.
		small := left
		if len(right) < len(left) {
			small = right
		}
		hs := gr.histogram(small, feats)
		for i, v := range hs {
			hist[i] -= v
		}
		hl, hr = hs, hist
		if len(right) < len(left) {
			hl, hr = hist, hs
		}
	} else {
		gr.release(hist)
	}
	rs := gr.floats(2 * k)
	for i := range rs {
		rs[i] = sums[i] - best.left[i]
	}
	llo, lhi, rlo, rhi := gr.childBounds(best, vlo, vhi)
	l := gr.node(left, hl, best.left, depth+1, llo, lhi)
	r := gr.node(right, hr, rs, depth+1, rlo, rhi)
	gr.t.Left[id], gr.t.Right[id] = l, r
	return id
}

// histogram sums each row's gradients, hessians and count into its bin of
// every feature in feats.
func (gr *grower) histogram(rows []int32, feats []int) []float64 {
	sz := gr.stride()
	offs := gr.offsets(feats)
	const grain = 8192
	work := min(max(gr.workers, 1), max(len(rows)/grain, 1))
	if gr.workers <= 0 {
		work = min(runtime.GOMAXPROCS(0), max(len(rows)/grain, 1))
	}
	// A node that draws a few features reads only their bins: clearing
	// and merging the rest of the histogram is wasted work.
	every := len(feats) >= gr.b.f
	alloc := func() []float64 {
		if every {
			return gr.alloc()
		}
		h := gr.allocDirty()
		for _, j := range feats {
			clear(h[gr.b.off[j]*sz : (gr.b.off[j]+gr.b.nb[j])*sz])
		}
		return h
	}
	hist := alloc()
	if work == 1 {
		// Too few rows to split among goroutines: split the features
		// among them instead, once there are enough rows to pay for it.
		w := gr.workers
		if len(rows) < 1024 || len(feats) < 2*4 || w == 1 {
			// Called directly, as parallel would: a closure handed to
			// parallel is an allocation even when it runs it in place.
			addRows(hist, gr.b, feats, offs, rows, gr.gh, sz)
			return hist
		}
		parallel(len(feats), w, 4, func(lo, hi int) {
			addRows(hist, gr.b, feats[lo:hi], offs[lo:hi], rows, gr.gh, sz)
		})
		return hist
	}
	// Each goroutine sums a run of rows into a histogram of its own.
	gr.parts = slices.Grow(gr.parts[:0], work)[:work]
	parts := gr.parts
	parts[0] = hist
	for w := 1; w < work; w++ {
		parts[w] = alloc()
	}
	step := (len(rows) + work - 1) / work
	var wg par.Group
	for w := range work {
		lo, hi := min(w*step, len(rows)), min((w+1)*step, len(rows))
		wg.Go(func() { addRows(parts[w], gr.b, feats, offs, rows[lo:hi], gr.gh, sz) })
	}
	wg.Wait()
	for _, p := range parts[1:] {
		if every {
			addTo(hist, p)
		} else {
			for _, j := range feats {
				lo, hi := gr.b.off[j]*sz, (gr.b.off[j]+gr.b.nb[j])*sz
				addTo(hist[lo:hi], p[lo:hi])
			}
		}
		gr.release(p)
	}
	clear(parts)
	return hist
}

// addTo adds src to dst, element by element.
func addTo(dst, src []float64) {
	dst = dst[:len(src)]
	for i, v := range src {
		dst[i] += v
	}
}

// interleave lays out the gradients g and hessians h of k outputs a row
// at a time, a stride of sz apart: the row's gradients, its hessians, a
// count of one, and zeros, as a histogram bin holds them.
func interleave(g, h []float32, k, sz int) []float32 {
	n := len(g) / k
	gh := make([]float32, n*sz)
	for i := range n {
		d := gh[i*sz : i*sz+sz]
		copy(d, g[i*k:i*k+k])
		copy(d[k:], h[i*k:i*k+k])
		d[2*k] = 1
	}
	return gh
}

// offsets returns where in a histogram the bins of each of feats start.
// The slice is the grower's, overwritten by the next call.
func (gr *grower) offsets(feats []int) []int {
	gr.offs = gr.offs[:0]
	for _, j := range feats {
		gr.offs = append(gr.offs, gr.b.off[j])
	}
	return gr.offs
}

// best finds the split of most gain on any feature of feats, given the
// node's histogram, its sums of G and H and its row count. The split's
// left sums are written to dst, 2k long, which its left then is.
func (gr *grower) best(hist []float64, feats []int, sums []float64, count, workers int, vlo, vhi float64, dst []float64) split {
	k, s, cfg := gr.k, gr.stride(), gr.cfg
	buf := searchBufs.Get().(*searchBuf)
	f := buf.floats(6 * s)
	total := f[:s:s]
	clear(total)
	copy(total, sums)
	total[2*k] = float64(count)
	reg := gr.regularized()
	var parent float64
	if reg {
		parent = gr.sides(total)
	} else {
		for j := range k {
			parent += total[j] * total[j] / (total[k+j] + cfg.l2)
		}
	}
	work := workers
	if count < 1024 {
		work = 1
	}
	var best split
	if work == 1 || len(feats) < 2*4 {
		// Serially, without a split per feature held at once.
		left, right, cum := f[s:2*s:2*s], f[2*s:3*s:3*s], f[3*s:4*s:4*s]
		out, keep := f[4*s:5*s:5*s], f[5*s:6*s:6*s]
		for _, j := range feats {
			if r := gr.search(hist, j, total, parent, reg, vlo, vhi, left, right, cum, out); r.gain > best.gain {
				best = r
				if r.left != nil {
					best.left = keep[:copy(keep, r.left)]
				}
			}
		}
	} else {
		results := buf.results(len(feats))
		outs := buf.outs(len(feats) * s)
		parallel(len(feats), work, 4, func(lo, hi int) {
			sb := searchBufs.Get().(*searchBuf)
			sc := sb.floats(3 * s)
			for fi := lo; fi < hi; fi++ {
				results[fi] = gr.search(hist, feats[fi], total, parent, reg, vlo, vhi,
					sc[:s:s], sc[s:2*s:2*s], sc[2*s:], outs[fi*s:(fi+1)*s:(fi+1)*s])
			}
			searchBufs.Put(sb)
		})
		for _, r := range results {
			if r.gain > best.gain {
				best = r
			}
		}
		clear(results)
	}
	if best.gain > 0 {
		if best.left != nil {
			copy(dst, best.left)
		} else {
			copy(dst, best.l[:2*k])
		}
		best.left = dst[:2*k]
	}
	searchBufs.Put(buf)
	return best
}

// search finds the best split on feature j, given the node's histogram,
// its totals and parent score, and three stride-long scratch slices; the
// split's left sums, for more than three outputs, are written to out.
func (gr *grower) search(hist []float64, j int, total []float64, parent float64, reg bool, vlo, vhi float64, left, right, cum, out []float64) split {
	k, s := gr.k, gr.stride()
	base := gr.b.off[j] * s
	h := hist[base : base+gr.b.nb[j]*s]
	switch {
	case gr.b.cat != nil && gr.b.cat[j] > 0:
		return gr.bestCat(h, j, total, parent)
	case k == 1 && gr.mono != nil:
		return gr.best1Bounded(h, j, total, vlo, vhi)
	case k == 1 && reg:
		return gr.best1Reg(h, j, total, parent)
	case k == 1:
		return gr.best1(h, j, total, parent)
	case k == 3 && !reg:
		return gr.best3(h, j, total, parent)
	}
	return gr.bestK(h, j, total, parent, left, right, cum, out)
}

// A searchBuf is scratch for best, pooled so that finding a split
// allocates nothing once the pool is warm.
type searchBuf struct {
	f, o   []float64
	splits []split
}

var searchBufs = sync.Pool{New: func() any { return new(searchBuf) }}

func (b *searchBuf) floats(n int) []float64 {
	if cap(b.f) < n {
		b.f = make([]float64, n)
	}
	return b.f[:n]
}

func (b *searchBuf) outs(n int) []float64 {
	if cap(b.o) < n {
		b.o = make([]float64, n)
	}
	return b.o[:n]
}

func (b *searchBuf) results(n int) []split {
	if cap(b.splits) < n {
		b.splits = make([]split, n)
	}
	return b.splits[:n]
}

// partition reorders rows so those that sp sends left come first, and
// returns how many do.
func (gr *grower) partition(rows []int32, sp split) int {
	const grain = 32768
	if len(rows) < 2*grain || gr.workers == 1 {
		return partitionSerial(gr.b, rows, sp)
	}
	return gr.partitionParallel(rows, sp, grain)
}

// partitionParallel is partition for rows enough to share among the
// workers, apart so that the goroutines' hold on sp moves it to the heap
// only here.
func (gr *grower) partitionParallel(rows []int32, sp split, grain int) int {
	// Each goroutine partitions its run of rows in place, then the runs'
	// left and right parts are copied together, lefts first.
	work := gr.workers
	if work <= 0 {
		work = runtime.GOMAXPROCS(0)
	}
	work = min(work, len(rows)/grain)
	step := (len(rows) + work - 1) / work
	lefts := make([]int, work)
	var wg par.Group
	for w := range work {
		wg.Go(func() {
			lefts[w] = partitionSerial(gr.b, rows[min(w*step, len(rows)):min((w+1)*step, len(rows))], sp)
		})
	}
	wg.Wait()
	total := 0
	for _, l := range lefts {
		total += l
	}
	gr.tmp = slices.Grow(gr.tmp[:0], len(rows))[:len(rows)]
	l, r := 0, total
	for w := range work {
		lo, hi := min(w*step, len(rows)), min((w+1)*step, len(rows))
		lw, rw := l, r
		l += lefts[w]
		r += hi - lo - lefts[w]
		wg.Go(func() {
			copy(gr.tmp[lw:], rows[lo:lo+lefts[w]])
			copy(gr.tmp[rw:], rows[lo+lefts[w]:hi])
		})
	}
	wg.Wait()
	parallel(len(rows), work, grain, func(lo, hi int) { copy(rows[lo:hi], gr.tmp[lo:hi]) })
	return total
}

// partitionSerial is partition on one goroutine.
func partitionSerial(b *binned, rows []int32, sp split) int {
	bins, f := b.bins[sp.feature:], b.f
	lo, hi := 0, len(rows)
	if sp.cats != nil {
		for lo < hi {
			bn := bins[int(rows[lo])*f]
			if (bn == 0 && sp.missLeft) || (bn != 0 && sp.cats[(bn-1)>>6]&(1<<((bn-1)&63)) != 0) {
				lo++
			} else {
				hi--
				rows[lo], rows[hi] = rows[hi], rows[lo]
			}
		}
		return lo
	}
	for lo < hi {
		bn := bins[int(rows[lo])*f]
		if (bn == 0 && sp.missLeft) || (bn != 0 && int(bn) <= sp.bin) {
			lo++
		} else {
			hi--
			rows[lo], rows[hi] = rows[hi], rows[lo]
		}
	}
	return lo
}

// leaf records that rows end in leaf id.
func (gr *grower) leaf(rows []int32, id int32) {
	if gr.leafOf != nil {
		for _, r := range rows {
			gr.leafOf[r] = id
		}
	}
}

func (gr *grower) alloc() []float64 {
	n := gr.b.total * gr.stride()
	if l := len(gr.free); l > 0 {
		h := gr.free[l-1]
		gr.free = gr.free[:l-1]
		clear(h)
		return h
	}
	return make([]float64, n)
}

// allocDirty is alloc without the clearing, for a histogram its user
// clears.
func (gr *grower) allocDirty() []float64 {
	if l := len(gr.free); l > 0 {
		h := gr.free[l-1]
		gr.free = gr.free[:l-1]
		return h
	}
	return make([]float64, gr.b.total*gr.stride())
}

func (gr *grower) release(h []float64) {
	if h != nil {
		gr.free = append(gr.free, h)
	}
}

// bestK is best's search of one feature for more than one output, given
// the feature's bins h, a stride of sums each, and three stride-long
// scratch slices.
func (gr *grower) bestK(h []float64, j int, total []float64, parent float64, left, right, cum, out []float64) split {
	k, s, cfg := gr.k, gr.stride(), gr.cfg
	l2, minLeaf, minWeight := cfg.l2, float64(cfg.minLeaf), cfg.minWeight
	miss := h[:s:s]
	clear(cum)
	best := split{feature: j}
	found := false
	try := func(bin int, missLeft bool) {
		for i := range s {
			left[i] = cum[i]
			if missLeft {
				left[i] += miss[i]
			}
			right[i] = total[i] - left[i]
		}
		if left[2*k] < minLeaf || right[2*k] < minLeaf {
			return
		}
		var wl, wr, sl, sr float64
		for o := range k {
			wl += left[k+o]
			wr += right[k+o]
		}
		if wl < minWeight || wr < minWeight {
			return
		}
		if gr.regularized() {
			sl, sr = gr.sides(left), gr.sides(right)
		} else {
			for o := range k {
				sl += left[o] * left[o] / (left[k+o] + l2)
			}
			for o := range k {
				sr += right[o] * right[o] / (right[k+o] + l2)
			}
		}
		if g := sl + sr - parent; g > best.gain {
			best = split{gain: g, feature: j, bin: bin, missLeft: missLeft}
			copy(out, left[:2*k])
			found = true
		}
	}
	for bin := 1; bin < len(h)/s-1; bin++ {
		e := h[bin*s : bin*s+s : bin*s+s]
		if e[2*k] == 0 {
			continue
		}
		for i, v := range e {
			cum[i] += v
		}
		if miss[2*k] > 0 {
			try(bin, true)
			try(bin, false)
		} else {
			// No row of this node is missing the feature: send
			// missing values with the larger side.
			try(bin, cum[2*k] >= total[2*k]-cum[2*k])
		}
	}
	if found {
		best.left = out[:2*k]
	}
	return best
}

// best3 is bestK for three outputs, written out so its sums stay in
// registers; it adds in the same order, so it finds the same split.
func (gr *grower) best3(h []float64, j int, total []float64, parent float64) split {
	cfg := gr.cfg
	l2, minLeaf, minWeight := cfg.l2, float64(cfg.minLeaf), cfg.minWeight
	t := total[:7:7]
	m := h[:7:7]
	var c0, c1, c2, c3, c4, c5, c6 float64
	best := split{feature: j}
	var b0, b1, b2, b3, b4, b5 float64
	try := func(bin int, missLeft bool) {
		g0, g1, g2, w0, w1, w2, n := c0, c1, c2, c3, c4, c5, c6
		if missLeft {
			g0, g1, g2, w0, w1, w2, n = g0+m[0], g1+m[1], g2+m[2], w0+m[3], w1+m[4], w2+m[5], n+m[6]
		}
		rg0, rg1, rg2, rw0, rw1, rw2, rn := t[0]-g0, t[1]-g1, t[2]-g2, t[3]-w0, t[4]-w1, t[5]-w2, t[6]-n
		if n < minLeaf || rn < minLeaf || (w0+w1)+w2 < minWeight || (rw0+rw1)+rw2 < minWeight {
			return
		}
		sl := (g0*g0/(w0+l2) + g1*g1/(w1+l2)) + g2*g2/(w2+l2)
		sr := (rg0*rg0/(rw0+l2) + rg1*rg1/(rw1+l2)) + rg2*rg2/(rw2+l2)
		if g := sl + sr - parent; g > best.gain {
			best = split{gain: g, feature: j, bin: bin, missLeft: missLeft}
			b0, b1, b2, b3, b4, b5 = g0, g1, g2, w0, w1, w2
		}
	}
	for bin := 1; bin < len(h)/8-1; bin++ {
		e := h[bin*8 : bin*8+7 : bin*8+7]
		if e[6] == 0 {
			continue
		}
		c0, c1, c2, c3, c4, c5, c6 = c0+e[0], c1+e[1], c2+e[2], c3+e[3], c4+e[4], c5+e[5], c6+e[6]
		if m[6] > 0 {
			try(bin, true)
			try(bin, false)
		} else {
			try(bin, c6 >= t[6]-c6)
		}
	}
	if best.gain > 0 {
		best.l = [6]float64{b0, b1, b2, b3, b4, b5}
	}
	return best
}

// best1 is best's search of one feature for one output, given the
// feature's bins h, three sums each.
func (gr *grower) best1(h []float64, j int, total []float64, parent float64) split {
	cfg := gr.cfg
	l2, minLeaf, minWeight := cfg.l2, float64(cfg.minLeaf), cfg.minWeight
	tg, th, tc := total[0], total[1], total[2]
	mg, mh, mc := h[0], h[1], h[2]
	var cg, ch, cc float64
	best := split{feature: j}
	try := func(bin int, lg, lh, lc float64, missLeft bool) {
		rg, rh, rc := tg-lg, th-lh, tc-lc
		if lc < minLeaf || rc < minLeaf || lh < minWeight || rh < minWeight {
			return
		}
		if g := lg*lg/(lh+l2) + rg*rg/(rh+l2) - parent; g > best.gain {
			best = split{gain: g, feature: j, bin: bin, missLeft: missLeft, l: [6]float64{lg, lh}}
		}
	}
	for bin := 1; bin < len(h)/4-1; bin++ {
		if h[bin*4+2] == 0 {
			continue
		}
		cg += h[bin*4]
		ch += h[bin*4+1]
		cc += h[bin*4+2]
		switch {
		case mc > 0:
			try(bin, cg+mg, ch+mh, cc+mc, true)
			try(bin, cg, ch, cc, false)
		case cc >= tc-cc:
			try(bin, cg, ch, cc, true)
		default:
			try(bin, cg, ch, cc, false)
		}
	}
	return best
}

// best1Reg is best1 for a regularized grower: each side scores as score
// at its weight, written out so the search stays as quick as best1's.
func (gr *grower) best1Reg(h []float64, j int, total []float64, parent float64) split {
	cfg := gr.cfg
	l2, l1, md := cfg.l2, gr.l1, gr.maxDelta
	minLeaf, minWeight := float64(cfg.minLeaf), cfg.minWeight
	side := func(g, h float64) float64 {
		t := g
		switch {
		case g > l1:
			t = g - l1
		case g < -l1:
			t = g + l1
		default:
			return 0
		}
		d := h + l2
		if md > 0 {
			if w := -t / d; w > md || w < -md {
				w = min(max(w, -md), md)
				return -(2*g*w + d*w*w) - 2*l1*math.Abs(w)
			}
		}
		return t * t / d
	}
	tg, th, tc := total[0], total[1], total[2]
	mg, mh, mc := h[0], h[1], h[2]
	var cg, ch, cc float64
	best := split{feature: j}
	try := func(bin int, lg, lh, lc float64, missLeft bool) {
		rg, rh, rc := tg-lg, th-lh, tc-lc
		if lc < minLeaf || rc < minLeaf || lh < minWeight || rh < minWeight {
			return
		}
		if g := side(lg, lh) + side(rg, rh) - parent; g > best.gain {
			best = split{gain: g, feature: j, bin: bin, missLeft: missLeft, l: [6]float64{lg, lh}}
		}
	}
	for bin := 1; bin < len(h)/4-1; bin++ {
		if h[bin*4+2] == 0 {
			continue
		}
		cg += h[bin*4]
		ch += h[bin*4+1]
		cc += h[bin*4+2]
		switch {
		case mc > 0:
			try(bin, cg+mg, ch+mh, cc+mc, true)
			try(bin, cg, ch, cc, false)
		case cc >= tc-cc:
			try(bin, cg, ch, cc, true)
		default:
			try(bin, cg, ch, cc, false)
		}
	}
	return best
}

// best1Bounded is best1 under monotone rules: each side's value is held
// within the node's bounds vlo and vhi, a split on a feature with a rule
// that would turn it around is refused, and gains are scored at the held
// values, as XGBoost does. It also serves a regularized grower, whose
// values and gains weight and score find.
func (gr *grower) best1Bounded(h []float64, j int, total []float64, vlo, vhi float64) split {
	cfg := gr.cfg
	l2, minLeaf, minWeight := cfg.l2, float64(cfg.minLeaf), cfg.minWeight
	var rule int8
	if gr.mono != nil {
		rule = gr.mono[j]
	}
	tg, th, tc := total[0], total[1], total[2]
	mg, mh, mc := h[0], h[1], h[2]
	value := func(g, h float64) float64 { return min(max(-g/(h+l2), vlo), vhi) }
	score := func(g, h, w float64) float64 { return -(2*g*w + (h+l2)*w*w) }
	if gr.regularized() {
		value = func(g, h float64) float64 { return gr.weight(g, h, vlo, vhi) }
		score = gr.score
	}
	parent := score(tg, th, value(tg, th))
	var cg, ch, cc float64
	best := split{feature: j}
	try := func(bin int, lg, lh, lc float64, missLeft bool) {
		rg, rh, rc := tg-lg, th-lh, tc-lc
		if lc < minLeaf || rc < minLeaf || lh < minWeight || rh < minWeight {
			return
		}
		wl, wr := value(lg, lh), value(rg, rh)
		if rule > 0 && wl > wr || rule < 0 && wl < wr {
			return
		}
		if g := score(lg, lh, wl) + score(rg, rh, wr) - parent; g > best.gain {
			best = split{gain: g, feature: j, bin: bin, missLeft: missLeft, l: [6]float64{lg, lh}, wl: wl, wr: wr}
		}
	}
	for bin := 1; bin < len(h)/4-1; bin++ {
		if h[bin*4+2] == 0 {
			continue
		}
		cg += h[bin*4]
		ch += h[bin*4+1]
		cc += h[bin*4+2]
		switch {
		case mc > 0:
			try(bin, cg+mg, ch+mh, cc+mc, true)
			try(bin, cg, ch, cc, false)
		case cc >= tc-cc:
			try(bin, cg, ch, cc, true)
		default:
			try(bin, cg, ch, cc, false)
		}
	}
	return best
}
