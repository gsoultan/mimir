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

package survival

import (
	"context"
	"math"
	"math/rand/v2"
	"runtime"
	"slices"
	"sync"

	"github.com/gsoultan/mimir/internal/par"
)

// RandomForest is a random survival forest, as Ishwaran, Kogalur,
// Blackstone and Lauer (2008) grew: each tree splits its bootstrap
// sample where the log-rank test tells the two sides' survival apart
// most, and each leaf holds the Nelson-Aalen cumulative hazard of its
// rows. The forest answers the mean of its trees' cumulative hazards.
type RandomForest struct {
	Features int
	// Times are the distinct times of events the trees' hazards are on.
	Times []float32
	Trees []SurvivalTree
	// OOB is Harrell's C of each row's risk from the trees that did not
	// see it, an honest score of the forest.
	OOB float64
}

// SurvivalTree is one tree of a RandomForest.
type SurvivalTree struct {
	Nodes  []Node
	Leaves []Leaf
}

// Node splits rows: those whose Feature is at most Threshold go Left,
// the rest Right, and a missing value goes Left when NaNLeft. A leaf has
// Left -1 and Leaf its index in Leaves.
type Node struct {
	Feature     int32   `json:"f"`
	Threshold   float32 `json:"t"`
	NaNLeft     bool    `json:"n,omitempty"`
	Left, Right int32
	Leaf        int32 `json:"leaf"`
}

// Leaf holds the hazard of its rows: at the event time Times[At[i]] the
// cumulative hazard rises by Hazard[i]. Mortality is the sum of the
// cumulative hazard over every event time, the leaf's risk.
type Leaf struct {
	At        []int32   `json:"at"`
	Hazard    []float64 `json:"h"`
	Mortality float64   `json:"m"`
}

// Forest grows a random survival forest on d.
func Forest(ctx context.Context, d Data, opts ...Option) (*RandomForest, error) {
	if err := d.check(); err != nil {
		return nil, err
	}
	c, err := newConfig(opts)
	if err != nil {
		return nil, err
	}
	n, p := d.Rows(), d.Features
	if c.perNode == 0 {
		c.perNode = max(1, int(math.Sqrt(float64(p))))
	}
	c.perNode = min(c.perNode, max(p, 1))
	if c.workers == 0 {
		c.workers = runtime.GOMAXPROCS(0)
	}
	times := eventTimes(d.Time, d.Event)
	timeIdx := make([]int32, n) // each row's place among times, or below
	for i, t := range d.Time {
		j, _ := slices.BinarySearch(times, t)
		timeIdx[i] = int32(j)
	}
	order := sortedByTime(d.Time)
	f := &RandomForest{Features: p, Times: times, Trees: make([]SurvivalTree, c.trees)}
	oobRisk := make([]float64, n)
	oobN := make([]int, n)
	var mu sync.Mutex
	jobs := make(chan int)
	var wg par.Group
	for range c.workers {
		wg.Go(func() {
			g := grower{d: d, c: c, timeIdx: timeIdx, k: len(times)}
			for t := range jobs {
				r := rand.New(rand.NewPCG(c.seed, uint64(t)))
				g.r = r
				in := make([]int, n)
				for range n {
					in[r.IntN(n)]++
				}
				// The sample in time order, a row once per draw.
				rows := make([]int32, 0, n)
				for _, i := range order {
					for range in[i] {
						rows = append(rows, int32(i))
					}
				}
				g.tree = SurvivalTree{}
				g.grow(rows, 0)
				tr := g.tree
				f.Trees[t] = tr
				mu.Lock()
				for i := range n {
					if in[i] == 0 {
						oobRisk[i] += tr.Leaves[tr.leaf(d.X[i*p:(i+1)*p])].Mortality
						oobN[i]++
					}
				}
				mu.Unlock()
			}
		})
	}
	var cerr error
send:
	for t := range c.trees {
		select {
		case jobs <- t:
		case <-ctx.Done():
			cerr = ctx.Err()
			break send
		case <-wg.Failed():
			break send // Wait raises the panic
		}
	}
	close(jobs)
	wg.Wait()
	if cerr != nil {
		return nil, cerr
	}
	var tm []float32
	var ev []bool
	var rk []float64
	for i := range n {
		if oobN[i] > 0 {
			tm = append(tm, d.Time[i])
			ev = append(ev, d.Event[i])
			rk = append(rk, oobRisk[i]/float64(oobN[i]))
		}
	}
	f.OOB = Concordance(tm, ev, rk)
	return f, nil
}

type grower struct {
	d       Data
	c       *config
	r       *rand.Rand
	timeIdx []int32
	k       int
	tree    SurvivalTree
}

// grow adds the node of rows, in time order, and its children, and
// returns its index.
func (g *grower) grow(rows []int32, depth int) int32 {
	id := int32(len(g.tree.Nodes))
	g.tree.Nodes = append(g.tree.Nodes, Node{Left: -1, Right: -1})
	f, thr, nanLeft, ok := g.best(rows, depth)
	if !ok {
		g.tree.Nodes[id].Leaf = int32(len(g.tree.Leaves))
		g.tree.Leaves = append(g.tree.Leaves, g.leaf(rows))
		return id
	}
	p := g.d.Features
	var left, right []int32
	for _, i := range rows {
		v := g.d.X[int(i)*p+f]
		if goesLeft(v, thr, nanLeft) {
			left = append(left, i)
		} else {
			right = append(right, i)
		}
	}
	l := g.grow(left, depth+1)
	r := g.grow(right, depth+1)
	g.tree.Nodes[id] = Node{Feature: int32(f), Threshold: thr, NaNLeft: nanLeft, Left: l, Right: r}
	return id
}

func goesLeft(v, thr float32, nanLeft bool) bool {
	if v != v {
		return nanLeft
	}
	return v <= thr
}

// best returns the split of rows with the largest log-rank statistic.
func (g *grower) best(rows []int32, depth int) (int, float32, bool, bool) {
	c, p := g.c, g.d.Features
	if len(rows) < 2*c.minLeaf || (c.maxDepth > 0 && depth >= c.maxDepth) || p == 0 {
		return 0, 0, false, false
	}
	deaths := 0
	for _, i := range rows {
		if g.d.Event[i] {
			deaths++
		}
	}
	if deaths == 0 {
		return 0, 0, false, false
	}
	bestStat := 0.0
	var bf int
	var bt float32
	var bn, found bool
	left := make([]bool, len(rows))
	for _, f := range g.r.Perm(p)[:c.perNode] {
		var vals []float32
		hasNaN := false
		for _, i := range rows {
			if v := g.d.X[int(i)*p+f]; v == v {
				vals = append(vals, v)
			} else {
				hasNaN = true
			}
		}
		if len(vals) < 2 {
			continue
		}
		hi := slices.Max(vals)
		for range c.splits {
			thr := vals[g.r.IntN(len(vals))]
			if thr == hi {
				continue
			}
			for _, nl := range []bool{false, true} {
				if nl && !hasNaN {
					break
				}
				nLeft := 0
				for k, i := range rows {
					left[k] = goesLeft(g.d.X[int(i)*p+f], thr, nl)
					if left[k] {
						nLeft++
					}
				}
				if nLeft < c.minLeaf || len(rows)-nLeft < c.minLeaf {
					continue
				}
				if s := g.logRank(rows, left); s > bestStat {
					bestStat, bf, bt, bn, found = s, f, thr, nl, true
				}
			}
		}
	}
	return bf, bt, bn, found
}

// logRank returns the log-rank statistic of rows, in time order, split
// by left.
func (g *grower) logRank(rows []int32, left []bool) float64 {
	var y, yl float64 // at risk, all and left
	var num, vr float64
	for k := len(rows) - 1; k >= 0; {
		t := g.d.Time[rows[k]]
		var dd, dl float64
		lo := k
		for lo >= 0 && g.d.Time[rows[lo]] == t {
			y++
			if left[lo] {
				yl++
			}
			if g.d.Event[rows[lo]] {
				dd++
				if left[lo] {
					dl++
				}
			}
			lo--
		}
		if dd > 0 {
			num += dl - dd*yl/y
			if y > 1 {
				vr += dd * (yl / y) * (1 - yl/y) * (y - dd) / (y - 1)
			}
		}
		k = lo
	}
	if vr <= 0 {
		return 0
	}
	return math.Abs(num) / math.Sqrt(vr)
}

// leaf returns the Nelson-Aalen hazard of rows, in time order.
func (g *grower) leaf(rows []int32) Leaf {
	var l Leaf
	y := float64(len(rows))
	for k := 0; k < len(rows); {
		t := g.d.Time[rows[k]]
		dd, hi := 0.0, k
		for hi < len(rows) && g.d.Time[rows[hi]] == t {
			if g.d.Event[rows[hi]] {
				dd++
			}
			hi++
		}
		if dd > 0 {
			l.At = append(l.At, g.timeIdx[rows[k]])
			l.Hazard = append(l.Hazard, dd/y)
		}
		y -= float64(hi - k)
		k = hi
	}
	// Mortality: the cumulative hazard summed over every event time.
	var cum float64
	for i, h := range l.Hazard {
		cum += h
		next := g.k
		if i+1 < len(l.At) {
			next = int(l.At[i+1])
		}
		l.Mortality += cum * float64(next-int(l.At[i]))
	}
	return l
}

// leaf returns the index of the leaf x reaches.
func (t *SurvivalTree) leaf(x []float32) int32 {
	n := int32(0)
	for {
		nd := &t.Nodes[n]
		if nd.Left < 0 {
			return nd.Leaf
		}
		if goesLeft(x[nd.Feature], nd.Threshold, nd.NaNLeft) {
			n = nd.Left
		} else {
			n = nd.Right
		}
	}
}

// EventTimes returns the times Survival answers at.
func (f *RandomForest) EventTimes() []float32 { return f.Times }

// Hazard returns the cumulative hazard of a row like x at each of Times.
func (f *RandomForest) Hazard(x []float32) []float64 {
	h := make([]float64, len(f.Times))
	for t := range f.Trees {
		l := &f.Trees[t].Leaves[f.Trees[t].leaf(x)]
		for i, at := range l.At {
			h[at] += l.Hazard[i]
		}
	}
	var s float64
	for i, v := range h {
		s += v
		h[i] = s / float64(len(f.Trees))
	}
	return h
}

// Survival returns the chance that the event has not happened yet to a
// row like x, at each of Times.
func (f *RandomForest) Survival(x []float32) []float64 {
	h := f.Hazard(x)
	for i, v := range h {
		h[i] = math.Exp(-v)
	}
	return h
}

// Risk returns the row's mortality: its cumulative hazard summed over
// every event time, the expected number of events of rows like it.
func (f *RandomForest) Risk(x []float32) float64 {
	var s float64
	for t := range f.Trees {
		s += f.Trees[t].Leaves[f.Trees[t].leaf(x)].Mortality
	}
	return s / float64(len(f.Trees))
}
