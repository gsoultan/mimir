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

import "math"

// flatNode is one node of a flat forest, in 16 bytes, so that four share
// a cache line where a Tree's node spreads over five slices.
type flatNode struct {
	// feat is the feature the node splits on. A leaf splits on feature
	// 0 at +Inf and leads to itself, so a row that reaches it stays.
	feat int32
	thr  float32
	// next is the left child, whose sibling on the right follows it.
	next int32
	// miss is 1 if a missing value goes right, 0 if left. In a tree with
	// category splits, a node that splits on a category holds in the
	// bits above the lowest its set's index in sets, plus 1.
	miss int32
}

// flatForest is a Model's trees laid out for prediction: every tree's
// nodes in one slice, each pair of siblings side by side.
type flatForest struct {
	nodes []flatNode
	// value is where each node's values start in values, for leaves.
	value  []int32
	values []float32
	// depth is each tree's depth, the steps from its root to its
	// deepest leaf.
	depth []int32
	// root is where each tree starts in nodes, or -1 for a tree with
	// category splits, which goes the slow way.
	root []int32
	// out is the one output a tree's leaves add to, or -1 when they add
	// to all of them. A tree whose leaves are zero but for one output,
	// as each of a multi-class XGBoost model's trees is, adds only that.
	out []int32
	// cats says a tree has category splits, and sets holds their sets
	// of codes sent left.
	cats []bool
	sets [][]uint64
}

// flatten lays out m's trees as a flatForest.
func flatten(m *Model) *flatForest {
	k := m.Outputs
	total, leaves := 0, 0
	for i := range m.Trees {
		total += len(m.Trees[i].Feature)
		for _, fe := range m.Trees[i].Feature {
			if fe < 0 {
				leaves++
			}
		}
	}
	ff := &flatForest{nodes: make([]flatNode, 0, total), value: make([]int32, 0, total),
		root: make([]int32, len(m.Trees)), out: make([]int32, len(m.Trees)), depth: make([]int32, len(m.Trees)),
		values: make([]float32, 0, leaves), cats: make([]bool, len(m.Trees))}
	inf := float32(math.Inf(1))
	// The walk's queue, shared by the trees: each node of the tree, where
	// it goes in nodes and its depth.
	var queue, at, depth []int32
	for ti := range m.Trees {
		t := &m.Trees[ti]
		ff.cats[ti] = t.Cats != nil
		// The one output the leaves use, if there is only one.
		out := int32(-1)
		if k > 1 {
			out = -2
			for i, fe := range t.Feature {
				if fe >= 0 {
					continue
				}
				for j, v := range t.Value[i*k : i*k+k] {
					if v == 0 {
						continue
					}
					switch out {
					case -2:
						out = int32(j)
					case int32(j):
					default:
						out = -1
					}
				}
				if out == -1 {
					break
				}
			}
			if out == -2 {
				out = 0 // every leaf zero
			}
		}
		ff.out[ti] = out
		width := k
		if out >= 0 {
			width = 1
		}
		// Breadth first, so each node's children sit side by side.
		root := int32(len(ff.nodes))
		ff.root[ti] = root
		ff.nodes = append(ff.nodes, flatNode{})
		ff.value = append(ff.value, -1)
		queue = append(queue[:0], 0)
		at = append(at[:0], root)
		depth = append(depth[:0], 0)
		for q := 0; q < len(queue); q++ {
			src, dst := queue[q], at[q]
			ff.depth[ti] = max(ff.depth[ti], depth[q])
			if t.Feature[src] < 0 {
				ff.nodes[dst] = flatNode{thr: inf, next: dst}
				ff.value[dst] = int32(len(ff.values))
				v := t.Value[int(src)*k : int(src)*k+k]
				if out >= 0 {
					v = v[out : out+1]
				}
				ff.values = append(ff.values, v[:width]...)
				continue
			}
			nd := flatNode{feat: t.Feature[src], thr: t.Threshold[src], next: int32(len(ff.nodes))}
			if !t.MissingLeft[src] {
				nd.miss = 1
			}
			if t.Cats != nil && t.Cats[src] != nil {
				ff.sets = append(ff.sets, t.Cats[src])
				nd.miss |= int32(len(ff.sets)) << 1
			}
			ff.nodes[dst] = nd
			ff.nodes = append(ff.nodes, flatNode{}, flatNode{})
			ff.value = append(ff.value, -1, -1)
			queue = append(queue, t.Left[src], t.Right[src])
			at = append(at, nd.next, nd.next+1)
			depth = append(depth, depth[q]+1, depth[q]+1)
		}
	}
	return ff
}

// leaves sets at[i] to where the leaf that row i of rows, rows of f
// numbers, reaches from root keeps its values. It walks the rows down
// side by side, so the loads of one row's next node overlap another's.
func (ff *flatForest) leaves(t int, rows []float32, f int, at []int32) {
	nodes := ff.nodes
	root := ff.root[t]
	for i := range at {
		at[i] = root
	}
	if ff.cats[t] {
		ff.leavesCats(rows, f, at)
		return
	}
	for range ff.depth[t] {
		// Four rows a step, each's walk independent of the others'.
		i := 0
		for ; i+4 <= len(at); i += 4 {
			a := at[i : i+4 : i+4]
			n0, n1, n2, n3 := &nodes[a[0]], &nodes[a[1]], &nodes[a[2]], &nodes[a[3]]
			a[0] = n0.next + step(rows[i*f+int(n0.feat)], n0)
			a[1] = n1.next + step(rows[(i+1)*f+int(n1.feat)], n1)
			a[2] = n2.next + step(rows[(i+2)*f+int(n2.feat)], n2)
			a[3] = n3.next + step(rows[(i+3)*f+int(n3.feat)], n3)
		}
		for ; i < len(at); i++ {
			nd := &nodes[at[i]]
			at[i] = nd.next + step(rows[i*f+int(nd.feat)], nd)
		}
	}
	for i, n := range at {
		at[i] = ff.value[n]
	}
}

// step returns which child of nd value v goes to: 0 for the left, 1 for
// the right, without a branch, which a split guesses wrong half the time.
func step(v float32, nd *flatNode) int32 {
	g := int32(1)
	if v <= nd.thr {
		g = 0
	}
	if v != v {
		g = nd.miss
	}
	return g
}

// leavesCats is leaves for a tree with category splits, at set to its
// root: a node splitting on a category sends a code in its set left, any
// other right, and a missing value its own way.
func (ff *flatForest) leavesCats(rows []float32, f int, at []int32) {
	nodes := ff.nodes
	for i := range at {
		row := rows[i*f : (i+1)*f]
		n := at[i]
		for {
			nd := &nodes[n]
			if nd.next == n {
				break // a leaf
			}
			v := row[nd.feat]
			var g int32
			switch {
			case v != v:
				g = nd.miss & 1
			case nd.miss>>1 != 0:
				if !inSet(ff.sets[nd.miss>>1-1], v) {
					g = 1
				}
			case v > nd.thr:
				g = 1
			}
			n = nd.next + g
		}
		at[i] = ff.value[n]
	}
}
