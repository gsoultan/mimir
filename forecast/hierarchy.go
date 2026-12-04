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

package forecast

import (
	"fmt"
	"math"

	"github.com/gsoultan/mimir/tensor"
)

// Hierarchy is a tree of series that add up, such as stores in regions
// in a country: node i's series is the sum of its children's, and a node
// with no children is a leaf, a series of its own.
type Hierarchy struct {
	// Parent is the index of each node's parent, or -1 for a top node.
	Parent []int
}

// check returns each node's leaves, in Leaves order.
func (h Hierarchy) check() ([][]int, error) {
	n := len(h.Parent)
	for i, p := range h.Parent {
		if p < -1 || p >= n || p == i {
			return nil, fmt.Errorf("forecast: node %d has parent %d of %d nodes: %w", i, p, n, tensor.ErrShape)
		}
		// Walking up from i must end within n steps.
		k := 0
		for q := p; q >= 0; q = h.Parent[q] {
			if k++; k > n {
				return nil, fmt.Errorf("forecast: node %d is its own ancestor: %w", i, tensor.ErrShape)
			}
		}
	}
	under := make([][]int, n)
	for l, leaf := range h.Leaves() {
		for q := leaf; q >= 0; q = h.Parent[q] {
			under[q] = append(under[q], l)
		}
	}
	return under, nil
}

// Leaves returns the nodes with no children, in order.
func (h Hierarchy) Leaves() []int {
	parent := make([]bool, len(h.Parent))
	for _, p := range h.Parent {
		if p >= 0 {
			parent[p] = true
		}
	}
	var l []int
	for i, p := range parent {
		if !p {
			l = append(l, i)
		}
	}
	return l
}

// Sum returns the series of every node from those of the leaves, given
// in Leaves order, all as long: the history to fit and forecast every
// level on.
func (h Hierarchy) Sum(leaves [][]float32) ([][]float32, error) {
	under, err := h.check()
	if err != nil {
		return nil, err
	}
	if len(leaves) != len(h.Leaves()) {
		return nil, fmt.Errorf("forecast: %d leaf series for %d leaves: %w", len(leaves), len(h.Leaves()), tensor.ErrShape)
	}
	out := make([][]float32, len(h.Parent))
	for i, ls := range under {
		steps := len(leaves[ls[0]])
		s := make([]float32, steps)
		for _, l := range ls {
			if len(leaves[l]) != steps {
				return nil, fmt.Errorf("forecast: leaf series of %d and %d steps: %w", steps, len(leaves[l]), tensor.ErrShape)
			}
			for t, v := range leaves[l] {
				s[t] += v // a NaN leaf makes the sum unknown too
			}
		}
		out[i] = s
	}
	return out, nil
}

// Reconciliation is how Reconcile makes forecasts add up.
type Reconciliation string

const (
	// BottomUp keeps the leaves' forecasts and sums them, ignoring the
	// forecasts of the levels above.
	BottomUp Reconciliation = "bottom-up"
	// OLS finds the forecasts that add up nearest to all of them, each
	// counting alike, as Hyndman et al. (2011) did.
	OLS Reconciliation = "ols"
	// Structural weighs each node's forecast by one over its number of
	// leaves, so a total of many stores, whose errors are larger, bends
	// more: the WLS of Athanasopoulos, Hyndman, Kourentzes and
	// Petropoulos (2017). It needs no errors and suits most.
	Structural Reconciliation = "wls"
	// MinT weighs each node's forecast by one over the variance of its
	// errors, given to Reconcile: the diagonal minimum trace
	// reconciliation of Wickramasuriya, Athanasopoulos and Hyndman
	// (2019). Model.Variance measures them.
	MinT Reconciliation = "mint"
)

// Reconcile returns forecasts of every node that add up, from forecasts
// made for each node on its own, forecasts[i] holding node i's steps.
// MinT reads variance, each node's error variance; the other methods
// ignore it.
func (h Hierarchy) Reconcile(forecasts [][]float32, method Reconciliation, variance []float64) ([][]float32, error) {
	under, err := h.check()
	if err != nil {
		return nil, err
	}
	n := len(h.Parent)
	leaves := h.Leaves()
	m := len(leaves)
	if len(forecasts) != n {
		return nil, fmt.Errorf("forecast: forecasts of %d nodes, want %d: %w", len(forecasts), n, tensor.ErrShape)
	}
	steps := len(forecasts[0])
	for _, f := range forecasts {
		if len(f) != steps {
			return nil, fmt.Errorf("forecast: forecasts of %d and %d steps: %w", steps, len(f), tensor.ErrShape)
		}
	}
	leaf := make([][]float64, steps) // the reconciled leaves of each step
	switch method {
	case BottomUp:
		for s := range steps {
			leaf[s] = make([]float64, m)
			for l, node := range leaves {
				leaf[s][l] = float64(forecasts[node][s])
			}
		}
	case OLS, Structural, MinT:
		w := make([]float64, n) // one over each node's weight
		for i := range n {
			switch method {
			case OLS:
				w[i] = 1
			case Structural:
				w[i] = 1 / float64(len(under[i]))
			case MinT:
				if len(variance) != n {
					return nil, fmt.Errorf("forecast: %d variances for %d nodes: %w", len(variance), n, tensor.ErrShape)
				}
				if !(variance[i] > 0) {
					return nil, fmt.Errorf("forecast: node %d has variance %v; want more than 0: %w", i, variance[i], tensor.ErrShape)
				}
				w[i] = 1 / variance[i]
			}
		}
		// Solve (Sᵀ W⁻¹ S) b = Sᵀ W⁻¹ ŷ for the leaves b, S summing
		// leaves into nodes.
		a := make([]float64, m*m)
		for i, ls := range under {
			for _, p := range ls {
				for _, q := range ls {
					a[p*m+q] += w[i]
				}
			}
		}
		l, ok := cholesky(a, m)
		if !ok {
			return nil, fmt.Errorf("forecast: the hierarchy's weights are singular: %w", tensor.ErrShape)
		}
		rhs := make([]float64, m)
		for s := range steps {
			clear(rhs)
			for i, ls := range under {
				for _, p := range ls {
					rhs[p] += w[i] * float64(forecasts[i][s])
				}
			}
			leaf[s] = cholSolve(l, rhs, m)
		}
	default:
		return nil, fmt.Errorf("forecast: reconciliation %q: %w", method, tensor.ErrShape)
	}
	out := make([][]float32, n)
	for i, ls := range under {
		out[i] = make([]float32, steps)
		for s := range steps {
			var v float64
			for _, p := range ls {
				v += leaf[s][p]
			}
			out[i][s] = float32(v)
		}
	}
	return out, nil
}

// Variance returns the mean squared error of the model's one-step
// forecasts of the last steps of the series, each from the steps before
// it, with each step's inputs in inputs, or nil: the error variance
// MinT weighs a node by.
func (m *Model) Variance(series []float32, inputs [][]float32, steps int) float64 {
	var s float64
	n := 0
	for t := max(len(series)-steps, 1); t < len(series); t++ {
		if series[t] != series[t] {
			continue
		}
		var next [][]float32
		if inputs != nil {
			next = inputs[t : t+1]
		}
		e := float64(m.ForecastWith(series[:t], next, 1)[0] - series[t])
		s += e * e
		n++
	}
	if n == 0 {
		return math.NaN()
	}
	return s / float64(n)
}

// cholesky factors the symmetric positive definite p×p matrix a into a
// lower triangle, or reports false.
func cholesky(a []float64, p int) ([]float64, bool) {
	l := make([]float64, p*p)
	for i := range p {
		for j := 0; j <= i; j++ {
			s := a[i*p+j]
			for k := range j {
				s -= l[i*p+k] * l[j*p+k]
			}
			if i == j {
				if !(s > 1e-12*math.Max(1, math.Abs(a[i*p+i]))) {
					return nil, false
				}
				l[i*p+i] = math.Sqrt(s)
			} else {
				l[i*p+j] = s / l[j*p+j]
			}
		}
	}
	return l, true
}

// cholSolve solves l lᵀ x = b.
func cholSolve(l, b []float64, p int) []float64 {
	y := make([]float64, p)
	for i := range p {
		s := b[i]
		for k := range i {
			s -= l[i*p+k] * y[k]
		}
		y[i] = s / l[i*p+i]
	}
	for i := p - 1; i >= 0; i-- {
		s := y[i]
		for k := i + 1; k < p; k++ {
			s -= l[k*p+i] * y[k]
		}
		y[i] = s / l[i*p+i]
	}
	return y
}
