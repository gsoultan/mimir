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
	"fmt"
	"math"

	"github.com/gsoultan/mimir/tensor"
)

// Option configures Cox and Forest.
type Option func(*config)

type config struct {
	l2                       float64
	iterations               int
	trees, minLeaf, maxDepth int
	perNode, splits, workers int
	seed                     uint64
}

// L2 sets how much Cox shrinks its coefficients toward 0, on columns
// scaled to a standard deviation of 1. The default is 0.01, which only
// keeps a column that separates the rows perfectly from running away.
func L2(l float64) Option { return func(c *config) { c.l2 = l } }

// Iterations sets the most Newton steps Cox takes. The default is 50.
func Iterations(n int) Option { return func(c *config) { c.iterations = n } }

// Trees sets how many trees Forest grows. The default is 300.
func Trees(n int) Option { return func(c *config) { c.trees = n } }

// MinLeaf sets the fewest rows a Forest leaf keeps. The default is 15.
func MinLeaf(n int) Option { return func(c *config) { c.minLeaf = n } }

// MaxDepth sets how deep a Forest tree grows, 0 for no limit, the
// default.
func MaxDepth(n int) Option { return func(c *config) { c.maxDepth = n } }

// PerNode sets how many columns, picked at random, each Forest split
// tries. The default is the square root of the columns.
func PerNode(n int) Option { return func(c *config) { c.perNode = n } }

// Splits sets how many cut points, picked at random from the rows, each
// column tries at a Forest split. The default is 10.
func Splits(n int) Option { return func(c *config) { c.splits = n } }

// Seed sets the random seed of Forest.
func Seed(s uint64) Option { return func(c *config) { c.seed = s } }

// Workers sets how many trees Forest grows at once. The default is the
// number of CPUs.
func Workers(n int) Option { return func(c *config) { c.workers = n } }

func newConfig(opts []Option) (*config, error) {
	c := &config{l2: 0.01, iterations: 50, trees: 300, minLeaf: 15, splits: 10, seed: 1}
	for _, o := range opts {
		o(c)
	}
	if c.l2 < 0 || c.iterations < 1 || c.trees < 1 || c.minLeaf < 1 || c.maxDepth < 0 ||
		c.perNode < 0 || c.splits < 1 || c.workers < 0 {
		return nil, fmt.Errorf("survival: bad option: %w", tensor.ErrShape)
	}
	return c, nil
}

// Proportional is a Cox proportional hazards model: the hazard of a row,
// its chance of the event in the next moment given none yet, is a shared
// baseline hazard times exp(sum of Coef times its columns).
type Proportional struct {
	// Coef is each column's coefficient, per unit of the column, and
	// HazardRatio its exp: 1.3 says each unit more makes the event 30%
	// more likely at any moment. StdErr is Coef's standard error, and P
	// the two-sided p-value of the coefficient being 0.
	Coef, HazardRatio, StdErr, P []float64
	// Mean is each column's mean, which a missing value takes.
	Mean []float64
	// Times are the distinct times of events, and Baseline the
	// cumulative baseline hazard at each, for a row at Mean.
	Times    []float32
	Baseline []float64
	// LogLik is the log partial likelihood, Concordance Harrell's C on
	// the rows it was fitted to, and Iterations the Newton steps taken.
	LogLik, Concordance float64
	Iterations          int
}

// Cox fits proportional hazards regression to d by Newton's method on
// the partial likelihood with Efron's handling of tied times, as R's
// coxph does by default, and the baseline hazard by Breslow's estimator
// in Efron's form.
func Cox(ctx context.Context, d Data, opts ...Option) (*Proportional, error) {
	if err := d.check(); err != nil {
		return nil, err
	}
	c, err := newConfig(opts)
	if err != nil {
		return nil, err
	}
	n, p := d.Rows(), d.Features
	// Standardize the columns: Newton then converges in a few steps and
	// the penalty treats each column alike.
	mean, std := make([]float64, p), make([]float64, p)
	for j := range p {
		var s, cnt float64
		for i := range n {
			if v := float64(d.X[i*p+j]); v == v {
				s += v
				cnt++
			}
		}
		if cnt > 0 {
			mean[j] = s / cnt
		}
		var sq float64
		for i := range n {
			if v := float64(d.X[i*p+j]); v == v {
				sq += (v - mean[j]) * (v - mean[j])
			}
		}
		if cnt > 0 {
			std[j] = math.Sqrt(sq / cnt)
		}
	}
	z := make([]float64, n*p)
	for i := range n {
		for j := range p {
			if v := float64(d.X[i*p+j]); v == v && std[j] > 0 {
				z[i*p+j] = (v - mean[j]) / std[j]
			}
		}
	}
	order := sortedByTime(d.Time)
	beta := make([]float64, p)
	ll, g, h := efron(z, p, d.Time, d.Event, order, beta, c.l2)
	it := 0
	for ; it < c.iterations; it++ {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		step, ok := solveSPD(h, g, p)
		if !ok {
			return nil, fmt.Errorf("survival: Cox's information matrix is singular; drop a column that copies another or raise L2: %w", tensor.ErrShape)
		}
		// Halve the step until the likelihood rises.
		t := 1.0
		var nll float64
		var ng, nh []float64
		next := make([]float64, p)
		for range 30 {
			for j := range p {
				next[j] = beta[j] + t*step[j]
			}
			nll, ng, nh = efron(z, p, d.Time, d.Event, order, next, c.l2)
			if nll >= ll-1e-12 {
				break
			}
			t /= 2
		}
		done := math.Abs(nll-ll) < 1e-9*(math.Abs(ll)+1)
		beta, ll, g, h = next, nll, ng, nh
		if done {
			it++
			break
		}
	}
	inv, ok := invertSPD(h, p)
	m := &Proportional{
		Coef: make([]float64, p), HazardRatio: make([]float64, p),
		StdErr: make([]float64, p), P: make([]float64, p), Mean: mean,
		LogLik: ll, Iterations: it,
	}
	for j := range p {
		if std[j] == 0 {
			m.HazardRatio[j], m.P[j] = 1, 1
			continue
		}
		m.Coef[j] = beta[j] / std[j]
		m.HazardRatio[j] = math.Exp(m.Coef[j])
		if ok {
			m.StdErr[j] = math.Sqrt(math.Max(inv[j*p+j], 0)) / std[j]
			if m.StdErr[j] > 0 {
				m.P[j] = math.Erfc(math.Abs(m.Coef[j]/m.StdErr[j]) / math.Sqrt2)
			}
		}
	}
	m.Times, m.Baseline = baseline(z, p, d.Time, d.Event, order, beta)
	m.Concordance = Score(m, d)
	return m, nil
}

// eta returns the linear predictor of the standardized row i.
func eta(z []float64, p, i int, beta []float64) float64 {
	var e float64
	for j := range p {
		e += z[i*p+j] * beta[j]
	}
	return min(e, 300)
}

// efron returns the penalized log partial likelihood with Efron's ties,
// its gradient and its information matrix, the negative Hessian, at beta.
// order lists the rows by increasing time.
func efron(z []float64, p int, time []float32, event []bool, order []int, beta []float64, l2 float64) (float64, []float64, []float64) {
	g := make([]float64, p)
	h := make([]float64, p*p)
	s1, s2 := make([]float64, p), make([]float64, p*p)
	d1, d2 := make([]float64, p), make([]float64, p*p)
	a := make([]float64, p)
	var ll, s0 float64
	// Walk from the latest time back, adding each time's rows to the
	// risk set before scoring its events.
	for k := len(order) - 1; k >= 0; {
		t := time[order[k]]
		var d0 float64
		clear(d1)
		clear(d2)
		deaths := 0
		lo := k
		for lo >= 0 && time[order[lo]] == t {
			i := order[lo]
			e := eta(z, p, i, beta)
			w := math.Exp(e)
			s0 += w
			for j := range p {
				zj := z[i*p+j]
				s1[j] += w * zj
				for l := 0; l <= j; l++ {
					s2[j*p+l] += w * zj * z[i*p+l]
				}
			}
			if event[i] {
				deaths++
				ll += e
				d0 += w
				for j := range p {
					zj := z[i*p+j]
					g[j] += zj
					d1[j] += w * zj
					for l := 0; l <= j; l++ {
						d2[j*p+l] += w * zj * z[i*p+l]
					}
				}
			}
			lo--
		}
		for r := range deaths {
			f := float64(r) / float64(deaths)
			phi := s0 - f*d0
			ll -= math.Log(phi)
			for j := range p {
				a[j] = (s1[j] - f*d1[j]) / phi
				g[j] -= a[j]
			}
			for j := range p {
				for l := 0; l <= j; l++ {
					h[j*p+l] += (s2[j*p+l]-f*d2[j*p+l])/phi - a[j]*a[l]
				}
			}
		}
		k = lo
	}
	for j := range p {
		ll -= l2 / 2 * beta[j] * beta[j]
		g[j] -= l2 * beta[j]
		h[j*p+j] += l2
		for l := 0; l < j; l++ {
			h[l*p+j] = h[j*p+l]
		}
	}
	return ll, g, h
}

// baseline returns the distinct event times and the cumulative baseline
// hazard at each, by Breslow's estimator with Efron's ties.
func baseline(z []float64, p int, time []float32, event []bool, order []int, beta []float64) ([]float32, []float64) {
	times := eventTimes(time, event)
	inc := make([]float64, len(times))
	var s0 float64
	j := len(times) - 1
	for k := len(order) - 1; k >= 0; {
		t := time[order[k]]
		var d0 float64
		deaths := 0
		lo := k
		for lo >= 0 && time[order[lo]] == t {
			i := order[lo]
			w := math.Exp(eta(z, p, i, beta))
			s0 += w
			if event[i] {
				deaths++
				d0 += w
			}
			lo--
		}
		if deaths > 0 {
			for r := range deaths {
				inc[j] += 1 / (s0 - float64(r)/float64(deaths)*d0)
			}
			j--
		}
		k = lo
	}
	cum := make([]float64, len(times))
	var s float64
	for i, v := range inc {
		s += v
		cum[i] = s
	}
	return times, cum
}

// linear returns the sum of m's coefficients times x's distances from
// the means, a missing value counting as the mean.
func (m *Proportional) linear(x []float32) float64 {
	var e float64
	for j, c := range m.Coef {
		if v := float64(x[j]); v == v {
			e += c * (v - m.Mean[j])
		}
	}
	return min(e, 300)
}

// Risk returns the row's hazard relative to a row at the means.
func (m *Proportional) Risk(x []float32) float64 { return math.Exp(m.linear(x)) }

// EventTimes returns the times Survival answers at.
func (m *Proportional) EventTimes() []float32 { return m.Times }

// Survival returns the chance that the event has not happened yet to a
// row like x, at each of Times.
func (m *Proportional) Survival(x []float32) []float64 {
	r := m.Risk(x)
	s := make([]float64, len(m.Baseline))
	for i, h := range m.Baseline {
		s[i] = math.Exp(-h * r)
	}
	return s
}
