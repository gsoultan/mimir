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
	"errors"
	"fmt"
	"math"

	"github.com/gsoultan/mimir/tensor"
)

// Group is several processes, usually on different machines, that boost
// one model together, each from its own share of the rows, as XGBoost
// and LightGBM train across machines: every member sums its rows'
// gradients into histograms, the group adds them up, and every member
// grows the very same tree from the sums. The model is the one a single
// process would boost from all the rows, the same size, with the same
// accuracy up to rounding, whatever the number of members.
type Group interface {
	// Rank is this member's place in the group, from 0, and Size how many
	// members it has.
	Rank() int
	Size() int
	// Sum replaces v with the sum, element by element, of every member's
	// v. Every member calls it the same number of times, in the same
	// order, with the same length, and gets the same sums back.
	Sum(ctx context.Context, v []float64) error
}

// Shared boosts the model together with the other members of g, each
// from its own share of the rows (see Group). It works for
// GradientBoosting with a squared-error, log or Poisson and Tweedie
// loss; a quantile loss can't be shared. Every member must be given the
// same options, and rows of the same columns.
func Shared(g Group) Option { return func(c *config) { c.group = g } }

// errShared marks what can't be boosted by a Group.
var errShared = errors.New("tree: can't be boosted by a group")

// shared is the Group a boosting run shares its sums through, with the
// context they are shared in. Its zero value is no group: every sum is
// this process's own.
type shared struct {
	g   Group
	ctx context.Context
	err error
	buf []float64 // reused for every level's histograms
}

// failed reports whether sharing a sum failed.
func (s *shared) failed() bool { return s != nil && s.err != nil }

// on reports whether sums are shared with a group.
func (s *shared) on() bool { return s != nil && s.g != nil }

// sum adds up v across the group. After a failure it does nothing more,
// and err keeps the first failure, for the run to end with; a group whose
// member fails is stopped by whatever carries its sums, so the others
// don't wait on this one.
func (s *shared) sum(v []float64) {
	if !s.on() || s.err != nil || len(v) == 0 {
		return
	}
	if err := s.g.Sum(s.ctx, v); err != nil {
		s.err = fmt.Errorf("tree: sharing sums with the group: %w", err)
	}
}

// broadcast replaces v with member 0's v. Every member's v has the same
// length.
func (s *shared) broadcast(v []float64) {
	if !s.on() {
		return
	}
	if s.g.Rank() != 0 {
		clear(v)
	}
	s.sum(v)
}

// shareEdges gives every member member 0's bin edges, which it finds
// from a sample of its share of the rows: a random share, so its
// quantiles are the table's. Every member must bin alike for the sums of
// one bin to be of the same values.
func (s *shared) shareEdges(e [][]float32) [][]float32 {
	if !s.on() {
		return e
	}
	lens := make([]float64, len(e))
	for j, ej := range e {
		lens[j] = float64(len(ej))
	}
	s.broadcast(lens)
	// A group may carry sums less exactly than float64: a count comes
	// back to the nearest whole number.
	total := 0
	for j, n := range lens {
		lens[j] = math.Round(n)
		total += int(lens[j])
	}
	flat := make([]float64, 0, total)
	if s.g.Rank() == 0 {
		for _, ej := range e {
			for _, v := range ej {
				flat = append(flat, float64(v))
			}
		}
	} else {
		flat = flat[:total]
	}
	s.broadcast(flat)
	out := make([][]float32, len(e))
	at := 0
	for j, n := range lens {
		if e[j] == nil && n == 0 {
			continue // a category's
		}
		out[j] = make([]float32, int(n))
		for i := range out[j] {
			out[j][i] = float32(flat[at+i])
		}
		at += int(n)
	}
	return out
}

// classes returns how many classes the group's answers have: the most of
// any member's.
func (s *shared) classes(mine int) int {
	if !s.on() {
		return mine
	}
	v := make([]float64, s.g.Size())
	v[s.g.Rank()] = float64(mine)
	s.sum(v)
	most := 0
	for _, n := range v {
		most = max(most, int(math.Round(n)))
	}
	return most
}

// base returns the constant answer that best fits every member's
// answers, as base and objBase do for one's own.
func (s *shared) base(m *Model, o Objective, y []float32) ([]float32, error) {
	if !s.on() {
		if o.Name != "" {
			return []float32{objBase(o, y)}, nil
		}
		return base(m, y), nil
	}
	if o.Name == "quantile" {
		return nil, fmt.Errorf("%w: a quantile loss needs every answer in one place", errShared)
	}
	n := float64(len(y))
	if o.Name != "" || m.Link != Softmax {
		var t float64
		for _, v := range y {
			t += float64(v)
		}
		v := []float64{t, n}
		s.sum(v)
		mean := v[0] / max(v[1], 1)
		switch {
		case o.Name != "":
			return []float32{float32(math.Log(mean))}, nil
		case m.Link == Sigmoid:
			p := math.Min(math.Max(mean, 1e-6), 1-1e-6)
			return []float32{float32(math.Log(p / (1 - p)))}, nil
		}
		return []float32{float32(mean)}, nil
	}
	count := make([]float64, m.Outputs+1)
	for _, v := range y {
		count[int(v)]++
	}
	count[m.Outputs] = n
	s.sum(count)
	b := make([]float32, m.Outputs)
	for j := range b {
		b[j] = float32(math.Log(math.Max(count[j]/max(count[m.Outputs], 1), 1e-6)))
	}
	return b, nil
}

// meanLoss returns the mean of every member's losses, each member's loss
// being the mean over its n rows.
func (s *shared) meanLoss(loss float64, n int) float64 {
	if !s.on() {
		return loss
	}
	v := []float64{loss * float64(n), float64(n)}
	s.sum(v)
	return v[0] / max(v[1], 1)
}

// checkShared refuses what a group can't boost.
func (c *config) checkShared() error {
	if c.group == nil {
		return nil
	}
	switch {
	case c.group.Size() < 1 || c.group.Rank() < 0 || c.group.Rank() >= c.group.Size():
		return fmt.Errorf("%w: member %d of a group of %d", tensor.ErrShape, c.group.Rank(), c.group.Size())
	case c.loss.Name == "quantile":
		return fmt.Errorf("%w: a quantile loss needs every answer in one place", errShared)
	}
	return nil
}
