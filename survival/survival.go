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

// Package survival predicts how long until something happens, such as a
// customer leaving or a machine failing, from rows where it happened and
// rows where it has not happened yet: a customer who is still a customer
// after 8 months says the time is more than 8 months, and a yes/no model
// would either drop that row or count it as staying for good.
//
//	d := survival.Data{X: x, Features: 6, Time: months, Event: left}
//	m, err := survival.Cox(ctx, d)
//	if err != nil { ... }
//	s := m.Survival(row)            // the chance of not having left yet, at m.Times
//	half := survival.Median(m, row) // the months by which half such customers leave
//
// Cox fits proportional hazards regression, whose hazard ratios say how
// much each column speeds up or slows down the event; Forest grows a
// random survival forest, which finds interactions and bends no column
// to a straight line. KaplanMeier estimates the curve of a group with no
// columns at all, and Concordance scores any model's risks.
package survival

import (
	"fmt"
	"math"
	"slices"
	"sort"

	"github.com/gsoultan/mimir/tensor"
)

// Data is a table of rows, each with the time it was watched for and
// whether the event happened at that time.
type Data struct {
	// X holds Features numbers for each row, one row after another. NaN
	// is a missing value.
	X        []float32
	Features int
	// Time is how long each row was watched, from its start until the
	// event or until watching stopped, in any unit, such as days or
	// months. It must be more than 0.
	Time []float32
	// Event says whether the event happened at Time. False means the row
	// is censored: at Time it had not happened yet, such as a customer
	// who is still a customer today.
	Event []bool
}

// Rows returns the number of rows.
func (d Data) Rows() int { return len(d.Time) }

func (d Data) check() error {
	n := len(d.Time)
	if n < 2 || len(d.Event) != n || d.Features < 0 || len(d.X) != n*d.Features {
		return fmt.Errorf("survival: %d times, %d events, %d values of %d features: %w",
			n, len(d.Event), len(d.X), d.Features, tensor.ErrShape)
	}
	events := 0
	for i, t := range d.Time {
		if !(t > 0) || math.IsInf(float64(t), 0) {
			return fmt.Errorf("survival: row %d has time %v; times must be more than 0: %w", i, t, tensor.ErrShape)
		}
		if d.Event[i] {
			events++
		}
	}
	if events == 0 {
		return fmt.Errorf("survival: none of %d rows has the event: %w", n, tensor.ErrShape)
	}
	return nil
}

// eventTimes returns the distinct times at which an event happened, in
// order.
func eventTimes(time []float32, event []bool) []float32 {
	var t []float32
	for i, v := range time {
		if event[i] {
			t = append(t, v)
		}
	}
	slices.Sort(t)
	return slices.Compact(t)
}

// Curve is the chance that the event has not happened yet by each of
// Times.
type Curve struct {
	Times    []float32 `json:"times"`
	Survival []float64 `json:"survival"`
	// Low and High bound each point with 95% confidence, by Greenwood's
	// variance on the log-log scale, when the curve is a KaplanMeier.
	Low  []float64 `json:"low,omitempty"`
	High []float64 `json:"high,omitempty"`
}

// At returns the chance that the event has not happened by time t.
func (c Curve) At(t float32) float64 { return at(c.Times, c.Survival, t) }

// Median returns the time by which the event happens to half, or +Inf
// when the curve never falls to a half.
func (c Curve) Median() float32 { return quantileTime(c.Times, c.Survival, 0.5) }

// at returns s at the last of times no later than t, or 1 before the
// first.
func at(times []float32, s []float64, t float32) float64 {
	i := sort.Search(len(times), func(i int) bool { return times[i] > t })
	if i == 0 {
		return 1
	}
	return s[i-1]
}

// quantileTime returns the first of times at which s is at most 1-p, or
// +Inf.
func quantileTime(times []float32, s []float64, p float64) float32 {
	for i, v := range s {
		if v <= 1-p+1e-12 {
			return times[i]
		}
	}
	return float32(math.Inf(1))
}

// KaplanMeier estimates the chance that the event has not happened yet
// by each time an event happened, from times and whether the event
// happened at each, as Kaplan and Meier (1958) did.
func KaplanMeier(time []float32, event []bool) (Curve, error) {
	d := Data{Time: time, Event: event}
	if err := d.check(); err != nil {
		return Curve{}, err
	}
	times := eventTimes(time, event)
	order := sortedByTime(time)
	c := Curve{Times: times, Survival: make([]float64, len(times)),
		Low: make([]float64, len(times)), High: make([]float64, len(times))}
	s, green := 1.0, 0.0
	atRisk := len(time)
	k := 0
	for j, t := range times {
		// Rows that left before t no longer count.
		for k < len(order) && time[order[k]] < t {
			atRisk--
			k++
		}
		deaths, leaving := 0, 0
		for k+leaving < len(order) && time[order[k+leaving]] == t {
			if event[order[k+leaving]] {
				deaths++
			}
			leaving++
		}
		n, dd := float64(atRisk), float64(deaths)
		s *= 1 - dd/n
		if n > dd {
			green += dd / (n * (n - dd))
		}
		c.Survival[j] = s
		c.Low[j], c.High[j] = s, s
		if s > 0 && s < 1 {
			ls := math.Log(s)
			se := math.Sqrt(green) / math.Abs(ls)
			c.Low[j] = math.Exp(-math.Exp(math.Log(-ls) + 1.96*se))
			c.High[j] = math.Exp(-math.Exp(math.Log(-ls) - 1.96*se))
		}
		atRisk -= leaving
		k += leaving
	}
	return c, nil
}

// sortedByTime returns the indexes of time in increasing order.
func sortedByTime(time []float32) []int {
	o := make([]int, len(time))
	for i := range o {
		o[i] = i
	}
	sort.SliceStable(o, func(a, b int) bool { return time[o[a]] < time[o[b]] })
	return o
}

// Concordance returns Harrell's C: of the pairs of rows where one row's
// event is known to have happened first, the share where the model gave
// that row the higher risk, ties counting a half. 0.5 is chance and 1 is
// perfect order. It takes time n log n in the rows.
func Concordance(time []float32, event []bool, risk []float64) float64 {
	n := len(time)
	// Rank the risks, equal risks sharing a rank.
	ranks := slices.Clone(risk)
	slices.Sort(ranks)
	ranks = slices.Compact(ranks)
	rank := make([]int, n)
	for i, r := range risk {
		rank[i], _ = slices.BinarySearch(ranks, r)
	}
	// bit counts, by risk rank, the rows whose time is later than the
	// group being scored.
	bit := make([]float64, len(ranks)+1)
	add := func(i int) {
		for i++; i < len(bit); i += i & -i {
			bit[i]++
		}
	}
	below := func(i int) float64 { // rows of rank below i
		var s float64
		for ; i > 0; i -= i & -i {
			s += bit[i]
		}
		return s
	}
	order := sortedByTime(time)
	var good, pairs, later float64
	for k := n - 1; k >= 0; {
		t := time[order[k]]
		lo := k
		for lo >= 0 && time[order[lo]] == t {
			lo--
		}
		group := order[lo+1 : k+1]
		// Censored rows at the same time also outlast an event there.
		var same []int
		for _, i := range group {
			if !event[i] {
				same = append(same, rank[i])
			}
		}
		slices.Sort(same)
		for _, i := range group {
			if !event[i] {
				continue
			}
			r := rank[i]
			lt, le := below(r), below(r+1)
			good += lt + (le-lt)/2
			pairs += later
			slt, _ := slices.BinarySearch(same, r)
			sle, _ := slices.BinarySearch(same, r+1)
			good += float64(slt) + float64(sle-slt)/2
			pairs += float64(len(same))
		}
		for _, i := range group {
			add(rank[i])
			later++
		}
		k = lo
	}
	if pairs == 0 {
		return 0.5
	}
	return good / pairs
}

// Model is what Cox and Forest return.
type Model interface {
	// Survival returns the chance that the event has not happened yet,
	// at each of the model's event times, for a row of features.
	Survival(x []float32) []float64
	// Risk returns a number that is higher for a row whose event comes
	// sooner.
	Risk(x []float32) float64
	// EventTimes returns the times Survival answers at.
	EventTimes() []float32
}

// Median returns the time by which the event happens to half the rows
// like x by m, or +Inf when the curve never falls to a half.
func Median(m Model, x []float32) float32 {
	return quantileTime(m.EventTimes(), m.Survival(x), 0.5)
}

// SurvivalAt returns the chance by m that the event has not happened to
// a row like x by time t.
func SurvivalAt(m Model, x []float32, t float32) float64 {
	return at(m.EventTimes(), m.Survival(x), t)
}

// Score returns the Concordance of m's risks on d.
func Score(m Model, d Data) float64 {
	r := make([]float64, d.Rows())
	for i := range r {
		r[i] = m.Risk(d.X[i*d.Features : (i+1)*d.Features])
	}
	return Concordance(d.Time, d.Event, r)
}
