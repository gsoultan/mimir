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
	"context"
	"encoding/json"
	"math"
	"math/rand/v2"
	"testing"
	"time"
)

func TestEventsCountDaysAround(t *testing.T) {
	jkt := time.FixedZone("WIB", 7*3600)
	steps := []time.Time{
		time.Date(2024, time.April, 5, 0, 0, 0, 0, jkt), // 5 days before Lebaran
		time.Date(2024, time.April, 10, 0, 0, 0, 0, jkt),
		time.Date(2024, time.May, 1, 0, 0, 0, 0, jkt),
		time.Date(2024, time.December, 13, 0, 0, 0, 0, jkt), // a day after Harbolnas
	}
	got := Events(steps, Lebaran(), Harbolnas())
	want := [][]float64{{-5, math.NaN()}, {0, math.NaN()}, {math.NaN(), math.NaN()}, {math.NaN(), 1}}
	for i, w := range want {
		for j, v := range w {
			g := float64(got[i][j])
			if !(g == v || (g != g && v != v)) {
				t.Errorf("step %d event %d = %v, want %v", i, j, g, v)
			}
		}
	}
}

// promoted returns n days of a weekly series that doubles on days with a
// promotion, which fall at random, and the promotion flags.
func promoted(n int, size float64, seed uint64) ([]float32, [][]float32) {
	r := rand.New(rand.NewPCG(seed, 5))
	s := weekly(n, size, seed)
	in := make([][]float32, n)
	for t := range s {
		in[t] = []float32{0}
		if r.IntN(6) == 0 {
			in[t][0] = 1
			s[t] *= 2
		}
	}
	return s, in
}

func TestInputsLearnPromotions(t *testing.T) {
	var series [][]float32
	var inputs [][][]float32
	for i := range 20 {
		s, in := promoted(200, math.Pow(10, float64(i%3)), uint64(i))
		series, inputs = append(series, s), append(inputs, in)
	}
	ctx := context.Background()
	m, err := Fit(ctx, series, Season(7), Inputs(inputs))
	if err != nil {
		t.Fatal(err)
	}
	if m.Inputs != 1 || m.Features() != m.Lags+2+2+1 {
		t.Fatalf("inputs %d, features %d", m.Inputs, m.Features())
	}
	plain, err := Fit(ctx, series, Season(7))
	if err != nil {
		t.Fatal(err)
	}
	h, in := promoted(228, 30, 77)
	with := m.ForecastWith(h[:200], in[200:], 28)
	without := plain.Forecast(h[:200], 28)
	var ew, eo float64
	for i := range 28 {
		ew += math.Abs(float64(with[i] - h[200+i]))
		eo += math.Abs(float64(without[i] - h[200+i]))
	}
	if ew > eo/2 {
		t.Errorf("error %v with the promotions known, %v without", ew, eo)
	}
	b, _ := json.Marshal(m)
	var back Model
	if err := json.Unmarshal(b, &back); err != nil || back.ForecastWith(h[:200], in[200:], 3)[2] != with[2] {
		t.Errorf("round trip: %v", err)
	}
	x, _ := m.Rows(h[:200], in[200]...)
	if len(x) != m.Features() || x[len(x)-1] != in[200][0] {
		t.Errorf("Rows = %v", x)
	}
	if _, err := Fit(ctx, series, Inputs(inputs[:3])); err == nil {
		t.Error("Fit took inputs for 3 of 20 series")
	}
}

// stores is two regions of 2 and 3 stores under a total: nodes 0 the
// total, 1 and 2 the regions, 3 to 7 the stores.
var stores = Hierarchy{Parent: []int{-1, 0, 0, 1, 1, 2, 2, 2}}

func TestHierarchySums(t *testing.T) {
	if l := stores.Leaves(); len(l) != 5 || l[0] != 3 {
		t.Fatalf("leaves %v", l)
	}
	all, err := stores.Sum([][]float32{{1, 2}, {3, 4}, {5, 6}, {7, 8}, {9, 10}})
	if err != nil {
		t.Fatal(err)
	}
	if all[0][1] != 30 || all[1][0] != 4 || all[2][0] != 21 || all[7][1] != 10 {
		t.Errorf("sums %v", all)
	}
	if _, err := (Hierarchy{Parent: []int{1, 0}}).Sum(nil); err == nil {
		t.Error("a cycle passed")
	}
}

func adds(t *testing.T, f [][]float32) {
	t.Helper()
	for s := range f[0] {
		if d := f[0][s] - f[1][s] - f[2][s]; math.Abs(float64(d)) > 1e-3 {
			t.Errorf("step %d: total %v != regions %v + %v", s, f[0][s], f[1][s], f[2][s])
		}
		if d := f[1][s] - f[3][s] - f[4][s]; math.Abs(float64(d)) > 1e-3 {
			t.Errorf("step %d: region %v != its stores", s, f[1][s])
		}
		if d := f[2][s] - f[5][s] - f[6][s] - f[7][s]; math.Abs(float64(d)) > 1e-3 {
			t.Errorf("step %d: region %v != its stores", s, f[2][s])
		}
	}
}

func TestReconcileAddsUp(t *testing.T) {
	// Forecasts made one node at a time: the total says 110 but the
	// stores add to 100.
	f := [][]float32{{110, 220}, {38, 80}, {66, 130}, {15, 30}, {20, 40}, {20, 40}, {20, 40}, {25, 50}}
	v := []float64{100, 20, 30, 4, 4, 4, 4, 4}
	for _, m := range []Reconciliation{BottomUp, OLS, Structural, MinT} {
		r, err := stores.Reconcile(f, m, v)
		if err != nil {
			t.Fatal(m, err)
		}
		adds(t, r)
		if m == BottomUp && r[0][0] != 100 {
			t.Errorf("bottom-up total %v", r[0][0])
		}
		if m != BottomUp && !(r[0][0] > 100 && r[0][0] < 110) {
			t.Errorf("%s total %v, want between the stores' 100 and the total's 110", m, r[0][0])
		}
	}
	// Forecasts that add up already stay as they are.
	coherent, _ := stores.Sum([][]float32{{1, 2}, {3, 4}, {5, 6}, {7, 8}, {9, 10}})
	r, err := stores.Reconcile(coherent, Structural, nil)
	if err != nil {
		t.Fatal(err)
	}
	for i := range r {
		for s := range r[i] {
			if math.Abs(float64(r[i][s]-coherent[i][s])) > 1e-4 {
				t.Errorf("node %d step %d moved from %v to %v", i, s, coherent[i][s], r[i][s])
			}
		}
	}
	if _, err := stores.Reconcile(f, MinT, nil); err == nil {
		t.Error("MinT ran with no variances")
	}
}

func TestForecastHierarchy(t *testing.T) {
	var leaves [][]float32
	for i := range 5 {
		leaves = append(leaves, weekly(160, float64(10*(i+1)), uint64(i)))
	}
	all, err := stores.Sum(leaves)
	if err != nil {
		t.Fatal(err)
	}
	hist := make([][]float32, len(all))
	for i := range all {
		hist[i] = all[i][:146]
	}
	m, err := Fit(context.Background(), hist, Season(7))
	if err != nil {
		t.Fatal(err)
	}
	f := make([][]float32, len(all))
	v := make([]float64, len(all))
	for i := range all {
		f[i] = m.Forecast(hist[i], 14)
		v[i] = m.Variance(hist[i], nil, 28)
	}
	r, err := stores.Reconcile(f, MinT, v)
	if err != nil {
		t.Fatal(err)
	}
	adds(t, r)
	var e float64
	for s := range 14 {
		e += math.Abs(float64(r[0][s]-all[0][146+s])) / float64(all[0][146+s])
	}
	if e /= 14; e > 0.08 {
		t.Errorf("total's error %v", e)
	}
}

func TestLebaranLiftsTheWeeksBefore(t *testing.T) {
	// Daily sales from 2019 that rise 60% in the two weeks before Lebaran
	// and fall to half in the three days after it.
	start := time.Date(2019, time.January, 1, 0, 0, 0, 0, time.UTC)
	var dates []time.Time
	for d := start; d.Before(time.Date(2025, time.April, 15, 0, 0, 0, 0, time.UTC)); d = d.AddDate(0, 0, 1) {
		dates = append(dates, d)
	}
	days := Events(dates, Lebaran())
	var series [][]float32
	var inputs [][][]float32
	for i := range 6 {
		s := weekly(len(dates), float64(10*(i+1)), uint64(i))
		for t, e := range days {
			switch d := e[0]; {
			case d >= -14 && d < 0:
				s[t] *= 1.6
			case d >= 0 && d < 3:
				s[t] *= 0.5
			}
		}
		series, inputs = append(series, s), append(inputs, days)
	}
	// Learn up to 1 March 2025 and forecast the 45 days through Lebaran
	// on 31 March.
	cut := 0
	for cut < len(dates) && dates[cut].Before(time.Date(2025, time.March, 1, 0, 0, 0, 0, time.UTC)) {
		cut++
	}
	hist := make([][]float32, len(series))
	for i := range series {
		hist[i] = series[i][:cut]
	}
	m, err := Fit(context.Background(), hist, Season(7), Inputs(inputs))
	if err != nil {
		t.Fatal(err)
	}
	got := m.ForecastWith(hist[2][:cut], days[cut:], 45)
	var e float64
	for s, v := range got {
		e += math.Abs(float64(v-series[2][cut+s])) / float64(series[2][cut+s])
	}
	if e /= 45; e > 0.1 {
		t.Errorf("error %v through Lebaran", e)
	}
}
