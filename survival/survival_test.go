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
	"encoding/json"
	"math"
	"math/rand/v2"
	"testing"
)

// simulate returns n rows of p columns, normal, whose event times are
// exponential with hazard exp(logHazard(row)), censored by a uniform
// follow-up of up to follow.
func simulate(n, p int, seed uint64, follow float64, logHazard func([]float32) float64) Data {
	r := rand.New(rand.NewPCG(seed, 7))
	d := Data{Features: p, X: make([]float32, n*p), Time: make([]float32, n), Event: make([]bool, n)}
	for i := range n {
		x := d.X[i*p : (i+1)*p]
		for j := range x {
			x[j] = float32(r.NormFloat64())
		}
		t := r.ExpFloat64() / math.Exp(logHazard(x))
		c := r.Float64() * follow
		d.Time[i], d.Event[i] = float32(min(t, c)), t <= c
		if d.Time[i] <= 0 {
			d.Time[i] = 1e-6
		}
	}
	return d
}

func TestKaplanMeier(t *testing.T) {
	// Times 1, 2+, 3, 3, 4+, 5: at 1, 6 at risk and 1 event; at 3, 4 at
	// risk and 2 events; at 5, 1 at risk and 1 event.
	c, err := KaplanMeier([]float32{1, 2, 3, 3, 4, 5}, []bool{true, false, true, true, false, true})
	if err != nil {
		t.Fatal(err)
	}
	want := []float64{5.0 / 6, 5.0 / 6 * 2 / 4, 0}
	for i, w := range want {
		if math.Abs(c.Survival[i]-w) > 1e-12 {
			t.Errorf("S(%v) = %v, want %v", c.Times[i], c.Survival[i], w)
		}
	}
	if c.At(0.5) != 1 || c.At(2.5) != 5.0/6 || c.Median() != 3 {
		t.Errorf("At(0.5) %v, At(2.5) %v, median %v", c.At(0.5), c.At(2.5), c.Median())
	}
	if !(c.Low[0] < c.Survival[0] && c.Survival[0] < c.High[0]) {
		t.Errorf("interval %v..%v misses %v", c.Low[0], c.High[0], c.Survival[0])
	}
}

func TestConcordanceMatchesPairs(t *testing.T) {
	r := rand.New(rand.NewPCG(4, 4))
	n := 300
	tm, ev, rk := make([]float32, n), make([]bool, n), make([]float64, n)
	for i := range n {
		tm[i] = float32(r.IntN(20) + 1) // many ties
		ev[i] = r.IntN(3) > 0
		rk[i] = float64(r.IntN(10)) // tied risks too
	}
	var good, pairs float64
	for i := range n {
		if !ev[i] {
			continue
		}
		for j := range n {
			if tm[j] > tm[i] || (tm[j] == tm[i] && !ev[j]) {
				pairs++
				switch {
				case rk[i] > rk[j]:
					good++
				case rk[i] == rk[j]:
					good += 0.5
				}
			}
		}
	}
	if got, want := Concordance(tm, ev, rk), good/pairs; math.Abs(got-want) > 1e-12 {
		t.Errorf("Concordance = %v, pairwise %v", got, want)
	}
}

func TestCoxRecoversHazardRatios(t *testing.T) {
	beta := []float64{0.7, -0.5, 0}
	d := simulate(3000, 3, 1, 3, func(x []float32) float64 {
		return beta[0]*float64(x[0]) + beta[1]*float64(x[1])
	})
	// Times rounded to tenths, so many tie, as months in a table do.
	for i, v := range d.Time {
		d.Time[i] = float32(math.Ceil(float64(v)*10) / 10)
	}
	m, err := Cox(context.Background(), d)
	if err != nil {
		t.Fatal(err)
	}
	for j, b := range beta {
		if math.Abs(m.Coef[j]-b) > 3*m.StdErr[j]+0.02 {
			t.Errorf("coef %d = %v ± %v, want %v", j, m.Coef[j], m.StdErr[j], b)
		}
	}
	if m.P[0] > 1e-6 || m.P[2] < 0.001 {
		t.Errorf("p-values %v", m.P)
	}
	if m.Concordance < 0.65 {
		t.Errorf("concordance %v", m.Concordance)
	}
	// The baseline at the means: exponential with hazard 1.
	if s := SurvivalAt(m, []float32{0, 0, 0}, 1); math.Abs(s-math.Exp(-1)) > 0.05 {
		t.Errorf("S(1) at the means = %v, want about %v", s, math.Exp(-1))
	}
	// A riskier row leaves sooner.
	if Median(m, []float32{1, -1, 0}) >= Median(m, []float32{-1, 1, 0}) {
		t.Error("the riskier row's median is not sooner")
	}
	b, _ := json.Marshal(m)
	var back Proportional
	if err := json.Unmarshal(b, &back); err != nil || back.Risk([]float32{1, 2, 3}) != m.Risk([]float32{1, 2, 3}) {
		t.Errorf("round trip: %v", err)
	}
}

func TestCoxMissingValuesAndConstantColumn(t *testing.T) {
	d := simulate(500, 2, 2, 3, func(x []float32) float64 { return float64(x[0]) })
	for i := range d.Rows() {
		d.X[i*2+1] = 5
		if i%10 == 0 {
			d.X[i*2] = float32(math.NaN())
		}
	}
	m, err := Cox(context.Background(), d)
	if err != nil {
		t.Fatal(err)
	}
	if m.HazardRatio[1] != 1 || m.Coef[0] < 0.7 {
		t.Errorf("coef %v", m.Coef)
	}
}

func TestForestFindsInteraction(t *testing.T) {
	// The event comes 5 times faster when x0 and x1 have the same sign:
	// no straight line in x0 or x1 sees it.
	hz := func(x []float32) float64 {
		if (x[0] > 0) == (x[1] > 0) {
			return math.Log(5)
		}
		return 0
	}
	train := simulate(1500, 4, 3, 2, hz)
	test := simulate(1000, 4, 4, 2, hz)
	ctx := context.Background()
	f, err := Forest(ctx, train, Trees(100), Seed(9))
	if err != nil {
		t.Fatal(err)
	}
	c, err := Cox(ctx, train)
	if err != nil {
		t.Fatal(err)
	}
	fs, cs := Score(f, test), Score(c, test)
	if fs < 0.62 || fs < cs+0.1 { // the true hazards score 0.667
		t.Errorf("forest C %v, Cox C %v", fs, cs)
	}
	if math.Abs(f.OOB-fs) > 0.05 {
		t.Errorf("out-of-bag C %v far from the test's %v", f.OOB, fs)
	}
	s := f.Survival([]float32{1, 1, 0, 0})
	for i := 1; i < len(s); i++ {
		if s[i] > s[i-1] {
			t.Fatal("survival rises")
		}
	}
	if Median(f, []float32{1, 1, 0, 0}) >= Median(f, []float32{1, -1, 0, 0}) {
		t.Error("the riskier row's median is not sooner")
	}
	b, _ := json.Marshal(f)
	var back RandomForest
	if err := json.Unmarshal(b, &back); err != nil || back.Risk([]float32{1, 1, 0, 0}) != f.Risk([]float32{1, 1, 0, 0}) {
		t.Errorf("round trip: %v", err)
	}
	again, _ := Forest(ctx, train, Trees(100), Seed(9), Workers(1))
	if again.Risk([]float32{1, 1, 0, 0}) != f.Risk([]float32{1, 1, 0, 0}) {
		t.Error("the same seed grew another forest")
	}
}

func TestRefusesBadData(t *testing.T) {
	ctx := context.Background()
	for _, d := range []Data{
		{Time: []float32{1, 2}, Event: []bool{false, false}},
		{Time: []float32{1, 0}, Event: []bool{true, true}},
		{Time: []float32{1, 2}, Event: []bool{true}},
	} {
		if _, err := Cox(ctx, d); err == nil {
			t.Errorf("Cox took %+v", d)
		}
	}
}
