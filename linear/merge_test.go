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

package linear

import (
	"context"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/gsoultan/mimir/tabular"
)

func TestMergeNearsTheWholeFit(t *testing.T) {
	ctx := context.Background()
	d := table(4000, 3, 2, func(r *rand.Rand, x []float32) float32 {
		return 2*x[0] - 0.3*x[1] + 5 + float32(r.NormFloat64())
	})
	var parts []tabular.Data
	for p := range 4 {
		var rows []int
		for i := p; i < d.Rows(); i += 4 {
			rows = append(rows, i)
		}
		parts = append(parts, d.Take(rows))
	}
	var ms []*Model
	for _, p := range parts {
		m, err := Regression(ctx, p)
		if err != nil {
			t.Fatal(err)
		}
		ms = append(ms, m)
	}
	whole, err := Regression(ctx, d)
	if err != nil {
		t.Fatal(err)
	}
	m, err := Merge(ms, nil)
	if err != nil {
		t.Fatal(err)
	}
	for j := range 3 {
		near(t, "weight", m.Weight(0, j), float64(whole.Weight(0, j)), 0.01*math.Max(1, math.Abs(float64(whole.Weight(0, j)))))
	}
	near(t, "bias", m.Bias[0], float64(whole.Bias[0]), 0.1)

	// The module gives back the model it holds.
	back, err := m.Module().Model()
	if err != nil {
		t.Fatal(err)
	}
	p, q := m.Predict(d.X[:30]), back.Predict(d.X[:30])
	for i := range p {
		if p[i] != q[i] {
			t.Fatalf("answer %d = %v from the module's model, %v", i, q[i], p[i])
		}
	}
}

func TestMergeClasses(t *testing.T) {
	ctx := context.Background()
	d := table(3000, 2, 5, func(r *rand.Rand, x []float32) float32 {
		if x[0]+x[1]/10 > 0 {
			return 1
		}
		return 0
	})
	a, err := Logistic(ctx, d.Take(evens(d.Rows())))
	if err != nil {
		t.Fatal(err)
	}
	b, err := Logistic(ctx, d.Take(odds(d.Rows())))
	if err != nil {
		t.Fatal(err)
	}
	m, err := Merge([]*Model{a, b}, []float64{1, 1})
	if err != nil {
		t.Fatal(err)
	}
	right := 0
	p := m.Predict(d.X)
	for i := range d.Rows() {
		if (p[i*2+1] > 0.5) == (d.Y[i] == 1) {
			right++
		}
	}
	if acc := float64(right) / float64(d.Rows()); acc < 0.97 {
		t.Errorf("accuracy %.3f", acc)
	}
	if _, err := Merge([]*Model{a, {Features: 3, Outputs: 1}}, nil); err == nil {
		t.Error("merged models of 2 and 3 features")
	}
}

func evens(n int) []int {
	var out []int
	for i := 0; i < n; i += 2 {
		out = append(out, i)
	}
	return out
}

func odds(n int) []int {
	var out []int
	for i := 1; i < n; i += 2 {
		out = append(out, i)
	}
	return out
}
