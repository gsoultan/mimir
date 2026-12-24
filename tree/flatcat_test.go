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
	"math"
	"math/rand/v2"
	"testing"

	"github.com/gsoultan/mimir/tabular"
)

// TestFlatCategoryTrees checks trees with category splits answer the
// same laid out flat, as Predict does for 16 rows or more, as walked one
// row at a time, missing values and unseen codes included.
func TestFlatCategoryTrees(t *testing.T) {
	ctx := context.Background()
	r := rand.New(rand.NewPCG(4, 4))
	const n = 3000
	d := tabular.Data{Features: 4}
	for range n {
		code, other := float32(r.IntN(12)), float32(r.IntN(5))
		x, z := float32(r.NormFloat64()), float32(r.NormFloat64())
		if r.IntN(20) == 0 {
			code = float32(math.NaN())
		}
		if r.IntN(20) == 0 {
			x = float32(math.NaN())
		}
		y := z + float32(int(other)%4)
		if x == x {
			y += x
		}
		if code == code {
			y += float32(int(code) % 3)
		}
		d.X = append(d.X, code, x, other, z)
		d.Y = append(d.Y, y)
	}
	cats := Categorical(Category{Feature: 0}, Category{Feature: 2})
	for name, fit := range map[string]func() (*Model, error){
		"forest": func() (*Model, error) { return RandomForest(ctx, d, tabular.Regression, Trees(20), cats) },
		"boost":  func() (*Model, error) { return GradientBoosting(ctx, d, tabular.Regression, Trees(30), cats) },
	} {
		m, err := fit()
		if err != nil {
			t.Fatal(err)
		}
		q := append([]float32(nil), d.X[:200*4]...)
		q[0], q[4] = 40, float32(math.NaN()) // a code never seen, and a missing one
		flat := m.Predict(q)
		for i := range 200 {
			one := m.Predict(q[i*4 : (i+1)*4])
			if one[0] != flat[i] {
				t.Fatalf("%s: row %d: walked %v, flat %v", name, i, one[0], flat[i])
			}
		}
	}
}
