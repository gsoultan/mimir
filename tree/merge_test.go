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
	"testing"

	"github.com/gsoultan/mimir/tabular"
)

// halves splits d into its even and odd rows, as two machines would
// share it.
func halves(d tabular.Data) (a, b tabular.Data) {
	var even, odd []int
	for i := range d.Rows() {
		if i%2 == 0 {
			even = append(even, i)
		} else {
			odd = append(odd, i)
		}
	}
	return d.Take(even), d.Take(odd)
}

func TestMergeAnswersTheMean(t *testing.T) {
	ctx := context.Background()
	cases := []struct {
		name string
		fit  func(d tabular.Data) (*Model, error)
		task tabular.Task
		y    func([]float32) float32
	}{
		{"forest classes", func(d tabular.Data) (*Model, error) {
			return RandomForest(ctx, d, tabular.Classification, Trees(10), Classes(3))
		}, tabular.Classification, quadrant},
		{"boosted numbers", func(d tabular.Data) (*Model, error) {
			return GradientBoosting(ctx, d, tabular.Regression, Trees(30))
		}, tabular.Regression, wave},
		{"boosted two classes", func(d tabular.Data) (*Model, error) {
			return GradientBoosting(ctx, d, tabular.Classification, Trees(30))
		}, tabular.Classification, xor},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			d := table(2000, 4, 3, c.y)
			a, b := halves(d)
			ma, err := c.fit(a)
			if err != nil {
				t.Fatal(err)
			}
			mb, err := c.fit(b)
			if err != nil {
				t.Fatal(err)
			}
			m, err := Merge([]*Model{ma, mb}, []float64{1, 3})
			if err != nil {
				t.Fatal(err)
			}
			if len(m.Trees) != len(ma.Trees)+len(mb.Trees) {
				t.Fatalf("%d trees, want %d", len(m.Trees), len(ma.Trees)+len(mb.Trees))
			}
			test := table(300, 4, 9, c.y)
			got, ra, rb := m.sums(test.X, nil), ma.sums(test.X, nil), mb.sums(test.X, nil)
			for i := range got {
				want := 0.25*float64(ra[i]) + 0.75*float64(rb[i])
				if math.Abs(float64(got[i])-want) > 1e-4 {
					t.Fatalf("sum %d = %v, want %v", i, got[i], want)
				}
			}
			// The merged model still learns what each part did.
			if c.task == tabular.Classification {
				if acc := accuracy(m, test); acc < 0.9 {
					t.Errorf("accuracy %.3f", acc)
				}
			} else if r := r2(m, test); r < 0.8 {
				t.Errorf("R² %.3f", r)
			}
			// It saves and loads as any tree model does.
			back, err := m.Module().Model()
			if err != nil {
				t.Fatal(err)
			}
			p, q := m.Predict(test.X), back.Predict(test.X)
			for i := range p {
				if math.Abs(float64(p[i]-q[i])) > 1e-5 {
					t.Fatalf("answer %d = %v after saving, %v before", i, q[i], p[i])
				}
			}
		})
	}
}

func TestMergeRefusesUnlikeModels(t *testing.T) {
	ctx := context.Background()
	d := table(200, 3, 1, wave)
	a, err := GradientBoosting(ctx, d, tabular.Regression, Trees(3))
	if err != nil {
		t.Fatal(err)
	}
	b, err := GradientBoosting(ctx, table(200, 4, 1, wave), tabular.Regression, Trees(3))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Merge([]*Model{a, b}, nil); err == nil {
		t.Error("merged models of 3 and 4 features")
	}
	if _, err := Merge(nil, nil); err == nil {
		t.Error("merged no models")
	}
	if _, err := Merge([]*Model{a}, []float64{0}); err == nil {
		t.Error("merged a model that weighs nothing")
	}
}
