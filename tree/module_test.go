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
	"bytes"
	"context"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/gsoultan/mimir/io/mim"
	"github.com/gsoultan/mimir/tabular"
	"github.com/gsoultan/mimir/tensor"
)

// TestModuleAnswersAsPredict checks a Module's softmax, or its values,
// against Predict for every kind of model, missing values included, and
// after a save to a Mimir Model file and a load into NewModule.
func TestModuleAnswersAsPredict(t *testing.T) {
	ctx := context.Background()
	for _, tc := range []struct {
		name string
		task tabular.Task
		y    func([]float32) float32
	}{
		{"two classes", tabular.Classification, xor},
		{"three classes", tabular.Classification, quadrant},
		{"regression", tabular.Regression, wave},
	} {
		d := table(600, 3, 20, tc.y)
		for i := 0; i < len(d.X); i += 7 {
			d.X[i] = float32(math.NaN())
		}
		for name, fit := range fitters {
			m, err := fit(ctx, d, tc.task, Trees(15))
			if err != nil {
				t.Fatal(err)
			}
			want := m.Predict(d.X)
			var buf bytes.Buffer
			if err := mim.Save(ctx, &buf, m.Module(), nil); err != nil {
				t.Fatal(err)
			}
			f, err := mim.Parse(buf.Bytes())
			if err != nil {
				t.Fatal(err)
			}
			mod := NewModule(m.Shape())
			if err := f.Load(mod); err != nil {
				t.Fatal(err)
			}
			f.Close()
			back, err := mod.Model()
			if err != nil {
				t.Fatal(err)
			}
			if got := back.Predict(d.X); !slices.Equal(got, want) {
				t.Fatalf("%s, %s: the Model of a loaded Module answers differently", tc.name, name)
			}
			out := mod.Forward(tensor.FromSlice(d.X, d.Rows(), 3))
			if tc.task == tabular.Classification {
				out = out.Softmax(1)
			}
			got, err := out.Data[float32](ctx)
			if err != nil {
				t.Fatal(err)
			}
			if len(got) != len(want) {
				t.Fatalf("%s, %s: %d answers, want %d", tc.name, name, len(got), len(want))
			}
			for i := range want {
				if math.Abs(float64(got[i]-want[i])) > 1e-4*math.Max(1, math.Abs(float64(want[i]))) {
					t.Fatalf("%s, %s: answer %d is %v, want %v", tc.name, name, i, got[i], want[i])
				}
			}
		}
	}
}

// TestWalker checks that a Walker answers as its Model's Module does,
// for every link.
func TestWalker(t *testing.T) {
	ctx := context.Background()
	r := rand.New(rand.NewPCG(5, 6))
	n, f := 600, 4
	reg := tabular.Data{X: make([]float32, n*f), Y: make([]float32, n), Features: f}
	two := tabular.Data{X: reg.X, Y: make([]float32, n), Features: f}
	three := tabular.Data{X: reg.X, Y: make([]float32, n), Features: f}
	for i := range n {
		for j := range f {
			reg.X[i*f+j] = float32(r.NormFloat64())
		}
		if i%17 == 0 {
			reg.X[i*f+2] = float32(math.NaN())
		}
		s := reg.X[i*f] + reg.X[i*f+1]
		reg.Y[i] = float32(math.Abs(float64(s)) * 3)
		two.Y[i] = float32(b2f(s > 0))
		three.Y[i] = float32(i % 3)
	}
	var models []*Model
	add := func(m *Model, err error) {
		if err != nil {
			t.Fatal(err)
		}
		models = append(models, m)
	}
	add(RandomForest(ctx, reg, tabular.Regression, Trees(5)))
	add(RandomForest(ctx, three, tabular.Classification, Trees(5)))
	add(GradientBoosting(ctx, reg, tabular.Regression, Trees(5)))
	add(GradientBoosting(ctx, reg, tabular.Regression, Trees(5), Loss(Poisson())))
	add(GradientBoosting(ctx, two, tabular.Classification, Trees(5)))
	add(GradientBoosting(ctx, three, tabular.Classification, Trees(5)))
	add(IsolationForest(ctx, reg.X, f, Trees(5)))
	x := tensor.FromSlice(reg.X, n, f)
	for i, m := range models {
		want, err := m.Module().Forward(x).Data[float32](ctx)
		if err != nil {
			t.Fatal(err)
		}
		got, err := m.Walker().Forward(x).Data[float32](ctx)
		if err != nil {
			t.Fatal(err)
		}
		if len(got) != len(want) {
			t.Fatalf("model %d (%s): %d answers, want %d", i, m.Link, len(got), len(want))
		}
		for j := range got {
			if d := math.Abs(float64(got[j] - want[j])); d > 1e-4*math.Max(1, math.Abs(float64(want[j]))) {
				t.Fatalf("model %d (%s): answer %d is %v, want %v", i, m.Link, j, got[j], want[j])
			}
		}
	}
}

func b2f(b bool) float64 {
	if b {
		return 1
	}
	return 0
}
