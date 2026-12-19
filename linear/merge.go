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
	"errors"
	"fmt"

	"github.com/gsoultan/mimir/tabular"
	"github.com/gsoultan/mimir/tensor"
)

// Merge returns the model whose weights, biases and fills are the
// weighted means of ms's: how models fit on separate shares of the rows,
// as several machines fit them, become one. With many rows in each
// share they are close to the model fit on all of them. weights, one a
// model, need not sum to 1; nil weighs them alike. The models must have
// the same features, outputs and link.
func Merge(ms []*Model, weights []float64) (*Model, error) {
	if len(ms) == 0 {
		return nil, errors.New("linear: no models to merge")
	}
	if weights == nil {
		weights = make([]float64, len(ms))
		for i := range weights {
			weights[i] = 1
		}
	}
	if len(weights) != len(ms) {
		return nil, fmt.Errorf("linear: %d weights for %d models", len(weights), len(ms))
	}
	total := 0.0
	for _, w := range weights {
		if !(w >= 0) {
			return nil, fmt.Errorf("linear: a model weighs %v", w)
		}
		total += w
	}
	if total <= 0 {
		return nil, errors.New("linear: the models weigh nothing")
	}
	first := ms[0]
	for i, m := range ms {
		if m.Features != first.Features || m.Outputs != first.Outputs || m.Classes != first.Classes || m.Link != first.Link || m.Task != first.Task {
			return nil, fmt.Errorf("linear: model %d answers %d outputs from %d features, model 0 %d from %d", i, m.Outputs, m.Features, first.Outputs, first.Features)
		}
		if len(m.Weights) != m.Outputs*m.Features || len(m.Bias) != m.Outputs || len(m.Fill) != m.Features {
			return nil, fmt.Errorf("linear: model %d has %d weights, %d biases and %d fills for %d outputs of %d features", i, len(m.Weights), len(m.Bias), len(m.Fill), m.Outputs, m.Features)
		}
	}
	w := make([]float64, len(first.Weights))
	b := make([]float64, len(first.Bias))
	f := make([]float64, len(first.Fill))
	out := &Model{Task: first.Task, Features: first.Features, Classes: first.Classes, Outputs: first.Outputs, Link: first.Link}
	for i, m := range ms {
		share := weights[i] / total
		for j, v := range m.Weights {
			w[j] += share * float64(v)
		}
		for j, v := range m.Bias {
			b[j] += share * float64(v)
		}
		for j, v := range m.Fill {
			f[j] += share * float64(v)
		}
		out.Iterations = max(out.Iterations, m.Iterations)
	}
	out.Weights, out.Bias, out.Fill = f32(w), f32(b), f32(f)
	return out, nil
}

func f32(v []float64) []float32 {
	out := make([]float32, len(v))
	for i, x := range v {
		out[i] = float32(x)
	}
	return out
}

// Model returns the Model mod holds, as Model.Module made it or saved
// weights loaded into it.
func (mod *Module) Model() (*Model, error) {
	ctx := context.Background()
	s := mod.shape
	read := func(p *tensor.Param) ([]float32, error) { return p.Value().Cast(tensor.Float32).Data[float32](ctx) }
	w, e1 := read(mod.Weight)
	b, e2 := read(mod.Bias)
	f, e3 := read(mod.Fill)
	if err := errors.Join(e1, e2, e3); err != nil {
		return nil, err
	}
	k, n := max(s.Outputs, 1), max(s.Features, 1)
	if len(w) != k*n || len(b) != k || len(f) != n {
		return nil, fmt.Errorf("linear: module of %d outputs and %d features holds %d weights: %w", k, n, len(w), tensor.ErrShape)
	}
	m := &Model{Task: tabular.Regression, Features: n, Classes: s.Classes, Outputs: k, Link: s.Link,
		Weights: append([]float32(nil), w...), Bias: append([]float32(nil), b...), Fill: append([]float32(nil), f...)}
	if s.Classes > 0 {
		m.Task = tabular.Classification
	}
	return m, nil
}
