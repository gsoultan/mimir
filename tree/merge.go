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
	"errors"
	"fmt"
	"slices"
)

// Merge returns one model that answers with the weighted mean of what
// ms answer, before their link: their trees side by side, each one's
// leaves scaled by its model's weight and Scale, and Base the weighted
// mean of theirs. It is how models fit on separate shares of the rows,
// as several machines fit them, become one: a forest grown in parts is
// the forest of all their trees, and boosted ensembles answer with their
// mean. weights, one a model, need not sum to 1; nil weighs them alike.
// The models must have the same features, outputs, link and categories.
func Merge(ms []*Model, weights []float64) (*Model, error) {
	if len(ms) == 0 {
		return nil, errors.New("tree: no models to merge")
	}
	if weights == nil {
		weights = make([]float64, len(ms))
		for i := range weights {
			weights[i] = 1
		}
	}
	if len(weights) != len(ms) {
		return nil, fmt.Errorf("tree: %d weights for %d models", len(weights), len(ms))
	}
	total := 0.0
	for _, w := range weights {
		if !(w >= 0) {
			return nil, fmt.Errorf("tree: a model weighs %v", w)
		}
		total += w
	}
	if total <= 0 {
		return nil, errors.New("tree: the models weigh nothing")
	}
	first := ms[0]
	for i, m := range ms[1:] {
		switch {
		case m.Features != first.Features, m.Outputs != first.Outputs, m.Classes != first.Classes:
			return nil, fmt.Errorf("tree: model %d answers %d outputs from %d features, model 0 %d from %d", i+1, m.Outputs, m.Features, first.Outputs, first.Features)
		case m.Link != first.Link, m.Task != first.Task, m.Loss != first.Loss:
			return nil, fmt.Errorf("tree: model %d is a %s %s model, model 0 a %s %s one", i+1, m.Link, m.Loss, first.Link, first.Loss)
		case !slices.Equal(m.Categories, first.Categories):
			return nil, fmt.Errorf("tree: model %d reads other columns as categories than model 0", i+1)
		}
	}
	k := max(first.Outputs, 1)
	out := &Model{Task: first.Task, Features: first.Features, Classes: first.Classes, Outputs: first.Outputs,
		Link: first.Link, Base: make([]float32, k), Scale: 1, Categories: slices.Clone(first.Categories), Loss: first.Loss}
	base := make([]float64, k)
	var importance []float64
	if len(first.Importance) == first.Features {
		importance = make([]float64, first.Features)
	}
	trees := 0
	for _, m := range ms {
		trees += len(m.Trees)
	}
	out.Trees = make([]Tree, 0, trees)
	for i, m := range ms {
		w := weights[i] / total
		for j := range k {
			if j < len(m.Base) {
				base[j] += w * float64(m.Base[j])
			}
		}
		if importance != nil {
			if len(m.Importance) != len(importance) {
				importance = nil
			} else {
				for j, v := range m.Importance {
					importance[j] += w * v
				}
			}
		}
		scale := w * float64(m.Scale)
		for _, t := range m.Trees {
			v := make([]float32, len(t.Value))
			for j, x := range t.Value {
				v[j] = float32(scale * float64(x))
			}
			t.Value = v
			out.Trees = append(out.Trees, t)
		}
	}
	for j, v := range base {
		out.Base[j] = float32(v)
	}
	out.Importance = importance
	return out, nil
}
