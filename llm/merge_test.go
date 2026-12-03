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

package llm_test

import (
	"bytes"
	"fmt"
	"testing"

	"github.com/gsoultan/mimir/io/mim"
	"github.com/gsoultan/mimir/llm"
	"github.com/gsoultan/mimir/tensor"
)

// write saves m as a whole model over the file f it came from and opens
// the result.
func write(t *testing.T, f *mim.Model, m *llm.Model) (*mim.Model, int) {
	t.Helper()
	ts, err := m.Tensors()
	if err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	if err := f.WriteWith(t.Context(), &buf, ts); err != nil {
		t.Fatal(err)
	}
	g, err := mim.Parse(buf.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { g.Close() })
	return g, buf.Len()
}

// TestMergeLoRA merges a fine-tune's pairs into each model's quantized
// weights: the model answers as it did with the pairs, and saves as a
// whole file whose graph, the weights keeping their types, answers the
// same.
func TestMergeLoRA(t *testing.T) {
	seq := []int32{1, 50, 60, 70, 80, 90, 100, 110}
	for _, tc := range models {
		for _, deq := range []bool{true, false} {
			t.Run(fmt.Sprintf("%s/deq=%v", tc.name, deq), func(t *testing.T) {
				f := open(t, tc.path)
				m := load(t, f, deq)
				if _, err := m.Tensors(); err != nil {
					t.Fatal(err)
				}
				if err := m.MergeLoRA(t.Context()); err == nil {
					t.Error("merged a model without pairs")
				}
				before := map[string]tensor.DType{}
				ts, _ := m.Tensors()
				for name, v := range ts {
					before[name] = v.DType()
				}
				if err := m.AddLoRA(llm.LoRAConfig{Rank: 4, Targets: llm.Projections}); err != nil {
					t.Fatal(err)
				}
				train(t, m, seq, 20)
				want := forward(t, m, prompt)
				if _, err := m.Tensors(); err == nil {
					t.Error("tensors of a model with pairs")
				}
				if err := m.MergeLoRA(t.Context()); err != nil {
					t.Fatal(err)
				}
				if n := len(m.Adapters()); n != 0 {
					t.Errorf("%d pair parameters after merging", n)
				}
				// Quantized weights are quantized again once merged, which on
				// models this small moves the logits by up to a fifth.
				tol := 1e-5
				if !deq {
					tol = 0.25
				}
				near(t, "merged", forward(t, m, prompt), want, tol)
				if deq {
					return
				}

				g, _ := write(t, f, m)
				ts, err := m.Tensors()
				if err != nil {
					t.Fatal(err)
				}
				for name, v := range ts {
					if v.DType() != before[name] {
						t.Errorf("%s in %s, was %s", name, v.DType(), before[name])
					}
				}
				back := load(t, g, false)
				near(t, "read back", forward(t, back, prompt), forward(t, m, prompt), 1e-6)
				// The graph decodes the weights to float32, as the model
				// does with them decoded.
				near(t, "graph", graphLogits(t, g, prompt), forward(t, load(t, g, true), prompt), 2e-5)
			})
		}
	}
}

// TestQuantizeModel stores a float32 model in 4 bits: it answers near
// what it did, takes a fraction of the file, and reads back.
func TestQuantizeModel(t *testing.T) {
	for _, tc := range models {
		t.Run(tc.name, func(t *testing.T) {
			f := open(t, tc.path)
			m := load(t, f, true)
			want := forward(t, m, prompt)
			_, size := write(t, f, m)
			if err := m.Quantize(t.Context(), tensor.BFloat16); err == nil {
				t.Error("quantized to bfloat16")
			}
			if err := m.Quantize(t.Context(), tensor.Q4_K); err != nil {
				t.Fatal(err)
			}
			got := forward(t, m, prompt)
			near(t, "4 bits", got, want, 0.15)
			g, small := write(t, f, m)
			t.Logf("file of %d bytes in float32, %d in 4 bits", size, small)
			if small > size/4 {
				t.Errorf("file of %d bytes in 4 bits, %d in float32", small, size)
			}
			near(t, "read back", forward(t, load(t, g, false), prompt), got, 1e-6)
		})
	}
}
