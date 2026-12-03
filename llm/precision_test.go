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
	"errors"
	"testing"

	"github.com/gsoultan/mimir/llm"
	"github.com/gsoultan/mimir/tensor"
)

// lossGrads returns the loss of m on seqs, learning every token, and the
// gradients of its pairs after Backward.
func lossGrads(t *testing.T, m *llm.Model, seqs [][]int32) (float32, [][]float32) {
	t.Helper()
	learn := make([][]bool, len(seqs))
	for i, s := range seqs {
		learn[i] = make([]bool, len(s))
		for j := range s {
			learn[i][j] = true
		}
	}
	loss := m.Loss(seqs, learn)
	if err := loss.Backward(t.Context()); err != nil {
		t.Fatal(err)
	}
	l, err := loss.Item[float32](t.Context())
	if err != nil {
		t.Fatal(err)
	}
	var gs [][]float32
	for _, p := range m.Adapters() {
		gs = append(gs, data(t, p.Grad()))
	}
	return l, gs
}

// TestRecomputeKeepsGradients checks that recomputing the blocks'
// activations in Backward gives the loss and gradients of keeping them.
func TestRecomputeKeepsGradients(t *testing.T) {
	seqs := [][]int32{{1, 50, 60, 70, 80, 90, 100, 110, 120}, {1, 7, 9, 11}}
	for _, tc := range models {
		t.Run(tc.name, func(t *testing.T) {
			run := func(recompute bool) (float32, [][]float32) {
				m := load(t, open(t, tc.path), true)
				if err := m.AddLoRA(llm.LoRAConfig{Rank: 2, Targets: llm.Projections, Seed: 3}); err != nil {
					t.Fatal(err)
				}
				// Fresh pairs have B at zero, which makes the gradients of A
				// zero too; a step first gives both something to carry.
				train(t, m, seqs[0], 1)
				for _, p := range m.Adapters() {
					p.ZeroGrad()
				}
				m.Recompute = recompute
				return lossGrads(t, m, seqs)
			}
			wantLoss, want := run(false)
			gotLoss, got := run(true)
			if d := gotLoss - wantLoss; d > 1e-5 || d < -1e-5 {
				t.Errorf("loss %v recomputed, %v kept", gotLoss, wantLoss)
			}
			for i := range want {
				near(t, "gradient", got[i], want[i], 1e-5)
			}
		})
	}
}

// TestBFloat16 keeps each model's weights in bfloat16: its logits stay
// near those in float32, one token at a time too, and its pairs learn,
// with the activations recomputed.
func TestBFloat16(t *testing.T) {
	seq := []int32{1, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150}
	for _, tc := range models {
		t.Run(tc.name, func(t *testing.T) {
			m := load(t, open(t, tc.path), true)
			want := forward(t, m, prompt)
			if err := m.SetPrecision(t.Context(), tensor.BFloat16); err != nil {
				t.Fatal(err)
			}
			if dt := m.Embed.Weight.Value().DType(); dt != tensor.BFloat16 {
				t.Errorf("embeddings in %s", dt)
			}
			got := forward(t, m, prompt)
			near(t, "bfloat16 logits", got, want, 5e-2)
			caches := m.NewCaches(len(prompt))
			vocab := m.Config.Vocab
			for i, id := range prompt {
				l, err := m.Logits(t.Context(), []int32{id}, caches, false)
				if err != nil {
					t.Fatal(err)
				}
				near(t, "bfloat16 step", data(t, l), got[i*vocab:(i+1)*vocab], 5e-2)
			}

			// Training is slow under the race detector; one model shows
			// that pairs learn over weights in bfloat16.
			if tc.name == "llama" {
				if err := m.AddLoRA(llm.LoRAConfig{Rank: 4, Targets: llm.Projections}); err != nil {
					t.Fatal(err)
				}
				m.Recompute = true
				before, after := train(t, m, seq, 30)
				t.Logf("loss %.3f -> %.3f", before, after)
				if !(after < before/2) {
					t.Errorf("loss %.3f -> %.3f, want it to fall to a half", before, after)
				}
				for _, p := range m.Adapters() {
					if dt := p.Value().DType(); dt != tensor.Float32 {
						t.Fatalf("pair in %s, want float32", dt)
					}
				}
			}

			if err := m.SetPrecision(t.Context(), tensor.Float16); !errors.Is(err, tensor.ErrDType) {
				t.Errorf("SetPrecision(Float16): %v, want ErrDType", err)
			}
			if err := m.SetPrecision(t.Context(), tensor.Float32); err != nil {
				t.Fatal(err)
			}
			if dt := m.Embed.Weight.Value().DType(); dt != tensor.Float32 {
				t.Errorf("embeddings in %s after going back to float32", dt)
			}
		})
	}
}
