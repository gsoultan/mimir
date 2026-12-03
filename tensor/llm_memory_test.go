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

package tensor_test

import (
	"math"
	"testing"

	"github.com/gsoultan/mimir/backend/cpu"
	"github.com/gsoultan/mimir/llm"
	"github.com/gsoultan/mimir/nn"
	"github.com/gsoultan/mimir/tensor"
)

// randomLlama returns a Llama-shaped language model of random float32
// weights: blocks of width 256 and an MLP of 1024, enough of them that
// the activations of a fine-tune's step weigh as much as the weights.
func randomLlama(t *testing.T, blocks int) *llm.Model {
	t.Helper()
	const embed, hidden, heads, dim, vocab = 256, 1024, 4, 64, 512
	seed := uint64(1)
	weight := func(shape ...int) *tensor.Param {
		seed++
		return tensor.NewBuffer(tensor.Randn(seed, shape...).Mul(tensor.Scalar[float32](0.05)))
	}
	ones := func(n int) *tensor.Param { return tensor.NewBuffer(tensor.Full(tensor.Float32, 1, n)) }
	linear := func(out, in int) nn.Module { return &nn.Linear{Weight: weight(out, in)} }
	c := llm.Config{Arch: "llama", Vocab: vocab, Context: 4096, Embed: embed, Hidden: hidden, Layers: blocks,
		Heads: heads, KVHeads: heads, HeadDim: dim, RopeDim: dim, RopeBase: 10000, RopeScale: 1, Eps: 1e-5}
	m := &llm.Model{Config: c, Embed: &nn.Embedding{Weight: weight(vocab, embed)}, Norm: &nn.RMSNorm{Weight: ones(embed), Eps: c.Eps},
		Rope: &nn.RotaryEmbedding{Dim: dim, Base: c.RopeBase, Interleaved: true}}
	m.Output = &nn.Linear{Weight: weight(vocab, embed)}
	for range blocks {
		m.Blocks = append(m.Blocks, &llm.Block{
			AttnNorm: &nn.RMSNorm{Weight: ones(embed), Eps: c.Eps}, MLPNorm: &nn.RMSNorm{Weight: ones(embed), Eps: c.Eps},
			Q: linear(embed, embed), K: linear(embed, embed), V: linear(embed, embed), O: linear(embed, embed),
			Gate: linear(hidden, embed), Up: linear(hidden, embed), Down: linear(embed, hidden),
		})
	}
	vs := make([]*tensor.Tensor, 0)
	for _, p := range m.Params() {
		vs = append(vs, p.Value())
	}
	if err := tensor.Realize(t.Context(), vs...); err != nil {
		t.Fatal(err)
	}
	return m
}

// TestRecomputeAndHalfLowerPeakMemory measures the memory a fine-tune's
// step takes: the weights the model holds and the most the step's
// buffers hold at once, keeping every block's activations, recomputing
// them, and recomputing them with the weights and the blocks' inputs in
// bfloat16.
func TestRecomputeAndHalfLowerPeakMemory(t *testing.T) {
	if tensor.Eager() {
		t.Skip("eager mode computes every operation into memory of its own")
	}
	seq := make([]int32, 257)
	for i := range seq {
		seq[i] = int32(1 + i*13%500)
	}
	seqs := [][]int32{seq, seq}
	learn := make([][]bool, len(seqs))
	for i := range learn {
		learn[i] = make([]bool, len(seq))
		for j := range learn[i] {
			learn[i][j] = true
		}
	}
	run := func(recompute bool, dt tensor.DType) (int, float32) {
		be := &peakMeter{Backend: cpu.New()}
		defer tensor.SetDevice(be)()
		m := randomLlama(t, 12)
		if err := m.SetPrecision(t.Context(), dt); err != nil {
			t.Fatal(err)
		}
		if err := m.AddLoRA(llm.LoRAConfig{Rank: 8, Targets: llm.Projections}); err != nil {
			t.Fatal(err)
		}
		m.Recompute = recompute
		weights := 0
		for _, p := range append(m.Params(), m.Adapters()...) {
			v := p.Value()
			b, _ := v.DType().Bytes(v.Size())
			weights += b
		}
		be.mu.Lock()
		be.inUse, be.peak = 0, 0
		be.mu.Unlock()
		l := m.Loss(seqs, learn)
		if err := l.Backward(t.Context()); err != nil {
			t.Fatal(err)
		}
		loss, err := l.Item[float32](t.Context())
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("recompute=%v, %s: weights %d MiB, step %d MiB, loss %.4f", recompute, dt, weights>>20, be.peak>>20, loss)
		return weights + be.peak, loss
	}
	kept, l0 := run(false, tensor.Float32)
	recomputed, l1 := run(true, tensor.Float32)
	half, l2 := run(true, tensor.BFloat16)
	t.Logf("%d MiB keeping the activations, %d MiB recomputing them, %d MiB in bfloat16 as well", kept>>20, recomputed>>20, half>>20)
	if recomputed > kept*7/10 {
		t.Errorf("recomputing takes %d bytes, keeping %d: want under 0.7", recomputed, kept)
	}
	if half > recomputed*7/10 {
		t.Errorf("bfloat16 takes %d bytes, float32 %d: want under 0.7", half, recomputed)
	}
	if d := l1 - l0; d > 1e-4 || d < -1e-4 {
		t.Errorf("loss %v recomputed, %v kept", l1, l0)
	}
	if d := l2 - l0; d > 0.05 || d < -0.05 {
		t.Errorf("loss %v in bfloat16, %v in float32", l2, l0)
	}
}

// TestMatMulTHalfWeight checks the product with a bfloat16 weight and
// its gradients against the product with the weight cast to float32.
func TestMatMulTHalfWeight(t *testing.T) {
	w16 := tensor.Randn(5, 4, 8).Cast(tensor.BFloat16)
	if err := w16.Realize(t.Context()); err != nil {
		t.Fatal(err)
	}
	run := func(half bool) (y, gx, gw []float32) {
		x := tensor.Randn(6, 3, 5, 8).RequiresGrad()
		w := tensor.NewParam(w16)
		var out *tensor.Tensor
		if half {
			out = x.MatMulT(w.Value())
		} else {
			out = x.MatMul(w.Value().Cast(tensor.Float32).Transpose(0, 1))
		}
		if err := out.Sin().Sum().Backward(t.Context()); err != nil {
			t.Fatal(err)
		}
		if dt := w.Grad().DType(); dt != tensor.BFloat16 {
			t.Fatalf("weight gradient in %s", dt)
		}
		return data[float32](t, out), data[float32](t, x.Grad()), data[float32](t, w.Grad().Cast(tensor.Float32))
	}
	y0, gx0, gw0 := run(false)
	y1, gx1, gw1 := run(true)
	for _, c := range []struct {
		what      string
		got, want []float32
	}{{"product", y1, y0}, {"input gradient", gx1, gx0}, {"weight gradient", gw1, gw0}} {
		for i := range c.want {
			if d := math.Abs(float64(c.got[i] - c.want[i])); d > 1e-5+1e-5*math.Abs(float64(c.want[i])) {
				t.Fatalf("%s %d: %v, want %v", c.what, i, c.got[i], c.want[i])
			}
		}
	}
}
