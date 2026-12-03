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

package llm

import (
	"context"
	"errors"
	"fmt"
	"strconv"

	"github.com/gsoultan/mimir/nn"
	"github.com/gsoultan/mimir/tensor"
)

// MergeLoRA folds the model's LoRA pairs into the weights they adapt,
// W + α/r·B·A, and takes the pairs away: the model then computes what it
// computed with them, without their extra products, and saves as a
// whole model (see Tensors). Each merged weight keeps its dtype: a
// quantized one is decoded, merged and quantized again in its own type,
// which costs it about one more rounding of its quantization.
func (m *Model) MergeLoRA(ctx context.Context) error {
	type merge struct {
		at *nn.Module
		l  *nn.LoRA
		w  *tensor.Tensor
	}
	var ms []merge
	for _, b := range m.Blocks {
		for _, at := range b.projections() {
			l, ok := (*at).(*nn.LoRA)
			if !ok {
				continue
			}
			w := l.Base.Weight.Value()
			d := l.B.Value().Detach().MatMul(l.A.Value().Detach())
			if l.Scale != 1 {
				d = d.Mul(tensor.Full(tensor.Float32, l.Scale).To(d.Device()))
			}
			ms = append(ms, merge{at: at, l: l, w: w.Cast(tensor.Float32).Add(d)})
		}
	}
	if len(ms) == 0 {
		return errors.New("llm: merge: the model has no LoRA pairs")
	}
	// Every weight is merged before the first is set, so a failure leaves
	// the model as it was.
	ws := make([]*tensor.Tensor, len(ms))
	for i, mg := range ms {
		ws[i] = mg.w
	}
	if err := tensor.Realize(ctx, ws...); err != nil {
		return fmt.Errorf("llm: merge: %w", err)
	}
	for i, mg := range ms {
		dt := mg.l.Base.Weight.Value().DType()
		var err error
		if dt.IsQuantized() {
			ws[i], err = nn.QuantizeWeight(ctx, ws[i], dt)
		} else if dt != tensor.Float32 {
			ws[i] = ws[i].Cast(dt)
			err = ws[i].Realize(ctx)
		}
		if err != nil {
			return fmt.Errorf("llm: merge: %w", err)
		}
	}
	for i, mg := range ms {
		*mg.at = &nn.Linear{Weight: tensor.NewBuffer(ws[i]), Bias: mg.l.Base.Bias}
	}
	m.alpha = 0
	return nil
}

// Quantize stores the model's float weights in fewer bits: those of the
// blocks' projections in dt, Q4_K, Q6_K or Q8_0, and the embeddings and
// output projection, which a few bits hurt more, in Q8_0, as llama.cpp's
// mixes keep them in more bits than the rest. A projection whose rows
// are not whole blocks of dt, as Q4_K's of 256, takes Q8_0 instead. The
// model must have no LoRA pairs: merge them first (see MergeLoRA).
// Quantized weights stay as they are. Q4_K takes about an eighth of
// float32's memory.
func (m *Model) Quantize(ctx context.Context, dt tensor.DType) error {
	if dt != tensor.Q4_K && dt != tensor.Q6_K && dt != tensor.Q8_0 {
		return fmt.Errorf("llm: quantize to %s, want q4_K, q6_K or q8_0: %w", dt, tensor.ErrDType)
	}
	if len(m.Adapters()) > 0 {
		return errors.New("llm: quantize: the model has LoRA pairs; merge them first")
	}
	type job struct {
		p  **tensor.Param
		dt tensor.DType
	}
	jobs := []job{{&m.Embed.Weight, tensor.Q8_0}}
	if m.Output.Weight != m.Embed.Weight {
		jobs = append(jobs, job{&m.Output.Weight, tensor.Q8_0})
	}
	for _, b := range m.Blocks {
		for _, at := range b.projections() {
			jobs = append(jobs, job{&linearOf(*at).Weight, dt})
		}
	}
	out := make([]*tensor.Param, len(jobs))
	for i, j := range jobs {
		v := (*j.p).Value()
		if !v.DType().IsFloat() {
			continue
		}
		to := j.dt
		if v.Shape()[1]%to.BlockSize() != 0 {
			to = tensor.Q8_0
		}
		q, err := nn.QuantizeWeight(ctx, v, to)
		if err != nil {
			return fmt.Errorf("llm: quantize: %w", err)
		}
		out[i] = tensor.NewBuffer(q)
	}
	tied := m.Output.Weight == m.Embed.Weight
	for i, j := range jobs {
		if out[i] != nil {
			*j.p = out[i]
		}
	}
	if tied {
		m.Output.Weight = m.Embed.Weight
	}
	m.half = false
	return nil
}

// Tensors returns the model's weights by the names of llama.cpp, which
// its file holds them by: with mim.Model.WriteWith, after MergeLoRA or
// Quantize, they write the model as a file that Load reads. It fails
// while the model has LoRA pairs, which the names of the file have no
// place for: merge them first, or save them alone with WriteAdapter.
func (m *Model) Tensors() (map[string]*tensor.Tensor, error) {
	if len(m.Adapters()) > 0 {
		return nil, errors.New("llm: tensors: the model has LoRA pairs; merge them first")
	}
	ts := map[string]*tensor.Tensor{
		"token_embd.weight":  m.Embed.Weight.Value(),
		"output_norm.weight": m.Norm.Weight.Value(),
	}
	if m.Output.Weight != m.Embed.Weight {
		ts["output.weight"] = m.Output.Weight.Value()
	}
	norms := []struct {
		name string
		n    func(*Block) *nn.RMSNorm
	}{
		{"attn_norm", func(b *Block) *nn.RMSNorm { return b.AttnNorm }},
		{"ffn_norm", func(b *Block) *nn.RMSNorm { return b.MLPNorm }},
		{"attn_q_norm", func(b *Block) *nn.RMSNorm { return b.QNorm }},
		{"attn_k_norm", func(b *Block) *nn.RMSNorm { return b.KNorm }},
		{"post_attention_norm", func(b *Block) *nn.RMSNorm { return b.PostAttnNorm }},
		{"post_ffw_norm", func(b *Block) *nn.RMSNorm { return b.PostMLPNorm }},
	}
	for i, b := range m.Blocks {
		p := "blk." + strconv.Itoa(i) + "."
		for _, n := range norms {
			if r := n.n(b); r != nil {
				ts[p+n.name+".weight"] = r.Weight.Value()
			}
		}
		for j, at := range b.projections() {
			l := linearOf(*at)
			ts[p+Projections[j]+".weight"] = l.Weight.Value()
			if l.Bias != nil {
				ts[p+Projections[j]+".bias"] = l.Bias.Value()
			}
		}
	}
	return ts, nil
}
