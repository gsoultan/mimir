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

package tensor

import (
	"fmt"

	"github.com/gsoultan/mimir/internal/graph"
)

// MatMulT returns t·wᵀ, the product with the transpose of the matrix w,
// [N, K], like torch.nn.functional.linear without a bias: t is [..., K]
// and the result [..., N]. A float w gives t.MatMul(w.Transpose(-2, -1)).
//
// A block-quantized w is multiplied without dequantizing it, as
// llama.cpp does: on the CPU each block of a row of t is rounded to int8
// with a float32 scale, and the product of the quants is summed in
// integers, so the result differs from the product with the dequantized
// weights by about the weights' own quantization error. A half t is
// multiplied in Float32 and the product returned in its dtype. The
// gradient with respect to t is that of the product with the dequantized
// weights; w has none.
//
// A half w with a Float32 t, a weight kept in half precision to take
// half the memory, is cast to Float32 for the product. Its gradient rule
// keeps w, not the cast, and casts it again in the backward pass, so
// that the float32 copy lives only while a product reads it.
func (t *Tensor) MatMulT(w *Tensor) *Tensor {
	if err := firstErr(t, w); err != nil {
		return fail(err)
	}
	if !w.node.DType.IsQuantized() {
		if len(w.node.Shape) < 2 {
			return fail(fmt.Errorf("tensor: product with the transpose of %v: %w", w.node.Shape, ErrShape))
		}
		if t.node.DType == Float32 && w.node.DType.Size() == 2 && w.node.DType.IsFloat() {
			if len(w.node.Shape) != 2 {
				return t.MatMul(w.Cast(Float32).Transpose(-2, -1))
			}
			out := t.detached().MatMul(w.detached().Cast(Float32).Transpose(-2, -1))
			return record(out, halfWeightRule(), t, w)
		}
		return t.MatMul(w.Transpose(-2, -1))
	}
	dt := t.node.DType
	if dt.Size() == 2 {
		return t.Cast(Float32).MatMulT(w).Cast(dt)
	}
	var out *Tensor
	if l := batchLevel(t, w); l != 0 {
		out = batchQMatMul(l, t, w)
	} else {
		out = wrap(graph.QMatMul(t.node, w.node))
	}
	return record(out, qmatmulRule(), t, w)
}

// halfWeightRule differentiates t·wᵀ for a Float32 t, [..., K], and a
// half w, [N, K], casting w to Float32 where it is read.
func halfWeightRule() rule {
	return rule{
		vjp: func(g *Tensor, in []*Tensor, _ *Tensor) []*Tensor {
			x, w := in[0], in[1]
			n, k := w.node.Shape[0], w.node.Shape[1]
			gw := g.Reshape(-1, n).Transpose(0, 1).MatMul(x.Reshape(-1, k)).Cast(w.node.DType)
			return grads(g.MatMul(w.Cast(Float32)), gw)
		},
		jvp: func(t, in []*Tensor, _ *Tensor) *Tensor {
			var a, b *Tensor
			if t[0] != nil {
				a = t[0].MatMul(in[1].Cast(Float32).Transpose(0, 1))
			}
			if t[1] != nil {
				b = in[0].MatMul(t[1].Cast(Float32).Transpose(0, 1))
			}
			return addGrad(a, b)
		},
	}
}

// qmatmulRule differentiates the product as if by the dequantized weights.
func qmatmulRule() rule {
	return rule{
		vjp: func(g *Tensor, in []*Tensor, _ *Tensor) []*Tensor { return grads(g.MatMul(in[1].Cast(Float32)), nil) },
		jvp: func(t, in []*Tensor, _ *Tensor) *Tensor { return t[0].MatMul(in[1].Cast(Float32).Transpose(-2, -1)) },
	}
}
