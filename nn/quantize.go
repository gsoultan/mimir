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


package nn

import (
	"context"
	"fmt"
	"reflect"
	"slices"
	"unsafe"

	"github.com/gsoultan/mimir/internal/quantize"
	"github.com/gsoultan/mimir/tensor"
)

// QuantizeWeight returns w, a float matrix [rows, cols] whose cols is a
// whole number of dt's blocks, quantized to dt, Q8_0, Q6_K or Q4_K, on
// w's device, as llama.cpp quantizes weights: Q8_0 keeps 8 bits a value
// and a scale for every 32, 8.5 bits in all, Q6_K 6.56 bits and Q4_K 4
// bits and a scale and minimum for every 32, 4.5 bits in all. Products with the result
// (Tensor.MatMulT) multiply the quants without decoding them.
func QuantizeWeight(ctx context.Context, w *tensor.Tensor, dt tensor.DType) (*tensor.Tensor, error) {
	if err := w.Err(); err != nil {
		return nil, err
	}
	if !dt.IsQuantized() {
		return nil, fmt.Errorf("nn: quantize to %s: %w", dt, tensor.ErrDType)
	}
	if !w.DType().IsFloat() || w.Rank() != 2 || w.Shape()[1]%dt.BlockSize() != 0 {
		return nil, fmt.Errorf("nn: quantize %s %v to %s, whose blocks are %d values along the rows: %w", w.DType(), w.Shape(), dt, dt.BlockSize(), tensor.ErrShape)
	}
	x, err := w.Cast(tensor.Float32).Data[float32](ctx)
	if err != nil {
		return nil, err
	}
	b, err := quantize.Encode(dt, x)
	if err != nil {
		return nil, err
	}
	q := tensor.FromBytes(dt, b, w.Shape()...).To(w.Device())
	return q, q.Realize(ctx)
}

// Quantize stores the weights of m's Linear, Embedding, Conv1d, Conv2d
// and Conv3d layers in dt, Q8_0, Q6_K or Q4_K (see QuantizeWeight), for about a
// quarter or an eighth of their float32 memory and of the size of a file
// Save writes, and returns how many it quantized. A model quantized to
// Q8_0 answers within a few thousandths of its float32 answers; Q4_K is
// coarser. Linear layers then multiply the quants directly, which is
// faster on the CPU; the other layers decode their weights to float32 as
// they read them.
//
// A quantized weight is a buffer: it trains no more. Weights of other
// dtypes, or whose rows are not whole blocks, as a convolution's of 3
// input channels are, stay as they are. To read a quantized model back,
// build it, quantize it the same way and Load it: the shapes and dtypes
// then match the file's.
func Quantize(ctx context.Context, m Module, dt tensor.DType) (int, error) {
	if !dt.IsQuantized() {
		return 0, fmt.Errorf("nn: quantize to %s: %w", dt, tensor.ErrDType)
	}
	type job struct {
		w      **tensor.Param
		rows   int
		kernel *[]int
	}
	var jobs []job
	fits := func(p *tensor.Param, rows int) bool {
		if p == nil {
			return false
		}
		v := p.Value()
		return v.Err() == nil && v.DType().IsFloat() && v.Rank() >= 2 && rows > 0 && (v.Size()/rows)%dt.BlockSize() == 0
	}
	w := walker{seen: map[unsafe.Pointer]bool{}, all: true}
	w.visit(reflect.ValueOf(m), "", func(_ string, v reflect.Value) bool {
		switch l := v.Interface().(type) {
		case *Linear:
			if fits(l.Weight, firstDim(l.Weight)) {
				jobs = append(jobs, job{w: &l.Weight, rows: firstDim(l.Weight)})
			}
		case *Embedding:
			if fits(l.Weight, firstDim(l.Weight)) {
				jobs = append(jobs, job{w: &l.Weight, rows: firstDim(l.Weight)})
			}
		case *Conv1d:
			if fits(l.Weight, firstDim(l.Weight)) {
				jobs = append(jobs, job{w: &l.Weight, rows: firstDim(l.Weight), kernel: &l.kernel})
			}
		case *Conv2d:
			if fits(l.Weight, firstDim(l.Weight)) {
				jobs = append(jobs, job{w: &l.Weight, rows: firstDim(l.Weight), kernel: &l.kernel})
			}
		case *Conv3d:
			if fits(l.Weight, firstDim(l.Weight)) {
				jobs = append(jobs, job{w: &l.Weight, rows: firstDim(l.Weight), kernel: &l.kernel})
			}
		}
		return true
	})
	// Every weight is quantized before the first is set, so a failure
	// leaves m as it was. A weight two layers share is quantized once.
	done := map[*tensor.Param]*tensor.Param{}
	for _, j := range jobs {
		p := *j.w
		if _, ok := done[p]; ok {
			continue
		}
		v := p.Value()
		q, err := QuantizeWeight(ctx, v.Reshape(j.rows, -1), dt)
		if err != nil {
			return 0, err
		}
		done[p] = tensor.NewBuffer(q)
	}
	for _, j := range jobs {
		if j.kernel != nil && *j.kernel == nil {
			*j.kernel = slices.Clone((*j.w).Value().Shape())
		}
		*j.w = done[*j.w]
	}
	return len(done), nil
}

func firstDim(p *tensor.Param) int {
	if p == nil || p.Value().Rank() == 0 {
		return 0
	}
	return p.Value().Shape()[0]
}

// convWeight returns the value of a convolution's weight p, decoded to
// float32 in the kernel's shape if Quantize stored it as quantized rows.
func convWeight(p *tensor.Param, kernel []int) *tensor.Tensor {
	w := p.Value()
	if !w.DType().IsQuantized() {
		return w
	}
	return w.Cast(tensor.Float32).Reshape(kernel...)
}
