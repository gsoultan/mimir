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


package quantize_test

import (
	"bytes"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/gsoultan/mimir/backend"
	"github.com/gsoultan/mimir/internal/quantize"
	"github.com/gsoultan/mimir/internal/quanttest"
)

// TestEncode decodes each type's blocks with the reference dequantizer
// of ggml's layouts and checks how near they come to what was encoded,
// and that Q8_0 is ggml's quantize_row_q8_0_ref to the byte.
func TestEncode(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	x := make([]float32, 256*64)
	for i := range x {
		x[i] = float32(rng.NormFloat64())
		if i%97 == 0 {
			x[i] *= 8 // a few outliers, as weights have
		}
	}
	for _, c := range []struct {
		dt   backend.DType
		most float64
	}{{backend.Q8_0, 0.01}, {backend.Q6_K, 0.03}, {backend.Q4_K, 0.1}} {
		b, err := quantize.Encode(c.dt, x)
		if err != nil {
			t.Fatal(err)
		}
		y := quanttest.Dequantize(c.dt, b)
		var d, s float64
		for i := range x {
			d += float64(y[i]-x[i]) * float64(y[i]-x[i])
			s += float64(x[i]) * float64(x[i])
		}
		e := math.Sqrt(d / s)
		t.Logf("%s: relative error %.4f", c.dt, e)
		if e > c.most {
			t.Errorf("%s: relative error %.4f, want under %v", c.dt, e, c.most)
		}
		if c.dt == backend.Q8_0 && !bytes.Equal(b, quanttest.QuantizeQ8_0(x)) {
			t.Error("Q8_0 differs from ggml's reference")
		}
	}
	zeros, err := quantize.Encode(backend.Q4_K, make([]float32, 256))
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range quanttest.Dequantize(backend.Q4_K, zeros) {
		if v != 0 {
			t.Fatalf("zeros decode to %v", v)
		}
	}
	if _, err := quantize.Encode(backend.Q4_K, x[:100]); err == nil {
		t.Error("encoded 100 values in blocks of 256")
	}
	if _, err := quantize.Encode(backend.Float32, x); err == nil {
		t.Error("encoded float32")
	}
}
