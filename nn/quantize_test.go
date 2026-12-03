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


package nn_test

import (
	"bytes"
	"errors"
	"math"
	"testing"

	"github.com/gsoultan/mimir/io/mim"
	"github.com/gsoultan/mimir/nn"
	"github.com/gsoultan/mimir/tensor"
)

// relErr returns the root of the mean squared difference of got and
// want over the root of want's mean square.
func relErr(got, want []float32) float64 {
	var d, s float64
	for i := range want {
		e := float64(got[i] - want[i])
		d += e * e
		s += float64(want[i]) * float64(want[i])
	}
	return math.Sqrt(d / s)
}

func f32s(t *testing.T, x *tensor.Tensor) []float32 {
	t.Helper()
	v, err := x.Cast(tensor.Float32).Data[float32](t.Context())
	if err != nil {
		t.Fatal(err)
	}
	return v
}

// TestQuantizeWeight checks how near each type's values come to the
// weights they encode.
func TestQuantizeWeight(t *testing.T) {
	w := tensor.Randn(3, 64, 512)
	want := f32s(t, w)
	for _, c := range []struct {
		dt   tensor.DType
		most float64
	}{{tensor.Q8_0, 0.006}, {tensor.Q6_K, 0.025}, {tensor.Q4_K, 0.1}} {
		q, err := nn.QuantizeWeight(t.Context(), w, c.dt)
		if err != nil {
			t.Fatal(err)
		}
		if q.DType() != c.dt {
			t.Fatalf("%s weight", q.DType())
		}
		e := relErr(f32s(t, q), want)
		t.Logf("%s: relative error %.4f", c.dt, e)
		if e > c.most {
			t.Errorf("%s: relative error %.4f, want under %v", c.dt, e, c.most)
		}
	}
	if _, err := nn.QuantizeWeight(t.Context(), tensor.Randn(1, 4, 48), tensor.Q8_0); !errors.Is(err, tensor.ErrShape) {
		t.Errorf("rows of 48 to Q8_0: %v, want ErrShape", err)
	}
	if _, err := nn.QuantizeWeight(t.Context(), w, tensor.BFloat16); !errors.Is(err, tensor.ErrDType) {
		t.Errorf("to bfloat16: %v, want ErrDType", err)
	}
}

// net is a small picture model: two convolutions, the first of 3 input
// channels, which stays float32, and a table model's layers after them.
func net() nn.Module {
	return nn.NewSequential(
		nn.NewConv2d(3, 64, 3, nn.Seed(1), nn.Padding(1)), nn.ReLU(),
		nn.NewConv2d(64, 64, 3, nn.Seed(2), nn.Padding(1)), nn.ReLU(),
		nn.GlobalAvgPool(), nn.Flatten(),
		nn.NewLinear(64, 256, nn.Seed(3)), nn.ReLU(),
		nn.NewLinear(256, 10, nn.Seed(4)),
	)
}

func saved(t *testing.T, m nn.Module) []byte {
	t.Helper()
	var buf bytes.Buffer
	if err := mim.Save(t.Context(), &buf, m, nil); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

// TestQuantize quantizes a model to 8 bits: its answers stay near, its
// file shrinks, and it reads back into a model quantized the same way.
func TestQuantize(t *testing.T) {
	x := tensor.Randn(9, 4, 3, 16, 16)
	m := net()
	want := f32s(t, nn.Inference(m).Forward(x))
	before := saved(t, m)
	n, err := nn.Quantize(t.Context(), m, tensor.Q8_0)
	if err != nil {
		t.Fatal(err)
	}
	if n != 3 {
		t.Errorf("%d weights quantized, want 3: the second convolution and the two linear layers", n)
	}
	got := f32s(t, nn.Inference(m).Forward(x))
	e := relErr(got, want)
	t.Logf("answers off by %.4f", e)
	if e > 0.01 {
		t.Errorf("answers off by %.4f after quantizing", e)
	}
	after := saved(t, m)
	t.Logf("file of %d bytes, %d quantized", len(before), len(after))
	if len(after) > len(before)*4/10 {
		t.Errorf("file of %d bytes quantized, %d before", len(after), len(before))
	}

	f, err := mim.Parse(after)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err := f.Load(net()); err == nil {
		t.Error("a quantized file loaded into a float32 model")
	}
	fresh := net()
	if _, err := nn.Quantize(t.Context(), fresh, tensor.Q8_0); err != nil {
		t.Fatal(err)
	}
	if err := f.Load(fresh); err != nil {
		t.Fatal(err)
	}
	if e := relErr(f32s(t, nn.Inference(fresh).Forward(x)), got); e != 0 {
		t.Errorf("read back, answers off by %v", e)
	}
	if n, err := nn.Quantize(t.Context(), m, tensor.Q8_0); err != nil || n != 0 {
		t.Errorf("quantized again: %d, %v", n, err)
	}
}
