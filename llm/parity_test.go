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
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"testing"

	"github.com/gsoultan/mimir/llm"
	"github.com/gsoultan/mimir/tensor"
)

// The parity suite checks Model, as the server runs it, against answers
// worked out without mimir. testdata/oracle holds, for each tiny model,
// what mimir-model's testdata/<family>/expected.json says of its GGUF
// file: the logits of a prompt and of a greedy continuation, computed in
// float64 from the dequantized weights and checked against llama.cpp,
// whose own distance from them is llama_cpp_max_diff.

type oracle struct {
	Vocab        int      `json:"vocab"`
	PromptIDs    []int32  `json:"prompt_ids"`
	PromptLogits string   `json:"prompt_logits"`
	Greedy       []int32  `json:"greedy"`
	GreedyLogits []string `json:"greedy_logits"`
	LlamaCpp     float64  `json:"llama_cpp_max_diff"`
}

func readOracle(t *testing.T, family string) *oracle {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("testdata", "oracle", family+".json"))
	if err != nil {
		t.Fatal(err)
	}
	var o oracle
	if err := json.Unmarshal(b, &o); err != nil {
		t.Fatal(err)
	}
	return &o
}

// floats decodes little-endian float32 values in base64.
func floats(t *testing.T, s string) []float32 {
	t.Helper()
	b, err := base64.StdEncoding.DecodeString(s)
	if err != nil {
		t.Fatal(err)
	}
	v := make([]float32, len(b)/4)
	for i := range v {
		v[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return v
}

// onDevice is load on the device tests run on, the GPU under
// MIMIR_DEVICE=gpu, with the tolerance of exact comparisons there: a GPU
// sums in other orders than the CPU.
func onDevice(t *testing.T, path string, deq bool) (*llm.Model, float64) {
	t.Helper()
	f := open(t, path)
	md, err := f.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	dev := tensor.DefaultDevice()
	m, err := llm.Load(f, md, dev)
	if err != nil {
		t.Fatal(err)
	}
	if deq {
		for _, p := range m.Params() {
			v := p.Value().Cast(tensor.Float32)
			if err := v.Realize(t.Context()); err != nil {
				t.Fatal(err)
			}
			if err := p.Set(v); err != nil {
				t.Fatal(err)
			}
		}
	}
	tol := 2e-5
	if dev.Name() != tensor.CPU().Name() {
		tol = 2e-4
	}
	return m, tol
}

// decode runs o's prompt through fresh caches one token at a time, then
// the oracle's continuation, and returns the logits after the prompt and
// after each token of the continuation.
func decode(t *testing.T, m *llm.Model, o *oracle) [][]float32 {
	t.Helper()
	caches := m.NewCaches(len(o.PromptIDs) + len(o.Greedy))
	var last []float32
	for _, id := range o.PromptIDs {
		l, err := m.Logits(t.Context(), []int32{id}, caches, false)
		if err != nil {
			t.Fatal(err)
		}
		last = data(t, l)
	}
	out := [][]float32{last}
	for _, id := range o.Greedy[:len(o.Greedy)-1] {
		l, err := m.Logits(t.Context(), []int32{id}, caches, false)
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, data(t, l))
	}
	return out
}

func argmax(v []float32) int32 {
	best := 0
	for i := range v {
		if v[i] > v[best] {
			best = i
		}
	}
	return int32(best)
}

func worstDiff(got, want []float32) float64 {
	var worst float64
	for i := range want {
		worst = max(worst, math.Abs(float64(got[i]-want[i])))
	}
	return worst
}

// TestMatchesOracle checks Model with its weights dequantized against the
// float64 oracle: every logit of the prompt with Forward, then the prompt
// and the greedy continuation one token at a time through the caches,
// which must pick the oracle's every token.
func TestMatchesOracle(t *testing.T) {
	for _, tc := range models {
		t.Run(tc.name, func(t *testing.T) {
			o := readOracle(t, tc.name)
			m, tol := onDevice(t, tc.path, true)
			if m.Config.Vocab != o.Vocab {
				t.Fatalf("vocabulary of %d, oracle's %d", m.Config.Vocab, o.Vocab)
			}
			near(t, "prompt", forward(t, m, o.PromptIDs), floats(t, o.PromptLogits), tol)
			for i, l := range decode(t, m, o) {
				near(t, "step", l, floats(t, o.GreedyLogits[i]), tol)
				if got := argmax(l); got != o.Greedy[i] {
					t.Fatalf("step %d: picked %d, the oracle %d", i, got, o.Greedy[i])
				}
			}
		})
	}
}

// quantSlack is how far past llama.cpp's own distance from the oracle
// Model may land with its weights quantized, as the server keeps them.
// Both round activations to 8 bits for the quantized products, but not
// to the same values.
const quantSlack = 1.5

// TestQuantizedNearOracle checks Model with its weights quantized, as the
// server runs it, against the oracle: its logits must stay about as close
// as llama.cpp's own, and it must pick the oracle's first token.
func TestQuantizedNearOracle(t *testing.T) {
	for _, tc := range models {
		t.Run(tc.name, func(t *testing.T) {
			o := readOracle(t, tc.name)
			m, _ := onDevice(t, tc.path, false)
			worst := worstDiff(forward(t, m, o.PromptIDs), floats(t, o.PromptLogits))
			steps := decode(t, m, o)
			for i, l := range steps {
				worst = max(worst, worstDiff(l, floats(t, o.GreedyLogits[i])))
			}
			t.Logf("off by %.3g, llama.cpp by %.3g", worst, o.LlamaCpp)
			if worst > quantSlack*o.LlamaCpp {
				t.Errorf("off by %.3g, past %.1f times llama.cpp's %.3g", worst, quantSlack, o.LlamaCpp)
			}
			if got := argmax(steps[0]); got != o.Greedy[0] {
				t.Errorf("first token %d, the oracle %d", got, o.Greedy[0])
			}
		})
	}
}

// TestRepeatable checks that the same model, given the same tokens, gives
// the same logits to the bit: twice in a row, through fresh caches, and
// from a second copy loaded from the same file, and on one core,
// quantized and not. A
// seeded sampler then picks the same tokens on every run.
func TestRepeatable(t *testing.T) {
	for _, tc := range models {
		for _, deq := range []bool{true, false} {
			name := tc.name + "/quantized"
			if deq {
				name = tc.name + "/dequantized"
			}
			t.Run(name, func(t *testing.T) {
				o := readOracle(t, tc.name)
				a, _ := onDevice(t, tc.path, deq)
				b, _ := onDevice(t, tc.path, deq)
				first := forward(t, a, o.PromptIDs)
				same(t, "forward again", forward(t, a, o.PromptIDs), first)
				same(t, "forward of a second copy", forward(t, b, o.PromptIDs), first)
				steps := decode(t, a, o)
				for i, l := range decode(t, a, o) {
					same(t, "steps again", l, steps[i])
				}
				for i, l := range decode(t, b, o) {
					same(t, "steps of a second copy", l, steps[i])
				}
				// Machines with fewer cores split the work differently.
				was := runtime.GOMAXPROCS(1)
				defer runtime.GOMAXPROCS(was)
				same(t, "forward on one core", forward(t, a, o.PromptIDs), first)
				for i, l := range decode(t, a, o) {
					same(t, "steps on one core", l, steps[i])
				}
			})
		}
	}
}

// same fails unless got and want hold the same bits.
func same(t *testing.T, what string, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d values, want %d", what, len(got), len(want))
	}
	for i := range want {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("%s: value %d is %v, was %v", what, i, got[i], want[i])
		}
	}
}
