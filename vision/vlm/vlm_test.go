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

package vlm_test

import (
	"bytes"
	"image"
	"image/color"
	"path/filepath"
	"testing"

	"github.com/gsoultan/mimir/io/mim"
	"github.com/gsoultan/mimir/llm"
	"github.com/gsoultan/mimir/tensor"
	"github.com/gsoultan/mimir/vision/clip"
	"github.com/gsoultan/mimir/vision/vlm"
)

// bytesTok is a tokenizer of one token per byte, from 1, which the tiny
// language model's vocabulary of 441 holds.
type bytesTok struct{}

func (bytesTok) Encode(s string) []int32 {
	out := make([]int32, len(s))
	for i := range len(s) {
		out[i] = int32(s[i]) + 1
	}
	return out
}

func (bytesTok) Decode(ids []int32) string {
	b := make([]byte, 0, len(ids))
	for _, id := range ids {
		if id >= 1 && id <= 256 {
			b = append(b, byte(id-1))
		}
	}
	return string(b)
}

const eos = 300

func open(t *testing.T, path string) *mim.Model {
	t.Helper()
	f, err := mim.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { f.Close() })
	return f
}

func models(t *testing.T) (*clip.Model, *llm.Model) {
	t.Helper()
	cf := open(t, filepath.Join("..", "clip", "testdata", "tiny.mim"))
	md, err := cf.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	c, err := clip.Load(cf, md, tensor.CPU())
	if err != nil {
		t.Fatal(err)
	}
	lf := open(t, filepath.Join("..", "..", "io", "mim", "testdata", "llama", "tiny-q4km-exact.mim"))
	if md, err = lf.Metadata(); err != nil {
		t.Fatal(err)
	}
	lm, err := llm.Load(lf, md, tensor.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return c, lm
}

// invoice draws a page of a document whose layout tells it apart: a
// header band of one colour and blocks of another, as invoices of
// different suppliers look different.
func invoice(header, body color.RGBA, blocks int) image.Image {
	img := image.NewRGBA(image.Rect(0, 0, 60, 90))
	for y := range 90 {
		for x := range 60 {
			c := color.RGBA{255, 255, 255, 255}
			switch {
			case y < 15:
				c = header
			case y >= 25 && (y-25)/12 < blocks && (y-25)%12 < 6 && x > 5 && x < 55:
				c = body
			}
			img.SetRGBA(x, y, c)
		}
	}
	return img
}

// TestFields teaches the model the fields of four invoices and reads
// them back, and keeps them through Save and Load.
func TestFields(t *testing.T) {
	vision, lm := models(t)
	docs := []struct {
		img    image.Image
		fields map[string]string
	}{
		{invoice(color.RGBA{200, 30, 30, 255}, color.RGBA{20, 20, 20, 255}, 1), map[string]string{"invoice number": "A-17", "total": "120.50"}},
		{invoice(color.RGBA{30, 30, 200, 255}, color.RGBA{20, 20, 20, 255}, 3), map[string]string{"invoice number": "B-02", "total": "88.00"}},
		{invoice(color.RGBA{30, 160, 30, 255}, color.RGBA{120, 120, 120, 255}, 2), map[string]string{"invoice number": "C-33", "total": "9.99"}},
		{invoice(color.RGBA{220, 200, 40, 255}, color.RGBA{60, 30, 200, 255}, 4), map[string]string{"invoice number": "D-41", "total": "1500"}},
	}
	m, err := vlm.New(vision, lm, bytesTok{}, vlm.Config{Skip: 0, Tiles: 2, MaxAnswer: 12, EOS: eos}, 7)
	if err != nil {
		t.Fatal(err)
	}
	var examples []vlm.Example
	for _, d := range docs {
		examples = append(examples, vlm.FieldExamples(d.img, d.fields)...)
	}
	f, err := m.See(t.Context(), docs[0].img)
	if err != nil {
		t.Fatal(err)
	}
	// A page of 60×90 in 2 columns of square tiles of 30 is 3 rows of
	// them, 6 tiles and the whole: 7 views of the tiny CLIP's patches.
	patches := (vision.Config.ImageSize / vision.Config.PatchSize) * (vision.Config.ImageSize / vision.Config.PatchSize)
	if got := f.Shape(); got[0] != 7*patches || got[1] != vision.Config.Vision.Embed {
		t.Errorf("features of shape %v, want [%d %d]", got, 7*patches, vision.Config.Vision.Embed)
	}
	// Training reads one view of each page, which is faster under the
	// race detector than seven.
	m.Config.Tiles = 0
	first := -1.0
	last, err := m.Train(t.Context(), examples, vlm.TrainOptions{
		Steps: 60, Batch: 4, LR: 3e-3, LoRA: &llm.LoRAConfig{Rank: 8, Targets: llm.Projections},
		Progress: func(step int, loss float64) {
			if step == 0 {
				first = loss
			}
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("loss %.3f -> %.3f", first, last)
	check := func(m *vlm.Model) {
		t.Helper()
		for _, d := range docs {
			got, err := m.Fields(t.Context(), d.img, []string{"invoice number", "total"})
			if err != nil {
				t.Fatal(err)
			}
			for k, want := range d.fields {
				if got[k] != want {
					t.Errorf("%s %q, want %q", k, got[k], want)
				}
			}
		}
	}
	check(m)

	var proj, adapter bytes.Buffer
	if err := m.Save(t.Context(), &proj); err != nil {
		t.Fatal(err)
	}
	if err := m.LM.WriteAdapter(t.Context(), &adapter, "", ""); err != nil {
		t.Fatal(err)
	}
	pf, err := mim.Parse(proj.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	defer pf.Close()
	af, err := mim.Parse(adapter.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	defer af.Close()
	vision2, lm2 := models(t)
	if err := lm2.ReadAdapter(af); err != nil {
		t.Fatal(err)
	}
	back, err := vlm.Load(pf, vision2, lm2, bytesTok{})
	if err != nil {
		t.Fatal(err)
	}
	if back.Config != m.Config {
		t.Errorf("config %+v read back, want %+v", back.Config, m.Config)
	}
	check(back)
}

func TestNewRefuses(t *testing.T) {
	vision, lm := models(t)
	for _, c := range []vlm.Config{{Skip: -1}, {Skip: 99}, {Tiles: -1}, {EOS: 1 << 20}} {
		if _, err := vlm.New(vision, lm, bytesTok{}, c, 0); err == nil {
			t.Errorf("config %+v taken", c)
		}
	}
	if _, err := vlm.New(nil, lm, bytesTok{}, vlm.Config{}, 0); err == nil {
		t.Error("a model without CLIP")
	}
}
