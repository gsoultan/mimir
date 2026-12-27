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

package clip_test

import (
	"bytes"
	"context"
	"errors"
	"image"
	"image/color"
	"math/rand/v2"
	"testing"

	"github.com/gsoultan/mimir/io/mim"
	"github.com/gsoultan/mimir/tensor"
	"github.com/gsoultan/mimir/vision/clip"
)

// shapes are photos of a coloured block on the left or the right of a
// grey background, with words that say which.
func shapes(n int, seed uint64) ([]clip.Pair, []string) {
	colors := []struct {
		name string
		c    color.RGBA
	}{{"red", color.RGBA{220, 30, 30, 255}}, {"green", color.RGBA{30, 200, 40, 255}}, {"blue", color.RGBA{30, 60, 220, 255}}, {"yellow", color.RGBA{230, 220, 30, 255}}}
	sides := []string{"left", "right"}
	var labels []string
	for _, c := range colors {
		for _, s := range sides {
			labels = append(labels, "a "+c.name+" block on the "+s)
		}
	}
	r := rand.New(rand.NewPCG(seed, 0))
	var out []clip.Pair
	for i := range n {
		k := i % len(labels)
		c, side := colors[k/2], k%2
		img := image.NewRGBA(image.Rect(0, 0, 32, 32))
		for y := range 32 {
			for x := range 32 {
				img.Set(x, y, color.RGBA{128, 128, 128, 255})
			}
		}
		x0 := r.IntN(4) + side*16
		y0 := r.IntN(16)
		for y := y0; y < y0+14; y++ {
			for x := x0; x < x0+12; x++ {
				img.Set(x, y, c.c)
			}
		}
		out = append(out, clip.Pair{Image: img, Text: labels[k]})
	}
	return out, labels
}

func TestTeachMatchesPhotosAndWords(t *testing.T) {
	ctx := context.Background()
	pairs, labels := shapes(96, 1)
	tower := clip.Tower{Embed: 64, Layers: 2, Heads: 2, Hidden: 128}
	o := clip.TeachOptions{Vision: tower, Text: tower, Projection: 32, ImageSize: 32, PatchSize: 8, Context: 16, Vocab: 600, Epochs: 40, Batch: 16, LR: 2e-3, Seed: 1}
	var losses []float64
	o.Progress = func(_, _ int, l float64) { losses = append(losses, l) }
	var buf bytes.Buffer
	if err := clip.Teach(ctx, &buf, pairs, o); err != nil {
		t.Fatal(err)
	}
	if !(losses[len(losses)-1] < losses[0]*0.5) {
		t.Errorf("losses %v", losses)
	}
	f, err := mim.Parse(buf.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	md, err := f.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	m, err := clip.Load(f, md, tensor.DefaultDevice())
	if err != nil {
		t.Fatal(err)
	}
	test, _ := shapes(48, 2)
	var imgs []image.Image
	for _, p := range test {
		imgs = append(imgs, p.Image)
	}
	iv, err := m.EmbedImages(ctx, imgs)
	if err != nil {
		t.Fatal(err)
	}
	tv, err := m.EmbedTexts(ctx, labels)
	if err != nil {
		t.Fatal(err)
	}
	right := 0
	for i, p := range test {
		sc := m.Scores(iv[i], tv)
		best := 0
		for j := range sc {
			if sc[j] > sc[best] {
				best = j
			}
		}
		if labels[best] == p.Text {
			right++
		}
	}
	if right < len(test)/2 {
		t.Errorf("labelled %d of %d new photos right", right, len(test))
	}
}

func TestTeachNeedsPairs(t *testing.T) {
	pairs, _ := shapes(3, 1)
	var buf bytes.Buffer
	if err := clip.Teach(context.Background(), &buf, pairs, clip.TeachOptions{ImageSize: 32, PatchSize: 8}); !errors.Is(err, clip.ErrTooFew) {
		t.Errorf("Teach of 3 pairs: %v", err)
	}
}
