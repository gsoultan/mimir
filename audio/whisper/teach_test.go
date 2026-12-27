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

package whisper_test

import (
	"bytes"
	"context"
	"errors"
	"math"
	"strings"
	"testing"

	"github.com/gsoultan/mimir/audio/whisper"
	"github.com/gsoultan/mimir/io/mim"
	"github.com/gsoultan/mimir/tensor"
)

// say is a made-up speech of words, each a tone of its own pitch.
func say(words ...string) []float32 {
	pitch := map[string]float64{"red": 300, "green": 500, "blue": 800, "stop": 1200, "go": 1700, "left": 2300, "right": 3000, "up": 3800}
	var out []float32
	for _, w := range words {
		for i := range 6400 {
			out = append(out, float32(0.5*math.Sin(2*math.Pi*pitch[w]*float64(i)/16000)))
		}
	}
	return out
}

func TestTeach(t *testing.T) {
	if testing.Short() {
		t.Skip("teaches a model")
	}
	ctx := context.Background()
	words := []string{"red", "green", "blue", "stop", "go", "left", "right", "up"}
	var recs []whisper.Recording
	for _, a := range words {
		for _, b := range words {
			recs = append(recs, whisper.Recording{Samples: say(a, b), Text: a + " " + b})
		}
	}
	var buf bytes.Buffer
	o := whisper.TeachOptions{Embed: 64, EncLayers: 2, DecLayers: 2, Heads: 2, Hidden: 128, Seconds: 1, TextCtx: 16, Vocab: 300, Epochs: 40, Batch: 16, Seed: 1}
	if err := whisper.Teach(ctx, &buf, recs, o); err != nil {
		t.Fatal(err)
	}
	f, err := mim.Parse(buf.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	md, err := f.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	m, err := whisper.Load(f, md, tensor.DefaultDevice())
	if err != nil {
		t.Fatal(err)
	}
	right := 0
	tries := [][2]string{{"red", "go"}, {"up", "left"}, {"blue", "blue"}, {"stop", "right"}, {"green", "up"}, {"go", "red"}}
	for _, p := range tries {
		tr, err := m.Transcribe(ctx, say(p[0], p[1]), whisper.Options{Language: "en", MaxTokens: 8})
		if err != nil {
			t.Fatal(err)
		}
		got := strings.TrimSpace(tr.Text())
		t.Logf("%s %s -> %q", p[0], p[1], got)
		if got == p[0]+" "+p[1] {
			right++
		}
	}
	if right < 5 {
		t.Errorf("%d of %d written down right, want at least 5", right, len(tries))
	}
}

func TestTeachTooFew(t *testing.T) {
	var buf bytes.Buffer
	err := whisper.Teach(context.Background(), &buf, []whisper.Recording{{Samples: say("red"), Text: "red"}}, whisper.TeachOptions{})
	if !errors.Is(err, whisper.ErrTooFew) {
		t.Fatalf("err = %v, want ErrTooFew", err)
	}
}
