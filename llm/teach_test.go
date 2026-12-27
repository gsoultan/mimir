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
	"bytes"
	"context"
	"errors"
	"fmt"
	"testing"

	"github.com/gsoultan/mimir-model/tokenizer"

	"github.com/gsoultan/mimir/io/mim"
	"github.com/gsoultan/mimir/llm"
	"github.com/gsoultan/mimir/tensor"
)

// shopNotes are short notes of the same few shapes, which a small model
// learns to write quickly.
func shopNotes(n int) []string {
	items := []string{"rice", "coffee", "sugar", "soap", "tea", "milk"}
	var out []string
	for i := range n {
		out = append(out, fmt.Sprintf("Order %d: two bags of %s, paid in cash. Thank you for shopping with us.", i, items[i%len(items)]))
	}
	return out
}

func TestTeachWritesALanguageModel(t *testing.T) {
	ctx := context.Background()
	texts := shopNotes(120)
	o := llm.TeachOptions{Embed: 64, Layers: 2, Heads: 4, Hidden: 128, Context: 32, Vocab: 300, Epochs: 6, Batch: 8, LR: 3e-3, Seed: 1, Held: shopNotes(130)[120:]}
	var losses []float64
	o.Progress = func(_, _ int, l float64) { losses = append(losses, l) }
	var buf bytes.Buffer
	got, err := llm.Teach(ctx, &buf, texts, o)
	if err != nil {
		t.Fatal(err)
	}
	if len(losses) != 6 || !(losses[5] < losses[0]*0.6) {
		t.Errorf("losses %v", losses)
	}
	if got.HeldRight < 0.5 || got.HeldLoss <= 0 || got.Tokens == 0 || got.Steps == 0 {
		t.Errorf("taught %+v", got)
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
	m, err := llm.Load(f, md, tensor.DefaultDevice())
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizer.New(md)
	if err != nil {
		t.Fatal(err)
	}
	if m.Config.Vocab != tok.VocabSize() || m.Config.Layers != 2 {
		t.Errorf("a model of %+v with %d tokens", m.Config, tok.VocabSize())
	}
	// The saved model scores the held notes as the taught one did.
	held := o.Held[0]
	ids := append(tok.Encode(held, true), tok.EOS())
	mask := make([]bool, len(ids))
	for i := range mask {
		mask[i] = true
	}
	_, right, total, err := m.Score(ctx, [][]int32{ids}, [][]bool{mask})
	if err != nil {
		t.Fatal(err)
	}
	if float64(right)/float64(total) < 0.5 {
		t.Errorf("the loaded model guessed %d of %d tokens", right, total)
	}
	if s := tok.Decode(tok.Encode(held, false)); s != held && s != " "+held {
		t.Errorf("tokens of %q read back as %q", held, s)
	}
}

func TestTeachNeedsText(t *testing.T) {
	var buf bytes.Buffer
	if _, err := llm.Teach(context.Background(), &buf, []string{"hi"}, llm.TeachOptions{Context: 32, Vocab: 300}); !errors.Is(err, llm.ErrTooLittle) {
		t.Errorf("Teach of one word: %v", err)
	}
}
