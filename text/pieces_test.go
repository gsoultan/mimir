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

package text_test

import (
	"testing"

	mimfile "github.com/gsoultan/mimir-model"
	"github.com/gsoultan/mimir-model/tokenizer"

	"github.com/gsoultan/mimir/text"
)

func TestLearnPiecesRoundTrips(t *testing.T) {
	texts := []string{
		"the parcel ships tomorrow morning",
		"the parcels ship every morning",
		"terima kasih, paketnya dikirim besok pagi",
	}
	p := text.LearnPieces(append(texts, texts...), 400)
	if len(p.Tokens) != len(p.Scores) || len(p.Tokens) != len(p.Types) || len(p.Tokens) > 400 || len(p.Tokens) <= 259 {
		t.Fatalf("%d tokens, %d scores, %d types", len(p.Tokens), len(p.Scores), len(p.Types))
	}
	tok, err := tokenizer.New(mimfile.Metadata{
		"tokenizer.ggml.model": "llama", "tokenizer.ggml.tokens": p.Tokens,
		"tokenizer.ggml.scores": p.Scores, "tokenizer.ggml.token_type": p.Types,
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range append(texts, "an unseen word: café ☕") {
		ids := tok.Encode(s, false)
		if got := tok.Decode(ids); got != s && got != " "+s {
			t.Errorf("%q reads back as %q", s, got)
		}
	}
	// A word seen often is one token or few.
	if n := len(tok.Encode("the parcel", false)); n > 4 {
		t.Errorf("%q is %d tokens", "the parcel", n)
	}
}
