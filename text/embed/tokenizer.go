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

package embed

import (
	"fmt"
	"math"
	"strings"
	"unicode"
	"unicode/utf8"

	mimfile "github.com/gsoultan/mimir-model"

	"github.com/gsoultan/mimir/tensor"
	"github.com/gsoultan/mimir/text"
)

// pieces splits text into token ids, without the special tokens around
// them.
type pieces interface {
	ids(s string) []int32
	size() int
}

// specials are the ids of the tokens that frame an encoder's input.
type specials struct {
	cls, sep, pad int32
	// doubleSep puts two separators between a pair, as RoBERTa does:
	// <s> A </s></s> B </s>.
	doubleSep bool
}

// wordPiece is BERT's tokenizer, over the vocabulary of the file.
type wordPiece struct{ t *text.Tokenizer }

func (w wordPiece) size() int { return w.t.Size() }

func (w wordPiece) ids(s string) []int32 {
	toks := w.t.Tokens(s)
	out := make([]int32, len(toks))
	for i, tok := range toks {
		out[i] = w.t.ID(tok)
	}
	return out
}

// unigram is SentencePiece's Unigram tokenizer, as XLM-RoBERTa's: each
// word, with ▁ for the space before it, split into the pieces whose
// scores add up to the most (the Viterbi path), unknown characters
// becoming one unknown token each run.
type unigram struct {
	tokens  map[string]int32
	scores  []float64
	unk     int32
	unkCost float64
	longest int // the longest piece, in bytes
	prefix  bool
	n       int
}

func (u *unigram) size() int { return u.n }

const space = "▁"

func (u *unigram) ids(s string) []int32 {
	var out []int32
	for _, w := range strings.FieldsFunc(s, unicode.IsSpace) {
		if u.prefix || len(out) > 0 {
			w = space + w
		}
		out = append(out, u.word(w)...)
	}
	return out
}

// word returns the best split of w.
func (u *unigram) word(w string) []int32 {
	n := len(w)
	best := make([]float64, n+1) // the best score of w[:i]
	from := make([]int, n+1)     // where the last piece of that split starts
	tok := make([]int32, n+1)    // and its id
	for i := 1; i <= n; i++ {
		best[i] = math.Inf(-1)
	}
	for start := 0; start < n; start++ {
		if math.IsInf(best[start], -1) || !utf8.RuneStart(w[start]) {
			continue
		}
		_, size := utf8.DecodeRuneInString(w[start:])
		// One character on its own may always be unknown.
		if sc := best[start] + u.unkCost; sc > best[start+size] {
			best[start+size], from[start+size], tok[start+size] = sc, start, u.unk
		}
		for end := start + 1; end <= min(n, start+u.longest); end++ {
			id, ok := u.tokens[w[start:end]]
			if !ok {
				continue
			}
			if sc := best[start] + u.scores[id]; sc > best[end] {
				best[end], from[end], tok[end] = sc, start, id
			}
		}
	}
	var rev []int32
	for i := n; i > 0; i = from[i] {
		// Runs of unknown characters are one unknown token.
		if tok[i] == u.unk && len(rev) > 0 && rev[len(rev)-1] == u.unk {
			continue
		}
		rev = append(rev, tok[i])
	}
	for i, j := 0, len(rev)-1; i < j; i, j = i+1, j-1 {
		rev[i], rev[j] = rev[j], rev[i]
	}
	return rev
}

func tokenID(md mimfile.Metadata, key string, def int32, size int) (int32, error) {
	v, ok := metaInt(md, "tokenizer.ggml."+key)
	if !ok {
		if _, there := md["tokenizer.ggml."+key]; there || def < 0 {
			return 0, fmt.Errorf("embed: tokenizer.ggml.%s = %v", key, md["tokenizer.ggml."+key])
		}
		return def, nil
	}
	if v < 0 || v >= int64(size) {
		return 0, fmt.Errorf("embed: tokenizer.ggml.%s %d of %d tokens: %w", key, v, size, tensor.ErrShape)
	}
	return int32(v), nil
}

// newTokenizer reads the tokenizer of the file's metadata.
func newTokenizer(md mimfile.Metadata) (pieces, specials, error) {
	toks, _ := md["tokenizer.ggml.tokens"].([]string)
	if len(toks) == 0 {
		return nil, specials{}, fmt.Errorf("embed: no tokenizer.ggml.tokens")
	}
	var sp specials
	var p pieces
	var err error
	switch model, _ := md["tokenizer.ggml.model"].(string); model {
	case "bert":
		t := text.NewTokenizer(toks)
		if t.Size() != len(toks) {
			return nil, sp, fmt.Errorf("embed: the vocabulary lacks some of %s %s %s %s %s", text.Pad, text.Unk, text.Cls, text.Sep, text.Mask)
		}
		lower, ok := md["tokenizer.ggml.lowercase"].(bool)
		t.Cased = ok && !lower
		p = wordPiece{t}
		if sp.cls, err = tokenID(md, "cls_token_id", t.ID(text.Cls), len(toks)); err != nil {
			return nil, sp, err
		}
		if sp.sep, err = tokenID(md, "seperator_token_id", t.ID(text.Sep), len(toks)); err != nil {
			return nil, sp, err
		}
		if sp.pad, err = tokenID(md, "padding_token_id", t.ID(text.Pad), len(toks)); err != nil {
			return nil, sp, err
		}
	case "t5":
		u := &unigram{tokens: make(map[string]int32, len(toks)), n: len(toks)}
		switch s := md["tokenizer.ggml.scores"].(type) {
		case []float64:
			u.scores = s
		case []float32:
			for _, x := range s {
				u.scores = append(u.scores, float64(x))
			}
		}
		if len(u.scores) != len(toks) {
			return nil, sp, fmt.Errorf("embed: %d tokens with %d scores: %w", len(toks), len(u.scores), tensor.ErrShape)
		}
		low := 0.0
		for i, tok := range toks {
			if _, dup := u.tokens[tok]; !dup && tok != "" {
				u.tokens[tok] = int32(i)
			}
			u.longest = max(u.longest, len(tok))
			low = min(low, u.scores[i])
		}
		// An unknown character costs more than any piece, as in
		// SentencePiece.
		u.unkCost = low - 10
		u.prefix = true
		if v, ok := md["tokenizer.ggml.add_space_prefix"].(bool); ok {
			u.prefix = v
		}
		if u.unk, err = tokenID(md, "unknown_token_id", -1, len(toks)); err != nil {
			return nil, sp, err
		}
		// Special tokens are never pieces of text.
		for _, key := range []string{"cls_token_id", "seperator_token_id", "padding_token_id", "unknown_token_id", "mask_token_id", "bos_token_id", "eos_token_id"} {
			if id, ok := metaInt(md, "tokenizer.ggml."+key); ok && id >= 0 && id < int64(len(toks)) {
				delete(u.tokens, toks[id])
			}
		}
		p = u
		if sp.cls, err = tokenID(md, "cls_token_id", -1, len(toks)); err != nil {
			return nil, sp, err
		}
		if sp.sep, err = tokenID(md, "seperator_token_id", -1, len(toks)); err != nil {
			return nil, sp, err
		}
		if sp.pad, err = tokenID(md, "padding_token_id", -1, len(toks)); err != nil {
			return nil, sp, err
		}
		sp.doubleSep = true
	default:
		return nil, sp, fmt.Errorf("embed: tokenizer %q, want bert or t5", model)
	}
	return p, sp, nil
}
