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

package text

import (
	"cmp"
	"fmt"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"
)

// Pieces is a SentencePiece vocabulary of the BPE kind, as a llama-family
// model's GGUF file holds it: tokens, their scores and their types, in
// tokenizer.ggml.tokens, .scores and .token_type, with "llama" in
// tokenizer.ggml.model. Token 0 is <unk>, 1 <s> and 2 </s>; 3 to 258 are
// the bytes <0x00> to <0xFF>, which any character no piece spells falls
// back to.
type Pieces struct {
	Tokens []string
	Scores []float64
	Types  []int64
}

// The ids of Pieces' special tokens, and SentencePiece's token types.
const (
	PieceUnk = 0
	PieceBOS = 1
	PieceEOS = 2

	pieceNormal  = 1
	pieceUnknown = 2
	pieceControl = 3
	pieceByte    = 6
)

// spaceMark is SentencePiece's ▁, which stands for the space before a word.
const spaceMark = "▁"

// LearnPieces learns a SentencePiece BPE vocabulary of at most size tokens
// from texts: the special and byte tokens, the characters the texts use,
// then the pairs of pieces that most often stand side by side in their
// words, merged one at a time, each scored below the one merged before,
// so an encoder that merges the best-scored pair first (as llama.cpp's
// does) splits a word as it was learned. A word is a run of characters
// that aren't spaces, after ▁ for the space before it.
func LearnPieces(texts []string, size int) Pieces {
	p := Pieces{
		Tokens: []string{"<unk>", "<s>", "</s>"},
		Scores: []float64{0, 0, 0},
		Types:  []int64{pieceUnknown, pieceControl, pieceControl},
	}
	for b := range 256 {
		p.Tokens = append(p.Tokens, fmt.Sprintf("<0x%02X>", b))
		p.Scores = append(p.Scores, 0)
		p.Types = append(p.Types, pieceByte)
	}
	seen := map[string]bool{}
	for _, t := range p.Tokens {
		seen[t] = true
	}
	add := func(t string, score float64) {
		if !seen[t] {
			seen[t] = true
			p.Tokens = append(p.Tokens, t)
			p.Scores = append(p.Scores, score)
			p.Types = append(p.Types, pieceNormal)
		}
	}
	// Words and how often each comes, as runs of characters.
	counts := map[string]int{}
	for _, s := range texts {
		for _, w := range strings.FieldsFunc(s, func(r rune) bool { return r == ' ' }) {
			counts[spaceMark+w]++
		}
	}
	type word struct {
		syms  []string
		count int
	}
	words := make([]word, 0, len(counts))
	chars := map[string]int{}
	for _, w := range slices.Sorted(func(yield func(string) bool) {
		for w := range counts {
			if !yield(w) {
				return
			}
		}
	}) {
		var syms []string
		for _, r := range w {
			if !utf8.ValidRune(r) || unicode.IsControl(r) && r != '\n' && r != '\t' {
				// Left to the byte tokens.
				syms = append(syms, string(r))
				continue
			}
			syms = append(syms, string(r))
			chars[string(r)] += counts[w]
		}
		words = append(words, word{syms: syms, count: counts[w]})
	}
	// The characters, commonest first, scored below every merge.
	byCount := func(m map[string]int) []string {
		keys := make([]string, 0, len(m))
		for k := range m {
			keys = append(keys, k)
		}
		slices.SortFunc(keys, func(a, b string) int {
			return cmp.Or(cmp.Compare(m[b], m[a]), strings.Compare(a, b))
		})
		return keys
	}
	low := -float64(size) - 1
	for _, c := range byCount(chars) {
		if len(p.Tokens) >= size {
			break
		}
		add(c, low)
	}
	syms := make([][]string, len(words))
	weights := make([]int, len(words))
	for i, w := range words {
		syms[i], weights[i] = w.syms, w.count
	}
	for rank, m := range LearnMerges(syms, weights, size-len(p.Tokens)) {
		add(m[0]+m[1], -float64(rank))
	}
	return p
}

// LearnMerges learns byte-pair merges from words, each a run of symbols
// that comes counts[i] times: at most n times, the pair of symbols that
// stands side by side most often in the words is merged into one symbol
// wherever it stands, the commonest first and, of pairs as common, the
// one whose merge sorts first. A pair seen once is never merged. It
// returns the merges in the order they were made, the order of their
// ranks; words is changed to the merged symbols.
func LearnMerges(words [][]string, counts []int, n int) [][2]string {
	type pair [2]string
	pairs := map[pair]int{}
	where := map[pair]map[int]bool{}
	count := func(i, sign int) {
		w := words[i]
		for j := 0; j+1 < len(w); j++ {
			k := pair{w[j], w[j+1]}
			pairs[k] += sign * counts[i]
			if sign > 0 {
				if where[k] == nil {
					where[k] = map[int]bool{}
				}
				where[k][i] = true
			}
		}
	}
	for i := range words {
		count(i, 1)
	}
	var out [][2]string
	for len(out) < n {
		var best pair
		most := 1 // a pair seen once isn't worth a symbol
		for k, c := range pairs {
			if c > most || c == most && most > 1 && (k[0]+k[1] < best[0]+best[1] || k[0]+k[1] == best[0]+best[1] && k[0] < best[0]) {
				best, most = k, c
			}
		}
		if most <= 1 {
			break
		}
		merged := best[0] + best[1]
		for i := range where[best] {
			count(i, -1)
			w := words[i]
			next := w[:0:0]
			for j := 0; j < len(w); j++ {
				if j+1 < len(w) && w[j] == best[0] && w[j+1] == best[1] {
					next = append(next, merged)
					j++
				} else {
					next = append(next, w[j])
				}
			}
			words[i] = next
			count(i, 1)
		}
		delete(where, best)
		for k, c := range pairs {
			if c <= 0 {
				delete(pairs, k)
				delete(where, k)
			}
		}
		out = append(out, [2]string(best))
	}
	return out
}
