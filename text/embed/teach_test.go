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

package embed_test

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"testing"

	"github.com/gsoultan/mimir/io/mim"
	"github.com/gsoultan/mimir/tensor"
	"github.com/gsoultan/mimir/text"
	"github.com/gsoultan/mimir/text/embed"
)

// faq is a small help desk: a question and its answer for each topic,
// asked a few ways.
func faq() []embed.Example {
	topics := []struct{ asks, answer string }{
		{"refund money back return", "Refunds reach your card within five working days after we receive the returned parcel."},
		{"delivery shipping courier late", "Parcels ship the next morning by courier and arrive in two to four days."},
		{"password login account locked", "Reset your password from the sign in page; a locked account opens again after an hour."},
		{"invoice tax receipt company", "Each order's tax invoice is in your account under orders, ready to download."},
		{"warranty broken repair faulty", "Faulty items are repaired or replaced free for a year under the warranty."},
		{"discount voucher promo code", "Type the voucher code at checkout; one code works per order."},
		{"size fit measurements small", "Our size guide lists chest and waist measurements; most items fit true to size."},
		{"store branch opening hours", "Every branch opens nine to nine, seven days a week, holidays included."},
	}
	var ex []embed.Example
	for _, tp := range topics {
		for i := range 4 {
			ex = append(ex, embed.Example{Query: fmt.Sprintf("question %d about %s", i, tp.asks), Passage: tp.answer})
		}
	}
	return ex
}

func open(t *testing.T, b []byte) *embed.Model {
	t.Helper()
	f, err := mim.Parse(b)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { f.Close() })
	md, err := f.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	if !embed.IsEncoder(md) {
		t.Fatal("the taught file isn't an encoder")
	}
	m, err := embed.Load(f, md, tensor.DefaultDevice())
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func small() embed.TeachOptions {
	return embed.TeachOptions{Shape: text.BERTTiny, Context: 32, Epochs: 25, Batch: 8, LR: 1e-3, Seed: 1}
}

func TestTeachEmbeddingFindsTheAnswer(t *testing.T) {
	ctx := context.Background()
	ex := faq()
	var buf bytes.Buffer
	var losses []float64
	o := small()
	o.Progress = func(_, _ int, l float64) { losses = append(losses, l) }
	if err := embed.Teach(ctx, &buf, ex, o); err != nil {
		t.Fatal(err)
	}
	if len(losses) != o.Epochs || !(losses[len(losses)-1] < losses[0]*0.5) {
		t.Errorf("losses %v", losses)
	}
	m := open(t, buf.Bytes())
	if m.Reranker() {
		t.Fatal("an embedding model loads as a re-ranker")
	}
	var answers []string
	for i := 0; i < len(ex); i += 4 {
		answers = append(answers, ex[i].Passage)
	}
	docs, err := m.EmbedDocuments(ctx, answers)
	if err != nil {
		t.Fatal(err)
	}
	right := 0
	for i, e := range ex {
		q, err := m.EmbedQueries(ctx, []string{e.Query})
		if err != nil {
			t.Fatal(err)
		}
		best, bestScore := -1, -2.0
		for j, d := range docs {
			var s float64
			for k := range d {
				s += float64(d[k] * q[0][k])
			}
			if s > bestScore {
				best, bestScore = j, s
			}
		}
		if best == i/4 {
			right++
		}
	}
	if right < len(ex)*3/4 {
		t.Errorf("found the right answer for %d of %d questions", right, len(ex))
	}
}

func TestTeachRerankerPutsTheAnswerFirst(t *testing.T) {
	ctx := context.Background()
	ex := faq()
	var buf bytes.Buffer
	o := small()
	o.Reranker = true
	if err := embed.Teach(ctx, &buf, ex, o); err != nil {
		t.Fatal(err)
	}
	m := open(t, buf.Bytes())
	if !m.Reranker() {
		t.Fatal("a re-ranker loads as an embedding model")
	}
	right := 0
	for i, e := range ex {
		other := ex[(i+4)%len(ex)].Passage
		sc, err := m.Rank(ctx, e.Query, []string{e.Passage, other})
		if err != nil {
			t.Fatal(err)
		}
		if sc[0] > sc[1] {
			right++
		}
	}
	if right < len(ex)*3/4 {
		t.Errorf("put the answer first for %d of %d questions", right, len(ex))
	}
}

func TestTeachNeedsExamples(t *testing.T) {
	var buf bytes.Buffer
	if err := embed.Teach(context.Background(), &buf, faq()[:3], small()); !errors.Is(err, embed.ErrTooFew) {
		t.Errorf("Teach of 3 examples: %v", err)
	}
}

func TestSelfExamples(t *testing.T) {
	ex := embed.SelfExamples([]string{
		"too short to use",
		"the parcel ships the next morning by courier and arrives in two to four working days",
	}, 1)
	if len(ex) != 1 {
		t.Fatalf("%d examples, want 1", len(ex))
	}
	if n, m := len(bytes.Fields([]byte(ex[0].Query))), len(bytes.Fields([]byte(ex[0].Passage))); n < 3 || n+m != 16 {
		t.Errorf("question %q, passage %q", ex[0].Query, ex[0].Passage)
	}
}
