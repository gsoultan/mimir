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
	"context"
	"encoding/json"
	"errors"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/gsoultan/mimir/io/mim"
	"github.com/gsoultan/mimir/tensor"
	"github.com/gsoultan/mimir/text/embed"
)

func load(t *testing.T, path string) *embed.Model {
	t.Helper()
	f, err := mim.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { f.Close() })
	md, err := f.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	if !embed.IsEncoder(md) {
		t.Fatalf("%s isn't an encoder", path)
	}
	m, err := embed.Load(f, md, tensor.DefaultDevice())
	if err != nil {
		t.Fatal(err)
	}
	return m
}

// readRef reads what Hugging Face Transformers answered for the tiny
// models make.py wrote.
func readRef(t *testing.T) (texts []string, pairs [][2]string, models map[string]map[string]json.RawMessage) {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("testdata", "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(b, &raw); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw["texts"], &texts); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw["pairs"], &pairs); err != nil {
		t.Fatal(err)
	}
	models = map[string]map[string]json.RawMessage{}
	for k, v := range raw {
		if k == "texts" || k == "pairs" {
			continue
		}
		var m map[string]json.RawMessage
		if err := json.Unmarshal(v, &m); err != nil {
			t.Fatal(err)
		}
		models[k] = m
	}
	return texts, pairs, models
}

func field[T any](t *testing.T, m map[string]json.RawMessage, key string) T {
	t.Helper()
	var v T
	if err := json.Unmarshal(m[key], &v); err != nil {
		t.Fatalf("%s: %v", key, err)
	}
	return v
}

func near(t *testing.T, what string, got, want []float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d numbers, want %d", what, len(got), len(want))
	}
	for i := range got {
		if d := math.Abs(float64(got[i] - want[i])); d > tol {
			t.Fatalf("%s[%d] = %v, want %v (off by %.2g)", what, i, got[i], want[i], d)
		}
	}
}

// TestMatchesTransformers checks the tiny BERT, XLM-RoBERTa and Nomic
// BERT encoders and the re-rankers in testdata against Hugging Face
// Transformers (and, for Nomic BERT, Nomic's model code written out in
// make.py): the tokens, both poolings and the re-rankers' scores.
func TestMatchesTransformers(t *testing.T) {
	texts, pairs, models := readRef(t)
	ctx := context.Background()
	for _, name := range []string{"bert", "xlmr", "nomic"} {
		t.Run(name, func(t *testing.T) {
			ref := models[name]
			m := load(t, filepath.Join("testdata", name+".mim"))
			ids := field[[][]int32](t, ref, "ids")
			for i, text := range texts {
				if got := m.Tokens(text); got != len(ids[i])-2 {
					t.Errorf("%q: %d tokens, want %d", text, got, len(ids[i])-2)
				}
			}
			for _, pool := range []embed.Pooling{embed.CLS, embed.Mean} {
				m.Config.Pooling = pool
				got, err := m.Embed(ctx, texts, "")
				if err != nil {
					t.Fatal(err)
				}
				want := field[[][]float32](t, ref, pool.String())
				for i := range texts {
					near(t, pool.String()+" "+texts[i], got[i], want[i], 2e-5)
				}
			}
			// One at a time, without the others' padding, gives the same.
			one, err := m.Embed(ctx, texts[:1], "")
			if err != nil {
				t.Fatal(err)
			}
			near(t, "alone", one[0], field[[][]float32](t, ref, "mean")[0], 2e-5)
		})
		if models[name+"_rank"] == nil {
			continue
		}
		t.Run(name+"_rank", func(t *testing.T) {
			ref := models[name+"_rank"]
			m := load(t, filepath.Join("testdata", name+"_rank.mim"))
			if !m.Reranker() {
				t.Fatal("not a re-ranker")
			}
			want := field[[]float64](t, ref, "scores")
			for i, p := range pairs {
				got, err := m.Rank(ctx, p[0], []string{p[1]})
				if err != nil {
					t.Fatal(err)
				}
				if math.Abs(got[0]-want[i]) > 1e-4 {
					t.Errorf("%q, %q scores %v, want %v", p[0], p[1], got[0], want[i])
				}
			}
			if _, err := m.Embed(ctx, texts, ""); !errors.Is(err, errors.ErrUnsupported) {
				t.Errorf("a re-ranker embedded: %v", err)
			}
		})
	}
}

// TestPrompts checks that queries and documents get the model's prompts.
func TestPrompts(t *testing.T) {
	m := load(t, filepath.Join("testdata", "xlmr.mim"))
	if m.Config.QueryPrompt != "query: " || m.Config.DocumentPrompt != "passage: " || m.Config.Pooling != embed.Mean {
		t.Fatalf("config %+v", m.Config)
	}
	ctx := context.Background()
	q, err := m.EmbedQueries(ctx, []string{"where is my order?"})
	if err != nil {
		t.Fatal(err)
	}
	same, err := m.Embed(ctx, []string{"query: where is my order?"}, "")
	if err != nil {
		t.Fatal(err)
	}
	near(t, "query", q[0], same[0], 1e-6)
	d, err := m.EmbedDocuments(ctx, []string{"where is my order?"})
	if err != nil {
		t.Fatal(err)
	}
	if slices.Equal(d[0], q[0]) {
		t.Error("a document embeds as the same text asked")
	}
}

// TestLongText checks that a text longer than the context is cut rather
// than refused, and a batch longer than one run is whole.
func TestLongText(t *testing.T) {
	m := load(t, filepath.Join("testdata", "bert.mim"))
	long := strings.Repeat("where is my order? ", 100)
	texts := make([]string, 40)
	for i := range texts {
		texts[i] = long[:20+i*30]
	}
	got, err := m.EmbedDocuments(context.Background(), texts)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != len(texts) {
		t.Fatalf("%d embeddings of %d texts", len(got), len(texts))
	}
	for _, v := range got {
		var s float64
		for _, x := range v {
			s += float64(x) * float64(x)
		}
		if math.Abs(s-1) > 1e-4 || len(v) != m.Width() {
			t.Fatalf("an embedding of %d numbers and length² %v", len(v), s)
		}
	}
	r := load(t, filepath.Join("testdata", "bert_rank.mim"))
	if _, err := r.Rank(context.Background(), long, []string{long, "where"}); err != nil {
		t.Fatal(err)
	}
}

// TestRealModel checks a real embedding model, when MIMIR_EMBED names its
// .mim file: the first of the texts in MIMIR_EMBED_TEXTS, separated by
// |, is a question, and the second must be the passage that answers it
// best. With MIMIR_RERANK naming a re-ranker, it checks that too.
func TestRealModel(t *testing.T) {
	path := os.Getenv("MIMIR_EMBED")
	if path == "" {
		t.Skip("MIMIR_EMBED is not set")
	}
	texts := strings.Split(os.Getenv("MIMIR_EMBED_TEXTS"), "|")
	if len(texts) < 3 {
		texts = []string{"How long does delivery take?", "Orders arrive within three to five working days.",
			"Our office is closed on public holidays.", "You can pay by card or bank transfer."}
	}
	ctx := context.Background()
	m := load(t, path)
	q, err := m.EmbedQueries(ctx, texts[:1])
	if err != nil {
		t.Fatal(err)
	}
	d, err := m.EmbedDocuments(ctx, texts[1:])
	if err != nil {
		t.Fatal(err)
	}
	if dump := os.Getenv("MIMIR_EMBED_DUMP"); dump != "" {
		b, _ := json.Marshal(map[string]any{"query": q[0], "documents": d})
		os.WriteFile(dump, b, 0o644)
	}
	sims := make([]float64, len(d))
	for i, v := range d {
		for k := range v {
			sims[i] += float64(v[k]) * float64(q[0][k])
		}
	}
	t.Logf("similarities %.4f", sims)
	if slices.Index(sims, slices.Max(sims)) != 0 {
		t.Errorf("%q isn't the best match", texts[1])
	}
	if rp := os.Getenv("MIMIR_RERANK"); rp != "" {
		r := load(t, rp)
		sc, err := r.Rank(ctx, texts[0], texts[1:])
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("re-ranker scores %.4f", sc)
		if slices.Index(sc, slices.Max(sc)) != 0 {
			t.Errorf("the re-ranker doesn't put %q first", texts[1])
		}
	}
}

// TestReadConfigRefuses checks that hyperparameters that can't be run
// are refused with ErrShape, and other architectures as unsupported.
func TestReadConfigRefuses(t *testing.T) {
	f, err := mim.Open(filepath.Join("testdata", "bert.mim"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	md, err := f.Metadata()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := embed.ReadConfig(md); err != nil {
		t.Fatal(err)
	}
	for key, v := range map[string]any{
		"bert.pooling_type":         int64(3),
		"bert.attention.head_count": int64(5),
		"bert.block_count":          int64(0),
		"bert.embedding_length":     "wide",
	} {
		bad := maps.Clone(md)
		bad[key] = v
		if _, err := embed.ReadConfig(bad); !errors.Is(err, tensor.ErrShape) {
			t.Errorf("%s = %v: %v", key, v, err)
		}
	}
	bad := maps.Clone(md)
	bad["general.architecture"] = "llama"
	if _, err := embed.ReadConfig(bad); !errors.Is(err, errors.ErrUnsupported) {
		t.Errorf("llama: %v", err)
	}
	bad = maps.Clone(md)
	bad["tokenizer.ggml.model"] = "gpt2"
	if _, err := embed.Load(f, bad, tensor.DefaultDevice()); err == nil {
		t.Error("loaded with a gpt2 tokenizer")
	}
}
