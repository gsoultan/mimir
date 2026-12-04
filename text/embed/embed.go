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

// Package embed runs text encoders made for search: embedding models,
// which turn a text into a vector whose dot product with another's says
// how alike their meanings are (BGE, E5, GTE, MiniLM, Nomic Embed), and
// re-rankers, which read a question and a passage together and score how
// well the passage answers it (the MS MARCO cross-encoders, BGE
// Reranker).
//
// The models are read from Mimir Model (.mim) files that mim-import
// converts from a Hugging Face checkpoint. Their weights keep their
// Hugging Face names; their metadata names the architecture
// (general.architecture "bert" for BERT and XLM-RoBERTa, "nomic-bert" for
// Nomic BERT) and, under its prefix, the hyperparameters as GGUF names
// them:
//
//	context_length, embedding_length, feed_forward_length, block_count,
//	attention.head_count, attention.layer_norm_epsilon, token_type_count,
//	position_offset   the first position's id: 2 for XLM-RoBERTa, else 0
//	pooling_type      1 mean, 2 the first token's, 4 a re-ranker's score
//	query_prompt, document_prompt   text put before queries and documents,
//	                  such as E5's "query: " and "passage: "
//	rope.freq_base    for Nomic BERT, which turns positions rather than
//	                  adding them
//
// The tokenizer is under tokenizer.ggml: "bert" for WordPiece, with
// tokenizer.ggml.lowercase, or "t5" for SentencePiece Unigram, with
// tokenizer.ggml.scores, and the ids of the special tokens.
//
//	m, err := embed.Load(f, md, tensor.DefaultDevice())
//	q, err := m.EmbedQueries(ctx, []string{"where is my order?"})
//	d, err := m.EmbedDocuments(ctx, passages)
//	scores, err := reranker.Rank(ctx, "where is my order?", passages)
package embed

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"

	mimfile "github.com/gsoultan/mimir-model"

	"github.com/gsoultan/mimir/io/mim"
	"github.com/gsoultan/mimir/nn"
	"github.com/gsoultan/mimir/tensor"
)

// Pooling is how a text's token vectors become one, numbered as GGUF's
// pooling_type.
type Pooling int

const (
	Mean Pooling = 1 // the mean over the text's tokens
	CLS  Pooling = 2 // the first token's
	Rank Pooling = 4 // a re-ranker's: a score of a pair rather than a vector
)

func (p Pooling) String() string {
	switch p {
	case Mean:
		return "mean"
	case CLS:
		return "cls"
	case Rank:
		return "rank"
	}
	return fmt.Sprintf("Pooling(%d)", int(p))
}

// Config holds an encoder's hyperparameters.
type Config struct {
	Arch           string // "bert" or "nomic-bert"
	Dim            int    // each token's vector
	Layers         int
	Heads          int
	Hidden         int // the feed-forward width
	Context        int // the most tokens a text may have
	Types          int // token types; 2 for BERT, 1 for XLM-RoBERTa
	PositionOffset int
	Eps            float64
	Pooling        Pooling
	RopeBase       float64 // Nomic BERT's
	QueryPrompt    string
	DocumentPrompt string
}

func metaInt(md mimfile.Metadata, key string) (int64, bool) {
	switch v := md[key].(type) {
	case int64:
		return v, true
	case uint64:
		return int64(v), v <= math.MaxInt64
	case int32:
		return int64(v), true
	case uint32:
		return int64(v), true
	}
	return 0, false
}

func metaFloat(md mimfile.Metadata, key string) (float64, bool) {
	switch v := md[key].(type) {
	case float64:
		return v, true
	case float32:
		return float64(v), true
	}
	if n, ok := metaInt(md, key); ok {
		return float64(n), true
	}
	return 0, false
}

const (
	maxLayers = 1 << 8
	maxDim    = 1 << 16
)

// IsEncoder reports whether md, a Mimir Model file's metadata, describes
// a model this package runs.
func IsEncoder(md mimfile.Metadata) bool {
	switch arch, _ := md["general.architecture"].(string); arch {
	case "bert", "nomic-bert":
		return true
	}
	return false
}

// ReadConfig reads an encoder's hyperparameters from a file's metadata.
func ReadConfig(md mimfile.Metadata) (Config, error) {
	arch, _ := md["general.architecture"].(string)
	if !IsEncoder(md) {
		return Config{}, fmt.Errorf("embed: architecture %q, want bert or nomic-bert: %w", arch, errors.ErrUnsupported)
	}
	var errs []error
	get := func(key string, def int) int {
		key = arch + "." + key
		v, there := md[key]
		if !there {
			if def < 0 {
				errs = append(errs, fmt.Errorf("no %s", key))
			}
			return max(def, 0)
		}
		n, ok := metaInt(md, key)
		if !ok || n < 0 || n > 1<<24 {
			errs = append(errs, fmt.Errorf("%s = %v", key, v))
			return max(def, 0)
		}
		return int(n)
	}
	c := Config{
		Arch:           arch,
		Dim:            get("embedding_length", -1),
		Layers:         get("block_count", -1),
		Heads:          get("attention.head_count", -1),
		Hidden:         get("feed_forward_length", -1),
		Context:        get("context_length", 512),
		Types:          get("token_type_count", 2),
		PositionOffset: get("position_offset", 0),
		Eps:            1e-12,
		Pooling:        Pooling(get("pooling_type", int(CLS))),
		RopeBase:       1000,
	}
	if arch == "nomic-bert" && md[arch+".pooling_type"] == nil {
		c.Pooling = Mean
	}
	if x, ok := metaFloat(md, arch+".attention.layer_norm_epsilon"); ok {
		c.Eps = x
	}
	if x, ok := metaFloat(md, arch+".rope.freq_base"); ok {
		c.RopeBase = x
	}
	c.QueryPrompt, _ = md[arch+".query_prompt"].(string)
	c.DocumentPrompt, _ = md[arch+".document_prompt"].(string)
	switch {
	case c.Layers < 1 || c.Layers > maxLayers || c.Dim < 1 || c.Dim > maxDim || c.Hidden < 1 || c.Hidden > 4*maxDim ||
		c.Heads < 1 || c.Dim%c.Heads != 0:
		errs = append(errs, fmt.Errorf("%d layers of %d features in %d heads", c.Layers, c.Dim, c.Heads))
	case arch == "nomic-bert" && (c.Dim/c.Heads)%2 != 0:
		errs = append(errs, fmt.Errorf("heads of %d features can't turn in pairs", c.Dim/c.Heads))
	}
	if c.Context < 3 || c.Context > 1<<16 || c.Types > 1<<10 || c.PositionOffset > 1<<10 {
		errs = append(errs, fmt.Errorf("a context of %d, %d token types, positions from %d", c.Context, c.Types, c.PositionOffset))
	}
	if c.Pooling != Mean && c.Pooling != CLS && c.Pooling != Rank {
		errs = append(errs, fmt.Errorf("%s.pooling_type %d: want 1 (mean), 2 (cls) or 4 (rank)", arch, int(c.Pooling)))
	}
	if !(c.Eps > 0 && c.Eps < 1) || !(c.RopeBase > 1) {
		errs = append(errs, fmt.Errorf("layer norm epsilon %v, rope base %v", c.Eps, c.RopeBase))
	}
	if err := errors.Join(errs...); err != nil {
		return c, fmt.Errorf("embed: hyperparameters: %w: %w", err, tensor.ErrShape)
	}
	return c, nil
}

// layer is one post-norm encoder layer.
type layer struct {
	Q, K, V, O   *nn.Linear // BERT's; Nomic BERT has QKV
	QKV          *nn.Linear
	Norm1, Norm2 *nn.LayerNorm
	Up, Down     *nn.Linear
	Gate         *nn.Linear // Nomic BERT's SwiGLU
}

// Model is a loaded text encoder: an embedding model or a re-ranker.
type Model struct {
	Config Config
	tok    pieces
	sp     specials

	words, positions, types *tensor.Tensor
	norm                    *nn.LayerNorm
	layers                  []*layer
	rope                    *nn.RotaryEmbedding

	// A re-ranker's head: BERT's pooler then a classifier, or RoBERTa's
	// dense layer then its output.
	pool, score *nn.Linear
}

// Load reads the encoder in f, whose metadata is md, to dev. Weights
// stored in another float type than float32 are converted to it.
func Load(f *mim.Model, md mimfile.Metadata, dev tensor.Device) (*Model, error) {
	c, err := ReadConfig(md)
	if err != nil {
		return nil, err
	}
	tok, sp, err := newTokenizer(md)
	if err != nil {
		return nil, err
	}
	// The weights may sit under the model's name, as they do in a
	// checkpoint of a classifier: bert.embeddings..., roberta.embeddings...
	prefix := ""
	for _, n := range f.Names() {
		if i := strings.Index(n, "embeddings.word_embeddings.weight"); i >= 0 {
			prefix = n[:i]
			break
		}
	}
	var errs []error
	load := func(name string, shape ...int) *tensor.Tensor {
		w, err := f.Tensor(name)
		if err != nil {
			errs = append(errs, fmt.Errorf("embed: %w", err))
			return nil
		}
		if got := w.Shape(); shape != nil && !slices.Equal(got, shape) {
			errs = append(errs, fmt.Errorf("embed: %s of shape %v, want %v: %w", name, got, shape, tensor.ErrShape))
			return nil
		}
		w = w.To(dev)
		if w.DType() != tensor.Float32 {
			w = w.Cast(tensor.Float32)
			if err := tensor.Realize(context.Background(), w); err != nil {
				errs = append(errs, fmt.Errorf("embed: %s: %w", name, err))
				return nil
			}
		}
		return w
	}
	param := func(name string, shape ...int) *tensor.Param {
		if w := load(name, shape...); w != nil {
			return tensor.NewBuffer(w)
		}
		return nil
	}
	linear := func(name string, out, in int, bias bool) *nn.Linear {
		l := &nn.Linear{Weight: param(name+".weight", out, in)}
		if bias {
			l.Bias = param(name+".bias", out)
		}
		return l
	}
	norm := func(name string) *nn.LayerNorm {
		return &nn.LayerNorm{Weight: param(name+".weight", c.Dim), Bias: param(name+".bias", c.Dim), Eps: c.Eps}
	}
	d := c.Dim
	m := &Model{Config: c, tok: tok, sp: sp}
	m.words = load(prefix + "embeddings.word_embeddings.weight")
	if m.words != nil {
		if s := m.words.Shape(); len(s) != 2 || s[1] != d || s[0] < tok.size() {
			errs = append(errs, fmt.Errorf("embed: word embeddings of %v for %d tokens of %d features: %w", s, tok.size(), d, tensor.ErrShape))
		}
	}
	if c.Types > 0 {
		m.types = load(prefix+"embeddings.token_type_embeddings.weight", c.Types, d)
	}
	switch c.Arch {
	case "bert":
		m.positions = load(prefix+"embeddings.position_embeddings.weight", c.Context+c.PositionOffset, d)
		m.norm = norm(prefix + "embeddings.LayerNorm")
		for i := range c.Layers {
			p := fmt.Sprintf("%sencoder.layer.%d.", prefix, i)
			m.layers = append(m.layers, &layer{
				Q:     linear(p+"attention.self.query", d, d, true),
				K:     linear(p+"attention.self.key", d, d, true),
				V:     linear(p+"attention.self.value", d, d, true),
				O:     linear(p+"attention.output.dense", d, d, true),
				Norm1: norm(p + "attention.output.LayerNorm"),
				Up:    linear(p+"intermediate.dense", c.Hidden, d, true),
				Down:  linear(p+"output.dense", d, c.Hidden, true),
				Norm2: norm(p + "output.LayerNorm"),
			})
		}
	case "nomic-bert":
		m.norm = norm(prefix + "emb_ln")
		m.rope = nn.NewRotaryEmbedding(d/c.Heads, c.RopeBase)
		for i := range c.Layers {
			p := fmt.Sprintf("%sencoder.layers.%d.", prefix, i)
			m.layers = append(m.layers, &layer{
				QKV:   linear(p+"attn.Wqkv", 3*d, d, false),
				O:     linear(p+"attn.out_proj", d, d, false),
				Norm1: norm(p + "norm1"),
				Up:    linear(p+"mlp.fc11", c.Hidden, d, false),
				Gate:  linear(p+"mlp.fc12", c.Hidden, d, false),
				Down:  linear(p+"mlp.fc2", d, c.Hidden, false),
				Norm2: norm(p + "norm2"),
			})
		}
	}
	if c.Pooling == Rank {
		if has(f, "classifier.out_proj.weight") {
			m.pool = linear("classifier.dense", d, d, true)
			m.score = linear("classifier.out_proj", 1, d, true)
		} else {
			m.pool = linear(prefix+"pooler.dense", d, d, true)
			m.score = linear("classifier", 1, d, true)
		}
	}
	if err := errors.Join(errs...); err != nil {
		return nil, err
	}
	return m, nil
}

func has(f *mim.Model, name string) bool { return slices.Contains(f.Names(), name) }

// Reranker reports whether the model scores pairs (Rank) rather than
// embedding texts.
func (m *Model) Reranker() bool { return m.Config.Pooling == Rank }

// Width returns the length of the model's embeddings.
func (m *Model) Width() int { return m.Config.Dim }

// MaxTokens returns the most tokens the model reads of a text, or of a
// pair, with its special tokens; the rest is left out.
func (m *Model) MaxTokens() int { return m.Config.Context }

// Tokens returns the number of tokens text is, without special tokens.
func (m *Model) Tokens(text string) int { return len(m.tok.ids(text)) }

// row is one input: token ids and their types.
type row struct {
	ids, types []int32
}

// single frames a text: [CLS] text [SEP], cut to fit.
func (m *Model) single(text string) row {
	ids := m.tok.ids(text)
	ids = ids[:min(len(ids), m.Config.Context-2)]
	out := make([]int32, 0, len(ids)+2)
	out = append(append(append(out, m.sp.cls), ids...), m.sp.sep)
	return row{ids: out, types: make([]int32, len(out))}
}

// pair frames a question and a passage: [CLS] q [SEP] p [SEP], or
// <s> q </s></s> p </s>, the longer one cut first until they fit.
func (m *Model) pair(q, p string) row {
	a, b := m.tok.ids(q), m.tok.ids(p)
	special := 3
	if m.sp.doubleSep {
		special = 4
	}
	for len(a)+len(b)+special > m.Config.Context {
		if len(a) > len(b) {
			a = a[:len(a)-1]
		} else {
			b = b[:len(b)-1]
		}
	}
	ids := append([]int32{m.sp.cls}, a...)
	ids = append(ids, m.sp.sep)
	if m.sp.doubleSep {
		ids = append(ids, m.sp.sep)
	}
	first := len(ids)
	ids = append(append(ids, b...), m.sp.sep)
	types := make([]int32, len(ids))
	if m.Config.Types > 1 {
		for i := first; i < len(types); i++ {
			types[i] = 1
		}
	}
	return row{ids: ids, types: types}
}

// batch is how many texts run through the model at once.
const batch = 16

// encode runs rows, padded to the longest, through the encoder and
// returns each token's vector, [N, S, Dim], with the mask of real
// tokens, [N, S].
func (m *Model) encode(ctx context.Context, rows []row) (*tensor.Tensor, []float32, error) {
	c := m.Config
	n, s := len(rows), 0
	for _, r := range rows {
		s = max(s, len(r.ids))
	}
	ids, types, pos := make([]int32, n*s), make([]int32, n*s), make([]int32, n*s)
	keep := make([]float32, n*s)
	for i, r := range rows {
		for j := range s {
			k := i*s + j
			if j < len(r.ids) {
				ids[k], types[k], pos[k], keep[k] = r.ids[j], r.types[j], int32(c.PositionOffset+j), 1
			} else {
				ids[k], pos[k] = m.sp.pad, int32(max(c.PositionOffset-1, 0))
			}
		}
	}
	dev := m.words.Device()
	gather := func(table *tensor.Tensor, idx []int32) *tensor.Tensor {
		return (&nn.Embedding{Weight: tensor.NewBuffer(table)}).Forward(tensor.FromSlice(idx, n, s).To(dev))
	}
	x := gather(m.words, ids)
	if m.types != nil {
		x = x.Add(gather(m.types, types))
	}
	if m.positions != nil {
		x = x.Add(gather(m.positions, pos))
	}
	x = m.norm.Forward(x)
	mask := tensor.BoolMask(tensor.FromSlice(keep, n, 1, 1, s).To(dev))
	heads, hd := c.Heads, c.Dim/c.Heads
	split := func(y *tensor.Tensor) *tensor.Tensor { return y.Reshape(n, s, heads, hd).Transpose(1, 2) }
	var cos, sin *tensor.Tensor
	if m.rope != nil {
		cos, sin = m.rope.Turn(0, s, dev)
	}
	for _, l := range m.layers {
		var q, k, v *tensor.Tensor
		if l.QKV != nil {
			qkv := l.QKV.Forward(x)
			q = qkv.Shrink([][2]int{{0, n}, {0, s}, {0, c.Dim}})
			k = qkv.Shrink([][2]int{{0, n}, {0, s}, {c.Dim, 2 * c.Dim}})
			v = qkv.Shrink([][2]int{{0, n}, {0, s}, {2 * c.Dim, 3 * c.Dim}})
		} else {
			q, k, v = l.Q.Forward(x), l.K.Forward(x), l.V.Forward(x)
		}
		q, k, v = split(q), split(k), split(v)
		if m.rope != nil {
			q, k = m.rope.Rotate(q, cos, sin), m.rope.Rotate(k, cos, sin)
		}
		a := tensor.ScaledDotProductAttention(q, k, v, mask)
		a = a.Transpose(1, 2).Reshape(n, s, c.Dim)
		x = l.Norm1.Forward(x.Add(l.O.Forward(a)))
		var h *tensor.Tensor
		if l.Gate != nil {
			h = l.Up.Forward(x).Mul(l.Gate.Forward(x).SiLU())
		} else {
			h = gelu(l.Up.Forward(x))
		}
		x = l.Norm2.Forward(x.Add(l.Down.Forward(h)))
		if err := tensor.Realize(ctx, x); err != nil {
			return nil, nil, err
		}
	}
	return x, keep, nil
}

// gelu is the exact GELU, x·Φ(x).
func gelu(x *tensor.Tensor) *tensor.Tensor {
	return x.Mul(tensor.Scalar[float32](0.5)).Mul(x.Mul(tensor.Scalar[float32](math.Sqrt2 / 2)).Erf().Add(tensor.Scalar[float32](1)))
}

// EmbedQueries returns the unit-length embeddings of texts searched
// with, each after the model's query prompt.
func (m *Model) EmbedQueries(ctx context.Context, texts []string) ([][]float32, error) {
	return m.Embed(ctx, texts, m.Config.QueryPrompt)
}

// EmbedDocuments returns the unit-length embeddings of texts searched
// for, each after the model's document prompt.
func (m *Model) EmbedDocuments(ctx context.Context, texts []string) ([][]float32, error) {
	return m.Embed(ctx, texts, m.Config.DocumentPrompt)
}

// Embed returns the unit-length embeddings of texts, each after prompt,
// pooled as the model's Config says. Each text counts up to MaxTokens
// tokens; the rest is left out.
func (m *Model) Embed(ctx context.Context, texts []string, prompt string) ([][]float32, error) {
	if m.Reranker() {
		return nil, fmt.Errorf("embed: a re-ranker scores pairs rather than embedding texts: %w", errors.ErrUnsupported)
	}
	out := make([][]float32, 0, len(texts))
	for start := 0; start < len(texts); start += batch {
		part := texts[start:min(len(texts), start+batch)]
		rows := make([]row, len(part))
		for i, t := range part {
			rows[i] = m.single(prompt + t)
		}
		x, keep, err := m.encode(ctx, rows)
		if err != nil {
			return nil, err
		}
		n, s, d := x.Shape()[0], x.Shape()[1], x.Shape()[2]
		var pooled *tensor.Tensor
		switch m.Config.Pooling {
		case CLS:
			pooled = x.Shrink([][2]int{{0, n}, {0, 1}, {0, d}}).Reshape(n, d)
		default:
			w := make([]float32, n*s)
			for i := range n {
				var count float32
				for j := range s {
					count += keep[i*s+j]
				}
				for j := range s {
					w[i*s+j] = keep[i*s+j] / count
				}
			}
			pooled = x.Mul(tensor.FromSlice(w, n, s, 1).To(x.Device())).Sum(1)
		}
		vecs, err := unit(ctx, pooled, n, d)
		if err != nil {
			return nil, err
		}
		out = append(out, vecs...)
	}
	return out, nil
}

// Rank returns how well each passage answers query, by a re-ranker: a
// higher score is a better answer. The scores are the model's logits;
// Sigmoid turns one into a chance between 0 and 1.
func (m *Model) Rank(ctx context.Context, query string, passages []string) ([]float64, error) {
	if !m.Reranker() {
		return nil, fmt.Errorf("embed: an embedding model doesn't score pairs: %w", errors.ErrUnsupported)
	}
	out := make([]float64, 0, len(passages))
	for start := 0; start < len(passages); start += batch {
		part := passages[start:min(len(passages), start+batch)]
		rows := make([]row, len(part))
		for i, p := range part {
			rows[i] = m.pair(query, p)
		}
		x, _, err := m.encode(ctx, rows)
		if err != nil {
			return nil, err
		}
		n, d := x.Shape()[0], x.Shape()[2]
		first := x.Shrink([][2]int{{0, n}, {0, 1}, {0, d}}).Reshape(n, d)
		sc, err := m.score.Forward(m.pool.Forward(first).Tanh()).Data[float32](ctx)
		if err != nil {
			return nil, err
		}
		for _, v := range sc {
			out = append(out, float64(v))
		}
	}
	return out, nil
}

// Sigmoid maps a re-ranker's score to a chance between 0 and 1.
func Sigmoid(score float64) float64 { return 1 / (1 + math.Exp(-score)) }

// unit returns the rows of x, [n, d], scaled to unit length.
func unit(ctx context.Context, x *tensor.Tensor, n, d int) ([][]float32, error) {
	v, err := x.Data[float32](ctx)
	if err != nil {
		return nil, err
	}
	out := make([][]float32, n)
	for i := range n {
		row := slices.Clone(v[i*d : (i+1)*d])
		var s float64
		for _, a := range row {
			s += float64(a) * float64(a)
		}
		if s = math.Sqrt(s); s > 0 {
			for j := range row {
				row[j] = float32(float64(row[j]) / s)
			}
		}
		out[i] = row
	}
	return out, nil
}
