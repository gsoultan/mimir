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

package llm

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"strings"

	mimfile "github.com/gsoultan/mimir-model"
	"github.com/gsoultan/mimir-model/tokenizer"

	"github.com/gsoultan/mimir/io/mim"
	"github.com/gsoultan/mimir/nn"
	"github.com/gsoultan/mimir/optim"
	"github.com/gsoultan/mimir/tensor"
	"github.com/gsoultan/mimir/text"
)

// TeachOptions shape a language model that Teach builds from scratch and
// say how it learns. The zero value is a model of about 5 million
// parameters, small enough to learn on one machine from a few megabytes of
// text.
type TeachOptions struct {
	// Embed, Layers, Heads and Hidden shape the decoder: each token's
	// vector, the blocks, the attention heads of each, and the width of
	// its feed-forward layer. 0 is 256, 4, 4 and 688.
	Embed, Layers, Heads, Hidden int
	// Context is the most tokens it reads at once, and the length of the
	// pieces it learns from; 0 is 256.
	Context int
	// Vocab is the most tokens of the vocabulary learned from the texts;
	// 0 is 4,000.
	Vocab int
	// Epochs is how many times it passes over the texts; 0 is 10. Batch
	// is how many pieces each step learns from; 0 is 16. LR is AdamW's
	// peak learning rate, reached after a warm-up and then lowered along
	// a cosine; 0 is 1e-3.
	Epochs, Batch int
	LR            float64
	// Steps, when set, caps the steps in all, whatever Epochs says.
	Steps int
	// Seed makes the weights and the order of the pieces the same each
	// time.
	Seed uint64
	// Held are texts it doesn't learn from, to score it on once it has
	// learned.
	Held []string
	// Progress, when set, is told the mean loss of each epoch as it ends.
	Progress func(epoch, epochs int, loss float64)
}

func (o TeachOptions) withDefaults() TeachOptions {
	def := func(v *int, d int) {
		if *v <= 0 {
			*v = d
		}
	}
	def(&o.Embed, 256)
	def(&o.Layers, 4)
	def(&o.Heads, 4)
	def(&o.Hidden, 688)
	def(&o.Context, 256)
	def(&o.Vocab, 4000)
	def(&o.Epochs, 10)
	def(&o.Batch, 16)
	if o.LR <= 0 {
		o.LR = 1e-3
	}
	return o
}

// Taught is how a model Teach built did.
type Taught struct {
	// Loss is the mean cross-entropy per token of the last epoch, and
	// HeldLoss and HeldRight that of the held texts and the share of their
	// tokens it guessed right; both 0 with no held texts.
	Loss, HeldLoss, HeldRight float64
	// Tokens is how many tokens it learned from, and Steps how many steps.
	Tokens, Steps int
}

// ErrTooLittle is returned for too little text to teach a model from.
var ErrTooLittle = errors.New("llm: too little text to teach a language model from")

// Teach builds a Llama-shaped decoder from scratch, with a SentencePiece
// vocabulary learned from the texts (text.LearnPieces), teaches it to
// write each next token of the texts, and writes it to w as a Mimir Model
// file of weights and metadata named as a GGUF file names them: Load reads
// it, and a converter that builds a GGUF model's forward pass builds this
// one's. Each text is one document: it starts with <s> and ends with </s>.
// It fails with ErrTooLittle when the texts make fewer than two pieces of
// Context tokens.
func Teach(ctx context.Context, w io.Writer, texts []string, o TeachOptions) (Taught, error) {
	o = o.withDefaults()
	if o.Embed%o.Heads != 0 || (o.Embed/o.Heads)%2 != 0 {
		return Taught{}, fmt.Errorf("llm: teach: %d features in %d heads: %w", o.Embed, o.Heads, tensor.ErrShape)
	}
	var kept []string
	for _, t := range texts {
		if strings.TrimSpace(t) != "" {
			kept = append(kept, t)
		}
	}
	pieces := text.LearnPieces(kept, o.Vocab)
	md := teachMetadata(o, pieces)
	tok, err := tokenizer.New(md)
	if err != nil {
		return Taught{}, fmt.Errorf("llm: teach: %w", err)
	}
	stream := func(texts []string) []int32 {
		var s []int32
		for _, t := range texts {
			s = append(s, tok.Encode(t, true)...)
			s = append(s, tok.EOS())
		}
		return s
	}
	cut := func(s []int32) [][]int32 {
		var out [][]int32
		for i := 0; i+1 < len(s); i += o.Context {
			if p := s[i:min(len(s), i+o.Context+1)]; len(p) >= 2 {
				out = append(out, p)
			}
		}
		return out
	}
	all := stream(kept)
	learn := cut(all)
	if len(learn) < 2 {
		return Taught{}, fmt.Errorf("%w: %d tokens", ErrTooLittle, len(all))
	}
	m, err := freshModel(o, md, len(pieces.Tokens))
	if err != nil {
		return Taught{}, err
	}
	params := m.Params()
	opt := optim.AdamW(params, optim.LR(o.LR), optim.WeightDecay(0.1), optim.Betas(0.9, 0.95), optim.ClipNorm(1))
	rng := rand.New(rand.NewPCG(o.Seed, 0x11a))
	perEpoch := (len(learn) + o.Batch - 1) / o.Batch
	total := perEpoch * o.Epochs
	if o.Steps > 0 {
		total = min(total, o.Steps)
	}
	warm := max(1, min(100, total/10))
	got := Taught{Tokens: len(all)}
	epochs := (total + perEpoch - 1) / perEpoch
	for epoch := range epochs {
		order := rng.Perm(len(learn))
		var sum float64
		n := 0
		for start := 0; start < len(order) && got.Steps < total; start += o.Batch {
			if err := ctx.Err(); err != nil {
				return Taught{}, err
			}
			// Warm up, then follow a cosine down to a tenth.
			lr := o.LR * float64(got.Steps+1) / float64(warm)
			if got.Steps >= warm {
				f := float64(got.Steps-warm) / float64(max(1, total-warm))
				lr = o.LR * (0.1 + 0.9*0.5*(1+math.Cos(math.Pi*f)))
			}
			opt.SetLR(lr)
			var seqs [][]int32
			var masks [][]bool
			for _, i := range order[start:min(len(order), start+o.Batch)] {
				seqs = append(seqs, learn[i])
				mask := make([]bool, len(learn[i]))
				for j := range mask {
					mask[j] = true
				}
				masks = append(masks, mask)
			}
			l := m.Loss(seqs, masks)
			if err := l.Backward(ctx); err != nil {
				return Taught{}, fmt.Errorf("llm: teach: %w", err)
			}
			if err := opt.Step(ctx); err != nil {
				return Taught{}, fmt.Errorf("llm: teach: %w", err)
			}
			opt.ZeroGrad()
			v, err := l.Item[float32](ctx)
			if err != nil {
				return Taught{}, fmt.Errorf("llm: teach: %w", err)
			}
			if math.IsNaN(float64(v)) {
				return Taught{}, errors.New("llm: teach: the loss became NaN; try a smaller learning rate")
			}
			sum += float64(v)
			n++
			got.Steps++
		}
		if n > 0 {
			got.Loss = sum / float64(n)
		}
		if o.Progress != nil {
			o.Progress(epoch+1, epochs, got.Loss)
		}
	}
	if held := cut(stream(o.Held)); len(held) > 0 {
		var loss float64
		right, count := 0, 0
		for _, s := range held {
			mask := make([]bool, len(s))
			for j := range mask {
				mask[j] = true
			}
			l, r, c, err := m.Score(ctx, [][]int32{s}, [][]bool{mask})
			if err != nil {
				return Taught{}, fmt.Errorf("llm: teach: %w", err)
			}
			loss += l * float64(c)
			right += r
			count += c
		}
		got.HeldLoss, got.HeldRight = loss/float64(max(count, 1)), float64(right)/float64(max(count, 1))
	}
	return got, m.writeGGUFNamed(ctx, w, md)
}

// teachMetadata is the metadata of a model Teach builds, as a GGUF file
// of a Llama model holds it.
func teachMetadata(o TeachOptions, p text.Pieces) mimfile.Metadata {
	return mimfile.Metadata{
		"general.architecture":                   "llama",
		"general.name":                           "taught from scratch",
		"llama.context_length":                   int64(o.Context),
		"llama.embedding_length":                 int64(o.Embed),
		"llama.feed_forward_length":              int64(o.Hidden),
		"llama.block_count":                      int64(o.Layers),
		"llama.attention.head_count":             int64(o.Heads),
		"llama.attention.head_count_kv":          int64(o.Heads),
		"llama.rope.dimension_count":             int64(o.Embed / o.Heads),
		"llama.rope.freq_base":                   10000.0,
		"llama.attention.layer_norm_rms_epsilon": 1e-5,
		"llama.vocab_size":                       int64(len(p.Tokens)),
		"tokenizer.ggml.model":                   "llama",
		"tokenizer.ggml.tokens":                  p.Tokens,
		"tokenizer.ggml.scores":                  p.Scores,
		"tokenizer.ggml.token_type":              p.Types,
		"tokenizer.ggml.unknown_token_id":        int64(text.PieceUnk),
		"tokenizer.ggml.bos_token_id":            int64(text.PieceBOS),
		"tokenizer.ggml.eos_token_id":            int64(text.PieceEOS),
		"tokenizer.ggml.add_bos_token":           true,
		"tokenizer.ggml.add_space_prefix":        true,
	}
}

// ggufNames returns m's weights by the names a GGUF file gives them.
func (m *Model) ggufNames() map[string]*tensor.Tensor {
	ts := map[string]*tensor.Tensor{
		"token_embd.weight":  m.Embed.Weight.Value(),
		"output_norm.weight": m.Norm.Weight.Value(),
	}
	if m.Output.Weight != m.Embed.Weight {
		ts["output.weight"] = m.Output.Weight.Value()
	}
	for i, b := range m.Blocks {
		p := fmt.Sprintf("blk.%d.", i)
		ts[p+"attn_norm.weight"] = b.AttnNorm.Weight.Value()
		ts[p+"ffn_norm.weight"] = b.MLPNorm.Weight.Value()
		for j, proj := range b.projections() {
			l := linearOf(*proj)
			ts[p+Projections[j]+".weight"] = l.Weight.Value()
			if l.Bias != nil {
				ts[p+Projections[j]+".bias"] = l.Bias.Value()
			}
		}
	}
	return ts
}

// writeGGUFNamed writes m's weights, as float32, and md to w.
func (m *Model) writeGGUFNamed(ctx context.Context, w io.Writer, md mimfile.Metadata) error {
	ts := m.ggufNames()
	for k, v := range ts {
		ts[k] = v.Cast(tensor.Float32)
	}
	return mim.WriteTensors(ctx, w, ts, &mim.SaveOptions{Metadata: md})
}

// freshModel returns a model of o's shape with random weights, every one
// trainable: the embeddings and projections drawn from N(0, 0.02²), the
// last projection of each block's attention and MLP scaled down by the
// depth (as GPT-2 does), the norms one.
func freshModel(o TeachOptions, md mimfile.Metadata, vocab int) (*Model, error) {
	rng := rand.New(rand.NewPCG(o.Seed, 0xf2e5))
	normal := func(std float64, shape ...int) *tensor.Tensor {
		n := 1
		for _, d := range shape {
			n *= d
		}
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.NormFloat64() * std)
		}
		return tensor.FromSlice(v, shape...)
	}
	ones := func(n int) *tensor.Tensor { return tensor.Full(tensor.Float32, 1, n) }
	d, h := o.Embed, o.Hidden
	deep := 0.02 / math.Sqrt(2*float64(o.Layers))
	ts := map[string]*tensor.Tensor{
		"token_embd.weight":  normal(0.02, vocab, d),
		"output_norm.weight": ones(d),
		"output.weight":      normal(0.02, vocab, d),
	}
	for i := range o.Layers {
		p := fmt.Sprintf("blk.%d.", i)
		ts[p+"attn_norm.weight"], ts[p+"ffn_norm.weight"] = ones(d), ones(d)
		ts[p+"attn_q.weight"], ts[p+"attn_k.weight"], ts[p+"attn_v.weight"] = normal(0.02, d, d), normal(0.02, d, d), normal(0.02, d, d)
		ts[p+"attn_output.weight"] = normal(deep, d, d)
		ts[p+"ffn_gate.weight"], ts[p+"ffn_up.weight"] = normal(0.02, h, d), normal(0.02, h, d)
		ts[p+"ffn_down.weight"] = normal(deep, d, h)
	}
	var buf bytes.Buffer
	if err := mim.WriteTensors(context.Background(), &buf, ts, &mim.SaveOptions{Metadata: md}); err != nil {
		return nil, fmt.Errorf("llm: teach: %w", err)
	}
	f, err := mim.Parse(buf.Bytes())
	if err != nil {
		return nil, fmt.Errorf("llm: teach: %w", err)
	}
	defer f.Close()
	m, err := Load(f, md, tensor.DefaultDevice())
	if err != nil {
		return nil, err
	}
	// Load keeps a file's weights as they are; these learn.
	train := func(p **tensor.Param) { *p = tensor.NewParam((*p).Value()) }
	train(&m.Embed.Weight)
	train(&m.Norm.Weight)
	train(&m.Output.Weight)
	for _, b := range m.Blocks {
		for _, n := range b.norms() {
			train(&n.Weight)
		}
		for _, proj := range b.projections() {
			train(&linearOf(*proj).Weight)
		}
	}
	nn.Train(m)
	return m, nil
}
