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
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"strings"

	mimfile "github.com/gsoultan/mimir-model"

	"github.com/gsoultan/mimir/io/mim"
	"github.com/gsoultan/mimir/nn"
	"github.com/gsoultan/mimir/nn/loss"
	"github.com/gsoultan/mimir/optim"
	"github.com/gsoultan/mimir/tensor"
	"github.com/gsoultan/mimir/text"
)

// Example is what a search model is taught from: a question and a
// passage that answers it.
type Example struct {
	Query, Passage string
}

// TeachOptions say how Teach builds and teaches a model. The zero value
// teaches an embedding model of BERT-mini's shape.
type TeachOptions struct {
	// Reranker teaches a re-ranker, which reads a question and a passage
	// together and scores the pair, in place of an embedding model.
	Reranker bool
	// Shape is the encoder's; zero is BERT-mini's (256 numbers, 4 layers
	// of 4 heads). Its MaxLen and Types are set from Context.
	Shape text.BERTConfig
	// Vocab is the most tokens the vocabulary built from the texts holds;
	// 0 is 8,000.
	Vocab int
	// Context is the most tokens a text, or a pair, is read to; 0 is 128.
	Context int
	// Epochs is how many times it passes over the examples; 0 is 10.
	Epochs int
	// Batch is how many examples each step learns from; 0 is 32. An
	// embedding model learns that each question's passage is closer to it
	// than the other passages of its batch, so a larger batch teaches
	// more each step.
	Batch int
	// LR is AdamW's learning rate; 0 is 5e-4.
	LR float64
	// Temperature divides an embedding model's similarities before the
	// softmax over a batch's passages; 0 is 0.05.
	Temperature float64
	// Negatives is how many passages of other questions a re-ranker is
	// shown with each question, as ones that don't answer it; 0 is 3.
	Negatives int
	// Seed makes the weights and the order of the examples the same each
	// time.
	Seed uint64
	// Texts are more texts the vocabulary is built from, such as the
	// passages no question was written for.
	Texts []string
	// Progress, when set, is told the mean loss of each epoch as it ends.
	Progress func(epoch, epochs int, loss float64)
}

func (o TeachOptions) withDefaults() TeachOptions {
	if o.Shape.Dim == 0 {
		o.Shape = text.BERTMini
	}
	o.Shape.Dropout = 0
	if o.Shape.LayerEps == 0 {
		o.Shape.LayerEps = 1e-12
	}
	if o.Vocab <= 0 {
		o.Vocab = 8000
	}
	if o.Context <= 0 {
		o.Context = 128
	}
	o.Shape.MaxLen, o.Shape.Types = o.Context, 1
	if o.Epochs <= 0 {
		o.Epochs = 10
	}
	if o.Batch <= 0 {
		o.Batch = 32
	}
	if o.LR <= 0 {
		o.LR = 5e-4
	}
	if o.Temperature <= 0 {
		o.Temperature = 0.05
	}
	if o.Negatives <= 0 {
		o.Negatives = 3
	}
	return o
}

// ErrTooFew is returned when there are too few examples to teach from.
var ErrTooFew = errors.New("embed: too few examples to teach from")

// MinExamples is the fewest examples Teach learns from.
const MinExamples = 8

// Teach builds a text encoder from scratch, with a vocabulary made from
// the examples' own words, teaches it from the examples and writes it to
// w as a Mimir Model file that Load reads, as it reads one converted from
// Hugging Face. An embedding model learns, by a contrastive loss over each
// batch (InfoNCE, both ways), to put a question near its passage and away
// from the others; a re-ranker learns, by binary cross-entropy, to score a
// question with its passage above it with other questions' passages. It
// fails with ErrTooFew for fewer than MinExamples examples.
func Teach(ctx context.Context, w io.Writer, examples []Example, o TeachOptions) error {
	o = o.withDefaults()
	var ex []Example
	for _, e := range examples {
		if strings.TrimSpace(e.Query) != "" && strings.TrimSpace(e.Passage) != "" {
			ex = append(ex, e)
		}
	}
	if len(ex) < MinExamples {
		return fmt.Errorf("%w: %d, want at least %d", ErrTooFew, len(ex), MinExamples)
	}
	corpus := make([]string, 0, 2*len(ex)+len(o.Texts))
	for _, e := range ex {
		corpus = append(corpus, e.Query, e.Passage)
	}
	corpus = append(corpus, o.Texts...)
	tok := text.NewTokenizer(text.BuildVocab(corpus, o.Vocab))
	classes := 1
	b, err := text.NewBERT(o.Shape, tok.Size(), classes)
	if err != nil {
		return fmt.Errorf("embed: teach: %w", err)
	}
	b.PadID = tok.PadID()
	for _, l := range b.Layers {
		l.Activation = gelu // the exact GELU, as Load runs
	}
	t := &teacher{o: o, tok: tok, b: b, rng: rand.New(rand.NewPCG(o.Seed, 0x5eed))}
	params := nn.Parameters(b)
	if !o.Reranker {
		// An embedding model has no use for the pooler or the head.
		params = params[:0]
		skip := map[*tensor.Param]bool{b.Pooler.Weight: true, b.Pooler.Bias: true, b.Head.Weight: true, b.Head.Bias: true}
		for _, p := range nn.Parameters(b) {
			if !skip[p] {
				params = append(params, p)
			}
		}
	}
	opt := optim.AdamW(params, optim.LR(o.LR), optim.ClipNorm(1))
	nn.Train(b)
	for epoch := range o.Epochs {
		order := t.rng.Perm(len(ex))
		var sum float64
		steps := 0
		for start := 0; start < len(order); start += o.Batch {
			if err := ctx.Err(); err != nil {
				return err
			}
			end := min(len(order), start+o.Batch)
			if end-start < 2 {
				break // a batch of one has nothing to tell apart
			}
			part := make([]Example, 0, end-start)
			for _, i := range order[start:end] {
				part = append(part, ex[i])
			}
			var l *tensor.Tensor
			if o.Reranker {
				l = t.rankLoss(part, ex)
			} else {
				l = t.embedLoss(part)
			}
			if err := l.Backward(ctx); err != nil {
				return fmt.Errorf("embed: teach: %w", err)
			}
			if err := opt.Step(ctx); err != nil {
				return fmt.Errorf("embed: teach: %w", err)
			}
			for _, p := range nn.Parameters(b) {
				p.ZeroGrad()
			}
			v, err := l.Data[float32](ctx)
			if err != nil {
				return fmt.Errorf("embed: teach: %w", err)
			}
			if math.IsNaN(float64(v[0])) {
				return errors.New("embed: teach: the loss became NaN; try a smaller learning rate")
			}
			sum += float64(v[0])
			steps++
		}
		if o.Progress != nil && steps > 0 {
			o.Progress(epoch+1, o.Epochs, sum/float64(steps))
		}
	}
	nn.Eval(b)
	return t.save(ctx, w)
}

type teacher struct {
	o   TeachOptions
	tok *text.Tokenizer
	b   *text.BERT
	rng *rand.Rand
}

func (t *teacher) ids(s string) []int32 {
	toks := t.tok.Tokens(s)
	out := make([]int32, len(toks))
	for i, tok := range toks {
		out[i] = t.tok.ID(tok)
	}
	return out
}

// pad lays rows out as [len(rows), longest], padded with [PAD].
func (t *teacher) pad(rows [][]int32) *tensor.Tensor {
	s := 0
	for _, r := range rows {
		s = max(s, len(r))
	}
	flat := make([]int32, 0, len(rows)*s)
	for _, r := range rows {
		flat = append(flat, r...)
		for range s - len(r) {
			flat = append(flat, t.tok.PadID())
		}
	}
	return tensor.FromSlice(flat, len(rows), s)
}

// single frames a text as Load does: [CLS] text [SEP], cut to fit.
func (t *teacher) single(s string) []int32 {
	ids := t.ids(s)
	ids = ids[:min(len(ids), t.o.Context-2)]
	return append(append([]int32{t.tok.ID(text.Cls)}, ids...), t.tok.ID(text.Sep))
}

// pair frames a question and a passage as Load does: [CLS] q [SEP] p
// [SEP], the longer one cut first until they fit.
func (t *teacher) pair(q, p string) []int32 {
	a, b := t.ids(q), t.ids(p)
	for len(a)+len(b)+3 > t.o.Context {
		if len(a) > len(b) {
			a = a[:len(a)-1]
		} else {
			b = b[:len(b)-1]
		}
	}
	out := append([]int32{t.tok.ID(text.Cls)}, a...)
	out = append(out, t.tok.ID(text.Sep))
	return append(append(out, b...), t.tok.ID(text.Sep))
}

// embed returns the unit-length mean of each text's token vectors, as
// Load's model pools them, [len(texts), Dim].
func (t *teacher) embed(texts []string) *tensor.Tensor {
	rows := make([][]int32, len(texts))
	for i, s := range texts {
		rows[i] = t.single(s)
	}
	x := t.pad(rows)
	n, s := x.Shape()[0], x.Shape()[1]
	w := make([]float32, n*s)
	for i, r := range rows {
		for j := range r {
			w[i*s+j] = 1 / float32(len(r))
		}
	}
	z := t.b.Encode(x).Mul(tensor.FromSlice(w, n, s, 1)).Sum(1)
	norm := z.Mul(z).Sum(1).Add(tensor.Scalar[float32](1e-12)).Sqrt().Reshape(n, 1)
	return z.Div(norm)
}

// embedLoss is InfoNCE over the batch, both ways: each question's own
// passage against the batch's others, and each passage's own question.
func (t *teacher) embedLoss(part []Example) *tensor.Tensor {
	qs, ps := make([]string, len(part)), make([]string, len(part))
	for i, e := range part {
		qs[i], ps[i] = e.Query, e.Passage
	}
	q, p := t.embed(qs), t.embed(ps)
	logits := q.MatMulT(p).Mul(tensor.Scalar(float32(1 / t.o.Temperature)))
	target := tensor.Arange[int32](0, int32(len(part)), 1)
	half := tensor.Scalar[float32](0.5)
	return loss.CrossEntropy(logits, target).Add(loss.CrossEntropy(logits.Transpose(0, 1), target)).Mul(half)
}

// rankLoss is, for each question with its passage and Negatives
// passages of other questions, the cross-entropy of a softmax over them
// that should pick its own passage, which teaches the order quickly, plus
// the binary cross-entropy of each pair, which keeps a score's sigmoid a
// chance that the passage answers.
func (t *teacher) rankLoss(part, all []Example) *tensor.Tensor {
	k := t.o.Negatives + 1
	rows := make([][]int32, 0, len(part)*k)
	labels := make([]float32, 0, len(part)*k)
	for _, e := range part {
		rows = append(rows, t.pair(e.Query, e.Passage))
		labels = append(labels, 1)
		for range t.o.Negatives {
			// A passage of another question; one that happens to be the
			// same passage isn't a wrong answer. With none found, the
			// slot is the question with an empty passage.
			p := ""
			for try := 0; try < 8; try++ {
				if other := all[t.rng.IntN(len(all))]; other.Passage != e.Passage {
					p = other.Passage
					break
				}
			}
			rows = append(rows, t.pair(e.Query, p))
			labels = append(labels, 0)
		}
	}
	logits := t.b.Forward(t.pad(rows))
	list := loss.CrossEntropy(logits.Reshape(len(part), k), tensor.Zeros(tensor.Int32, len(part)))
	pairs := loss.BCEWithLogits(logits.Reshape(len(rows)), tensor.FromSlice(labels, len(labels)))
	return list.Add(pairs)
}

// save writes the model with the names and metadata of a BERT converted
// from Hugging Face, which Load reads.
func (t *teacher) save(ctx context.Context, w io.Writer) error {
	b, c := t.b, t.o.Shape
	d := c.Dim
	ts := map[string]*tensor.Tensor{
		"embeddings.word_embeddings.weight":       b.Words.Weight.Value(),
		"embeddings.position_embeddings.weight":   b.Positions.Weight.Value(),
		"embeddings.token_type_embeddings.weight": b.Types.Weight.Value(),
		"embeddings.LayerNorm.weight":             b.Norm.Weight.Value(),
		"embeddings.LayerNorm.bias":               b.Norm.Bias.Value(),
	}
	linear := func(name string, l *nn.Linear) {
		ts[name+".weight"], ts[name+".bias"] = l.Weight.Value(), l.Bias.Value()
	}
	norm := func(name string, l *nn.LayerNorm) {
		ts[name+".weight"], ts[name+".bias"] = l.Weight.Value(), l.Bias.Value()
	}
	for i, l := range b.Layers {
		p := fmt.Sprintf("encoder.layer.%d.", i)
		in, bias := l.SelfAttn.InProjWeight.Value(), l.SelfAttn.InProjBias.Value()
		for j, name := range []string{"query", "key", "value"} {
			ts[p+"attention.self."+name+".weight"] = in.Shrink([][2]int{{j * d, (j + 1) * d}, {0, d}})
			ts[p+"attention.self."+name+".bias"] = bias.Shrink([][2]int{{j * d, (j + 1) * d}})
		}
		linear(p+"attention.output.dense", l.SelfAttn.OutProj)
		norm(p+"attention.output.LayerNorm", l.Norm1)
		linear(p+"intermediate.dense", l.Linear1)
		linear(p+"output.dense", l.Linear2)
		norm(p+"output.LayerNorm", l.Norm2)
	}
	pooling := Mean
	if t.o.Reranker {
		pooling = Rank
		linear("pooler.dense", b.Pooler)
		linear("classifier", b.Head)
	}
	md := mimfile.Metadata{
		"general.architecture":              "bert",
		"general.name":                      "taught from scratch",
		"bert.embedding_length":             int64(d),
		"bert.block_count":                  int64(c.Depth),
		"bert.attention.head_count":         int64(c.Heads),
		"bert.feed_forward_length":          int64(c.Hidden),
		"bert.context_length":               int64(c.MaxLen),
		"bert.token_type_count":             int64(1),
		"bert.pooling_type":                 int64(pooling),
		"bert.attention.layer_norm_epsilon": c.LayerEps,
		"tokenizer.ggml.model":              "bert",
		"tokenizer.ggml.tokens":             t.tok.Vocab(),
		"tokenizer.ggml.lowercase":          !t.tok.Cased,
	}
	return mim.WriteTensors(ctx, w, ts, &mim.SaveOptions{Metadata: md})
}

// SelfExamples makes examples from passages alone, for a collection no
// questions were written for: each passage of at least 8 words gives a
// question of a run of its words, about a sixth of them, and itself
// without that run as the answer (the inverse cloze task of Lee et al.,
// 2019). Shorter passages are left out.
func SelfExamples(passages []string, seed uint64) []Example {
	r := rand.New(rand.NewPCG(seed, 0xc102e))
	var out []Example
	for _, p := range passages {
		words := strings.Fields(p)
		if len(words) < 8 {
			continue
		}
		n := max(3, min(len(words)/6, 32))
		at := r.IntN(len(words) - n + 1)
		q := strings.Join(words[at:at+n], " ")
		rest := append(append([]string{}, words[:at]...), words[at+n:]...)
		out = append(out, Example{Query: q, Passage: strings.Join(rest, " ")})
	}
	return out
}
