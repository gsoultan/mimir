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

package clip

import (
	"context"
	"errors"
	"fmt"
	"image"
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

// Pair is a photo and the words that say what is in it, which Teach
// learns to match.
type Pair struct {
	Image image.Image
	Text  string
}

// TeachOptions shape a CLIP model that Teach builds from scratch and say
// how it learns. The zero value is a small model, about 4 million
// parameters, that reads photos at 64×64 pixels.
type TeachOptions struct {
	// Vision and Text shape the two encoders; zero is 4 layers of 192
	// features in 3 heads, with a feed-forward width of 768.
	Vision, Text Tower
	// Projection is the features of the shared space; 0 is 128.
	Projection int
	// ImageSize and PatchSize are the photo's side and each patch's, in
	// pixels; 0 is 64 and 8.
	ImageSize, PatchSize int
	// Context is the most tokens of a text, with the start and end
	// tokens; 0 is 32. Vocab is the most tokens the vocabulary learned
	// from the texts holds; 0 is 4,000.
	Context, Vocab int
	// Epochs is how many times it passes over the pairs, Batch how many
	// pairs each step learns from, and LR AdamW's learning rate; 0 is 30,
	// 64 and 5e-4. Each photo is told apart from the batch's other texts,
	// and each text from its other photos, so a larger batch teaches
	// more each step.
	Epochs, Batch int
	LR            float64
	// Flip mirrors photos left to right at random as it learns, which
	// teaches more from fewer photos, unless the words say which side
	// things are on.
	Flip bool
	// Seed makes the weights and the order of the pairs the same each
	// time.
	Seed uint64
	// Progress, when set, is told the mean loss of each epoch as it ends.
	Progress func(epoch, epochs int, loss float64)
}

func (o TeachOptions) withDefaults() TeachOptions {
	tower := func(t *Tower) {
		if t.Embed == 0 {
			*t = Tower{Embed: 192, Layers: 4, Heads: 3, Hidden: 768}
		}
		if t.Eps == 0 {
			t.Eps = 1e-5
		}
		t.QuickGELU = true
	}
	tower(&o.Vision)
	tower(&o.Text)
	def := func(v *int, d int) {
		if *v <= 0 {
			*v = d
		}
	}
	def(&o.Projection, 128)
	def(&o.ImageSize, 64)
	def(&o.PatchSize, 8)
	def(&o.Context, 32)
	def(&o.Vocab, 4000)
	def(&o.Epochs, 30)
	def(&o.Batch, 64)
	if o.LR <= 0 {
		o.LR = 5e-4
	}
	return o
}

// MinPairs is the fewest pairs Teach learns from.
const MinPairs = 8

// ErrTooFew is returned when there are too few pairs to teach from.
var ErrTooFew = errors.New("clip: too few photos with words to teach from")

// Teach builds a CLIP model from scratch, with a vocabulary learned from
// the pairs' own words (LearnVocab), teaches it to match each photo with
// its words by CLIP's contrastive loss over each batch, and writes it to w
// as a Mimir Model file that Load reads, as it reads one converted from
// Hugging Face.
func Teach(ctx context.Context, w io.Writer, pairs []Pair, o TeachOptions) error {
	o = o.withDefaults()
	if o.ImageSize%o.PatchSize != 0 {
		return fmt.Errorf("clip: teach: photos of %d in patches of %d: %w", o.ImageSize, o.PatchSize, tensor.ErrShape)
	}
	var texts []string
	for _, p := range pairs {
		texts = append(texts, p.Text)
	}
	tokens, merges := LearnVocab(texts, o.Vocab)
	c := Config{
		Projection: o.Projection, Text: o.Text, Vision: o.Vision, Vocab: len(tokens), Context: o.Context,
		ImageSize: o.ImageSize, PatchSize: o.PatchSize, Resize: o.ImageSize,
		Mean: [3]float64{0.48145466, 0.4578275, 0.40821073}, Std: [3]float64{0.26862954, 0.26130258, 0.27577711},
	}
	md := teachMetadata(c, tokens, merges)
	tok, err := newTokenizer(md, c.Vocab, c.Context)
	if err != nil {
		return err
	}
	// Each photo prepared once, and each text tokenized.
	prep := &Model{Config: c}
	s := c.ImageSize
	var px [][]float32
	var ids [][]int32
	for _, p := range pairs {
		if p.Image == nil || strings.TrimSpace(p.Text) == "" {
			continue
		}
		v, err := prep.Prepare(p.Image)
		if err != nil {
			continue
		}
		px = append(px, v)
		ids = append(ids, tok.Encode(p.Text))
	}
	if len(px) < MinPairs {
		return fmt.Errorf("%w: %d, want at least %d", ErrTooFew, len(px), MinPairs)
	}
	t := newTrainee(c, o.Seed)
	opt := optim.AdamW(t.params(), optim.LR(o.LR), optim.WeightDecay(0.1), optim.ClipNorm(1))
	rng := rand.New(rand.NewPCG(o.Seed, 0xc11b))
	steps := (len(px) + o.Batch - 1) / o.Batch * o.Epochs
	warm := max(1, min(200, steps/10))
	step := 0
	for epoch := range o.Epochs {
		order := rng.Perm(len(px))
		var sum float64
		n := 0
		for start := 0; start < len(order); start += o.Batch {
			if err := ctx.Err(); err != nil {
				return err
			}
			part := order[start:min(len(order), start+o.Batch)]
			if len(part) < 2 {
				break
			}
			lr := o.LR * float64(step+1) / float64(warm)
			if step >= warm {
				lr = o.LR * 0.5 * (1 + math.Cos(math.Pi*float64(step-warm)/float64(max(1, steps-warm))))
			}
			opt.SetLR(lr)
			batch := make([]float32, 0, len(part)*3*s*s)
			rows := make([][]int32, len(part))
			for i, k := range part {
				img := px[k]
				if o.Flip && rng.IntN(2) == 0 {
					img = flip(img, s)
				}
				batch = append(batch, img...)
				rows[i] = ids[k]
			}
			l := t.loss(ctx, tensor.FromSlice(batch, len(part), 3, s, s), rows, tok.eos)
			if err := l.Backward(ctx); err != nil {
				return fmt.Errorf("clip: teach: %w", err)
			}
			if err := opt.Step(ctx); err != nil {
				return fmt.Errorf("clip: teach: %w", err)
			}
			opt.ZeroGrad()
			if err := t.clampScale(); err != nil {
				return err
			}
			v, err := l.Item[float32](ctx)
			if err != nil {
				return fmt.Errorf("clip: teach: %w", err)
			}
			if math.IsNaN(float64(v)) {
				return errors.New("clip: teach: the loss became NaN; try a smaller learning rate")
			}
			sum += float64(v)
			n++
			step++
		}
		if o.Progress != nil && n > 0 {
			o.Progress(epoch+1, o.Epochs, sum/float64(n))
		}
	}
	return mim.WriteTensors(ctx, w, t.named(), &mim.SaveOptions{Metadata: md})
}

// flip returns prepared pixels, [3, s, s], mirrored left to right.
func flip(px []float32, s int) []float32 {
	out := make([]float32, len(px))
	for ch := range 3 {
		for y := range s {
			row := px[(ch*s+y)*s : (ch*s+y+1)*s]
			dst := out[(ch*s+y)*s : (ch*s+y+1)*s]
			for x := range s {
				dst[x] = row[s-1-x]
			}
		}
	}
	return out
}

// trainee is a CLIP model whose every weight learns.
type trainee struct {
	c                            Config
	patch, class, imagePos       *tensor.Param
	textPos, scale               *tensor.Param
	preNorm, postNorm, finalNorm *nn.LayerNorm
	vision, text                 *encoder
	imageProj, textProj          *nn.Linear
	tokens                       *nn.Embedding
}

func newTrainee(c Config, seed uint64) *trainee {
	rng := rand.New(rand.NewPCG(seed, 0xc0de))
	normal := func(std float64, shape ...int) *tensor.Param {
		n := 1
		for _, d := range shape {
			n *= d
		}
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.NormFloat64() * std)
		}
		return tensor.NewParam(tensor.FromSlice(v, shape...))
	}
	stack := func(tw Tower) *encoder {
		e := &encoder{tower: tw}
		for range tw.Layers {
			e.layers = append(e.layers, &layer{
				Norm1: nn.NewLayerNorm(tw.Embed, nn.Eps(tw.Eps)), Norm2: nn.NewLayerNorm(tw.Embed, nn.Eps(tw.Eps)),
				Q: nn.NewLinear(tw.Embed, tw.Embed), K: nn.NewLinear(tw.Embed, tw.Embed),
				V: nn.NewLinear(tw.Embed, tw.Embed), O: nn.NewLinear(tw.Embed, tw.Embed),
				Up: nn.NewLinear(tw.Embed, tw.Hidden), Down: nn.NewLinear(tw.Hidden, tw.Embed),
			})
		}
		return e
	}
	v, tt := c.Vision, c.Text
	grid := c.ImageSize / c.PatchSize
	t := &trainee{
		c:        c,
		patch:    normal(0.02, v.Embed, 3, c.PatchSize, c.PatchSize),
		class:    normal(0.02, v.Embed),
		imagePos: normal(0.01, 1+grid*grid, v.Embed),
		preNorm:  nn.NewLayerNorm(v.Embed, nn.Eps(v.Eps)),
		vision:   stack(v),
		postNorm: nn.NewLayerNorm(v.Embed, nn.Eps(v.Eps)),
		tokens:   &nn.Embedding{Weight: normal(0.02, c.Vocab, tt.Embed)},
		textPos:  normal(0.01, c.Context, tt.Embed),
		text:     stack(tt),
		// CLIP starts its scale at 1/0.07.
		scale:     tensor.NewParam(tensor.Scalar(float32(math.Log(1 / 0.07)))),
		finalNorm: nn.NewLayerNorm(tt.Embed, nn.Eps(tt.Eps)),
	}
	t.imageProj = nn.NewLinear(v.Embed, c.Projection, nn.NoBias())
	t.textProj = nn.NewLinear(tt.Embed, c.Projection, nn.NoBias())
	return t
}

func (t *trainee) params() []*tensor.Param {
	ps := []*tensor.Param{t.patch, t.class, t.imagePos, t.textPos, t.scale, t.tokens.Weight, t.imageProj.Weight, t.textProj.Weight}
	for _, n := range []*nn.LayerNorm{t.preNorm, t.postNorm, t.finalNorm} {
		ps = append(ps, n.Weight, n.Bias)
	}
	for _, e := range []*encoder{t.vision, t.text} {
		for _, l := range e.layers {
			for _, n := range []*nn.LayerNorm{l.Norm1, l.Norm2} {
				ps = append(ps, n.Weight, n.Bias)
			}
			for _, x := range []*nn.Linear{l.Q, l.K, l.V, l.O, l.Up, l.Down} {
				ps = append(ps, x.Weight, x.Bias)
			}
		}
	}
	return ps
}

// clampScale keeps the scale at most 100, as CLIP does.
func (t *trainee) clampScale() error {
	v, err := t.scale.Value().Item[float32](context.Background())
	if err != nil {
		return err
	}
	if top := float32(math.Log(100)); v > top {
		return t.scale.Set(tensor.Scalar(top))
	}
	return nil
}

// norm scales each row of x, [n, d], to unit length.
func norm(x *tensor.Tensor) *tensor.Tensor {
	n := x.Shape()[0]
	return x.Div(x.Mul(x).Sum(1).Add(tensor.Scalar[float32](1e-12)).Sqrt().Reshape(n, 1))
}

// loss is CLIP's: the cross-entropy of each photo's softmax over the
// batch's texts, and of each text's over its photos, averaged.
func (t *trainee) loss(ctx context.Context, pixels *tensor.Tensor, rows [][]int32, pad int32) *tensor.Tensor {
	c := t.c
	n, e, grid := len(rows), c.Vision.Embed, c.ImageSize/c.PatchSize
	x := pixels.Conv2d(t.patch.Value(), nil, tensor.ConvOptions{Stride: c.PatchSize})
	x = x.Reshape(n, e, grid*grid).Transpose(1, 2)
	x = tensor.Cat(1, t.class.Value().Reshape(1, 1, e).Expand(n, 1, e), x).Add(t.imagePos.Value())
	x, err := t.vision.forward(ctx, t.preNorm.Forward(x))
	if err != nil {
		return tensor.Failed(err)
	}
	img := t.imageProj.Forward(t.postNorm.Forward(x.Shrink([][2]int{{0, n}, {0, 1}, {0, e}}).Reshape(n, e)))

	te := c.Text.Embed
	longest := 0
	for _, r := range rows {
		longest = max(longest, len(r))
	}
	flat := make([]int32, 0, n*longest)
	for _, r := range rows {
		flat = append(flat, r...)
		for range longest - len(r) {
			flat = append(flat, pad)
		}
	}
	y := t.tokens.Forward(tensor.FromSlice(flat, n, longest))
	y = y.Add(t.textPos.Value().Shrink([][2]int{{0, longest}, {0, te}}))
	y, err = t.text.forward(ctx, y, tensor.Causal())
	if err != nil {
		return tensor.Failed(err)
	}
	y = t.finalNorm.Forward(y)
	ends := make([]*tensor.Tensor, n)
	for i, r := range rows {
		end := len(r) - 1
		ends[i] = y.Shrink([][2]int{{i, i + 1}, {end, end + 1}, {0, te}}).Reshape(1, te)
	}
	txt := t.textProj.Forward(tensor.Cat(0, ends...))

	logits := norm(img).MatMulT(norm(txt)).Mul(t.scale.Value().Exp())
	target := tensor.Arange[int32](0, int32(n), 1)
	return loss.CrossEntropy(logits, target).Add(loss.CrossEntropy(logits.Transpose(0, 1), target)).Mul(tensor.Scalar[float32](0.5))
}

// named returns the weights by the names Load reads them by, as Hugging
// Face's CLIPModel names them.
func (t *trainee) named() map[string]*tensor.Tensor {
	ts := map[string]*tensor.Tensor{
		"vision_model.embeddings.patch_embedding.weight":    t.patch.Value(),
		"vision_model.embeddings.class_embedding":           t.class.Value(),
		"vision_model.embeddings.position_embedding.weight": t.imagePos.Value(),
		"visual_projection.weight":                          t.imageProj.Weight.Value(),
		"text_model.embeddings.token_embedding.weight":      t.tokens.Weight.Value(),
		"text_model.embeddings.position_embedding.weight":   t.textPos.Value(),
		"text_projection.weight":                            t.textProj.Weight.Value(),
		"logit_scale":                                       t.scale.Value(),
	}
	norm := func(name string, l *nn.LayerNorm) {
		ts[name+".weight"], ts[name+".bias"] = l.Weight.Value(), l.Bias.Value()
	}
	linear := func(name string, l *nn.Linear) {
		ts[name+".weight"], ts[name+".bias"] = l.Weight.Value(), l.Bias.Value()
	}
	norm("vision_model.pre_layrnorm", t.preNorm)
	norm("vision_model.post_layernorm", t.postNorm)
	norm("text_model.final_layer_norm", t.finalNorm)
	for prefix, e := range map[string]*encoder{"vision_model": t.vision, "text_model": t.text} {
		for i, l := range e.layers {
			p := fmt.Sprintf("%s.encoder.layers.%d.", prefix, i)
			norm(p+"layer_norm1", l.Norm1)
			norm(p+"layer_norm2", l.Norm2)
			linear(p+"self_attn.q_proj", l.Q)
			linear(p+"self_attn.k_proj", l.K)
			linear(p+"self_attn.v_proj", l.V)
			linear(p+"self_attn.out_proj", l.O)
			linear(p+"mlp.fc1", l.Up)
			linear(p+"mlp.fc2", l.Down)
		}
	}
	return ts
}

// teachMetadata is the metadata of a model Teach builds, as mim-import
// writes a converted CLIP model's.
func teachMetadata(c Config, tokens, merges []string) mimfile.Metadata {
	md := mimfile.Metadata{
		"general.architecture":        "clip",
		"general.name":                "taught from scratch",
		"clip.projection_dim":         int64(c.Projection),
		"clip.text.vocab_size":        int64(c.Vocab),
		"clip.text.context_length":    int64(c.Context),
		"clip.vision.image_size":      int64(c.ImageSize),
		"clip.vision.patch_size":      int64(c.PatchSize),
		"clip.image.resize":           int64(c.Resize),
		"clip.image.mean":             c.Mean[:],
		"clip.image.std":              c.Std[:],
		"tokenizer.ggml.model":        "clip",
		"tokenizer.ggml.tokens":       tokens,
		"tokenizer.ggml.merges":       merges,
		"tokenizer.ggml.bos_token_id": int64(len(tokens) - 2),
		"tokenizer.ggml.eos_token_id": int64(len(tokens) - 1),
	}
	for name, t := range map[string]Tower{"text": c.Text, "vision": c.Vision} {
		md["clip."+name+".embedding_length"] = int64(t.Embed)
		md["clip."+name+".block_count"] = int64(t.Layers)
		md["clip."+name+".head_count"] = int64(t.Heads)
		md["clip."+name+".feed_forward_length"] = int64(t.Hidden)
		md["clip."+name+".layer_norm_epsilon"] = t.Eps
		md["clip."+name+".activation"] = "quick_gelu"
	}
	return md
}

// LearnVocab learns a vocabulary of at most size tokens, and its merges,
// for the Tokenizer from texts, as CLIP's was learned: the 256 bytes as
// GPT-2 writes them, alone and ending a word (</w>), then the pairs that
// most often stand side by side in the texts' words (text.LearnMerges),
// then the start and end tokens.
func LearnVocab(texts []string, size int) (tokens, merges []string) {
	for b := range 256 {
		tokens = append(tokens, string(byteRune[b]))
	}
	for b := range 256 {
		tokens = append(tokens, string(byteRune[b])+"</w>")
	}
	counts := map[string]int{}
	for _, s := range texts {
		s = strings.ToLower(strings.TrimSpace(spaces.ReplaceAllString(strings.ToValidUTF8(s, ""), " ")))
		for _, w := range wordPattern.FindAllString(s, -1) {
			counts[w]++
		}
	}
	var words [][]string
	var weights []int
	for w, n := range counts {
		syms := make([]string, len(w))
		for i := range len(w) {
			syms[i] = string(byteRune[w[i]])
		}
		syms[len(syms)-1] += "</w>"
		words = append(words, syms)
		weights = append(weights, n)
	}
	seen := map[string]bool{}
	for _, t := range tokens {
		seen[t] = true
	}
	for _, m := range text.LearnMerges(words, weights, max(0, size-len(tokens)-2)) {
		merges = append(merges, m[0]+" "+m[1])
		if t := m[0] + m[1]; !seen[t] {
			seen[t] = true
			tokens = append(tokens, t)
		}
	}
	return append(tokens, "<|startoftext|>", "<|endoftext|>"), merges
}
