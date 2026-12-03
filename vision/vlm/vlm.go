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


// Package vlm reads images with a small vision-language model: it answers
// questions about a photo, and pulls the fields of a scanned document,
// such as an invoice's number, date and total, by asking for each.
//
// It joins two models mimir already runs, as LLaVA does: CLIP's image
// encoder sees an image as a grid of patches (clip.Model.PatchFeatures),
// a small projector turns each patch's features into an embedding of a
// language model's (llm.Model), and the language model reads them before
// the question's tokens and writes the answer. Print is small next to
// CLIP's 224 pixels, so an image can also be cut into tiles, each seen at
// full size after a view of the whole (Config.Tiles).
//
// Train teaches it from examples of an image, a question and its answer:
// the projector learns, and with TrainOptions.LoRA so do LoRA pairs on
// the language model, while CLIP and the language model's own weights
// stay as they are. Fields of documents become examples by asking "What
// is the <field>?" of each (see FieldExamples). Save and Load keep the
// projector; the pairs save as an adapter (llm.Model.WriteAdapter).
package vlm

import (
	"context"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"io"
	"math"
	"math/rand/v2"
	"reflect"
	"strings"

	mimfile "github.com/gsoultan/mimir-model"

	"github.com/gsoultan/mimir/io/mim"
	"github.com/gsoultan/mimir/llm"
	"github.com/gsoultan/mimir/nn"
	"github.com/gsoultan/mimir/optim"
	"github.com/gsoultan/mimir/tensor"
	"github.com/gsoultan/mimir/vision/clip"
)

// Tokenizer turns text into the language model's tokens and back.
type Tokenizer interface {
	Encode(text string) []int32
	Decode(tokens []int32) string
}

// Config says how the model sees images and writes answers.
type Config struct {
	// Skip is how many layers before CLIP's last the patch features come
	// from: LLaVA reads the layer before the last, 1.
	Skip int
	// Tiles cuts an image into this many columns of square tiles, and as
	// many rows as its shape needs, each seen at CLIP's full size after
	// a view of the whole image: 2 or 3 reads an invoice's print that
	// one view of 224 pixels blurs, for that many times more positions
	// in the language model. 0 sees the whole image alone.
	Tiles int
	// MaxRows bounds the rows of tiles of a tall image; 0 means 2·Tiles.
	MaxRows int
	// MaxAnswer bounds the tokens of an answer; 0 means 64.
	MaxAnswer int
	// EOS is the token that ends an answer.
	EOS int32
}

// Projector maps CLIP's patch features to the language model's
// embeddings: two linear layers with a GELU between, as LLaVA 1.5's.
type Projector struct {
	In, Out *nn.Linear
}

// Forward maps [..., vision features] to [..., language embeddings].
func (p *Projector) Forward(x *tensor.Tensor) *tensor.Tensor {
	return p.Out.Forward(p.In.Forward(x).GELU())
}

// Model is a vision-language model.
type Model struct {
	Vision    *clip.Model
	LM        *llm.Model
	Tok       Tokenizer
	Projector *Projector
	Config    Config
}

// New joins vision and lm with a fresh projector, drawn from seed, on
// lm's device.
func New(vision *clip.Model, lm *llm.Model, tok Tokenizer, c Config, seed uint64) (*Model, error) {
	if vision == nil || lm == nil || tok == nil {
		return nil, errors.New("vlm: a model needs CLIP, a language model and its tokenizer")
	}
	if c.Skip < 0 || c.Skip >= vision.Config.Vision.Layers || c.Tiles < 0 || c.MaxRows < 0 || c.MaxAnswer < 0 || c.EOS < 0 || int(c.EOS) >= lm.Config.Vocab {
		return nil, fmt.Errorf("vlm: config %+v for CLIP of %d layers and a vocabulary of %d: %w", c, vision.Config.Vision.Layers, lm.Config.Vocab, tensor.ErrShape)
	}
	ev, e := vision.Config.Vision.Embed, lm.Config.Embed
	p := &Projector{In: nn.NewLinear(ev, e, nn.Seed(seed)), Out: nn.NewLinear(e, e, nn.Seed(seed+1))}
	if err := nn.To(p, lm.Embed.Weight.Value().Device()); err != nil {
		return nil, err
	}
	return &Model{Vision: vision, LM: lm, Tok: tok, Projector: p, Config: c}, nil
}

// views returns the images the model sees of img: the whole of it, then
// its tiles row by row, each padded to a square with white so that
// nothing is cut off.
func (m *Model) views(img image.Image) []image.Image {
	out := []image.Image{square(img, img.Bounds())}
	cols := m.Config.Tiles
	if cols == 0 {
		return out
	}
	b := img.Bounds()
	side := (b.Dx() + cols - 1) / cols
	rows := (b.Dy() + side - 1) / side
	maxRows := m.Config.MaxRows
	if maxRows == 0 {
		maxRows = 2 * cols
	}
	if rows > maxRows {
		rows = maxRows
		side = max(side, (b.Dy()+rows-1)/rows)
	}
	for r := range rows {
		for c := range cols {
			t := image.Rect(b.Min.X+c*side, b.Min.Y+r*side, b.Min.X+(c+1)*side, b.Min.Y+(r+1)*side).Intersect(b)
			if !t.Empty() {
				out = append(out, square(img, t))
			}
		}
	}
	return out
}

// square returns the part r of img on a white square of r's longer side.
func square(img image.Image, r image.Rectangle) image.Image {
	s := max(r.Dx(), r.Dy())
	dst := image.NewRGBA(image.Rect(0, 0, s, s))
	draw.Draw(dst, dst.Bounds(), image.NewUniform(color.White), image.Point{}, draw.Src)
	draw.Draw(dst, image.Rect(0, 0, r.Dx(), r.Dy()), img, r.Min, draw.Over)
	return dst
}

// See returns the features of what the model sees of img, [positions,
// CLIP's vision features]: the patches of each view (see Config.Tiles),
// one after another. Training on an image many times reads them once.
func (m *Model) See(ctx context.Context, img image.Image) (*tensor.Tensor, error) {
	if img == nil || img.Bounds().Empty() {
		return nil, fmt.Errorf("vlm: an empty image: %w", tensor.ErrShape)
	}
	vs := m.views(img)
	s := m.Vision.Config.ImageSize
	px := make([]float32, 0, len(vs)*3*s*s)
	for _, v := range vs {
		p, err := m.Vision.Prepare(v)
		if err != nil {
			return nil, err
		}
		px = append(px, p...)
	}
	f, err := m.Vision.PatchFeatures(ctx, tensor.FromSlice(px, len(vs), 3, s, s), m.Config.Skip)
	if err != nil {
		return nil, err
	}
	sh := f.Shape()
	f = f.Reshape(sh[0]*sh[1], sh[2]).To(m.LM.Embed.Weight.Value().Device())
	return f, f.Realize(ctx)
}

// prompt returns the tokens of the text between an image and an answer.
func (m *Model) prompt(question string) []int32 {
	return m.Tok.Encode("\nQuestion: " + strings.TrimSpace(question) + "\nAnswer:")
}

// answer returns the tokens of an answer, the end token after them.
func (m *Model) answer(text string) []int32 {
	return append(m.Tok.Encode(" "+strings.TrimSpace(text)), m.Config.EOS)
}

// sequence returns the language model's input for an image's features
// and tokens, [1, positions+tokens, Embed].
func (m *Model) sequence(p *Projector, lm *llm.Model, feats *tensor.Tensor, tokens []int32) *tensor.Tensor {
	img := p.Forward(feats).Unsqueeze(0)
	if len(tokens) == 0 {
		return img
	}
	return tensor.Cat(1, img, lm.EmbedTokens(tensor.FromSlice(tokens, 1, len(tokens))))
}

// Loss returns the mean cross-entropy of the answers' tokens, the end
// token of each included, given the features of each image (see See) and
// the question asked of it, as a scalar ready for Backward. The sequences
// are padded at their ends to the longest, which the language model's
// causal attention keeps from changing the others' positions.
func (m *Model) Loss(feats []*tensor.Tensor, questions, answers []string) *tensor.Tensor {
	n := len(feats)
	if n == 0 || len(questions) != n || len(answers) != n {
		return tensor.Failed(fmt.Errorf("vlm: %d images with %d questions and %d answers: %w", n, len(questions), len(answers), tensor.ErrShape))
	}
	e := m.LM.Config.Embed
	seqs := make([]*tensor.Tensor, n)
	type span struct{ img, prompt, total int }
	spans := make([]span, n)
	toks := make([][]int32, n)
	longest := 0
	for i := range n {
		if err := feats[i].Err(); err != nil {
			return feats[i]
		}
		p, a := m.prompt(questions[i]), m.answer(answers[i])
		toks[i] = append(p, a...)
		pos := feats[i].Shape()[0]
		spans[i] = span{pos, pos + len(p), pos + len(toks[i])}
		seqs[i] = m.sequence(m.Projector, m.LM, feats[i], toks[i])
		longest = max(longest, spans[i].total)
	}
	dev := m.LM.Embed.Weight.Value().Device()
	for i, s := range seqs {
		if pad := longest - spans[i].total; pad > 0 {
			seqs[i] = tensor.Cat(1, s, tensor.Zeros(tensor.Float32, 1, pad, e).To(dev))
		}
	}
	// Position j predicts the token at j+1; those of the answers count.
	l := longest - 1
	next := make([]int32, n*l)
	weight := make([]float32, n*l)
	count := 0
	for i, s := range spans {
		for j := s.prompt - 1; j+1 < s.total; j++ {
			next[i*l+j] = toks[i][j+1-s.img]
			weight[i*l+j] = 1
			count++
		}
	}
	h := m.LM.HiddenEmbeds(tensor.Cat(0, seqs...)).Shrink([][2]int{{0, n}, {0, l}, {0, e}})
	logp := m.LM.Head(h).Reshape(n*l, m.LM.Config.Vocab).LogSoftmax(1)
	nt, w := tensor.FromSlice(next, n*l, 1).To(dev), tensor.FromSlice(weight, n*l, 1).To(dev)
	nll := logp.Gather(1, nt).Mul(w).Sum().Neg()
	return nll.Div(tensor.Full(tensor.Float32, float64(count)).To(dev))
}

// Parameters returns what Train steps: the projector's weights and
// biases, and the language model's LoRA pairs if it has any.
func (m *Model) Parameters() []*tensor.Param {
	return append(nn.Parameters(m.Projector), m.LM.Adapters()...)
}

// Ask answers question about the image whose features are feats (see
// See), greedily: the likeliest token each time, up to the end token or
// Config.MaxAnswer tokens. It records no gradients.
func (m *Model) Ask(ctx context.Context, feats *tensor.Tensor, question string) (string, error) {
	if err := feats.Err(); err != nil {
		return "", err
	}
	limit := m.Config.MaxAnswer
	if limit == 0 {
		limit = 64
	}
	p, lm := nn.Inference(m.Projector), nn.Inference(m.LM)
	prompt := m.prompt(question)
	caches := lm.NewCaches(feats.Shape()[0] + len(prompt) + limit)
	logits, err := lm.LogitsEmbeds(ctx, m.sequence(p, lm, feats, prompt), caches, false)
	if err != nil {
		return "", err
	}
	var out []int32
	for len(out) < limit {
		best, err := argmax(ctx, logits)
		if err != nil {
			return "", err
		}
		if best == m.Config.EOS {
			break
		}
		out = append(out, best)
		if len(out) == limit {
			break
		}
		if logits, err = lm.Logits(ctx, []int32{best}, caches, false); err != nil {
			return "", err
		}
	}
	return strings.TrimSpace(m.Tok.Decode(out)), nil
}

func argmax(ctx context.Context, logits *tensor.Tensor) (int32, error) {
	v, err := logits.Data[float32](ctx)
	if err != nil {
		return 0, err
	}
	best := 0
	for i, x := range v {
		if x > v[best] || math.IsNaN(float64(v[best])) {
			best = i
		}
	}
	return int32(best), nil
}

// FieldQuestion is the question Fields asks for a field, such as
// "invoice number" or "total".
func FieldQuestion(field string) string {
	return "What is the " + strings.TrimSpace(field) + "?"
}

// Fields reads the named fields of a document, such as an invoice's
// "invoice number", "date" and "total", asking FieldQuestion of each.
// A model learns them from FieldExamples.
func (m *Model) Fields(ctx context.Context, img image.Image, fields []string) (map[string]string, error) {
	f, err := m.See(ctx, img)
	if err != nil {
		return nil, err
	}
	out := make(map[string]string, len(fields))
	for _, name := range fields {
		a, err := m.Ask(ctx, f, FieldQuestion(name))
		if err != nil {
			return nil, err
		}
		out[name] = a
	}
	return out, nil
}

// Example is an image, a question asked of it and its answer.
type Example struct {
	Image            image.Image
	Question, Answer string
}

// FieldExamples turns a document's fields and their values, as a person
// read them off it, into one example for each, asking FieldQuestion.
func FieldExamples(img image.Image, fields map[string]string) []Example {
	out := make([]Example, 0, len(fields))
	for _, name := range sortedKeys(fields) {
		out = append(out, Example{Image: img, Question: FieldQuestion(name), Answer: fields[name]})
	}
	return out
}

func sortedKeys(m map[string]string) []string {
	ks := make([]string, 0, len(m))
	for k := range m {
		ks = append(ks, k)
	}
	for i := 1; i < len(ks); i++ {
		for j := i; j > 0 && ks[j] < ks[j-1]; j-- {
			ks[j], ks[j-1] = ks[j-1], ks[j]
		}
	}
	return ks
}

// TrainOptions configure Train.
type TrainOptions struct {
	// Steps of the optimizer; 0 means 200.
	Steps int
	// Batch is how many examples each step learns from; 0 means 4.
	Batch int
	// LR is AdamW's learning rate; 0 means 1e-3.
	LR float64
	// LoRA, if set, also trains LoRA pairs of this config on the
	// language model, unless it has pairs already, which then train.
	// Without it only the projector learns.
	LoRA *llm.LoRAConfig
	// Seed orders the examples.
	Seed uint64
	// Progress, if set, gets the loss of each step.
	Progress func(step int, loss float64)
}

// Train teaches the model the answers of examples, and returns the mean
// loss of its last steps. It reads each image once (see See).
func (m *Model) Train(ctx context.Context, examples []Example, o TrainOptions) (float64, error) {
	if len(examples) == 0 {
		return 0, fmt.Errorf("vlm: no examples to train on: %w", tensor.ErrShape)
	}
	if o.Steps == 0 {
		o.Steps = 200
	}
	if o.Batch == 0 {
		o.Batch = 4
	}
	if o.LR == 0 {
		o.LR = 1e-3
	}
	if o.LoRA != nil && len(m.LM.Adapters()) == 0 {
		if err := m.LM.AddLoRA(*o.LoRA); err != nil {
			return 0, err
		}
	}
	// Images are read once; examples that share one, as the fields of a
	// document do, share its features.
	seen := map[any]*tensor.Tensor{}
	feats := make([]*tensor.Tensor, len(examples))
	for i, ex := range examples {
		var key any
		if ex.Image != nil && reflect.TypeOf(ex.Image).Comparable() {
			key = ex.Image
			if f, ok := seen[key]; ok {
				feats[i] = f
				continue
			}
		}
		f, err := m.See(ctx, ex.Image)
		if err != nil {
			return 0, fmt.Errorf("vlm: example %d: %w", i, err)
		}
		feats[i] = f
		if key != nil {
			seen[key] = f
		}
	}
	opt := optim.AdamW(m.Parameters(), optim.LR(o.LR), optim.WeightDecay(0))
	rng := rand.New(rand.NewPCG(o.Seed, 0x766c6d))
	order := rng.Perm(len(examples))
	at := 0
	var recent []float64
	for step := range o.Steps {
		bf, bq, ba := make([]*tensor.Tensor, 0, o.Batch), make([]string, 0, o.Batch), make([]string, 0, o.Batch)
		for range min(o.Batch, len(examples)) {
			if at == len(order) {
				order, at = rng.Perm(len(examples)), 0
			}
			i := order[at]
			at++
			bf, bq, ba = append(bf, feats[i]), append(bq, examples[i].Question), append(ba, examples[i].Answer)
		}
		loss := m.Loss(bf, bq, ba)
		if err := loss.Backward(ctx); err != nil {
			return 0, err
		}
		if err := opt.Step(ctx); err != nil {
			return 0, err
		}
		opt.ZeroGrad()
		l, err := loss.Item[float32](ctx)
		if err != nil {
			return 0, err
		}
		if o.Progress != nil {
			o.Progress(step, float64(l))
		}
		recent = append(recent, float64(l))
		if len(recent) > 10 {
			recent = recent[1:]
		}
	}
	var sum float64
	for _, l := range recent {
		sum += l
	}
	return sum / float64(len(recent)), nil
}

// Save writes the projector to w as a Mimir Model file, with the config
// in its metadata. The language model's pairs, if any, are saved apart,
// with llm.Model.WriteAdapter.
func (m *Model) Save(ctx context.Context, w io.Writer) error {
	c := m.Config
	md := mimfile.Metadata{
		"general.architecture": "vlm-projector",
		"vlm.skip":             int64(c.Skip),
		"vlm.tiles":            int64(c.Tiles),
		"vlm.max_rows":         int64(c.MaxRows),
		"vlm.max_answer":       int64(c.MaxAnswer),
		"vlm.eos":              int64(c.EOS),
	}
	return mim.Save(ctx, w, m.Projector, &mim.SaveOptions{Metadata: md})
}

// Load reads a projector that Save wrote, and its config, into a model
// joining vision and lm.
func Load(f *mim.Model, vision *clip.Model, lm *llm.Model, tok Tokenizer) (*Model, error) {
	md, err := f.Metadata()
	if err != nil {
		return nil, err
	}
	if a, _ := md["general.architecture"].(string); a != "vlm-projector" {
		return nil, fmt.Errorf("vlm: architecture %q, want vlm-projector: %w", a, errors.ErrUnsupported)
	}
	get := func(key string) int {
		switch v := md["vlm."+key].(type) {
		case int64:
			return int(v)
		case uint64:
			return int(min(v, math.MaxInt32))
		}
		return 0
	}
	c := Config{Skip: get("skip"), Tiles: get("tiles"), MaxRows: get("max_rows"), MaxAnswer: get("max_answer"), EOS: int32(get("eos"))}
	m, err := New(vision, lm, tok, c, 0)
	if err != nil {
		return nil, err
	}
	if err := f.LoadOn(m.Projector, lm.Embed.Weight.Value().Device()); err != nil {
		return nil, err
	}
	return m, nil
}
