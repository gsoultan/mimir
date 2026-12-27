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

package whisper

import (
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"regexp"
	"strings"

	mimfile "github.com/gsoultan/mimir-model"

	"github.com/gsoultan/mimir/io/mim"
	"github.com/gsoultan/mimir/nn"
	"github.com/gsoultan/mimir/optim"
	"github.com/gsoultan/mimir/tensor"
	"github.com/gsoultan/mimir/text"
)

// Recording is a recording of speech, as samples at the model's rate
// between -1 and 1, and the words said in it, which Teach learns to write
// down.
type Recording struct {
	Samples []float32
	Text    string
}

// TeachOptions shape a speech-to-text model that Teach builds from scratch
// and say how it learns. The zero value is a small English-only model,
// about 3 million parameters, that hears 5 seconds at a time.
type TeachOptions struct {
	// Embed is each position's features; 0 is 192. EncLayers and
	// DecLayers are the encoder's and the decoder's layers, of Heads heads
	// each and a feed-forward width of Hidden; 0 is 3, 3, 3 and 768.
	Embed, EncLayers, DecLayers, Heads, Hidden int
	// Seconds is the length of the window it hears at once; 0 is 5. A
	// longer recording is transcribed a window at a time; one it learns
	// from is cut to the window.
	Seconds int
	// TextCtx is the most tokens it writes for a window, with its prompt;
	// 0 is 64. Vocab is the most tokens of the vocabulary learned from
	// the transcripts; 0 is 2,000.
	TextCtx, Vocab int
	// Epochs is how many times it passes over the recordings, Batch how
	// many each step learns from, and LR AdamW's peak learning rate; 0 is
	// 40, 16 and 1e-3.
	Epochs, Batch int
	LR            float64
	// Seed makes the weights and the order of the recordings the same
	// each time.
	Seed uint64
	// Progress, when set, is told the mean loss of each epoch as it ends.
	Progress func(epoch, epochs int, loss float64)
}

func (o TeachOptions) withDefaults() TeachOptions {
	def := func(v *int, d int) {
		if *v <= 0 {
			*v = d
		}
	}
	def(&o.Embed, 192)
	def(&o.EncLayers, 3)
	def(&o.DecLayers, 3)
	def(&o.Heads, 3)
	def(&o.Hidden, 768)
	def(&o.Seconds, 5)
	def(&o.TextCtx, 64)
	def(&o.Vocab, 2000)
	def(&o.Epochs, 40)
	def(&o.Batch, 16)
	if o.LR <= 0 {
		o.LR = 1e-3
	}
	return o
}

// MinRecordings is the fewest recordings Teach learns from.
const MinRecordings = 8

// ErrTooFew is returned when there are too few recordings to teach from.
var ErrTooFew = errors.New("whisper: too few recordings with their words to teach from")

// The special tokens of a model Teach builds, after its text tokens, as an
// English-only Whisper's: Transcribe writes after <|startoftranscript|>
// <|notimestamps|> until <|endoftext|>.
var teachSpecials = []string{"<|endoftext|>", "<|startoftranscript|>", "<|notimestamps|>"}

// Teach builds an English-only Whisper-shaped model from scratch, with a
// byte-level BPE vocabulary learned from the transcripts, teaches it to
// write each recording's words from its log mel spectrogram, and writes it
// to w as a Mimir Model file that Load reads, as it reads one converted
// from Hugging Face, so Transcribe writes down speech with it.
func Teach(ctx context.Context, w io.Writer, recs []Recording, o TeachOptions) error {
	o = o.withDefaults()
	if o.Embed%o.Heads != 0 {
		return fmt.Errorf("whisper: teach: %d features in %d heads: %w", o.Embed, o.Heads, tensor.ErrShape)
	}
	c := Config{
		Embed: o.Embed, Mels: 80, TextCtx: o.TextCtx,
		EncLayers: o.EncLayers, EncHeads: o.Heads, EncHidden: o.Hidden,
		DecLayers: o.DecLayers, DecHeads: o.Heads, DecHidden: o.Hidden,
		SampleRate: 16000, FFT: 400, Hop: 160, ChunkSecond: o.Seconds,
	}
	c.AudioCtx = c.Frames() / 2
	var texts []string
	for _, r := range recs {
		texts = append(texts, r.Text)
	}
	tokens, merges := learnBytePieces(texts, o.Vocab-len(teachSpecials))
	enc := newPieceEncoder(tokens, merges)
	eos := int32(len(tokens))
	sot, noTS := eos+1, eos+2
	tokens = append(tokens, teachSpecials...)
	c.Vocab = len(tokens)
	md := teachMetadata(c, tokens)

	feat := &Model{Config: c, filters: MelFilters(c.SampleRate, c.FFT, c.Mels)}
	var mels [][]float32
	var seqs [][]int32
	for _, r := range recs {
		words := strings.TrimSpace(r.Text)
		if words == "" || len(r.Samples) == 0 {
			continue
		}
		mel, err := feat.LogMel(ctx, r.Samples[:min(len(r.Samples), c.Samples())])
		if err != nil {
			return err
		}
		v, err := mel.Data[float32](ctx)
		if err != nil {
			return err
		}
		ids := enc.encode(" " + words)
		ids = ids[:min(len(ids), c.TextCtx-3)]
		seq := append([]int32{sot, noTS}, ids...)
		mels = append(mels, v)
		seqs = append(seqs, append(seq, eos))
	}
	if len(mels) < MinRecordings {
		return fmt.Errorf("%w: %d, want at least %d", ErrTooFew, len(mels), MinRecordings)
	}
	t := newTrainee(c, o.Seed)
	opt := optim.AdamW(t.params(), optim.LR(o.LR), optim.WeightDecay(0.01), optim.ClipNorm(1))
	rng := rand.New(rand.NewPCG(o.Seed, 0x5bee))
	steps := (len(mels) + o.Batch - 1) / o.Batch * o.Epochs
	warm := max(1, min(200, steps/10))
	step := 0
	for epoch := range o.Epochs {
		order := rng.Perm(len(mels))
		var sum float64
		n := 0
		for start := 0; start < len(order); start += o.Batch {
			if err := ctx.Err(); err != nil {
				return err
			}
			lr := o.LR * float64(step+1) / float64(warm)
			if step >= warm {
				lr = o.LR * (0.05 + 0.95*0.5*(1+math.Cos(math.Pi*float64(step-warm)/float64(max(1, steps-warm)))))
			}
			opt.SetLR(lr)
			part := order[start:min(len(order), start+o.Batch)]
			batch := make([]float32, 0, len(part)*c.Mels*c.Frames())
			var rows [][]int32
			for _, k := range part {
				batch = append(batch, mels[k]...)
				rows = append(rows, seqs[k])
			}
			l := t.loss(tensor.FromSlice(batch, len(part), c.Mels, c.Frames()), rows, eos)
			if err := l.Backward(ctx); err != nil {
				return fmt.Errorf("whisper: teach: %w", err)
			}
			if err := opt.Step(ctx); err != nil {
				return fmt.Errorf("whisper: teach: %w", err)
			}
			opt.ZeroGrad()
			v, err := l.Item[float32](ctx)
			if err != nil {
				return fmt.Errorf("whisper: teach: %w", err)
			}
			if math.IsNaN(float64(v)) {
				return errors.New("whisper: teach: the loss became NaN; try a smaller learning rate")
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

// trainee is a Whisper model whose every weight learns.
type trainee struct {
	c                 Config
	conv1, conv2      *nn.Conv1d
	audioPos, textPos *tensor.Param
	encoder, decoder  []*block
	encNorm, decNorm  *nn.LayerNorm
	tokens            *nn.Embedding
}

func newTrainee(c Config, seed uint64) *trainee {
	rng := rand.New(rand.NewPCG(seed, 0xa0d1))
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
	ln := func() *nn.LayerNorm { return nn.NewLayerNorm(c.Embed, nn.Eps(1e-5)) }
	attn := func(heads int) *attention {
		return &attention{
			Q: nn.NewLinear(c.Embed, c.Embed), K: nn.NewLinear(c.Embed, c.Embed, nn.NoBias()),
			V: nn.NewLinear(c.Embed, c.Embed), O: nn.NewLinear(c.Embed, c.Embed), heads: heads,
		}
	}
	layer := func(heads, hidden int, cross bool) *block {
		b := &block{AttnNorm: ln(), Attn: attn(heads), MLPNorm: ln(), Up: nn.NewLinear(c.Embed, hidden), Down: nn.NewLinear(hidden, c.Embed)}
		if cross {
			b.CrossNorm, b.Cross = ln(), attn(heads)
		}
		return b
	}
	t := &trainee{
		c:        c,
		conv1:    nn.NewConv1d(c.Mels, c.Embed, 3),
		conv2:    nn.NewConv1d(c.Embed, c.Embed, 3),
		audioPos: tensor.NewParam(sinusoids(c.AudioCtx, c.Embed)),
		textPos:  normal(0.01, c.TextCtx, c.Embed),
		encNorm:  ln(),
		decNorm:  ln(),
		tokens:   &nn.Embedding{Weight: normal(0.02, c.Vocab, c.Embed)},
	}
	t.conv1.Options = tensor.ConvOptions{Stride: 1, Padding: 1}
	t.conv2.Options = tensor.ConvOptions{Stride: 2, Padding: 1}
	for range c.EncLayers {
		t.encoder = append(t.encoder, layer(c.EncHeads, c.EncHidden, false))
	}
	for range c.DecLayers {
		t.decoder = append(t.decoder, layer(c.DecHeads, c.DecHidden, true))
	}
	return t
}

// sinusoids are the encoder's positions as Whisper starts them: sines and
// cosines of geometrically spaced frequencies.
func sinusoids(n, d int) *tensor.Tensor {
	v := make([]float32, n*d)
	half := d / 2
	step := math.Log(10000) / float64(max(half-1, 1))
	for p := range n {
		for i := range half {
			a := float64(p) * math.Exp(-step*float64(i))
			v[p*d+i], v[p*d+half+i] = float32(math.Sin(a)), float32(math.Cos(a))
		}
	}
	return tensor.FromSlice(v, n, d)
}

func (t *trainee) params() []*tensor.Param {
	ps := []*tensor.Param{t.conv1.Weight, t.conv1.Bias, t.conv2.Weight, t.conv2.Bias, t.audioPos, t.textPos, t.tokens.Weight}
	ps = append(ps, t.encNorm.Weight, t.encNorm.Bias, t.decNorm.Weight, t.decNorm.Bias)
	for _, b := range append(append([]*block{}, t.encoder...), t.decoder...) {
		for _, n := range []*nn.LayerNorm{b.AttnNorm, b.CrossNorm, b.MLPNorm} {
			if n != nil {
				ps = append(ps, n.Weight, n.Bias)
			}
		}
		for _, a := range []*attention{b.Attn, b.Cross} {
			if a == nil {
				continue
			}
			for _, l := range []*nn.Linear{a.Q, a.K, a.V, a.O} {
				ps = append(ps, l.Weight)
				if l.Bias != nil {
					ps = append(ps, l.Bias)
				}
			}
		}
		ps = append(ps, b.Up.Weight, b.Up.Bias, b.Down.Weight, b.Down.Bias)
	}
	return ps
}

// loss is the cross-entropy of each next token of rows, after the prompt,
// given its recording's spectrogram, mels [N, Mels, Frames]: as Load's
// model encodes and decodes, every position at once.
func (t *trainee) loss(mels *tensor.Tensor, rows [][]int32, pad int32) *tensor.Tensor {
	c := t.c
	n := len(rows)
	x := gelu(t.conv1.Forward(mels))
	x = gelu(t.conv2.Forward(x)).Transpose(1, 2).Add(t.audioPos.Value())
	for _, b := range t.encoder {
		h := b.AttnNorm.Forward(x)
		a := b.Attn
		x = x.Add(a.merge(tensor.ScaledDotProductAttention(a.split(a.Q.Forward(h)), a.split(a.K.Forward(h)), a.split(a.V.Forward(h)))))
		x = x.Add(b.mlp(x))
	}
	audio := t.encNorm.Forward(x)

	s := 0
	for _, r := range rows {
		s = max(s, len(r)-1)
	}
	in := make([]int32, n*s)
	next := make([]int32, n*s)
	weight := make([]float32, n*s)
	count := 0
	for i, r := range rows {
		for j := range s {
			in[i*s+j], next[i*s+j] = pad, pad
			if j+1 < len(r) {
				in[i*s+j], next[i*s+j] = r[j], r[j+1]
				// The prompt is given, not learned: learn from the token
				// after <|notimestamps|> on.
				if j >= 1 {
					weight[i*s+j] = 1
					count++
				}
			}
		}
	}
	y := t.tokens.Forward(tensor.FromSlice(in, n, s)).Add(t.textPos.Value().Shrink([][2]int{{0, s}, {0, c.Embed}}))
	for _, b := range t.decoder {
		h := b.AttnNorm.Forward(y)
		a := b.Attn
		y = y.Add(a.merge(tensor.ScaledDotProductAttention(a.split(a.Q.Forward(h)), a.split(a.K.Forward(h)), a.split(a.V.Forward(h)), tensor.Causal())))
		h = b.CrossNorm.Forward(y)
		cr := b.Cross
		y = y.Add(cr.merge(tensor.ScaledDotProductAttention(cr.split(cr.Q.Forward(h)), cr.split(cr.K.Forward(audio)), cr.split(cr.V.Forward(audio)))))
		y = y.Add(b.mlp(y))
	}
	logits := t.decNorm.Forward(y).MatMulT(t.tokens.Weight.Value()).Reshape(n*s, c.Vocab)
	nll := logits.LogSoftmax(1).Gather(1, tensor.FromSlice(next, n*s).Unsqueeze(1)).Mul(tensor.FromSlice(weight, n*s, 1)).Sum().Neg()
	return nll.Div(tensor.Scalar(float32(max(count, 1))))
}

// named returns the weights by the names Load reads them by, as Hugging
// Face's WhisperForConditionalGeneration names them.
func (t *trainee) named() map[string]*tensor.Tensor {
	ts := map[string]*tensor.Tensor{
		"model.encoder.conv1.weight":           t.conv1.Weight.Value(),
		"model.encoder.conv1.bias":             t.conv1.Bias.Value(),
		"model.encoder.conv2.weight":           t.conv2.Weight.Value(),
		"model.encoder.conv2.bias":             t.conv2.Bias.Value(),
		"model.encoder.embed_positions.weight": t.audioPos.Value(),
		"model.decoder.embed_tokens.weight":    t.tokens.Weight.Value(),
		"model.decoder.embed_positions.weight": t.textPos.Value(),
	}
	linear := func(name string, l *nn.Linear) {
		ts[name+".weight"] = l.Weight.Value()
		if l.Bias != nil {
			ts[name+".bias"] = l.Bias.Value()
		}
	}
	norm := func(name string, l *nn.LayerNorm) {
		ts[name+".weight"], ts[name+".bias"] = l.Weight.Value(), l.Bias.Value()
	}
	attn := func(name string, a *attention) {
		linear(name+".q_proj", a.Q)
		linear(name+".k_proj", a.K)
		linear(name+".v_proj", a.V)
		linear(name+".out_proj", a.O)
	}
	layer := func(p string, b *block) {
		norm(p+"self_attn_layer_norm", b.AttnNorm)
		attn(p+"self_attn", b.Attn)
		norm(p+"final_layer_norm", b.MLPNorm)
		linear(p+"fc1", b.Up)
		linear(p+"fc2", b.Down)
		if b.Cross != nil {
			norm(p+"encoder_attn_layer_norm", b.CrossNorm)
			attn(p+"encoder_attn", b.Cross)
		}
	}
	for i, b := range t.encoder {
		layer(fmt.Sprintf("model.encoder.layers.%d.", i), b)
	}
	for i, b := range t.decoder {
		layer(fmt.Sprintf("model.decoder.layers.%d.", i), b)
	}
	norm("model.encoder.layer_norm", t.encNorm)
	norm("model.decoder.layer_norm", t.decNorm)
	return ts
}

// teachMetadata is the metadata of a model Teach builds, as mim-import
// writes a converted Whisper model's.
func teachMetadata(c Config, tokens []string) mimfile.Metadata {
	types := make([]int64, len(tokens))
	for i := range types {
		types[i] = 1
		if i >= len(tokens)-len(teachSpecials) {
			types[i] = typeControl
		}
	}
	return mimfile.Metadata{
		"general.architecture":                "whisper",
		"general.name":                        "taught from scratch",
		"whisper.vocab_size":                  int64(c.Vocab),
		"whisper.embedding_length":            int64(c.Embed),
		"whisper.mel_bins":                    int64(c.Mels),
		"whisper.encoder.context_length":      int64(c.AudioCtx),
		"whisper.decoder.context_length":      int64(c.TextCtx),
		"whisper.encoder.block_count":         int64(c.EncLayers),
		"whisper.encoder.head_count":          int64(c.EncHeads),
		"whisper.encoder.feed_forward_length": int64(c.EncHidden),
		"whisper.decoder.block_count":         int64(c.DecLayers),
		"whisper.decoder.head_count":          int64(c.DecHeads),
		"whisper.decoder.feed_forward_length": int64(c.DecHidden),
		"whisper.sample_rate":                 int64(c.SampleRate),
		"whisper.fft_length":                  int64(c.FFT),
		"whisper.hop_length":                  int64(c.Hop),
		"whisper.chunk_length":                int64(c.ChunkSecond),
		"whisper.multilingual":                false,
		"tokenizer.ggml.model":                "gpt2",
		"tokenizer.ggml.tokens":               tokens,
		"tokenizer.ggml.token_type":           types,
	}
}

// pieceWords splits text into GPT-2's words: a run of letters, of digits
// or of other signs, each with the space before it.
var pieceWords = regexp.MustCompile(` ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+`)

// learnBytePieces learns a byte-level BPE vocabulary of at most size
// tokens from texts, as GPT-2's: the 256 bytes as printable characters,
// then the pairs that most often stand side by side in the texts' words
// (text.LearnMerges).
func learnBytePieces(texts []string, size int) (tokens []string, merges [][2]string) {
	for b := range 256 {
		tokens = append(tokens, string(byteRuneOf(byte(b))))
	}
	counts := map[string]int{}
	for _, s := range texts {
		for _, w := range pieceWords.FindAllString(" "+strings.TrimSpace(s), -1) {
			counts[w]++
		}
	}
	var words [][]string
	var weights []int
	for w, n := range counts {
		syms := make([]string, len(w))
		for i := range len(w) {
			syms[i] = string(byteRuneOf(w[i]))
		}
		words = append(words, syms)
		weights = append(weights, n)
	}
	seen := map[string]bool{}
	for _, t := range tokens {
		seen[t] = true
	}
	for _, m := range text.LearnMerges(words, weights, max(0, size-len(tokens))) {
		merges = append(merges, m)
		if t := m[0] + m[1]; !seen[t] {
			seen[t] = true
			tokens = append(tokens, t)
		}
	}
	return tokens, merges
}

// byteRuneOf is GPT-2's printable character for byte b.
func byteRuneOf(b byte) rune { return byteRunes[b] }

// byteRunes is runeByte the other way round, built the same way: the
// printable bytes stand for themselves and the rest, in order, for the
// characters from U+0100 on.
var byteRunes = func() (rs [256]rune) {
	n := 0
	for b := range 256 {
		rs[b] = rune(b)
		if !(b >= '!' && b <= '~' || b >= 0xA1 && b <= 0xAC || b >= 0xAE) {
			rs[b] = rune(256 + n)
			n++
		}
	}
	return rs
}()

// pieceEncoder splits text into the tokens of a learned vocabulary, merging
// each word's pairs lowest rank first.
type pieceEncoder struct {
	ids   map[string]int32
	ranks map[[2]string]int
}

func newPieceEncoder(tokens []string, merges [][2]string) *pieceEncoder {
	e := &pieceEncoder{ids: map[string]int32{}, ranks: map[[2]string]int{}}
	for i, t := range tokens {
		e.ids[t] = int32(i)
	}
	for i, m := range merges {
		if _, dup := e.ranks[m]; !dup {
			e.ranks[m] = i
		}
	}
	return e
}

func (e *pieceEncoder) encode(s string) []int32 {
	var out []int32
	for _, w := range pieceWords.FindAllString(s, -1) {
		syms := make([]string, len(w))
		for i := range len(w) {
			syms[i] = string(byteRuneOf(w[i]))
		}
		for len(syms) > 1 {
			best, at := -1, -1
			for i := 0; i+1 < len(syms); i++ {
				if r, ok := e.ranks[[2]string{syms[i], syms[i+1]}]; ok && (best < 0 || r < best) {
					best, at = r, i
				}
			}
			if at < 0 {
				break
			}
			syms = append(syms[:at], append([]string{syms[at] + syms[at+1]}, syms[at+2:]...)...)
		}
		for _, sym := range syms {
			out = append(out, e.ids[sym])
		}
	}
	return out
}
