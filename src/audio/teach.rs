// Copyright (c) 2026 Gembit Soultan Shirazi
// SPDX-License-Identifier: Apache-2.0
//
// This file is part of mimir, a machine learning framework,
// created and owned by Gembit Soultan Shirazi.
// It is licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License in the LICENSE file at the root
// of this repository or at http://www.apache.org/licenses/LICENSE-2.0.
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.

//! Whisper taught from scratch (Go mimir's `whisper.Teach`): a byte-level
//! vocabulary learned from the transcripts, an encoder of sound and a
//! decoder of words taught to write each recording's words, and a file that
//! [`Whisper`](super::Whisper) opens as it opens one converted from Hugging
//! Face.

use super::whisper::{feature_mel, log_mel, WhisperConfig};
use crate::error::{Result, StatError};
use crate::model::weights::Weights;
use crate::nn::layers::Conv1dLayer;
use crate::nn::optim::Optimizer;
use crate::nn::{Embedding, LayerNorm, Linear, Module, MultiheadAttention};
use crate::random::Rng;
use crate::tensor::{Conv1d, Tape, Tensor, Var};
use crate::text::bpe::{learn_byte_pieces, BytePieces};
use mim::{Metadata, Value};
use std::path::Path;

/// A recording and the words said in it, which [`teach_whisper`] learns to
/// write down.
#[derive(Debug, Clone, Copy)]
pub struct Recording<'a> {
    /// Samples at 16 000 a second, between −1 and 1; those past the
    /// window are left out.
    pub samples: &'a [f32],
    /// The words said.
    pub text: &'a str,
}

/// How [`teach_whisper`] shapes a Whisper model and how it learns. The
/// default is a small English model, about 3 million parameters, that
/// hears 5 seconds at a time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WhisperTeaching {
    /// Each position's vector (192).
    pub dim: usize,
    /// Layers of the encoder and of the decoder (3 and 3).
    pub layers: [usize; 2],
    /// Attention heads of every layer (3); they divide `dim`.
    pub heads: usize,
    /// Width of each feed-forward layer (768).
    pub hidden: usize,
    /// Seconds of a window (5).
    pub seconds: usize,
    /// The most tokens of a transcript, the special ones included (64).
    pub text_context: usize,
    /// The most tokens of the vocabulary, the 3 special ones included
    /// (2 000).
    pub vocab: usize,
    /// Passes over the recordings (40).
    pub epochs: usize,
    /// Recordings each step learns from (16).
    pub batch: usize,
    /// `AdamW`'s peak learning rate, reached after a warm-up and then
    /// lowered along a cosine to a twentieth (1e-3).
    pub lr: f64,
    /// Makes the weights and the order of the recordings the same each
    /// time.
    pub seed: u64,
}

impl Default for WhisperTeaching {
    fn default() -> Self {
        Self {
            dim: 192,
            layers: [3, 3],
            heads: 3,
            hidden: 768,
            seconds: 5,
            text_context: 64,
            vocab: 2000,
            epochs: 40,
            batch: 16,
            lr: 1e-3,
            seed: 0,
        }
    }
}

/// The fewest recordings [`teach_whisper`] learns from.
pub const MIN_RECORDINGS: usize = 8;

const SPECIALS: [&str; 3] = ["<|endoftext|>", "<|startoftranscript|>", "<|notimestamps|>"];

/// Builds an English Whisper model from scratch, with a byte-level
/// vocabulary learned from the transcripts, teaches it to write each
/// recording's words after `<|startoftranscript|><|notimestamps|>`, and
/// writes it to `path` as a `.mim` file that
/// [`Whisper::open`](super::Whisper::open) reads, as it reads one converted
/// from Hugging Face. `progress` is told the epoch, the epochs and the
/// mean loss of each as it ends; it returns whether to go on.
///
/// AdamW (weight decay 0.01, gradients clipped to norm 1) learns; the
/// learning rate warms up over a tenth of the steps (at most 200), then
/// follows a cosine down to a twentieth.
///
/// # Errors
///
/// [`StatError::NotEnoughData`] for fewer than [`MIN_RECORDINGS`]
/// recordings with samples and words; [`StatError::InvalidParameter`] for
/// a shape that does not fit; [`StatError::NaNInput`] if the loss stops
/// being a number; [`StatError::Io`] if the file cannot be written.
pub fn teach_whisper(
    path: impl AsRef<Path>,
    recordings: &[Recording<'_>],
    how: &WhisperTeaching,
    mut progress: impl FnMut(usize, usize, f64) -> bool,
) -> Result<()> {
    let o = *how;
    if o.heads == 0
        || !o.dim.is_multiple_of(o.heads)
        || o.layers.contains(&0)
        || o.hidden == 0
        || o.seconds == 0
        || o.text_context < 8
        || o.vocab <= SPECIALS.len()
        || o.epochs == 0
        || o.batch == 0
        || !(o.lr > 0.0 && o.lr.is_finite())
    {
        return Err(StatError::InvalidParameter(
            "a Whisper to teach takes heads that divide its width, and steps",
        ));
    }
    let mut c = WhisperConfig {
        vocab: 0,
        dim: o.dim,
        mels: 80,
        audio_context: 0,
        text_context: o.text_context,
        layers: o.layers,
        heads: [o.heads; 2],
        hidden: [o.hidden; 2],
        rate: 16_000,
        fft: 400,
        hop: 160,
        seconds: o.seconds,
    };
    c.audio_context = c.frames() / 2;
    let kept: Vec<&Recording<'_>> = recordings
        .iter()
        .filter(|r| !r.text.trim().is_empty() && !r.samples.is_empty())
        .collect();
    if kept.len() < MIN_RECORDINGS {
        return Err(StatError::NotEnoughData {
            needed: MIN_RECORDINGS,
            got: kept.len(),
        });
    }
    let texts: Vec<&str> = kept.iter().map(|r| r.text).collect();
    let (mut tokens, merges) = learn_byte_pieces(&texts, o.vocab - SPECIALS.len());
    let pieces = BytePieces::new(&tokens, &merges);
    let eos = u32::try_from(tokens.len()).map_err(|_| StatError::MemoryBudget)?;
    let (sot, no_times) = (eos + 1, eos + 2);
    tokens.extend(SPECIALS.iter().map(|s| (*s).to_owned()));
    c.vocab = tokens.len();
    // Each recording heard once, and its words tokenized.
    let mut mel = feature_mel(&c)?;
    let (mut window, mut one) = (Vec::new(), Vec::new());
    let per = c.mels * c.frames();
    let mut mels = Vec::with_capacity(kept.len() * per);
    let mut seqs: Vec<Vec<u32>> = Vec::with_capacity(kept.len());
    for r in &kept {
        let s = &r.samples[..r.samples.len().min(c.samples())];
        log_mel(&c, &mut mel, &mut window, s, &mut one)?;
        mels.extend_from_slice(&one);
        let mut ids = Vec::new();
        pieces.encode(&format!(" {}", r.text.trim()), &mut ids);
        ids.truncate(c.text_context - 3);
        let mut seq = vec![sot, no_times];
        seq.extend_from_slice(&ids);
        seq.push(eos);
        seqs.push(seq);
    }
    let mut tape = Tape::<f32>::new();
    let mut rng = Rng::seed_from_u64(o.seed);
    let mut t = Trainee::new(&mut tape, &c, &mut rng)?;
    let mut opt = Optimizer::adamw(o.lr)
        .weight_decay(0.01)
        .clip_grad_norm(1.0);
    let steps = kept.len().div_ceil(o.batch) * o.epochs;
    let warm = (steps / 10).clamp(1, 200);
    let mut step = 0usize;
    let mut order: Vec<usize> = (0..kept.len()).collect();
    let mut b = Batch::default();
    for epoch in 0..o.epochs {
        rng.shuffle(&mut order);
        let (mut sum, mut count) = (0.0, 0usize);
        for part in order.chunks(o.batch) {
            #[allow(clippy::cast_precision_loss)]
            let lr = if step < warm {
                o.lr * (step + 1) as f64 / warm as f64
            } else {
                let f = (step - warm) as f64 / (steps - warm).max(1) as f64;
                o.lr * (0.05 + 0.95 * 0.5 * (1.0 + (std::f64::consts::PI * f).cos()))
            };
            opt.set_lr(lr);
            b.fill(part, &mels, per, &seqs, eos);
            let loss = t.loss(&mut tape, &c, &b, part.len())?;
            let v = f64::from(tape.value(loss)?.item()?);
            if !v.is_finite() {
                return Err(StatError::NaNInput);
            }
            tape.backward(loss)?;
            opt.step(&mut tape)?;
            tape.clear_grads();
            tape.reset();
            sum += v;
            count += 1;
            step += 1;
        }
        #[allow(clippy::cast_precision_loss)]
        let mean = sum / count.max(1) as f64;
        if count > 0 && !progress(epoch + 1, o.epochs, mean) {
            break;
        }
    }
    t.save(path.as_ref(), &tape, &c, &tokens)
}

/// A batch laid out for the tape, with buffers kept from step to step.
#[derive(Default)]
struct Batch {
    mels: Vec<f32>,
    /// Each position's token, `[n, s]`, padded with `<|endoftext|>`.
    tokens: Vec<usize>,
    /// The positions that learn their next token, and that token.
    rows: Vec<usize>,
    next: Vec<usize>,
    s: usize,
}

impl Batch {
    fn fill(&mut self, part: &[usize], mels: &[f32], per: usize, seqs: &[Vec<u32>], pad: u32) {
        self.mels.clear();
        for &k in part {
            self.mels.extend_from_slice(&mels[k * per..(k + 1) * per]);
        }
        let s = part.iter().map(|&k| seqs[k].len() - 1).max().unwrap_or(1);
        self.s = s;
        self.tokens.clear();
        self.rows.clear();
        self.next.clear();
        for (i, &k) in part.iter().enumerate() {
            let r = &seqs[k];
            for j in 0..s {
                if j + 1 < r.len() {
                    self.tokens.push(r[j] as usize);
                    // The token after the start of the transcript is always
                    // the one that leaves out times, which is not learned.
                    if j >= 1 {
                        self.rows.push(i * s + j);
                        self.next.push(r[j + 1] as usize);
                    }
                } else {
                    self.tokens.push(pad as usize);
                }
            }
        }
    }
}

/// A block of the encoder, or of the decoder with attention to the sound.
struct Block {
    norm: LayerNorm,
    attn: MultiheadAttention,
    cross: Option<(LayerNorm, MultiheadAttention)>,
    mlp_norm: LayerNorm,
    up: Linear,
    down: Linear,
}

impl Block {
    fn new(tape: &mut Tape<f32>, c: &WhisperConfig, decoder: bool, rng: &mut Rng) -> Result<Self> {
        let i = usize::from(decoder);
        let (d, h) = (c.dim, c.heads[i]);
        let norm =
            |tape: &mut Tape<f32>| -> Result<LayerNorm> { Ok(LayerNorm::new(tape, d)?.eps(1e-5)) };
        let attn =
            |tape: &mut Tape<f32>, rng: &mut Rng, causal: bool| -> Result<MultiheadAttention> {
                let a = MultiheadAttention::new(tape, d, h, rng)?.causal(causal);
                // Whisper's keys have no bias.
                if let Some(b) = a.k.bias {
                    tape.param_mut(b)?.0.fill(0.0);
                    tape.set_trainable(b, false)?;
                }
                Ok(a)
            };
        Ok(Self {
            norm: norm(tape)?,
            attn: attn(tape, rng, decoder)?,
            cross: if decoder {
                Some((norm(tape)?, attn(tape, rng, false)?))
            } else {
                None
            },
            mlp_norm: norm(tape)?,
            up: Linear::new(tape, d, c.hidden[i], rng)?,
            down: Linear::new(tape, c.hidden[i], d, rng)?,
        })
    }

    fn forward(&mut self, tape: &mut Tape<f32>, x: Var, heard: Option<Var>) -> Result<Var> {
        let h = self.norm.forward(tape, x)?;
        let a = self.attn.attend(tape, h, h)?;
        let mut x = tape.add(x, a)?;
        if let (Some((norm, cross)), Some(heard)) = (&mut self.cross, heard) {
            let h = norm.forward(tape, x)?;
            let a = cross.attend(tape, h, heard)?;
            x = tape.add(x, a)?;
        }
        let h = self.mlp_norm.forward(tape, x)?;
        let h = self.up.forward(tape, h)?;
        let h = tape.gelu(h)?;
        let h = self.down.forward(tape, h)?;
        tape.add(x, h)
    }
}

/// A Whisper model whose every weight learns.
struct Trainee {
    conv: [Conv1dLayer; 2],
    /// `[audio_context, dim]`, starting from sinusoids.
    places: Var,
    encoder: Vec<Block>,
    heard: LayerNorm,
    words: Embedding,
    /// `[text_context, dim]`.
    word_places: Var,
    decoder: Vec<Block>,
    last: LayerNorm,
}

impl Trainee {
    fn new(tape: &mut Tape<f32>, c: &WhisperConfig, rng: &mut Rng) -> Result<Self> {
        let d = c.dim;
        let spec = |stride| Conv1d {
            stride,
            padding: 1,
            dilation: 1,
            groups: 1,
        };
        let conv = [
            Conv1dLayer::with_spec(tape, c.mels, d, 3, spec(1), true, rng)?,
            Conv1dLayer::with_spec(tape, d, d, 3, spec(2), true, rng)?,
        ];
        let places = tape.param(sinusoids(c.audio_context, d)?)?;
        let mut normal = |std: f32, dims: &[usize]| -> Result<Tensor<f32>> {
            let mut x = Tensor::<f32>::randn(dims, rng)?;
            x.data_mut().iter_mut().for_each(|x| *x *= std);
            Ok(x)
        };
        let word_places = tape.param(normal(0.01, &[c.text_context, d])?)?;
        let table = normal(0.02, &[c.vocab, d])?;
        let words = Embedding::new(tape, c.vocab, d, rng)?;
        tape.param_mut(words.weight)?
            .0
            .copy_from_slice(table.data());
        let mut encoder = Vec::with_capacity(c.layers[0]);
        for _ in 0..c.layers[0] {
            encoder.push(Block::new(tape, c, false, rng)?);
        }
        let mut decoder = Vec::with_capacity(c.layers[1]);
        for _ in 0..c.layers[1] {
            decoder.push(Block::new(tape, c, true, rng)?);
        }
        Ok(Self {
            conv,
            places,
            encoder,
            heard: LayerNorm::new(tape, d)?.eps(1e-5),
            words,
            word_places,
            decoder,
            last: LayerNorm::new(tape, d)?.eps(1e-5),
        })
    }

    /// The mean cross-entropy of each transcript's next tokens.
    fn loss(
        &mut self,
        tape: &mut Tape<f32>,
        c: &WhisperConfig,
        b: &Batch,
        n: usize,
    ) -> Result<Var> {
        let d = c.dim;
        let x = tape.input_slice(&[n, c.mels, c.frames()], &b.mels)?;
        let x = self.conv[0].forward(tape, x)?;
        let x = tape.gelu(x)?;
        let x = self.conv[1].forward(tape, x)?;
        let x = tape.gelu(x)?;
        let x = tape.transpose(x, 1, 2)?;
        let mut x = tape.add(x, self.places)?;
        for l in &mut self.encoder {
            x = l.forward(tape, x, None)?;
        }
        let heard = self.heard.forward(tape, x)?;
        let s = b.s;
        let y = self.words.lookup(tape, &b.tokens)?;
        let y = tape.reshape(y, &[n, s, d])?;
        let places = tape.narrow(self.word_places, 0, 0, s)?;
        let mut y = tape.add(y, places)?;
        for l in &mut self.decoder {
            y = l.forward(tape, y, Some(heard))?;
        }
        let y = self.last.forward(tape, y)?;
        let y = tape.reshape(y, &[n * s, d])?;
        let y = tape.index_select(y, &b.rows)?;
        let w = tape.transpose(self.words.weight, 0, 1)?;
        let logits = tape.matmul(y, w)?;
        tape.cross_entropy(logits, &b.next)
    }

    /// Writes the weights by the names Hugging Face's Whisper gives them,
    /// with the metadata Go mimir's `mim-import` writes.
    fn save(
        &self,
        path: &Path,
        tape: &Tape<f32>,
        c: &WhisperConfig,
        tokens: &[String],
    ) -> Result<()> {
        let mut plain: Vec<(String, Var)> = vec![
            ("model.encoder.conv1.weight".into(), self.conv[0].weight),
            ("model.encoder.conv2.weight".into(), self.conv[1].weight),
            ("model.encoder.embed_positions.weight".into(), self.places),
            (
                "model.decoder.embed_tokens.weight".into(),
                self.words.weight,
            ),
            (
                "model.decoder.embed_positions.weight".into(),
                self.word_places,
            ),
        ];
        let mut turned: Vec<(String, Var)> = Vec::new();
        let norm = |plain: &mut Vec<(String, Var)>, name: &str, n: &LayerNorm| {
            plain.push((format!("{name}.weight"), n.gamma));
            plain.push((format!("{name}.bias"), n.beta));
        };
        let linear = |plain: &mut Vec<(String, Var)>,
                      turned: &mut Vec<(String, Var)>,
                      name: &str,
                      l: &Linear,
                      bias: bool| {
            turned.push((format!("{name}.weight"), l.weight));
            if let (true, Some(b)) = (bias, l.bias) {
                plain.push((format!("{name}.bias"), b));
            }
        };
        let attn = |plain: &mut Vec<(String, Var)>,
                    turned: &mut Vec<(String, Var)>,
                    name: &str,
                    a: &MultiheadAttention| {
            linear(plain, turned, &format!("{name}.q_proj"), &a.q, true);
            linear(plain, turned, &format!("{name}.k_proj"), &a.k, false);
            linear(plain, turned, &format!("{name}.v_proj"), &a.v, true);
            linear(plain, turned, &format!("{name}.out_proj"), &a.out, true);
        };
        for (side, blocks) in [("encoder", &self.encoder), ("decoder", &self.decoder)] {
            for (i, b) in blocks.iter().enumerate() {
                let p = format!("model.{side}.layers.{i}.");
                norm(&mut plain, &format!("{p}self_attn_layer_norm"), &b.norm);
                attn(&mut plain, &mut turned, &format!("{p}self_attn"), &b.attn);
                norm(&mut plain, &format!("{p}final_layer_norm"), &b.mlp_norm);
                linear(&mut plain, &mut turned, &format!("{p}fc1"), &b.up, true);
                linear(&mut plain, &mut turned, &format!("{p}fc2"), &b.down, true);
                if let Some((n, a)) = &b.cross {
                    norm(&mut plain, &format!("{p}encoder_attn_layer_norm"), n);
                    attn(&mut plain, &mut turned, &format!("{p}encoder_attn"), a);
                }
            }
        }
        norm(&mut plain, "model.encoder.layer_norm", &self.heard);
        norm(&mut plain, "model.decoder.layer_norm", &self.last);
        let mut w = Weights::new()
            .with_metadata(metadata(c, tokens))
            .params("", tape, &plain)?
            .turned("", tape, &turned)?;
        // The convolutions' biases are `[out, 1]` on the tape.
        for (i, conv) in self.conv.iter().enumerate() {
            if let Some(b) = conv.bias {
                let v = tape.value(b)?;
                let name = format!("model.encoder.conv{}.bias", i + 1);
                w = w.floats(&name, &[v.numel()], v.data())?;
            }
        }
        w.save(path)
    }
}

/// Whisper's positions of the sound: sines then cosines of each position
/// at wavelengths from 1 to 10 000 in a geometric row.
fn sinusoids(n: usize, d: usize) -> Result<Tensor<f32>> {
    let half = d / 2;
    #[allow(clippy::cast_precision_loss)]
    let step = 10_000f64.ln() / half.saturating_sub(1).max(1) as f64;
    let mut v = vec![0.0f32; n * d];
    for p in 0..n {
        for i in 0..half {
            #[allow(clippy::cast_precision_loss)]
            let a = p as f64 * (-step * i as f64).exp();
            #[allow(clippy::cast_possible_truncation)]
            {
                v[p * d + i] = a.sin() as f32;
                v[p * d + half + i] = a.cos() as f32;
            }
        }
    }
    Tensor::from_vec(&[n, d], v)
}

/// The metadata of a model [`teach_whisper`] builds, as Go mimir's
/// `mim-import` writes a converted Whisper model's.
fn metadata(c: &WhisperConfig, tokens: &[String]) -> Metadata {
    let int = |v: usize| Value::Int(i64::try_from(v).unwrap_or(i64::MAX));
    let text = |s: &str| Value::String(s.to_owned());
    let specials = tokens.len() - SPECIALS.len();
    let types: Vec<i64> = (0..tokens.len())
        .map(|i| if i >= specials { 3 } else { 1 })
        .collect();
    let mut md = Metadata::new();
    md.insert("general.architecture", text("whisper"));
    md.insert("general.name", text("taught from scratch"));
    md.insert("whisper.vocab_size", int(c.vocab));
    md.insert("whisper.embedding_length", int(c.dim));
    md.insert("whisper.mel_bins", int(c.mels));
    md.insert("whisper.encoder.context_length", int(c.audio_context));
    md.insert("whisper.decoder.context_length", int(c.text_context));
    for (i, side) in ["encoder", "decoder"].iter().enumerate() {
        md.insert(format!("whisper.{side}.block_count"), int(c.layers[i]));
        md.insert(format!("whisper.{side}.head_count"), int(c.heads[i]));
        md.insert(
            format!("whisper.{side}.feed_forward_length"),
            int(c.hidden[i]),
        );
    }
    md.insert("whisper.sample_rate", int(c.rate));
    md.insert("whisper.fft_length", int(c.fft));
    md.insert("whisper.hop_length", int(c.hop));
    md.insert("whisper.chunk_length", int(c.seconds));
    md.insert("whisper.multilingual", Value::Bool(false));
    md.insert("tokenizer.ggml.model", text("gpt2"));
    md.insert("tokenizer.ggml.tokens", Value::Strings(tokens.to_vec()));
    md.insert("tokenizer.ggml.token_type", Value::Ints(types));
    md
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::{Speech, Whisper};

    /// A second of tones whose pitches spell a word.
    fn tones(pitches: &[f64]) -> Vec<f32> {
        let rate = 16_000.0;
        let each = 4000;
        let mut v = Vec::with_capacity(each * pitches.len());
        for &f in pitches {
            for i in 0..each {
                #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
                v.push((0.5 * (2.0 * std::f64::consts::PI * f * i as f64 / rate).sin()) as f32);
            }
        }
        v
    }

    #[test]
    fn teaches_a_whisper_that_opens_and_writes_what_it_heard() {
        let words = [
            ("one", [300.0, 600.0]),
            ("two", [900.0, 450.0]),
            ("three", [1200.0, 300.0]),
            ("four", [500.0, 1500.0]),
            ("five", [2000.0, 700.0]),
            ("six", [350.0, 2500.0]),
            ("seven", [1800.0, 1100.0]),
            ("eight", [2800.0, 400.0]),
        ];
        let sounds: Vec<Vec<f32>> = words.iter().map(|(_, p)| tones(p)).collect();
        let recs: Vec<Recording<'_>> = words
            .iter()
            .zip(&sounds)
            .map(|((w, _), s)| Recording {
                samples: s,
                text: w,
            })
            .collect();
        let how = WhisperTeaching {
            dim: 32,
            layers: [1, 1],
            heads: 2,
            hidden: 64,
            seconds: 1,
            text_context: 16,
            vocab: 300,
            epochs: 150,
            batch: 8,
            lr: 3e-3,
            ..WhisperTeaching::default()
        };
        let path = std::env::temp_dir().join("mimir-teach-whisper.mim");
        let mut losses = Vec::new();
        let r = teach_whisper(&path, &recs, &how, |_, _, l| {
            losses.push(l);
            true
        });
        assert!(r.is_ok(), "{r:?}");
        assert!(losses[losses.len() - 1] < 0.1 * losses[0], "{losses:?}");
        let mut m = match Whisper::open(&path) {
            Ok(m) => m,
            Err(e) => panic!("open: {e}"),
        };
        let mut right = 0;
        let mut heard = Vec::new();
        for r in &recs {
            let t = m.transcribe(r.samples, &Speech::default());
            let t = match t {
                Ok(t) => t,
                Err(e) => panic!("transcribe: {e}"),
            };
            right += usize::from(t.text().trim() == r.text);
            heard.push(t.text());
        }
        assert!(right >= 7, "{right} of 8: {heard:?}");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn rejects_too_few_recordings() {
        let s = tones(&[440.0]);
        let recs = [Recording {
            samples: &s,
            text: "a",
        }];
        let path = std::env::temp_dir().join("mimir-teach-whisper-few.mim");
        let r = teach_whisper(&path, &recs, &WhisperTeaching::default(), |_, _, _| true);
        assert!(matches!(r, Err(StatError::NotEnoughData { .. })));
    }
}
