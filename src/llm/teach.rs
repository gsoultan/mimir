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

//! A language model taught from scratch (Go mimir's `llm.Teach`): a
//! SentencePiece vocabulary learned from the texts, a Llama-shaped decoder
//! that learns to write each next token of them, and a file of its weights
//! named as a GGUF file names them, which [`Pretrained`](super::Pretrained)
//! and Go mimir open.

use super::net::NAMES;
use super::{Llm, LlmConfig};
use crate::error::{Result, StatError};
use crate::model::weights::Weights;
use crate::nn::optim::Optimizer;
use crate::random::Rng;
use crate::tensor::Tape;
use crate::text::{learn_pieces, Pieces};
use mim::tokenizer::{Encoder, Tokenizer};
use mim::{Metadata, MetadataView, Value};
use std::ops::Range;
use std::path::Path;

/// How [`teach`] shapes a language model and how it learns. The default
/// is a model of about 5 million parameters, small enough to learn on one
/// machine from a few megabytes of text.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Teaching {
    /// Each token's vector (256).
    pub embed: usize,
    /// Decoder blocks (4).
    pub layers: usize,
    /// Attention heads of each block (4); they divide `embed` into heads
    /// of an even width.
    pub heads: usize,
    /// Width of each block's feed-forward layer (688).
    pub hidden: usize,
    /// The most tokens the model reads at once, and the length of the
    /// pieces it learns from (256).
    pub context: usize,
    /// The most tokens of the vocabulary learned from the texts (4 000).
    pub vocab: usize,
    /// Passes over the texts (10).
    pub epochs: usize,
    /// Pieces each step learns from (16).
    pub batch: usize,
    /// `AdamW`'s peak learning rate, reached after a warm-up and then
    /// lowered along a cosine to a tenth (1e-3).
    pub lr: f64,
    /// When above 0, the most steps in all, whatever `epochs` says.
    pub steps: usize,
    /// Makes the weights and the order of the pieces the same each time.
    pub seed: u64,
}

impl Default for Teaching {
    fn default() -> Self {
        Self {
            embed: 256,
            layers: 4,
            heads: 4,
            hidden: 688,
            context: 256,
            vocab: 4000,
            epochs: 10,
            batch: 16,
            lr: 1e-3,
            steps: 0,
            seed: 0,
        }
    }
}

/// How a model that [`teach`] built did.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Taught {
    /// The mean cross-entropy per token of the last epoch.
    pub loss: f64,
    /// The mean cross-entropy per token of the held texts (0 without).
    pub held_loss: f64,
    /// The share of the held texts' tokens it guessed right (0 without).
    pub held_right: f64,
    /// The tokens it learned from.
    pub tokens: usize,
    /// The steps it took.
    pub steps: usize,
}

const TOO_LITTLE: StatError =
    StatError::InvalidParameter("too little text to teach a language model from");

/// Builds a Llama-shaped decoder from scratch, with a SentencePiece
/// vocabulary learned from `texts` ([`learn_pieces`]), teaches it to write
/// each next token of the texts, and writes it to `path` as a `.mim` file
/// of weights and metadata named as a GGUF file names them:
/// [`Pretrained::open`](super::Pretrained::open) reads it, and
/// `mim::tokenizer::Tokenizer` its vocabulary. Each text is one document:
/// it starts with `<s>` and ends with `</s>`. `held` are texts it does not
/// learn from, scored once it has learned. `progress` is told the epoch,
/// the epochs and the mean loss of each epoch as it ends; it returns
/// whether to go on.
///
/// AdamW (betas 0.9 and 0.95, weight decay 0.1, gradients of norm at most
/// one) learns from pieces of `context` tokens in a shuffled order; the
/// learning rate warms up over a tenth of the steps (at most 100), then
/// follows a cosine down to a tenth. Embeddings and projections start from
/// N(0, 0.02²), the last projection of each block's attention and MLP
/// scaled down by √(2·layers), as GPT-2 does, and the norms from 1.
///
/// # Errors
///
/// [`StatError::InvalidParameter`] for a shape that does not fit together,
/// or texts that make fewer than two pieces of `context` tokens;
/// [`StatError::NaNInput`] if the loss stops being a number (a smaller
/// learning rate helps); [`StatError::Io`] if the file cannot be written.
pub fn teach<S: AsRef<str>, H: AsRef<str>>(
    path: impl AsRef<Path>,
    texts: &[S],
    held: &[H],
    how: &Teaching,
    mut progress: impl FnMut(usize, usize, f64) -> bool,
) -> Result<Taught> {
    let o = *how;
    if o.heads == 0
        || !o.embed.is_multiple_of(o.heads)
        || !(o.embed / o.heads).is_multiple_of(2)
        || [o.layers, o.hidden, o.context, o.epochs, o.batch].contains(&0)
        || !(o.lr > 0.0 && o.lr.is_finite())
    {
        return Err(StatError::InvalidParameter(
            "a model to teach takes heads of an even width, and steps",
        ));
    }
    let kept: Vec<&str> = texts
        .iter()
        .map(AsRef::as_ref)
        .filter(|t| !t.trim().is_empty())
        .collect();
    let pieces = learn_pieces(&kept, o.vocab);
    let md = metadata(&o, &pieces);
    let bytes = md
        .encode()
        .map_err(|_| StatError::BadModel("the metadata"))?;
    let view = MetadataView::parse(&bytes).map_err(|_| StatError::BadModel("the metadata"))?;
    let tok = Tokenizer::new(&view).map_err(|_| StatError::BadModel("the vocabulary"))?;
    let mut enc = Encoder::new();
    let mut stream = |texts: &mut dyn Iterator<Item = &str>| -> Result<Vec<u32>> {
        let mut s = Vec::new();
        for t in texts {
            tok.encode(t, true, &mut enc, &mut s)
                .map_err(|_| StatError::InvalidParameter("a text of 1 GiB or more"))?;
            s.push(tok.eos());
        }
        Ok(s)
    };
    let all = stream(&mut kept.iter().copied())?;
    let learn = cut(all.len(), o.context);
    if learn.len() < 2 {
        return Err(TOO_LITTLE);
    }
    let mut cfg = LlmConfig::llama(
        pieces.tokens.len(),
        o.context + 1,
        o.embed,
        o.hidden,
        o.layers,
        o.heads,
        o.heads,
    );
    // llama.cpp's layout, which a GGUF file of a Llama model holds.
    cfg.rope_interleaved = true;
    let mut tape = Tape::<f32>::new();
    let mut rng = Rng::seed_from_u64(o.seed);
    let mut llm = Llm::new(&mut tape, cfg, &mut rng)?;
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    let deep = (1.0 / (2.0 * o.layers as f64).sqrt()) as f32;
    for b in &llm.blocks {
        for p in [b.proj[3].w, b.proj[6].w] {
            tape.param_mut(p)?.0.iter_mut().for_each(|v| *v *= deep);
        }
    }
    let mut opt = Optimizer::adamw(o.lr)
        .betas(0.9, 0.95)
        .weight_decay(0.1)
        .clip_grad_norm(1.0);
    let per_epoch = learn.len().div_ceil(o.batch);
    let mut total = per_epoch.saturating_mul(o.epochs);
    if o.steps > 0 {
        total = total.min(o.steps);
    }
    let warm = (total / 10).clamp(1, 100);
    let epochs = total.div_ceil(per_epoch);
    let mut got = Taught {
        tokens: all.len(),
        ..Taught::default()
    };
    let mut order: Vec<usize> = (0..learn.len()).collect();
    let (mut tokens, mut mask) = (Vec::new(), Vec::new());
    for epoch in 0..epochs {
        rng.shuffle(&mut order);
        let (mut sum, mut n) = (0.0, 0usize);
        for chunk in order.chunks(o.batch) {
            if got.steps >= total {
                break;
            }
            #[allow(clippy::cast_precision_loss)]
            let lr = if got.steps < warm {
                o.lr * (got.steps + 1) as f64 / warm as f64
            } else {
                let f = (got.steps - warm) as f64 / (total - warm).max(1) as f64;
                o.lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f64::consts::PI * f).cos()))
            };
            opt.set_lr(lr);
            // Rows of one length: a short piece is padded with `</s>`
            // after its end, which it does not learn from.
            let longest = chunk.iter().map(|&i| learn[i].len()).max().unwrap_or(0);
            tokens.clear();
            mask.clear();
            for &i in chunk {
                let r = learn[i].clone();
                let len = r.len();
                tokens.extend_from_slice(&all[r]);
                tokens.resize(tokens.len() + longest - len, tok.eos());
                mask.extend((0..longest).map(|j| j < len));
            }
            let loss = llm.loss(&mut tape, &tokens, chunk.len(), Some(&mask))?;
            let v = f64::from(tape.value(loss)?.item()?);
            if !v.is_finite() {
                return Err(StatError::NaNInput);
            }
            tape.backward(loss)?;
            opt.step(&mut tape)?;
            tape.clear_grads();
            tape.reset();
            sum += v;
            n += 1;
            got.steps += 1;
        }
        if n > 0 {
            #[allow(clippy::cast_precision_loss)]
            let mean = sum / n as f64;
            got.loss = mean;
        }
        if !progress(epoch + 1, epochs, got.loss) {
            break;
        }
    }
    let held_stream = stream(&mut held.iter().map(AsRef::as_ref))?;
    let (mut loss, mut right, mut count) = (0.0, 0usize, 0usize);
    for r in cut(held_stream.len(), o.context) {
        let (l, ri, c) = llm.score(&mut tape, &held_stream[r], 1, None)?;
        tape.reset();
        #[allow(clippy::cast_precision_loss)]
        let lc = l * c as f64;
        loss += lc;
        right += ri;
        count += c;
    }
    if count > 0 {
        #[allow(clippy::cast_precision_loss)]
        let c = count as f64;
        got.held_loss = loss / c;
        #[allow(clippy::cast_precision_loss)]
        let r = right as f64;
        got.held_right = r / c;
    }
    write(path.as_ref(), &tape, &llm, md)?;
    Ok(got)
}

/// The pieces of a stream of `len` tokens: `context + 1` tokens each, one
/// more than the model reads, so that each of its tokens has a next one to
/// learn; each starts where the one before ends.
fn cut(len: usize, context: usize) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    let mut i = 0;
    while i + 1 < len {
        let end = len.min(i + context + 1);
        if end - i >= 2 {
            out.push(i..end);
        }
        i += context;
    }
    out
}

/// The metadata of a model [`teach`] builds, as a GGUF file of a Llama
/// model holds it.
fn metadata(o: &Teaching, p: &Pieces) -> Metadata {
    let int = |v: usize| Value::Int(i64::try_from(v).unwrap_or(i64::MAX));
    let mut md = Metadata::new();
    let text = |s: &str| Value::String(s.to_owned());
    md.insert("general.architecture", text("llama"));
    md.insert("general.name", text("taught from scratch"));
    md.insert("llama.context_length", int(o.context));
    md.insert("llama.embedding_length", int(o.embed));
    md.insert("llama.feed_forward_length", int(o.hidden));
    md.insert("llama.block_count", int(o.layers));
    md.insert("llama.attention.head_count", int(o.heads));
    md.insert("llama.attention.head_count_kv", int(o.heads));
    md.insert("llama.rope.dimension_count", int(o.embed / o.heads));
    md.insert("llama.rope.freq_base", Value::Float(10_000.0));
    md.insert("llama.attention.layer_norm_rms_epsilon", Value::Float(1e-5));
    md.insert("llama.vocab_size", int(p.tokens.len()));
    p.write_metadata(&mut md);
    md
}

/// Writes the weights by their GGUF names, matrices as `[out, in]`.
fn write(path: &Path, tape: &Tape<f32>, llm: &Llm, md: Metadata) -> Result<()> {
    let mut plain: Vec<(String, _)> = vec![
        ("token_embd.weight".to_owned(), llm.embed),
        ("output_norm.weight".to_owned(), llm.norm),
    ];
    let mut turned: Vec<(String, _)> = Vec::new();
    if let Some(out) = llm.output {
        turned.push(("output.weight".to_owned(), out));
    }
    for (l, b) in llm.blocks.iter().enumerate() {
        plain.push((format!("blk.{l}.attn_norm.weight"), b.attn_norm));
        plain.push((format!("blk.{l}.ffn_norm.weight"), b.mlp_norm));
        for (name, p) in NAMES.iter().zip(&b.proj) {
            turned.push((format!("blk.{l}.{name}.weight"), p.w));
        }
    }
    Weights::new()
        .with_metadata(md)
        .params("", tape, &plain)?
        .turned("", tape, &turned)?
        .save(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::Pretrained;

    #[test]
    fn cuts_pieces_that_overlap_by_one() {
        assert_eq!(cut(10, 4), [0..5, 4..9, 8..10]);
        assert_eq!(cut(9, 4), [0..5, 4..9]);
        assert!(cut(1, 4).is_empty());
    }

    #[test]
    fn rejects_too_little_text() {
        let path = std::env::temp_dir().join("mimir-teach-little.mim");
        let how = Teaching {
            context: 64,
            ..Teaching::default()
        };
        let r = teach(&path, &["hi"], &[] as &[&str], &how, |_, _, _| true);
        assert_eq!(r, Err(TOO_LITTLE));
        let how = Teaching {
            heads: 3,
            ..Teaching::default()
        };
        assert!(teach(&path, &["hi"], &[] as &[&str], &how, |_, _, _| true).is_err());
    }

    #[test]
    fn teaches_a_model_that_pretrained_opens() {
        let texts: Vec<String> = (0..40)
            .map(|i| format!("the cat {} sat on the mat and the dog ran {}", i % 3, i % 5))
            .collect();
        let held = ["the cat 1 sat on the mat and the dog ran 2"];
        let how = Teaching {
            embed: 32,
            layers: 2,
            heads: 2,
            hidden: 64,
            context: 16,
            vocab: 300,
            epochs: 30,
            batch: 8,
            lr: 3e-3,
            ..Teaching::default()
        };
        let path = std::env::temp_dir().join("mimir-teach.mim");
        let mut losses = Vec::new();
        let got = teach(&path, &texts, &held, &how, |_, _, l| {
            losses.push(l);
            true
        });
        let got = match got {
            Ok(g) => g,
            Err(e) => panic!("teach: {e}"),
        };
        assert!(got.steps > 0 && got.tokens > 100);
        assert!(losses.len() == 30);
        assert!(losses[29] < losses[0] * 0.5, "{losses:?}");
        assert!(got.held_right > 0.5, "{got:?}");
        // The file opens as a pretrained model, whose vocabulary and
        // predictions are those it learned.
        let bytes = std::fs::read(&path).unwrap_or_default();
        let file = mim::File::parse(&bytes);
        let md = file.as_ref().ok().and_then(|f| f.metadata().ok());
        let tok = md.as_ref().and_then(|md| Tokenizer::new(md).ok());
        let Some(tok) = tok else {
            panic!("no vocabulary in the file")
        };
        let mut ids = Vec::new();
        let r = tok.encode(held[0], true, &mut Encoder::new(), &mut ids);
        assert!(r.is_ok());
        ids.push(tok.eos());
        let mut m = match Pretrained::open(&path) {
            Ok(m) => m,
            Err(e) => panic!("open: {e}"),
        };
        let learn = vec![true; ids.len()];
        let s = m.score(&[&ids], &[&learn]);
        let s = match s {
            Ok(s) => s,
            Err(e) => panic!("score: {e}"),
        };
        assert!(
            (s.loss - got.held_loss).abs() < 1e-3 * got.held_loss.max(1.0),
            "{s:?} {got:?}"
        );
        #[allow(clippy::cast_precision_loss)]
        let right = s.right as f64 / s.total as f64;
        assert!((right - got.held_right).abs() < 1e-9, "{s:?} {got:?}");
        let _ = std::fs::remove_file(&path);
    }
}
