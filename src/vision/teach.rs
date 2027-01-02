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

//! CLIP taught from scratch (Go mimir's `clip.Teach`): a vocabulary learned
//! from the captions, an encoder of pictures and one of texts taught to
//! match each picture with its words, and a file that [`Clip`](super::Clip)
//! opens as it opens one converted from Hugging Face.

use super::image::Eye;
use super::{Image, Tower};
use crate::error::{Result, StatError};
use crate::model::weights::Weights;
use crate::nn::optim::Optimizer;
use crate::nn::{Activation, Conv2dLayer, Embedding, LayerNorm, Linear, Module, TransformerBlock};
use crate::random::Rng;
use crate::tensor::{Conv2d as ConvSpec, Tape, Tensor, Var};
use crate::text::bpe::{learn_clip_vocab, Bpe};
use mim::{Metadata, Value};
use std::path::Path;

/// A picture and the words that say what is in it, which [`teach_clip`]
/// learns to match.
#[derive(Debug, Clone, Copy)]
pub struct Captioned<'a> {
    /// The picture.
    pub image: Image<'a>,
    /// What is in it.
    pub text: &'a str,
}

/// How [`teach_clip`] shapes a CLIP model and how it learns. The default is
/// a small model, about 4 million parameters, that reads pictures at 64×64
/// pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClipTeaching {
    /// The encoder of pictures (4 layers of 192 features in 3 heads, a
    /// feed-forward width of 768, OpenAI's GELU).
    pub vision: Tower,
    /// The encoder of texts (as `vision`).
    pub text: Tower,
    /// The features of the shared space (128).
    pub width: usize,
    /// The side of the square the encoder sees, and of each patch of it,
    /// in pixels (64 and 8).
    pub image_size: usize,
    /// See [`image_size`](Self::image_size).
    pub patch_size: usize,
    /// The most tokens of a text, the start and end tokens included (32).
    pub context: usize,
    /// The most tokens the vocabulary learned from the texts holds (4 000).
    pub vocab: usize,
    /// Passes over the pairs (30).
    pub epochs: usize,
    /// Pairs each step learns from (64). Each picture is told apart from
    /// the batch's other texts, and each text from its other pictures, so
    /// a larger batch teaches more each step.
    pub batch: usize,
    /// `AdamW`'s peak learning rate, reached after a warm-up and then
    /// lowered along a cosine (5e-4).
    pub lr: f64,
    /// Mirrors pictures left to right at random as it learns, which teaches
    /// more from fewer pictures, unless the words say which side things
    /// are on.
    pub flip: bool,
    /// Makes the weights and the order of the pairs the same each time.
    pub seed: u64,
}

const TOWER: Tower = Tower {
    dim: 192,
    layers: 4,
    heads: 3,
    hidden: 768,
    eps: 1e-5,
    quick_gelu: true,
};

impl Default for ClipTeaching {
    fn default() -> Self {
        Self {
            vision: TOWER,
            text: TOWER,
            width: 128,
            image_size: 64,
            patch_size: 8,
            context: 32,
            vocab: 4000,
            epochs: 30,
            batch: 64,
            lr: 5e-4,
            flip: false,
            seed: 0,
        }
    }
}

/// The fewest pairs [`teach_clip`] learns from.
pub const MIN_PAIRS: usize = 8;

/// OpenAI's mean and deviation of red, green and blue.
const MEAN: [f64; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
const STD: [f64; 3] = [0.268_629_54, 0.261_302_58, 0.275_777_11];

/// Builds a CLIP model from scratch, with a vocabulary learned from the
/// pairs' own words ([`learn_clip_vocab`]), teaches it to match each
/// picture with its words by CLIP's contrastive loss over each batch, and
/// writes it to `path` as a `.mim` file that [`Clip::open`](super::Clip::open)
/// reads, as it reads one converted from Hugging Face. `progress` is told
/// the epoch, the epochs and the mean loss of each as it ends; it returns
/// whether to go on.
///
/// AdamW (weight decay 0.1, gradients clipped to norm 1) learns; the
/// learning rate warms up over a tenth of the steps (at most 200), then
/// follows a cosine down to 0. The scale of the similarities starts at
/// 1/0.07 and stays at most 100, as CLIP's does.
///
/// # Errors
///
/// [`StatError::NotEnoughData`] for fewer than [`MIN_PAIRS`] pairs with a
/// picture and words; [`StatError::InvalidParameter`] for a shape that does
/// not fit; [`StatError::NaNInput`] if the loss stops being a number;
/// [`StatError::Io`] if the file cannot be written.
pub fn teach_clip(
    path: impl AsRef<Path>,
    pairs: &[Captioned<'_>],
    how: &ClipTeaching,
    mut progress: impl FnMut(usize, usize, f64) -> bool,
) -> Result<()> {
    let o = *how;
    let fits =
        |t: &Tower| t.heads > 0 && t.dim.is_multiple_of(t.heads) && t.layers > 0 && t.hidden > 0;
    if o.patch_size == 0
        || !o.image_size.is_multiple_of(o.patch_size)
        || o.image_size == 0
        || !fits(&o.vision)
        || !fits(&o.text)
        || o.width == 0
        || o.context < 3
        || o.epochs == 0
        || o.batch < 2
        || !(o.lr > 0.0 && o.lr.is_finite())
    {
        return Err(StatError::InvalidParameter(
            "a CLIP to teach takes patches that tile its pictures, and heads that divide its towers",
        ));
    }
    let kept: Vec<&Captioned<'_>> = pairs.iter().filter(|p| !p.text.trim().is_empty()).collect();
    if kept.len() < MIN_PAIRS {
        return Err(StatError::NotEnoughData {
            needed: MIN_PAIRS,
            got: kept.len(),
        });
    }
    let texts: Vec<&str> = kept.iter().map(|p| p.text).collect();
    let (tokens, merges) = learn_clip_vocab(&texts, o.vocab);
    let token_refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
    let merge_refs: Vec<&str> = merges.iter().map(String::as_str).collect();
    let bpe = Bpe::new(&token_refs, &merge_refs)?;
    let (first, last) = (tokens.len() as u32 - 2, tokens.len() as u32 - 1);
    // Each picture prepared once, and each text tokenized.
    let s = o.image_size;
    let n = 3 * s * s;
    let mut eye = Eye::new(s, s, MEAN, STD);
    let mut px = vec![0.0f32; kept.len() * n];
    let mut ids: Vec<Vec<u32>> = Vec::with_capacity(kept.len());
    for (p, out) in kept.iter().zip(px.chunks_exact_mut(n)) {
        eye.see(&p.image, out)?;
        let mut t = vec![first];
        bpe.encode_into(p.text, o.context - 2, &mut t);
        t.push(last);
        ids.push(t);
    }
    let mut tape = Tape::<f32>::new();
    let mut rng = Rng::seed_from_u64(o.seed);
    let mut t = Trainee::new(&mut tape, &o, tokens.len(), &mut rng)?;
    let mut opt = Optimizer::adamw(o.lr).weight_decay(0.1).clip_grad_norm(1.0);
    let steps = kept.len().div_ceil(o.batch) * o.epochs;
    let warm = (steps / 10).clamp(1, 200);
    let mut step = 0usize;
    let mut order: Vec<usize> = (0..kept.len()).collect();
    let (mut batch, mut flat, mut ends) = (Vec::new(), Vec::new(), Vec::new());
    for epoch in 0..o.epochs {
        rng.shuffle(&mut order);
        let (mut sum, mut count) = (0.0, 0usize);
        for part in order.chunks(o.batch) {
            if part.len() < 2 {
                break;
            }
            #[allow(clippy::cast_precision_loss)]
            let lr = if step < warm {
                o.lr * (step + 1) as f64 / warm as f64
            } else {
                let f = (step - warm) as f64 / (steps - warm).max(1) as f64;
                o.lr * 0.5 * (1.0 + (std::f64::consts::PI * f).cos())
            };
            opt.set_lr(lr);
            batch.clear();
            for &k in part {
                let img = &px[k * n..(k + 1) * n];
                if o.flip && rng.next_u64() & 1 == 0 {
                    for row in img.chunks_exact(s) {
                        batch.extend(row.iter().rev());
                    }
                } else {
                    batch.extend_from_slice(img);
                }
            }
            let longest = part.iter().map(|&k| ids[k].len()).max().unwrap_or(1);
            flat.clear();
            ends.clear();
            for (i, &k) in part.iter().enumerate() {
                flat.extend_from_slice(&ids[k]);
                flat.resize((i + 1) * longest, last);
                ends.push(i * longest + ids[k].len() - 1);
            }
            let loss = t.loss(&mut tape, &batch, part.len(), &flat, longest, &ends)?;
            let v = f64::from(tape.value(loss)?.item()?);
            if !v.is_finite() {
                return Err(StatError::NaNInput);
            }
            tape.backward(loss)?;
            opt.step(&mut tape)?;
            tape.clear_grads();
            tape.reset();
            // The scale stays at most 100, as CLIP's does.
            #[allow(clippy::cast_possible_truncation)]
            let top = 100f64.ln() as f32;
            if let Some(v) = tape.param_mut(t.scale)?.0.first_mut() {
                *v = v.min(top);
            }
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
    t.save(path.as_ref(), &tape, &o, &tokens, &merges)
}

/// One of CLIP's encoders: pre-norm layers.
struct Stack {
    layers: Vec<TransformerBlock>,
}

impl Stack {
    fn new(tape: &mut Tape<f32>, t: &Tower, causal: bool, rng: &mut Rng) -> Result<Self> {
        let act = if t.quick_gelu {
            Activation::QuickGelu
        } else {
            Activation::Gelu
        };
        let mut layers = Vec::with_capacity(t.layers);
        for _ in 0..t.layers {
            layers.push(
                TransformerBlock::new(tape, t.dim, t.heads, t.hidden, rng)?
                    .norm_first(true)
                    .activation(act)
                    .eps(t.eps)
                    .causal(causal),
            );
        }
        Ok(Self { layers })
    }

    fn forward(&mut self, tape: &mut Tape<f32>, mut x: Var) -> Result<Var> {
        for l in &mut self.layers {
            x = l.forward(tape, x)?;
        }
        Ok(x)
    }
}

/// A CLIP model whose every weight learns.
struct Trainee {
    patch: Conv2dLayer,
    /// `[dim]`.
    class: Var,
    /// `[1 + patches, dim]`.
    places: Var,
    before: LayerNorm,
    vision: Stack,
    after: LayerNorm,
    to_shared: Linear,
    words: Embedding,
    /// `[context, dim]`.
    word_places: Var,
    text: Stack,
    last: LayerNorm,
    text_to_shared: Linear,
    /// The log of the scale of the similarities.
    scale: Var,
    grid: usize,
    size: usize,
}

impl Trainee {
    fn new(tape: &mut Tape<f32>, o: &ClipTeaching, vocab: usize, rng: &mut Rng) -> Result<Self> {
        let (v, t, p) = (&o.vision, &o.text, o.patch_size);
        let grid = o.image_size / p;
        let mut normal = |tape: &mut Tape<f32>, std: f32, dims: &[usize]| -> Result<Var> {
            let mut x = Tensor::<f32>::randn(dims, rng)?;
            x.data_mut().iter_mut().for_each(|x| *x *= std);
            tape.param(x)
        };
        let class = normal(tape, 0.02, &[v.dim])?;
        let places = normal(tape, 0.01, &[1 + grid * grid, v.dim])?;
        let word_places = normal(tape, 0.01, &[o.context, t.dim])?;
        #[allow(clippy::cast_possible_truncation)]
        let scale = tape.param(Tensor::from_vec(&[], vec![(1.0 / 0.07f64).ln() as f32])?)?;
        let patch =
            Conv2dLayer::with_spec(tape, 3, v.dim, (p, p), ConvSpec::new(p, 0), false, rng)?;
        let words = Embedding::new(tape, vocab, t.dim, rng)?;
        for w in [patch.weight, words.weight] {
            let mut x = Tensor::<f32>::randn(tape.value(w)?.dims(), rng)?;
            x.data_mut().iter_mut().for_each(|x| *x *= 0.02);
            tape.param_mut(w)?.0.copy_from_slice(x.data());
        }
        Ok(Self {
            patch,
            class,
            places,
            before: LayerNorm::new(tape, v.dim)?.eps(v.eps),
            vision: Stack::new(tape, v, false, rng)?,
            after: LayerNorm::new(tape, v.dim)?.eps(v.eps),
            to_shared: Linear::with_bias(tape, v.dim, o.width, false, rng)?,
            words,
            word_places,
            text: Stack::new(tape, t, true, rng)?,
            last: LayerNorm::new(tape, t.dim)?.eps(t.eps),
            text_to_shared: Linear::with_bias(tape, t.dim, o.width, false, rng)?,
            scale,
            grid,
            size: o.image_size,
        })
    }

    /// CLIP's loss: the cross-entropy of each picture's softmax over the
    /// batch's texts, and of each text's over its pictures, averaged.
    fn loss(
        &mut self,
        tape: &mut Tape<f32>,
        pixels: &[f32],
        n: usize,
        tokens: &[u32],
        longest: usize,
        ends: &[usize],
    ) -> Result<Var> {
        let s = self.size;
        let x = tape.input_slice(&[n, 3, s, s], pixels)?;
        let x = self.patch.forward(tape, x)?;
        let e = tape.value(self.class)?.numel();
        let g2 = self.grid * self.grid;
        let x = tape.reshape(x, &[n, e, g2])?;
        let x = tape.transpose(x, 1, 2)?;
        let cls = tape.reshape(self.class, &[1, 1, e])?;
        let cls = tape.expand(cls, &[n, 1, e])?;
        let x = tape.cat(&[cls, x], 1)?;
        let x = tape.add(x, self.places)?;
        let x = self.before.forward(tape, x)?;
        let x = self.vision.forward(tape, x)?;
        let x = tape.narrow(x, 1, 0, 1)?;
        let x = tape.reshape(x, &[n, e])?;
        let x = self.after.forward(tape, x)?;
        let img = self.to_shared.forward(tape, x)?;

        let idx: Vec<usize> = tokens.iter().map(|&t| t as usize).collect();
        let te = tape.value(self.word_places)?.dims()[1];
        let y = self.words.lookup(tape, &idx)?;
        let y = tape.reshape(y, &[n, longest, te])?;
        let places = tape.narrow(self.word_places, 0, 0, longest)?;
        let y = tape.add(y, places)?;
        let y = self.text.forward(tape, y)?;
        let y = self.last.forward(tape, y)?;
        let y = tape.reshape(y, &[n * longest, te])?;
        let y = tape.index_select(y, ends)?;
        let txt = self.text_to_shared.forward(tape, y)?;

        let img = unit(tape, img)?;
        let txt = unit(tape, txt)?;
        let tt = tape.transpose(txt, 0, 1)?;
        let logits = tape.matmul(img, tt)?;
        let k = tape.exp(self.scale)?;
        let logits = tape.mul(logits, k)?;
        let target: Vec<usize> = (0..n).collect();
        let a = tape.cross_entropy(logits, &target)?;
        let lt = tape.transpose(logits, 0, 1)?;
        let b = tape.cross_entropy(lt, &target)?;
        let l = tape.add(a, b)?;
        tape.scale(l, 0.5)
    }

    /// Writes the weights by the names Hugging Face's `CLIPModel` gives
    /// them, with the metadata Go mimir's `mim-import` writes.
    fn save(
        &self,
        path: &Path,
        tape: &Tape<f32>,
        o: &ClipTeaching,
        tokens: &[String],
        merges: &[String],
    ) -> Result<()> {
        let e = "vision_model.embeddings";
        let te = "text_model.embeddings";
        let mut plain: Vec<(String, Var)> = vec![
            (format!("{e}.patch_embedding.weight"), self.patch.weight),
            (format!("{e}.class_embedding"), self.class),
            (format!("{e}.position_embedding.weight"), self.places),
            (format!("{te}.token_embedding.weight"), self.words.weight),
            (format!("{te}.position_embedding.weight"), self.word_places),
        ];
        let mut turned: Vec<(String, Var)> = vec![
            ("visual_projection.weight".into(), self.to_shared.weight),
            ("text_projection.weight".into(), self.text_to_shared.weight),
        ];
        let norm = |plain: &mut Vec<(String, Var)>, name: &str, n: &LayerNorm| {
            plain.push((format!("{name}.weight"), n.gamma));
            plain.push((format!("{name}.bias"), n.beta));
        };
        norm(&mut plain, "vision_model.pre_layrnorm", &self.before);
        norm(&mut plain, "vision_model.post_layernorm", &self.after);
        norm(&mut plain, "text_model.final_layer_norm", &self.last);
        for (model, stack) in [("vision_model", &self.vision), ("text_model", &self.text)] {
            for (i, l) in stack.layers.iter().enumerate() {
                let p = format!("{model}.encoder.layers.{i}.");
                norm(&mut plain, &format!("{p}layer_norm1"), &l.norm1);
                norm(&mut plain, &format!("{p}layer_norm2"), &l.norm2);
                let a = &l.attn;
                for (name, lin) in [
                    ("self_attn.q_proj", &a.q),
                    ("self_attn.k_proj", &a.k),
                    ("self_attn.v_proj", &a.v),
                    ("self_attn.out_proj", &a.out),
                    ("mlp.fc1", &l.ff1),
                    ("mlp.fc2", &l.ff2),
                ] {
                    turned.push((format!("{p}{name}.weight"), lin.weight));
                    if let Some(b) = lin.bias {
                        plain.push((format!("{p}{name}.bias"), b));
                    }
                }
            }
        }
        let scale = tape.value(self.scale)?.data().to_vec();
        Weights::new()
            .with_metadata(metadata(o, tokens, merges))
            .params("", tape, &plain)?
            .turned("", tape, &turned)?
            .floats("logit_scale", &[], &scale)?
            .save(path)
    }
}

/// Each row of `x`, `[n, d]`, scaled to unit length.
fn unit(tape: &mut Tape<f32>, x: Var) -> Result<Var> {
    let sq = tape.mul(x, x)?;
    let s = tape.sum(sq, 1, true)?;
    let s = tape.shift(s, 1e-12)?;
    let s = tape.sqrt(s)?;
    tape.div(x, s)
}

/// The metadata of a model [`teach_clip`] builds, as Go mimir's `mim-import`
/// writes a converted CLIP model's.
fn metadata(o: &ClipTeaching, tokens: &[String], merges: &[String]) -> Metadata {
    let int = |v: usize| Value::Int(i64::try_from(v).unwrap_or(i64::MAX));
    let text = |s: &str| Value::String(s.to_owned());
    let mut md = Metadata::new();
    md.insert("general.architecture", text("clip"));
    md.insert("general.name", text("taught from scratch"));
    md.insert("clip.projection_dim", int(o.width));
    md.insert("clip.text.vocab_size", int(tokens.len()));
    md.insert("clip.text.context_length", int(o.context));
    md.insert("clip.vision.image_size", int(o.image_size));
    md.insert("clip.vision.patch_size", int(o.patch_size));
    md.insert("clip.image.resize", int(o.image_size));
    md.insert("clip.image.mean", Value::Floats(MEAN.to_vec()));
    md.insert("clip.image.std", Value::Floats(STD.to_vec()));
    md.insert("tokenizer.ggml.model", text("clip"));
    md.insert("tokenizer.ggml.tokens", Value::Strings(tokens.to_vec()));
    md.insert("tokenizer.ggml.merges", Value::Strings(merges.to_vec()));
    md.insert("tokenizer.ggml.bos_token_id", int(tokens.len() - 2));
    md.insert("tokenizer.ggml.eos_token_id", int(tokens.len() - 1));
    for (name, t) in [("text", &o.text), ("vision", &o.vision)] {
        md.insert(format!("clip.{name}.embedding_length"), int(t.dim));
        md.insert(format!("clip.{name}.block_count"), int(t.layers));
        md.insert(format!("clip.{name}.head_count"), int(t.heads));
        md.insert(format!("clip.{name}.feed_forward_length"), int(t.hidden));
        md.insert(
            format!("clip.{name}.layer_norm_epsilon"),
            Value::Float(t.eps),
        );
        let act = if t.quick_gelu { "quick_gelu" } else { "gelu" };
        md.insert(format!("clip.{name}.activation"), text(act));
    }
    md
}

/// The cosine similarity of two unit-length embeddings: their dot product.
#[must_use]
pub fn similarity(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::Clip;

    /// A picture of a square of one color on another.
    fn picture(fg: [u8; 3], bg: [u8; 3], left: bool) -> Vec<u8> {
        let (w, h) = (32, 32);
        let mut rgb = Vec::with_capacity(3 * w * h);
        for y in 0..h {
            for x in 0..w {
                let inside = (8..24).contains(&y) && if left { x < 16 } else { x >= 16 };
                rgb.extend_from_slice(if inside { &fg } else { &bg });
            }
        }
        rgb
    }

    #[test]
    fn teaches_a_clip_that_opens_and_matches() {
        let colors = [
            ("red", [220, 30, 30]),
            ("green", [30, 200, 40]),
            ("blue", [30, 40, 220]),
            ("yellow", [230, 220, 30]),
            ("black", [10, 10, 10]),
            ("white", [245, 245, 245]),
            ("purple", [140, 30, 160]),
            ("orange", [240, 140, 20]),
        ];
        let bg = [128, 128, 128];
        let pics: Vec<(Vec<u8>, String)> = colors
            .iter()
            .map(|(name, c)| (picture(*c, bg, true), format!("a {name} square")))
            .collect();
        let pairs: Vec<Captioned<'_>> = pics
            .iter()
            .map(|(rgb, text)| Captioned {
                image: Image::new(rgb, 32, 32).unwrap_or_else(|_| panic!("image")),
                text,
            })
            .collect();
        let tower = Tower {
            dim: 32,
            layers: 2,
            heads: 2,
            hidden: 64,
            eps: 1e-5,
            quick_gelu: true,
        };
        let how = ClipTeaching {
            vision: tower,
            text: tower,
            width: 16,
            image_size: 32,
            patch_size: 8,
            context: 8,
            vocab: 600,
            epochs: 80,
            batch: 8,
            lr: 3e-3,
            ..ClipTeaching::default()
        };
        let path = std::env::temp_dir().join("mimir-teach-clip.mim");
        let mut losses = Vec::new();
        let r = teach_clip(&path, &pairs, &how, |_, _, l| {
            losses.push(l);
            true
        });
        assert!(r.is_ok(), "{r:?}");
        assert!(losses[losses.len() - 1] < losses[0] * 0.3, "{losses:?}");
        let mut m = match Clip::open(&path) {
            Ok(m) => m,
            Err(e) => panic!("open: {e}"),
        };
        let images: Vec<Image<'_>> = pairs.iter().map(|p| p.image).collect();
        let texts: Vec<&str> = pairs.iter().map(|p| p.text).collect();
        let (a, b) = match (m.embed_images(&images), m.embed_texts(&texts)) {
            (Ok(a), Ok(b)) => (a, b),
            _ => panic!("embed"),
        };
        let d = m.width();
        for i in 0..pairs.len() {
            let sim = |j: usize| similarity(&a[i * d..(i + 1) * d], &b[j * d..(j + 1) * d]);
            let best = (0..pairs.len()).max_by(|&x, &y| sim(x).total_cmp(&sim(y)));
            assert_eq!(best, Some(i), "picture {i}");
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn learns_a_vocabulary_of_bytes_and_merges() {
        let (tokens, merges) = learn_clip_vocab(&["a cat, a cat", "the cat"], 600);
        assert_eq!(tokens.len(), 512 + merges.len() + 2);
        assert_eq!(tokens[tokens.len() - 1], "<|endoftext|>");
        assert!(merges.iter().any(|m| m.ends_with("</w>")));
        assert!(tokens.iter().any(|t| t == "cat</w>"));
    }
}
