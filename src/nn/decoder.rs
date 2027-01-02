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

//! The blocks of GPT-2 and Llama on the tape (Go mimir's `SelfAttention`,
//! `KVCache`, `MLP`, `GatedMLP`, `RotaryEmbedding` and `DecoderBlock`):
//! attention whose keys and values may be shared by groups of heads, rotary
//! positions with linear or Llama 3's scaling, and a cache of keys and
//! values to write one token after another.
//!
//! ```
//! use mimir::nn::{DecoderBlock, KvCache, RotaryEmbedding};
//! use mimir::random::Rng;
//! use mimir::tensor::Tape;
//!
//! let mut tape = Tape::<f32>::new();
//! let rope = RotaryEmbedding::new(8, 10_000.0).unwrap();
//! let mut rng = Rng::seed_from_u64(1);
//! let mut block = DecoderBlock::llama(&mut tape, 32, 4, 2, 64, rope, 1e-5, &mut rng).unwrap();
//! let x = tape.input_slice(&[1, 3, 32], &[0.1; 96]).unwrap();
//! let all = block.step(&mut tape, x, None).unwrap();
//! assert_eq!(tape.value(all).unwrap().dims(), &[1, 3, 32]);
//!
//! // One token after another, with the keys and values of those before.
//! let mut cache = KvCache::new(1, 2, 16, 8).unwrap();
//! let one = tape.input_slice(&[1, 1, 32], &[0.1; 32]).unwrap();
//! let y = block.step(&mut tape, one, Some(&mut cache)).unwrap();
//! assert_eq!(tape.value(y).unwrap().dims(), &[1, 1, 32]);
//! assert_eq!(cache.len(), 1);
//! ```

use super::{projections, Activation, LayerNorm, Linear, Module, RmsNorm};
use crate::error::{Result, StatError};
use crate::random::Rng;
use crate::tensor::{Float, Tape, Var};

/// How [`RotaryEmbedding`] stretches its frequencies to a longer context.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum RopeScaling {
    /// The frequencies as they are.
    #[default]
    None,
    /// Every frequency divided by the factor, which stretches positions by
    /// it: position interpolation.
    Linear(f64),
    /// Llama 3.1's: wavelengths shorter than `original / high` stay, those
    /// longer than `original / low` are divided by `factor`, and those
    /// between move smoothly from one to the other. Llama 3.1 has 8, 1, 4
    /// and 8192.
    Llama3 {
        /// What the longest wavelengths are divided by.
        factor: f64,
        /// Below it, in turns over the original context, a wavelength is
        /// divided.
        low: f64,
        /// Above it a wavelength stays.
        high: f64,
        /// The context the model was first trained with.
        original: usize,
    },
}

impl RopeScaling {
    /// The frequency used in place of `f`.
    #[must_use]
    pub fn apply(self, f: f64) -> f64 {
        match self {
            Self::None => f,
            Self::Linear(k) => f / k,
            Self::Llama3 {
                factor,
                low,
                high,
                original,
            } => {
                #[allow(clippy::cast_precision_loss)]
                let o = original as f64;
                let wave = std::f64::consts::TAU / f;
                if wave < o / high {
                    f
                } else if wave > o / low {
                    f / factor
                } else {
                    let smooth = (o / wave - low) / (high - low);
                    (1.0 - smooth) * f / factor + smooth * f
                }
            }
        }
    }

    fn fits(self) -> bool {
        match self {
            Self::None => true,
            Self::Linear(k) => k > 0.0 && k.is_finite(),
            Self::Llama3 {
                factor,
                low,
                high,
                original,
            } => factor > 0.0 && factor.is_finite() && low > 0.0 && high > low && original > 0,
        }
    }
}

/// Rotary position embedding (RoPE): pairs of features of queries and
/// keys turn by angles in proportion to their positions, so that their
/// products depend on how far apart they are. Pair `i` turns by `position ·
/// base^(−2i/dim)`, the frequency as [`RopeScaling`] makes it.
#[derive(Debug, Clone, PartialEq)]
pub struct RotaryEmbedding {
    dim: usize,
    base: f64,
    interleaved: bool,
    scaling: RopeScaling,
    mscale: f64,
    /// Each pair's frequency.
    freqs: Vec<f64>,
}

impl RotaryEmbedding {
    /// The first `dim` features of each head turn (an even number; the
    /// rest pass, as GPT-NeoX's partial rotation), with base `base`
    /// (10 000 in Llama 2, 500 000 in Llama 3), feature `i` with `i +
    /// dim/2` as in Hugging Face's Llama.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] for an odd or zero `dim`, or a base
    /// not above 1.
    pub fn new(dim: usize, base: f64) -> Result<Self> {
        if dim == 0 || !dim.is_multiple_of(2) || !(base > 1.0 && base.is_finite()) {
            return Err(StatError::InvalidParameter(
                "a rotation takes an even number of features and a base above 1",
            ));
        }
        let mut r = Self {
            dim,
            base,
            interleaved: false,
            scaling: RopeScaling::None,
            mscale: 1.0,
            freqs: Vec::new(),
        };
        r.freqs = r.frequencies();
        Ok(r)
    }

    /// Turns the pairs `(2i, 2i + 1)`, as Meta's Llama code and GPT-J do.
    #[must_use]
    pub fn interleaved(mut self, on: bool) -> Self {
        self.interleaved = on;
        self
    }

    /// Stretches the frequencies for a longer context.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] for a factor that is not above 0, or
    /// Llama 3's bounds out of order.
    pub fn scaling(mut self, s: RopeScaling) -> Result<Self> {
        if !s.fits() {
            return Err(StatError::InvalidParameter(
                "a scaling of the rotation that does not fit",
            ));
        }
        self.scaling = s;
        self.freqs = self.frequencies();
        Ok(self)
    }

    /// Multiplies the cosines and sines, which scales the turned features,
    /// as YaRN and Phi 3's LongRoPE do.
    #[must_use]
    pub fn mscale(mut self, m: f64) -> Self {
        self.mscale = m;
        self
    }

    /// The features that turn.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.dim
    }

    fn frequencies(&self) -> Vec<f64> {
        #[allow(clippy::cast_precision_loss)]
        let d = self.dim as f64;
        (0..self.dim / 2)
            .map(|i| {
                #[allow(clippy::cast_precision_loss)]
                let e = -2.0 * i as f64 / d;
                self.scaling.apply(self.base.powf(e))
            })
            .collect()
    }

    /// Turns the last axis of `x`, `[.., s, head_dim]`, its rows being the
    /// positions `start..start + s`.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if `x` has fewer than two axes or
    /// heads narrower than the rotation.
    pub fn rotate<T: Float>(&self, tape: &mut Tape<T>, x: Var, start: usize) -> Result<Var> {
        let dims = tape.value(x)?.dims().to_vec();
        let r = dims.len();
        if r < 2 || dims[r - 1] < self.dim {
            return Err(StatError::InvalidParameter(
                "a rotation takes [.., positions, features] with enough features",
            ));
        }
        let (s, hd, dim) = (dims[r - 2], dims[r - 1], self.dim);
        let half = dim / 2;
        let m = self.mscale;
        let angle = |i: usize| {
            #[allow(clippy::cast_precision_loss)]
            let p = (start + i / half) as f64;
            p * self.freqs[i % half]
        };
        let table: &[usize] = if self.interleaved {
            &[s, half, 1]
        } else {
            &[s, half]
        };
        let cos = tape.input_fn(table, |i| T::from_f64(angle(i).cos() * m))?;
        let sin = tape.input_fn(table, |i| T::from_f64(angle(i).sin() * m))?;
        let last = r - 1;
        let xr = if dim < hd {
            tape.narrow(x, last, 0, dim)?
        } else {
            x
        };
        let turned = if self.interleaved {
            let lead: usize = dims[..r - 2].iter().product();
            let p = tape.reshape(xr, &[lead, s, half, 2])?;
            let even = tape.narrow(p, 3, 0, 1)?;
            let odd = tape.narrow(p, 3, 1, 1)?;
            let (ec, es) = (tape.mul(even, cos)?, tape.mul(even, sin)?);
            let (oc, os) = (tape.mul(odd, cos)?, tape.mul(odd, sin)?);
            let ne = tape.sub(ec, os)?;
            let no = tape.add(oc, es)?;
            let y = tape.cat(&[ne, no], 3)?;
            let mut out = dims.clone();
            out[last] = dim;
            tape.reshape(y, &out)?
        } else {
            let x1 = tape.narrow(xr, last, 0, half)?;
            let x2 = tape.narrow(xr, last, half, half)?;
            let (c1, s1) = (tape.mul(x1, cos)?, tape.mul(x1, sin)?);
            let (c2, s2) = (tape.mul(x2, cos)?, tape.mul(x2, sin)?);
            let n1 = tape.sub(c1, s2)?;
            let n2 = tape.add(c2, s1)?;
            tape.cat(&[n1, n2], last)?
        };
        if dim < hd {
            let rest = tape.narrow(x, last, dim, hd - dim)?;
            tape.cat(&[turned, rest], last)
        } else {
            Ok(turned)
        }
    }
}

/// The keys and values of the tokens written so far, for
/// [`SelfAttention::attend`] to write one token after another. It holds
/// numbers, not parts of the tape: nothing learns through it. Its room is
/// taken once.
#[derive(Debug, Clone)]
pub struct KvCache<T> {
    batch: usize,
    heads: usize,
    capacity: usize,
    dim: usize,
    len: usize,
    /// `[batch, heads, capacity, dim]` each.
    k: Vec<T>,
    v: Vec<T>,
}

impl<T: Float> KvCache<T> {
    /// Room for `capacity` positions of `batch` sequences, with `heads`
    /// heads of keys and values of `dim` features.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] for a zero size;
    /// [`StatError::MemoryBudget`] if the room does not fit in memory.
    pub fn new(batch: usize, heads: usize, capacity: usize, dim: usize) -> Result<Self> {
        if batch == 0 || heads == 0 || capacity == 0 || dim == 0 {
            return Err(StatError::InvalidParameter(
                "a cache takes sizes of at least 1",
            ));
        }
        let n = [batch, heads, capacity, dim]
            .iter()
            .try_fold(1usize, |a, &b| a.checked_mul(b))
            .ok_or(StatError::MemoryBudget)?;
        Ok(Self {
            batch,
            heads,
            capacity,
            dim,
            len: 0,
            k: vec![T::ZERO; n],
            v: vec![T::ZERO; n],
        })
    }

    /// Keeps the first `n` positions and forgets the others: what a text
    /// that starts like the last one need not read again. Nothing changes
    /// if it holds no more than that.
    pub fn truncate(&mut self, n: usize) {
        self.len = self.len.min(n);
    }

    /// The positions held.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether it holds nothing.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The most positions it holds.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Forgets every position, to write another text.
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Adds keys and values `[batch, heads, s, dim]` and gives all those
    /// held, `[batch, heads, len, dim]`, as inputs of `tape`.
    fn push(&mut self, tape: &mut Tape<T>, k: Var, v: Var) -> Result<(Var, Var)> {
        let (b, h, c, d) = (self.batch, self.heads, self.capacity, self.dim);
        let dims = tape.value(k)?.dims().to_vec();
        let s = match dims[..] {
            [bb, hh, s, dd] if bb == b && hh == h && dd == d => s,
            _ => {
                return Err(StatError::InvalidParameter(
                    "keys of another shape than the cache's",
                ))
            }
        };
        if self.len + s > c {
            return Err(StatError::InvalidParameter("the cache is full"));
        }
        for (from, to) in [(k, 0), (v, 1)] {
            let (src, dst) = (
                tape.value(from)?.data(),
                if to == 0 { &mut self.k } else { &mut self.v },
            );
            for (row, part) in src.chunks_exact(s * d).enumerate() {
                let at = (row * c + self.len) * d;
                dst[at..at + s * d].copy_from_slice(part);
            }
        }
        self.len += s;
        let n = self.len;
        let at = |i: usize| (i / (n * d) * c) * d + i % (n * d);
        let (kk, vv) = (&self.k, &self.v);
        let k = tape.input_fn(&[b, h, n, d], |i| kk[at(i)])?;
        let v = tape.input_fn(&[b, h, n, d], |i| vv[at(i)])?;
        Ok((k, v))
    }
}

/// Attention of a sequence to itself whose keys and values may be shared by
/// groups of heads (grouped-query attention, as Llama 2 70B and Llama 3),
/// with rotary positions if given, causal by default.
#[derive(Debug, Clone)]
pub struct SelfAttention {
    /// `[embed, heads · head_dim]`.
    pub q: Linear,
    /// `[embed, kv_heads · head_dim]`.
    pub k: Linear,
    /// `[embed, kv_heads · head_dim]`.
    pub v: Linear,
    /// `[heads · head_dim, embed]`.
    pub out: Linear,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    rope: Option<RotaryEmbedding>,
    causal: bool,
}

impl SelfAttention {
    /// The heads of keys and values, each with as many of queries.
    #[must_use]
    pub fn groups(&self) -> usize {
        self.kv_heads
    }

    /// `heads` heads over `embed` features, with `kv_heads` heads of keys
    /// and values that divide them (as many for GPT-2's attention), biases
    /// if `bias` (GPT-2 has them, Llama not).
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if `heads` does not divide `embed`
    /// or `kv_heads` does not divide `heads`.
    pub fn new<T: Float>(
        tape: &mut Tape<T>,
        embed: usize,
        heads: usize,
        kv_heads: usize,
        bias: bool,
        rng: &mut Rng,
    ) -> Result<Self> {
        if heads == 0
            || kv_heads == 0
            || !embed.is_multiple_of(heads)
            || !heads.is_multiple_of(kv_heads)
        {
            return Err(StatError::InvalidParameter(
                "heads divide the features and key heads divide the heads",
            ));
        }
        let d = embed / heads;
        let [q, k, v] = if rng.seeded() {
            let outs = [heads * d, kv_heads * d, kv_heads * d];
            let bound = 1.0 / (embed as f64).sqrt();
            projections(tape, embed, outs, bound, bias.then_some(bound), rng)?
        } else {
            [
                Linear::with_bias(tape, embed, heads * d, bias, rng)?,
                Linear::with_bias(tape, embed, kv_heads * d, bias, rng)?,
                Linear::with_bias(tape, embed, kv_heads * d, bias, rng)?,
            ]
        };
        Ok(Self {
            q,
            k,
            v,
            out: Linear::with_bias(tape, heads * d, embed, bias, rng)?,
            heads,
            kv_heads,
            head_dim: d,
            rope: None,
            causal: true,
        })
    }

    /// Turns queries and keys by their positions.
    #[must_use]
    pub fn rope(mut self, r: RotaryEmbedding) -> Self {
        self.rope = Some(r);
        self
    }

    /// Whether a position sees only those before it and itself (true by
    /// default).
    #[must_use]
    pub fn causal(mut self, on: bool) -> Self {
        self.causal = on;
        self
    }

    /// The attention of `x`, `[batch, s, embed]`, to itself and to what
    /// `cache` holds, which it then holds too; its positions follow those
    /// of the cache.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] for another shape or a full cache.
    pub fn attend<T: Float>(
        &mut self,
        tape: &mut Tape<T>,
        x: Var,
        cache: Option<&mut KvCache<T>>,
    ) -> Result<Var> {
        let dims = tape.value(x)?.dims().to_vec();
        let (b, s, e) = match dims[..] {
            [b, s, e] if b > 0 && s > 0 => (b, s, e),
            _ => {
                return Err(StatError::InvalidParameter(
                    "attention takes [batch, s, embed]",
                ))
            }
        };
        let (h, kvh, d) = (self.heads, self.kv_heads, self.head_dim);
        let rep = h / kvh;
        let start = cache.as_ref().map_or(0, |c| c.len());
        let q = self.q.forward(tape, x)?;
        let k = self.k.forward(tape, x)?;
        let v = self.v.forward(tape, x)?;
        // [b, s, kvh, rep, d] → [b, kvh, rep, s, d]
        let q = tape.reshape(q, &[b, s, kvh, rep, d])?;
        let mut q = tape.permute(q, &[0, 2, 3, 1, 4])?;
        let k = tape.reshape(k, &[b, s, kvh, d])?;
        let mut k = tape.permute(k, &[0, 2, 1, 3])?;
        let v = tape.reshape(v, &[b, s, kvh, d])?;
        let mut v = tape.permute(v, &[0, 2, 1, 3])?;
        if let Some(r) = &self.rope {
            q = r.rotate(tape, q, start)?;
            k = r.rotate(tape, k, start)?;
        }
        let mut n = s;
        if let Some(c) = cache {
            (k, v) = c.push(tape, k, v)?;
            n = c.len();
        }
        let k = tape.reshape(k, &[b, kvh, 1, n, d])?;
        let v = tape.reshape(v, &[b, kvh, 1, n, d])?;
        let kt = tape.transpose(k, 3, 4)?;
        let sc = tape.matmul(q, kt)?;
        #[allow(clippy::cast_precision_loss)]
        let sc = tape.scale(sc, T::from_f64(1.0 / (d as f64).sqrt()))?;
        let sc = if self.causal && s > 1 {
            let mask = tape.input_fn(&[s, n], |i| {
                if i % n > start + i / n {
                    T::NEG_INFINITY
                } else {
                    T::ZERO
                }
            })?;
            tape.add(sc, mask)?
        } else {
            sc
        };
        let a = tape.softmax(sc, 4)?;
        let ctx = tape.matmul(a, v)?;
        let ctx = tape.permute(ctx, &[0, 3, 1, 2, 4])?;
        let ctx = tape.reshape(ctx, &[b, s, h * d])?;
        let y = self.out.forward(tape, ctx)?;
        debug_assert_eq!(tape.value(y).map(|v| v.dims()[2]).unwrap_or(e), e);
        Ok(y)
    }
}

impl<T: Float> Module<T> for SelfAttention {
    fn forward(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        self.attend(tape, x, None)
    }
    fn params(&self) -> Vec<Var> {
        [&self.q, &self.k, &self.v, &self.out]
            .iter()
            .flat_map(|l| <Linear as Module<T>>::params(l))
            .collect()
    }
}

/// GPT-2's feed-forward layer: up to `hidden`, an activation, and down.
#[derive(Debug, Clone)]
pub struct Mlp {
    /// `[embed, hidden]`.
    pub up: Linear,
    /// `[hidden, embed]`.
    pub down: Linear,
    /// Between the two (GPT-2's is [`Activation::GeluTanh`]).
    pub act: Activation,
}

impl Mlp {
    /// From `embed` features to `hidden` and back, with biases.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] for a zero size.
    pub fn new<T: Float>(
        tape: &mut Tape<T>,
        embed: usize,
        hidden: usize,
        act: Activation,
        rng: &mut Rng,
    ) -> Result<Self> {
        Ok(Self {
            up: Linear::new(tape, embed, hidden, rng)?,
            down: Linear::new(tape, hidden, embed, rng)?,
            act,
        })
    }
}

impl<T: Float> Module<T> for Mlp {
    fn forward(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        let h = self.up.forward(tape, x)?;
        let h = self.act.forward(tape, h)?;
        self.down.forward(tape, h)
    }
    fn params(&self) -> Vec<Var> {
        let mut p = <Linear as Module<T>>::params(&self.up);
        p.extend(<Linear as Module<T>>::params(&self.down));
        p
    }
}

/// Llama's feed-forward layer (SwiGLU): `down(silu(gate x) · up x)`, no
/// biases.
#[derive(Debug, Clone)]
pub struct GatedMlp {
    /// `[embed, hidden]`.
    pub gate: Linear,
    /// `[embed, hidden]`.
    pub up: Linear,
    /// `[hidden, embed]`.
    pub down: Linear,
}

impl GatedMlp {
    /// From `embed` features to `hidden` and back.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] for a zero size.
    pub fn new<T: Float>(
        tape: &mut Tape<T>,
        embed: usize,
        hidden: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        Ok(Self {
            gate: Linear::with_bias(tape, embed, hidden, false, rng)?,
            up: Linear::with_bias(tape, embed, hidden, false, rng)?,
            down: Linear::with_bias(tape, hidden, embed, false, rng)?,
        })
    }
}

impl<T: Float> Module<T> for GatedMlp {
    fn forward(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        let g = self.gate.forward(tape, x)?;
        let g = tape.silu(g)?;
        let u = self.up.forward(tape, x)?;
        let gu = tape.mul(g, u)?;
        self.down.forward(tape, gu)
    }
    fn params(&self) -> Vec<Var> {
        [&self.gate, &self.up, &self.down]
            .iter()
            .flat_map(|l| <Linear as Module<T>>::params(l))
            .collect()
    }
}

/// The normalization of a [`DecoderBlock`].
#[derive(Debug, Clone)]
pub enum Norm {
    /// GPT-2's.
    Layer(LayerNorm),
    /// Llama's.
    Rms(RmsNorm),
}

impl<T: Float> Module<T> for Norm {
    fn forward(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        match self {
            Self::Layer(n) => n.forward(tape, x),
            Self::Rms(n) => n.forward(tape, x),
        }
    }
    fn params(&self) -> Vec<Var> {
        match self {
            Self::Layer(n) => <LayerNorm as Module<T>>::params(n),
            Self::Rms(n) => <RmsNorm as Module<T>>::params(n),
        }
    }
}

/// The feed-forward layer of a [`DecoderBlock`].
#[derive(Debug, Clone)]
pub enum FeedForward {
    /// GPT-2's.
    Plain(Mlp),
    /// Llama's.
    Gated(GatedMlp),
}

impl<T: Float> Module<T> for FeedForward {
    fn forward(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        match self {
            Self::Plain(m) => m.forward(tape, x),
            Self::Gated(m) => m.forward(tape, x),
        }
    }
    fn params(&self) -> Vec<Var> {
        match self {
            Self::Plain(m) => <Mlp as Module<T>>::params(m),
            Self::Gated(m) => <GatedMlp as Module<T>>::params(m),
        }
    }
}

/// A block of a decoder-only transformer, normalized first: `x +
/// attention(norm(x))`, then `x + feed_forward(norm(x))`, as GPT-2 and
/// Llama are.
#[derive(Debug, Clone)]
pub struct DecoderBlock {
    /// Before the attention.
    pub norm1: Norm,
    /// Causal attention.
    pub attn: SelfAttention,
    /// Before the feed-forward layer.
    pub norm2: Norm,
    /// The feed-forward layer.
    pub ff: FeedForward,
}

impl DecoderBlock {
    /// GPT-2's block: layer norms (eps 1e-5), attention with biases, and a
    /// feed-forward layer four times as wide with GELU by tanh.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if `heads` does not divide `embed`.
    pub fn gpt2<T: Float>(
        tape: &mut Tape<T>,
        embed: usize,
        heads: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        Ok(Self {
            norm1: Norm::Layer(LayerNorm::new(tape, embed)?.eps(1e-5)),
            attn: SelfAttention::new(tape, embed, heads, heads, true, rng)?,
            norm2: Norm::Layer(LayerNorm::new(tape, embed)?.eps(1e-5)),
            ff: FeedForward::Plain(Mlp::new(tape, embed, 4 * embed, Activation::GeluTanh, rng)?),
        })
    }

    /// Llama's block: RMS norms of `eps`, attention without biases with
    /// `kv_heads` heads of keys and values and the rotation `rope`, and a
    /// gated feed-forward layer of `hidden`.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if the heads do not divide as
    /// [`SelfAttention::new`] needs.
    #[allow(clippy::too_many_arguments)]
    pub fn llama<T: Float>(
        tape: &mut Tape<T>,
        embed: usize,
        heads: usize,
        kv_heads: usize,
        hidden: usize,
        rope: RotaryEmbedding,
        eps: f64,
        rng: &mut Rng,
    ) -> Result<Self> {
        Ok(Self {
            norm1: Norm::Rms(RmsNorm::new(tape, embed)?.eps(eps)),
            attn: SelfAttention::new(tape, embed, heads, kv_heads, false, rng)?.rope(rope),
            norm2: Norm::Rms(RmsNorm::new(tape, embed)?.eps(eps)),
            ff: FeedForward::Gated(GatedMlp::new(tape, embed, hidden, rng)?),
        })
    }

    /// The block over `x`, `[batch, s, embed]`, after what `cache` holds.
    ///
    /// # Errors
    ///
    /// As [`SelfAttention::attend`].
    pub fn step<T: Float>(
        &mut self,
        tape: &mut Tape<T>,
        x: Var,
        cache: Option<&mut KvCache<T>>,
    ) -> Result<Var> {
        let h = self.norm1.forward(tape, x)?;
        let a = self.attn.attend(tape, h, cache)?;
        let x = tape.add(x, a)?;
        let h = self.norm2.forward(tape, x)?;
        let f = self.ff.forward(tape, h)?;
        tape.add(x, f)
    }
}

impl<T: Float> Module<T> for DecoderBlock {
    fn forward(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        self.step(tape, x, None)
    }
    fn params(&self) -> Vec<Var> {
        let mut p = <Norm as Module<T>>::params(&self.norm1);
        p.extend(<SelfAttention as Module<T>>::params(&self.attn));
        p.extend(<Norm as Module<T>>::params(&self.norm2));
        p.extend(<FeedForward as Module<T>>::params(&self.ff));
        p
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(tape: &Tape<f64>, v: Var) -> Vec<f64> {
        tape.value(v)
            .map(|t| t.data().to_vec())
            .unwrap_or_else(|e| panic!("{e}"))
    }

    fn ok<V>(r: Result<V>) -> V {
        r.unwrap_or_else(|e| panic!("{e}"))
    }

    #[test]
    fn products_depend_on_the_distance_alone() {
        for interleaved in [false, true] {
            let r = ok(RotaryEmbedding::new(4, 100.0)).interleaved(interleaved);
            let mut tape = Tape::<f64>::new();
            let q = [0.3, -0.7, 0.2, 0.9, 0.5, 1.0];
            let k = [0.8, 0.1, -0.4, 0.6, -0.2, 0.3];
            let dot = |tape: &mut Tape<f64>, a: usize, b: usize| {
                let qv = ok(tape.input_slice(&[1, 6], &q));
                let kv = ok(tape.input_slice(&[1, 6], &k));
                let (qv, kv) = (ok(r.rotate(tape, qv, a)), ok(r.rotate(tape, kv, b)));
                let (qd, kd) = (data(tape, qv), data(tape, kv));
                assert_eq!(
                    (qd[4], qd[5]),
                    (0.5, 1.0),
                    "the features past the rotation pass"
                );
                qd.iter().zip(&kd).map(|(a, b)| a * b).sum::<f64>()
            };
            let (near, far) = (dot(&mut tape, 5, 3), dot(&mut tape, 12, 10));
            assert!((near - far).abs() < 1e-12, "{near} {far}");
            assert!((dot(&mut tape, 3, 3) - dot(&mut tape, 0, 0)).abs() < 1e-12);
        }
    }

    #[test]
    fn llama3_scaling_keeps_the_fast_frequencies() {
        let s = RopeScaling::Llama3 {
            factor: 8.0,
            low: 1.0,
            high: 4.0,
            original: 8192,
        };
        assert_eq!(s.apply(1.0), 1.0);
        let slow = std::f64::consts::TAU / 10_000.0;
        assert!((s.apply(slow) - slow / 8.0).abs() < 1e-18);
        let between = std::f64::consts::TAU / 4000.0;
        assert!(s.apply(between) < between && s.apply(between) > between / 8.0);
        assert!(ok(RotaryEmbedding::new(8, 500_000.0)).scaling(s).is_ok());
        assert!(RotaryEmbedding::new(3, 10.0).is_err());
    }

    /// Writing one token after another with a cache gives what the whole
    /// sequence gives at once.
    #[test]
    fn the_cache_gives_what_the_whole_sequence_gives() {
        let (b, s, e) = (2, 5, 16);
        let x: Vec<f64> = (0..b * s * e)
            .map(|i| ((i * 37 % 23) as f64 - 11.0) / 11.0)
            .collect();
        for llama in [true, false] {
            let mut tape = Tape::<f64>::new();
            let mut rng = Rng::seed_from_u64(7);
            let mut block = if llama {
                let rope = ok(RotaryEmbedding::new(4, 10_000.0));
                ok(DecoderBlock::llama(
                    &mut tape, e, 4, 2, 24, rope, 1e-5, &mut rng,
                ))
            } else {
                ok(DecoderBlock::gpt2(&mut tape, e, 4, &mut rng))
            };
            let all = ok(tape.input_slice(&[b, s, e], &x));
            let all = ok(block.step(&mut tape, all, None));
            let want = data(&tape, all);
            let kv = if llama { 2 } else { 4 };
            let mut cache = ok(KvCache::new(b, kv, 8, 4));
            // The first two tokens at once, then one by one.
            let mut got = vec![0.0; b * s * e];
            let mut at = 0;
            for len in [2, 1, 1, 1] {
                let mut part = Vec::with_capacity(b * len * e);
                for n in 0..b {
                    part.extend_from_slice(&x[(n * s + at) * e..(n * s + at + len) * e]);
                }
                let p = ok(tape.input_slice(&[b, len, e], &part));
                let y = ok(block.step(&mut tape, p, Some(&mut cache)));
                for (n, row) in data(&tape, y).chunks(len * e).enumerate() {
                    got[(n * s + at) * e..(n * s + at + len) * e].copy_from_slice(row);
                }
                at += len;
            }
            assert_eq!(cache.len(), s);
            // The last two again.
            cache.truncate(s - 2);
            cache.truncate(s);
            assert_eq!(cache.len(), s - 2);
            let mut part = Vec::with_capacity(b * 2 * e);
            for n in 1..=b {
                part.extend_from_slice(&x[(n * s - 2) * e..n * s * e]);
            }
            let p = ok(tape.input_slice(&[b, 2, e], &part));
            let y = ok(block.step(&mut tape, p, Some(&mut cache)));
            for (n, row) in data(&tape, y).chunks(2 * e).enumerate() {
                got[((n + 1) * s - 2) * e..(n + 1) * s * e].copy_from_slice(row);
            }
            for (a, w) in got.iter().zip(&want) {
                assert!((a - w).abs() < 1e-10, "{llama}: {a} {w}");
            }
            // Learning goes through the whole block.
            let loss = ok(tape.sum_all(all));
            ok(tape.backward(loss));
            let p = <DecoderBlock as Module<f64>>::params(&block);
            assert!(p.iter().all(|&v| tape.grad(v).is_some()));
        }
    }

    #[test]
    fn a_full_cache_says_so() {
        let mut tape = Tape::<f64>::new();
        let mut rng = Rng::seed_from_u64(1);
        let mut a = ok(SelfAttention::new(&mut tape, 8, 2, 2, false, &mut rng));
        let mut cache = ok(KvCache::new(1, 2, 2, 4));
        let x = ok(tape.input_slice(&[1, 3, 8], &[0.1; 24]));
        assert!(a.attend(&mut tape, x, Some(&mut cache)).is_err());
    }
}
