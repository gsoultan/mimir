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

//! Multi-head attention and the transformer encoder block (PyTorch's
//! `MultiheadAttention` and `TransformerEncoderLayer`, batch first).

use super::{projections, Activation, Dropout, LayerNorm, Linear, Module};
use crate::error::{Result, StatError};
use crate::random::Rng;
use crate::tensor::{Float, Shape, Tape, Var, MAX_DIMS};

/// Scaled dot-product attention alone, `softmax(q·kᵀ·scale + mask)·v`, for
/// queries, keys and values a model has projected itself (PyTorch's
/// `scaled_dot_product_attention`).
///
/// ```
/// use mimir::nn::DotProduct;
/// use mimir::tensor::Tape;
/// # fn main() -> Result<(), mimir::StatError> {
/// let mut tape = Tape::<f32>::new();
/// // One batch of 2 heads, 4 positions of 8 features.
/// let q = tape.input_fn(&[1, 2, 4, 8], |i| (i % 5) as f32)?;
/// let y = DotProduct::new().causal(0).attend(&mut tape, q, q, q)?;
/// assert_eq!(tape.value(y)?.dims(), &[1, 2, 4, 8]);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Copy, Default)]
pub struct DotProduct {
    causal: Option<isize>,
    add: Option<Var>,
    keep: Option<Var>,
    scale: Option<f64>,
}

impl DotProduct {
    /// Every query sees every key; scores are scaled by `1/√d`.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Lets query `i` see the keys up to `i + offset`: 0 within one
    /// sequence, `keys − queries` for queries that go on from cached keys.
    #[must_use]
    pub fn causal(mut self, offset: isize) -> Self {
        self.causal = Some(offset);
        self
    }

    /// Adds `m`, of a shape that broadcasts to `[…, heads, queries, keys]`,
    /// to the scores: −∞ hides a key. No gradient flows into it.
    #[must_use]
    pub fn add_mask(mut self, m: Var) -> Self {
        self.add = Some(m);
        self
    }

    /// Hides the keys where `m`, of a shape that broadcasts to `[…, heads,
    /// queries, keys]`, is zero.
    #[must_use]
    pub fn keep_mask(mut self, m: Var) -> Self {
        self.keep = Some(m);
        self
    }

    /// Scales the scores by `s` instead of `1/√d`.
    #[must_use]
    pub fn scale(mut self, s: f64) -> Self {
        self.scale = Some(s);
        self
    }

    /// Attention of `q` (`[…, heads, queries, d]`) over `k` (`[…, groups,
    /// keys, d]`) and `v` (`[…, groups, keys, dv]`), or of matrices without
    /// heads: `[…, heads, queries, dv]`. With fewer groups than heads, each
    /// group of keys serves `heads / groups` heads in turn (grouped-query
    /// attention). A query that sees no key answers zero.
    pub fn attend<T: Float>(&self, tape: &mut Tape<T>, q: Var, k: Var, v: Var) -> Result<Var> {
        let shape = |tape: &Tape<T>, x: Var| -> Result<Shape> { Ok(tape.value(x)?.shape()) };
        let (sq, sk, sv) = (shape(tape, q)?, shape(tape, k)?, shape(tape, v)?);
        let (&[.., tq, d], &[.., tk, dk], &[.., tv, _]) = (sq.dims(), sk.dims(), sv.dims()) else {
            return Err(StatError::InvalidParameter("attention needs matrices"));
        };
        let r = sq.dims().len();
        if sk.dims().len() != r || sv.dims().len() != r {
            return Err(StatError::InvalidParameter(
                "queries, keys and values must have as many dimensions",
            ));
        }
        for (want, got) in [(d, dk), (tk, tv)] {
            if want != got {
                return Err(StatError::DimensionMismatch {
                    expected: want,
                    found: got,
                });
            }
        }
        if d == 0 || tk == 0 || tq == 0 {
            return Err(StatError::EmptyInput);
        }
        let kt = tape.transpose(k, r - 2, r - 1)?;
        let scale = self.scale.unwrap_or(1.0 / (d as f64).sqrt());
        let heads = |s: &Shape| if r > 2 { s.dims()[r - 3] } else { 1 };
        let (h, g) = (heads(&sq), heads(&sk));
        if heads(&sv) != g || g == 0 || !h.is_multiple_of(g) {
            return Err(StatError::InvalidParameter(
                "the groups of keys and values must divide the heads",
            ));
        }
        if g == h || g == 1 {
            let s = tape.matmul(q, kt)?;
            let s = tape.scale(s, T::from_f64(scale))?;
            let (a, live) = self.weights(tape, s, [tq, tk])?;
            let y = tape.matmul(a, v)?;
            return match live {
                Some(l) => tape.mul(y, l),
                None => Ok(y),
            };
        }
        // `[…, groups, heads/groups, queries, d]` over `[…, groups, 1, …]`.
        let q = split(tape, q, r - 3, [g, h / g])?;
        let kt = tape.unsqueeze(kt, r - 2)?;
        let v = tape.unsqueeze(v, r - 2)?;
        let s = tape.matmul(q, kt)?;
        let s = tape.scale(s, T::from_f64(scale))?;
        let s = tape.flatten(s, r - 3, r - 2)?;
        let (a, live) = self.weights(tape, s, [tq, tk])?;
        let a = split(tape, a, r - 3, [g, h / g])?;
        let y = tape.matmul(a, v)?;
        let y = tape.flatten(y, r - 3, r - 2)?;
        match live {
            Some(l) => tape.mul(y, l),
            None => Ok(y),
        }
    }

    /// The softmax of the scores under the masks and, where a query may see
    /// no key, 1 for the queries that see one and 0 for the others.
    fn weights<T: Float>(
        &self,
        tape: &mut Tape<T>,
        mut s: Var,
        [tq, tk]: [usize; 2],
    ) -> Result<(Var, Option<Var>)> {
        let mut mask = match self.causal {
            Some(off) => Some(tape.input_fn(&[tq, tk], |i| {
                if (i % tk).cast_signed() > (i / tk).cast_signed().saturating_add(off) {
                    T::NEG_INFINITY
                } else {
                    T::ZERO
                }
            })?),
            None => None,
        };
        if let Some(m) = self.keep {
            let m = tape.detach(m)?;
            let zero = tape.input_fn(&[1], |_| T::ZERO)?;
            let hide = tape.input_fn(&[1], |_| T::NEG_INFINITY)?;
            let m = tape.where_(m, zero, hide)?;
            mask = Some(match mask {
                Some(c) => tape.add(c, m)?,
                None => m,
            });
        }
        if let Some(m) = self.add {
            let m = tape.detach(m)?;
            mask = Some(match mask {
                Some(c) => tape.add(c, m)?,
                None => m,
            });
        }
        let r = tape.value(s)?.dims().len();
        let Some(m) = mask else {
            return Ok((tape.softmax(s, r - 1)?, None));
        };
        if self.keep.is_none() && self.add.is_none() && self.causal.is_some_and(|o| o >= 0) {
            s = tape.add(s, m)?;
            return Ok((tape.softmax(s, r - 1)?, None));
        }
        // A row without a key gets no mask, and its answer times zero.
        let rm = tape.value(m)?.dims().len();
        let top = tape.max(m, rm - 1, true)?;
        let none = tape.input_fn(&[1], |_| T::NEG_INFINITY)?;
        let live = tape.greater(top, none)?;
        let zero = tape.input_fn(&[1], |_| T::ZERO)?;
        let m = tape.where_(live, m, zero)?;
        s = tape.add(s, m)?;
        Ok((tape.softmax(s, r - 1)?, Some(live)))
    }
}

/// `x` with its `axis` split into two of the sizes `to`.
fn split<T: Float>(tape: &mut Tape<T>, x: Var, axis: usize, to: [usize; 2]) -> Result<Var> {
    let s = tape.value(x)?.shape();
    let mut dims = [0; MAX_DIMS + 1];
    let n = s.dims().len() + 1;
    for (i, d) in dims.iter_mut().enumerate().take(n) {
        *d = match i {
            i if i < axis => s.dims()[i],
            i if i < axis + 2 => to[i - axis],
            i => s.dims()[i - 1],
        };
    }
    tape.reshape(x, &dims[..n])
}

/// Scaled dot-product attention over `heads` heads of `embed / heads`
/// features each, with input and output projections.
#[derive(Debug, Clone)]
pub struct MultiheadAttention {
    /// Query projection.
    pub q: Linear,
    /// Key projection.
    pub k: Linear,
    /// Value projection.
    pub v: Linear,
    /// Output projection.
    pub out: Linear,
    embed: usize,
    heads: usize,
    causal: bool,
}

impl MultiheadAttention {
    /// How many heads it has.
    #[must_use]
    pub fn heads(&self) -> usize {
        self.heads
    }

    /// `heads` heads over `embed` features (`embed` divisible by
    /// `heads`).
    pub fn new<T: Float>(
        tape: &mut Tape<T>,
        embed: usize,
        heads: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        if heads == 0 || embed == 0 || !embed.is_multiple_of(heads) {
            return Err(StatError::InvalidParameter(
                "embed must be a positive multiple of heads",
            ));
        }
        if rng.seeded() {
            let bound = (6.0 / (4 * embed) as f64).sqrt();
            let [q, k, v] = projections(tape, embed, [embed; 3], bound, Some(0.0), rng)?;
            let out = Linear::new(tape, embed, embed, rng)?;
            if let Some(b) = out.bias {
                tape.param_mut(b)?.0.fill(T::ZERO);
            }
            return Ok(Self {
                q,
                k,
                v,
                out,
                embed,
                heads,
                causal: false,
            });
        }
        Ok(Self {
            q: Linear::new(tape, embed, embed, rng)?,
            k: Linear::new(tape, embed, embed, rng)?,
            v: Linear::new(tape, embed, embed, rng)?,
            out: Linear::new(tape, embed, embed, rng)?,
            embed,
            heads,
            causal: false,
        })
    }

    /// Masks each position from attending to later ones (self-attention
    /// in a decoder or language model).
    pub fn causal(mut self, on: bool) -> Self {
        self.causal = on;
        self
    }

    /// Attention of queries `x` (`[batch, tq, embed]`) over keys and
    /// values `ctx` (`[batch, tk, embed]`).
    pub fn attend<T: Float>(&mut self, tape: &mut Tape<T>, x: Var, ctx: Var) -> Result<Var> {
        self.attend_masked(tape, x, ctx, None)
    }

    /// As [`attend`](Self::attend), hiding the keys whose entry of `keep`
    /// (`batch · tk` flags, row-major) is false, such as padding. Every
    /// query needs at least one key kept.
    pub fn attend_masked<T: Float>(
        &mut self,
        tape: &mut Tape<T>,
        x: Var,
        ctx: Var,
        keep: Option<&[bool]>,
    ) -> Result<Var> {
        let (b, tq) = self.bt(tape, x)?;
        let (bk, tk) = self.bt(tape, ctx)?;
        if b != bk {
            return Err(StatError::DimensionMismatch {
                expected: b,
                found: bk,
            });
        }
        let (h, dh) = (self.heads, self.embed / self.heads);
        let q = self.q.forward(tape, x)?;
        let q = tape.reshape(q, &[b, tq, h, dh])?;
        let q = tape.permute(q, &[0, 2, 1, 3])?;
        let k = self.k.forward(tape, ctx)?;
        let k = tape.reshape(k, &[b, tk, h, dh])?;
        let k = tape.permute(k, &[0, 2, 3, 1])?;
        let v = self.v.forward(tape, ctx)?;
        let v = tape.reshape(v, &[b, tk, h, dh])?;
        let v = tape.permute(v, &[0, 2, 1, 3])?;
        let s = tape.matmul(q, k)?;
        let mut s = tape.scale(s, T::from_f64(1.0 / (dh as f64).sqrt()))?;
        if self.causal {
            // Query i sees keys up to i + (tk − tq), so that a query block
            // at the end of a longer context lines up with its last keys.
            let off = tk.saturating_sub(tq);
            let m = tape.input_fn(&[tq, tk], |i| {
                if i % tk > i / tk + off {
                    T::NEG_INFINITY
                } else {
                    T::ZERO
                }
            })?;
            s = tape.add(s, m)?;
        }
        if let Some(keep) = keep {
            if keep.len() != b * tk {
                return Err(StatError::DimensionMismatch {
                    expected: b * tk,
                    found: keep.len(),
                });
            }
            if keep.chunks(tk).any(|r| !r.contains(&true)) {
                return Err(StatError::InvalidParameter(
                    "every row must keep at least one key",
                ));
            }
            let m = tape.input_fn(&[b, 1, 1, tk], |i| {
                if keep.get(i).copied().unwrap_or(false) {
                    T::ZERO
                } else {
                    T::NEG_INFINITY
                }
            })?;
            s = tape.add(s, m)?;
        }
        let a = tape.softmax(s, 3)?;
        let c = tape.matmul(a, v)?;
        let c = tape.permute(c, &[0, 2, 1, 3])?;
        let c = tape.reshape(c, &[b, tq, self.embed])?;
        self.out.forward(tape, c)
    }

    /// Attention of `q` (`[batch, tq, embed]`) over keys and values of their
    /// own (`[batch, tk, embed]`), under the masks and the scale of `how`
    /// (which has the causal mask, not [`causal`](Self::causal)).
    pub fn attend_with<T: Float>(
        &mut self,
        tape: &mut Tape<T>,
        [q, k, v]: [Var; 3],
        how: &DotProduct,
    ) -> Result<Var> {
        let (b, tq) = self.bt(tape, q)?;
        let (h, dh) = (self.heads, self.embed / self.heads);
        let embed = self.embed;
        let heads = |tape: &mut Tape<T>, l: &mut Linear, x: Var| -> Result<Var> {
            let (bx, t) = bt(tape, x, embed)?;
            if bx != b {
                return Err(StatError::DimensionMismatch {
                    expected: b,
                    found: bx,
                });
            }
            let x = l.forward(tape, x)?;
            let x = tape.reshape(x, &[b, t, h, dh])?;
            tape.permute(x, &[0, 2, 1, 3])
        };
        let q = heads(tape, &mut self.q, q)?;
        let k = heads(tape, &mut self.k, k)?;
        let v = heads(tape, &mut self.v, v)?;
        let y = how.attend(tape, q, k, v)?;
        let y = tape.permute(y, &[0, 2, 1, 3])?;
        let y = tape.reshape(y, &[b, tq, self.embed])?;
        self.out.forward(tape, y)
    }

    fn bt<T: Float>(&self, tape: &Tape<T>, x: Var) -> Result<(usize, usize)> {
        bt(tape, x, self.embed)
    }
}

/// The batch and time of `[batch, time, embed]`.
fn bt<T: Float>(tape: &Tape<T>, x: Var, embed: usize) -> Result<(usize, usize)> {
    match *tape.value(x)?.dims() {
        [b, t, e] if e == embed => {
            if b == 0 || t == 0 {
                Err(StatError::EmptyInput)
            } else {
                Ok((b, t))
            }
        }
        [_, _, e] => Err(StatError::DimensionMismatch {
            expected: embed,
            found: e,
        }),
        _ => Err(StatError::InvalidParameter(
            "attention input must be [batch, time, embed]",
        )),
    }
}

impl<T: Float> Module<T> for MultiheadAttention {
    /// Self-attention.
    fn forward(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        self.attend(tape, x, x)
    }
    fn params(&self) -> Vec<Var> {
        [&self.q, &self.k, &self.v, &self.out]
            .iter()
            .flat_map(|l| <Linear as Module<T>>::params(l))
            .collect()
    }
}

/// A transformer encoder block: self-attention and a two-layer
/// feed-forward network, each with a residual connection and layer
/// normalization, after (PyTorch's default) or before (`norm_first`).
#[derive(Debug, Clone)]
pub struct TransformerBlock {
    /// Self-attention.
    pub attn: MultiheadAttention,
    /// Norm around attention.
    pub norm1: LayerNorm,
    /// Norm around the feed-forward network.
    pub norm2: LayerNorm,
    /// Feed-forward input layer.
    pub ff1: Linear,
    /// Feed-forward output layer.
    pub ff2: Linear,
    act: Activation,
    norm_first: bool,
    dropout: Option<Dropout>,
}

impl TransformerBlock {
    /// `heads` heads over `embed` features and a hidden feed-forward
    /// width `ff`; ReLU, post-norm, no dropout.
    pub fn new<T: Float>(
        tape: &mut Tape<T>,
        embed: usize,
        heads: usize,
        ff: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        let new = Self {
            attn: MultiheadAttention::new(tape, embed, heads, rng)?,
            norm1: LayerNorm::new(tape, embed)?,
            norm2: LayerNorm::new(tape, embed)?,
            ff1: Linear::new(tape, embed, ff, rng)?,
            ff2: Linear::new(tape, ff, embed, rng)?,
            act: Activation::Relu,
            norm_first: false,
            dropout: None,
        };
        // The layer of Go mimir has three dropouts, each with a seed.
        for _ in 0..3 {
            let _ = rng.next_seed();
        }
        Ok(new)
    }

    /// Normalizes before each sub-layer (pre-norm, as GPT-2 and most
    /// language models).
    pub fn norm_first(mut self, on: bool) -> Self {
        self.norm_first = on;
        self
    }

    /// Sets both layer norms' epsilon (1e-5 by default; ViT uses 1e-6).
    pub fn eps(mut self, eps: f64) -> Self {
        self.norm1 = self.norm1.eps(eps);
        self.norm2 = self.norm2.eps(eps);
        self
    }

    /// Masks attention to later positions.
    pub fn causal(mut self, on: bool) -> Self {
        self.attn = self.attn.causal(on);
        self
    }

    /// The feed-forward activation (ReLU by default; GELU is common).
    pub fn activation(mut self, act: Activation) -> Self {
        self.act = act;
        self
    }

    /// Dropout with probability `p` on each sub-layer's output while
    /// training.
    pub fn dropout(mut self, p: f64, seed: u64) -> Result<Self> {
        self.dropout = Some(Dropout::new(p, seed)?);
        Ok(self)
    }

    fn drop<T: Float>(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        match &mut self.dropout {
            Some(d) => d.forward(tape, x),
            None => Ok(x),
        }
    }

    fn ff<T: Float>(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        let h = self.ff1.forward(tape, x)?;
        let h = self.act.forward(tape, h)?;
        let h = self.ff2.forward(tape, h)?;
        self.drop(tape, h)
    }
}

impl TransformerBlock {
    /// The block with attention hidden from keys whose `keep` flag
    /// (`batch · time`) is false, such as padding.
    pub fn forward_masked<T: Float>(
        &mut self,
        tape: &mut Tape<T>,
        x: Var,
        keep: Option<&[bool]>,
    ) -> Result<Var> {
        if self.norm_first {
            let n = self.norm1.forward(tape, x)?;
            let a = self.attn.attend_masked(tape, n, n, keep)?;
            let a = self.drop(tape, a)?;
            let x = tape.add(x, a)?;
            let n = self.norm2.forward(tape, x)?;
            let f = self.ff(tape, n)?;
            tape.add(x, f)
        } else {
            let a = self.attn.attend_masked(tape, x, x, keep)?;
            let a = self.drop(tape, a)?;
            let s = tape.add(x, a)?;
            let x = self.norm1.forward(tape, s)?;
            let f = self.ff(tape, x)?;
            let s = tape.add(x, f)?;
            self.norm2.forward(tape, s)
        }
    }
}

impl<T: Float> Module<T> for TransformerBlock {
    fn forward(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        self.forward_masked(tape, x, None)
    }
    fn params(&self) -> Vec<Var> {
        let mut p = <MultiheadAttention as Module<T>>::params(&self.attn);
        p.extend(<LayerNorm as Module<T>>::params(&self.norm1));
        p.extend(<LayerNorm as Module<T>>::params(&self.norm2));
        p.extend(<Linear as Module<T>>::params(&self.ff1));
        p.extend(<Linear as Module<T>>::params(&self.ff2));
        p
    }
    fn set_training(&mut self, on: bool) {
        if let Some(d) = &mut self.dropout {
            <Dropout as Module<T>>::set_training(d, on);
        }
    }
}
