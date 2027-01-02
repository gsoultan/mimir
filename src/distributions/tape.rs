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

//! Distributions whose parameters are variables of a [`Tape`], so that
//! gradients flow through densities, entropies, divergences and
//! reparameterized samples (Go mimir's `distributions`, PyTorch's
//! `torch.distributions`).
//!
//! A distribution holds a batch of one family, its parameters broadcast to
//! the batch's shape, over events of one shape: a scalar for most, a vector
//! for [`MultivariateNormal`], [`Dirichlet`] and [`Categorical`]'s
//! probabilities. A sample of shape `s` is `s`, then the batch, then the
//! event. [`Reparameterized::rsample`] draws samples through which
//! gradients reach the parameters; [`Distribution::sample`] draws the same
//! values without. [`Gamma`], [`Beta`] and [`Dirichlet`] are
//! reparameterized by the implicit gradients of their gamma draws. A seed
//! makes each draw the same every time. Parameters are not checked: a
//! scale that is not positive gives NaN where it is used.
//!
//! ```
//! use mimir::distributions::tape::{Distribution, Normal, Reparameterized, Divergence};
//! use mimir::tensor::Tape;
//!
//! let mut tape = Tape::<f64>::new();
//! let loc = tape.param(mimir::tensor::Tensor::from_vec(&[2], vec![0.0, 1.0]).unwrap()).unwrap();
//! let scale = tape.input_slice(&[2], &[1.0, 2.0]).unwrap();
//! let p = Normal::new(loc, scale);
//! let x = p.rsample(&mut tape, 7, &[5]).unwrap();
//! assert_eq!(tape.value(x).unwrap().dims(), &[5, 2]);
//! let lp = p.log_prob(&mut tape, x).unwrap();
//! let l = tape.sum_all(lp).unwrap();
//! tape.backward(l).unwrap();
//! assert!(tape.grad(loc).is_some());
//! let q = Normal::new(scale, scale);
//! let kl = p.kl(&mut tape, &q).unwrap();
//! assert_eq!(tape.value(kl).unwrap().dims(), &[2]);
//! ```

use crate::error::{Result, StatError};
use crate::random::Rng;
use crate::tensor::{Float, Tape, Var};

const LN_2PI: f64 = 1.837_877_066_409_345_5;

/// A batch of distributions of one family.
pub trait Distribution<T: Float> {
    /// The shape of the batch.
    ///
    /// # Errors
    ///
    /// [`StatError::DimensionMismatch`] if the parameters do not broadcast.
    fn batch_shape(&self, tape: &Tape<T>) -> Result<Vec<usize>>;

    /// The shape of one value: empty for a scalar.
    ///
    /// # Errors
    ///
    /// If a parameter is not on the tape.
    fn event_shape(&self, tape: &Tape<T>) -> Result<Vec<usize>>;

    /// Values drawn without gradients, of shape `shape`, then the batch's
    /// and the event's, from `seed`.
    ///
    /// # Errors
    ///
    /// If the parameters do not broadcast.
    fn sample(&self, tape: &mut Tape<T>, seed: u64, shape: &[usize]) -> Result<Var>;

    /// The log density or log mass of `value`, which broadcasts against the
    /// batch and event shapes; of `value`'s shape without the event's.
    ///
    /// # Errors
    ///
    /// If the shapes do not broadcast.
    fn log_prob(&self, tape: &mut Tape<T>, value: Var) -> Result<Var>;

    /// Each distribution's entropy, in nats.
    ///
    /// # Errors
    ///
    /// If the parameters do not broadcast.
    fn entropy(&self, tape: &mut Tape<T>) -> Result<Var>;

    /// Each distribution's mean, of the batch and event shapes.
    ///
    /// # Errors
    ///
    /// If the parameters do not broadcast.
    fn mean(&self, tape: &mut Tape<T>) -> Result<Var>;

    /// The variance of each element of an event.
    ///
    /// # Errors
    ///
    /// If the parameters do not broadcast.
    fn variance(&self, tape: &mut Tape<T>) -> Result<Var>;
}

/// A distribution whose samples are a function of its parameters that
/// gradients go through (PyTorch's `rsample`).
pub trait Reparameterized<T: Float>: Distribution<T> {
    /// Values as [`Distribution::sample`] draws them, with gradients that
    /// reach the parameters.
    ///
    /// # Errors
    ///
    /// If the parameters do not broadcast.
    fn rsample(&self, tape: &mut Tape<T>, seed: u64, shape: &[usize]) -> Result<Var>;
}

/// The Kullback–Leibler divergence `KL(self ‖ q)` of two distributions of
/// one family, for each of the batch.
pub trait Divergence<T: Float> {
    /// `KL(self ‖ q)`.
    ///
    /// # Errors
    ///
    /// If the parameters do not broadcast.
    fn kl(&self, tape: &mut Tape<T>, q: &Self) -> Result<Var>;
}

fn dims<T: Float>(tape: &Tape<T>, v: Var) -> Result<Vec<usize>> {
    Ok(tape.value(v)?.dims().to_vec())
}

/// The dimensions of `d` without its last `n`.
fn all_but(d: &[usize], n: usize) -> &[usize] {
    d.get(..d.len().saturating_sub(n)).unwrap_or_default()
}

/// The shape that `a` and `b` broadcast to, aligned at the right.
fn broadcast(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let n = a.len().max(b.len());
    let at = |s: &[usize], i: usize| {
        (i + s.len())
            .checked_sub(n)
            .and_then(|j| s.get(j))
            .copied()
            .unwrap_or(1)
    };
    (0..n)
        .map(|i| match (at(a, i), at(b, i)) {
            (x, y) if x == y || y == 1 => Ok(x),
            (1, y) => Ok(y),
            (x, y) => Err(StatError::DimensionMismatch {
                expected: x,
                found: y,
            }),
        })
        .collect()
}

fn batch_of<T: Float>(tape: &Tape<T>, params: &[Var]) -> Result<Vec<usize>> {
    params
        .iter()
        .try_fold(Vec::new(), |s, &p| broadcast(&s, &dims(tape, p)?))
}

fn full(shape: &[usize], batch: &[usize], event: &[usize]) -> Vec<usize> {
    [shape, batch, event].concat()
}

/// Noise of `dims` from `seed`, one draw of `f` an element.
fn noise<T: Float>(
    tape: &mut Tape<T>,
    dims: &[usize],
    seed: u64,
    mut f: impl FnMut(&mut Rng) -> f64,
) -> Result<Var> {
    let mut rng = Rng::seed_from_u64(seed);
    tape.input_fn(dims, |_| T::from_f64(f(&mut rng)))
}

/// `ln Β(a, b) = ln Γ(a) + ln Γ(b) − ln Γ(a + b)`.
fn log_beta<T: Float>(tape: &mut Tape<T>, a: Var, b: Var) -> Result<Var> {
    let (la, lb) = (tape.lgamma(a)?, tape.lgamma(b)?);
    let s = tape.add(a, b)?;
    let ls = tape.lgamma(s)?;
    let l = tape.add(la, lb)?;
    tape.sub(l, ls)
}

/// `ln σ(x)`.
fn log_sigmoid<T: Float>(tape: &mut Tape<T>, x: Var) -> Result<Var> {
    let n = tape.neg(x)?;
    let s = tape.softplus(n)?;
    tape.neg(s)
}

/// Sums the last axis.
fn sum_last<T: Float>(tape: &mut Tape<T>, x: Var) -> Result<Var> {
    let n = dims(tape, x)?.len();
    if n == 0 {
        return Ok(x);
    }
    tape.sum(x, n - 1, false)
}

/// The normal distribution of mean `loc` and standard deviation `scale`.
#[derive(Debug, Clone, Copy)]
pub struct Normal {
    /// The means.
    pub loc: Var,
    /// The standard deviations.
    pub scale: Var,
}

impl Normal {
    /// Normal distributions of `loc` and `scale`.
    #[must_use]
    pub fn new(loc: Var, scale: Var) -> Self {
        Self { loc, scale }
    }

    /// `P(X ≤ value)`.
    ///
    /// # Errors
    ///
    /// If the shapes do not broadcast.
    pub fn cdf<T: Float>(&self, tape: &mut Tape<T>, value: Var) -> Result<Var> {
        let d = tape.sub(value, self.loc)?;
        let z = tape.div(d, self.scale)?;
        let z = tape.scale(z, T::from_f64(std::f64::consts::FRAC_1_SQRT_2))?;
        let e = tape.erf(z)?;
        let e = tape.shift(e, T::ONE)?;
        tape.scale(e, T::from_f64(0.5))
    }

    /// The value below which a share `p` of the mass lies.
    ///
    /// # Errors
    ///
    /// If the shapes do not broadcast.
    pub fn icdf<T: Float>(&self, tape: &mut Tape<T>, p: Var) -> Result<Var> {
        let u = tape.scale(p, T::from_f64(2.0))?;
        let u = tape.shift(u, T::from_f64(-1.0))?;
        let z = tape.erfinv(u)?;
        let z = tape.scale(z, T::from_f64(std::f64::consts::SQRT_2))?;
        let z = tape.mul(z, self.scale)?;
        tape.add(z, self.loc)
    }
}

impl<T: Float> Distribution<T> for Normal {
    fn batch_shape(&self, tape: &Tape<T>) -> Result<Vec<usize>> {
        batch_of(tape, &[self.loc, self.scale])
    }
    fn event_shape(&self, _: &Tape<T>) -> Result<Vec<usize>> {
        Ok(Vec::new())
    }
    fn sample(&self, tape: &mut Tape<T>, seed: u64, shape: &[usize]) -> Result<Var> {
        let x = self.rsample(tape, seed, shape)?;
        tape.detach(x)
    }
    fn log_prob(&self, tape: &mut Tape<T>, value: Var) -> Result<Var> {
        let d = tape.sub(value, self.loc)?;
        let z = tape.div(d, self.scale)?;
        let z2 = tape.square(z)?;
        let z2 = tape.scale(z2, T::from_f64(-0.5))?;
        let ls = tape.ln(self.scale)?;
        let l = tape.sub(z2, ls)?;
        tape.shift(l, T::from_f64(-0.5 * LN_2PI))
    }
    fn entropy(&self, tape: &mut Tape<T>) -> Result<Var> {
        let b = self.batch_shape(tape)?;
        let ls = tape.ln(self.scale)?;
        let e = tape.shift(ls, T::from_f64(0.5 + 0.5 * LN_2PI))?;
        tape.expand(e, &b)
    }
    fn mean(&self, tape: &mut Tape<T>) -> Result<Var> {
        let b = self.batch_shape(tape)?;
        tape.expand(self.loc, &b)
    }
    fn variance(&self, tape: &mut Tape<T>) -> Result<Var> {
        let b = self.batch_shape(tape)?;
        let v = tape.square(self.scale)?;
        tape.expand(v, &b)
    }
}

impl<T: Float> Reparameterized<T> for Normal {
    fn rsample(&self, tape: &mut Tape<T>, seed: u64, shape: &[usize]) -> Result<Var> {
        let b = self.batch_shape(tape)?;
        let e = noise(tape, &full(shape, &b, &[]), seed, Rng::standard_normal)?;
        let e = tape.mul(e, self.scale)?;
        tape.add(e, self.loc)
    }
}

impl<T: Float> Divergence<T> for Normal {
    fn kl(&self, tape: &mut Tape<T>, q: &Self) -> Result<Var> {
        // ln(σq/σp) + (σp² + (μp − μq)²) / (2σq²) − ½
        let r = tape.div(self.scale, q.scale)?;
        let r2 = tape.square(r)?;
        let d = tape.sub(self.loc, q.loc)?;
        let d = tape.div(d, q.scale)?;
        let d2 = tape.square(d)?;
        let s = tape.add(r2, d2)?;
        let s = tape.scale(s, T::from_f64(0.5))?;
        let lr = tape.ln(r)?;
        let k = tape.sub(s, lr)?;
        tape.shift(k, T::from_f64(-0.5))
    }
}

/// The uniform distribution on `[low, high)`.
#[derive(Debug, Clone, Copy)]
pub struct Uniform {
    /// The lower bounds.
    pub low: Var,
    /// The upper bounds.
    pub high: Var,
}

impl Uniform {
    /// Uniform distributions on `[low, high)`.
    #[must_use]
    pub fn new(low: Var, high: Var) -> Self {
        Self { low, high }
    }

    fn width<T: Float>(&self, tape: &mut Tape<T>) -> Result<Var> {
        tape.sub(self.high, self.low)
    }
}

impl<T: Float> Distribution<T> for Uniform {
    fn batch_shape(&self, tape: &Tape<T>) -> Result<Vec<usize>> {
        batch_of(tape, &[self.low, self.high])
    }
    fn event_shape(&self, _: &Tape<T>) -> Result<Vec<usize>> {
        Ok(Vec::new())
    }
    fn sample(&self, tape: &mut Tape<T>, seed: u64, shape: &[usize]) -> Result<Var> {
        let x = self.rsample(tape, seed, shape)?;
        tape.detach(x)
    }
    fn log_prob(&self, tape: &mut Tape<T>, value: Var) -> Result<Var> {
        // −ln(high − low) inside, −∞ outside.
        let w = self.width(tape)?;
        let lw = tape.ln(w)?;
        let l = tape.neg(lw)?;
        let (x, lo, hi) = (
            dims(tape, value)?,
            dims(tape, self.low)?,
            dims(tape, self.high)?,
        );
        let out = broadcast(&broadcast(&x, &lo)?, &hi)?;
        let (xv, lv, hv) = (
            tape.expand(value, &out)?,
            tape.expand(self.low, &out)?,
            tape.expand(self.high, &out)?,
        );
        let off: Vec<T> = {
            let (a, b, c) = (
                tape.value(xv)?.data(),
                tape.value(lv)?.data(),
                tape.value(hv)?.data(),
            );
            a.iter()
                .zip(b)
                .zip(c)
                .map(|((x, l), h)| {
                    if x >= l && x < h {
                        T::ZERO
                    } else {
                        T::NEG_INFINITY
                    }
                })
                .collect()
        };
        let off = tape.input_slice(&out, &off)?;
        tape.add(l, off)
    }
    fn entropy(&self, tape: &mut Tape<T>) -> Result<Var> {
        let w = self.width(tape)?;
        tape.ln(w)
    }
    fn mean(&self, tape: &mut Tape<T>) -> Result<Var> {
        let s = tape.add(self.low, self.high)?;
        tape.scale(s, T::from_f64(0.5))
    }
    fn variance(&self, tape: &mut Tape<T>) -> Result<Var> {
        let w = self.width(tape)?;
        let w2 = tape.square(w)?;
        tape.scale(w2, T::from_f64(1.0 / 12.0))
    }
}

impl<T: Float> Reparameterized<T> for Uniform {
    fn rsample(&self, tape: &mut Tape<T>, seed: u64, shape: &[usize]) -> Result<Var> {
        let b = self.batch_shape(tape)?;
        let u = noise(tape, &full(shape, &b, &[]), seed, Rng::next_f64)?;
        let w = self.width(tape)?;
        let u = tape.mul(u, w)?;
        tape.add(u, self.low)
    }
}

impl<T: Float> Divergence<T> for Uniform {
    fn kl(&self, tape: &mut Tape<T>, q: &Self) -> Result<Var> {
        // ln(wq / wp) where p lies inside q, else ∞.
        let (wp, wq) = (self.width(tape)?, q.width(tape)?);
        let r = tape.div(wq, wp)?;
        let k = tape.ln(r)?;
        let out = dims(tape, k)?;
        let ends = [self.low, q.low, self.high, q.high]
            .iter()
            .map(|&v| tape.expand(v, &out))
            .collect::<Result<Vec<_>>>()?;
        let off: Vec<T> = {
            let v: Vec<&[T]> = ends
                .iter()
                .map(|&e| tape.value(e).map(|t| t.data()))
                .collect::<Result<_>>()?;
            let (pl, ql, ph, qh) = match v[..] {
                [a, b, c, d] => (a, b, c, d),
                _ => return Err(StatError::EmptyInput),
            };
            pl.iter()
                .zip(ql)
                .zip(ph.iter().zip(qh))
                .map(|((pl, ql), (ph, qh))| {
                    if ql <= pl && ph <= qh {
                        T::ZERO
                    } else {
                        T::from_f64(f64::INFINITY)
                    }
                })
                .collect()
        };
        let off = tape.input_slice(&out, &off)?;
        tape.add(k, off)
    }
}

/// The exponential distribution of rate `rate`.
#[derive(Debug, Clone, Copy)]
pub struct Exponential {
    /// The rates.
    pub rate: Var,
}

impl Exponential {
    /// Exponential distributions of `rate`.
    #[must_use]
    pub fn new(rate: Var) -> Self {
        Self { rate }
    }
}

impl<T: Float> Distribution<T> for Exponential {
    fn batch_shape(&self, tape: &Tape<T>) -> Result<Vec<usize>> {
        dims(tape, self.rate)
    }
    fn event_shape(&self, _: &Tape<T>) -> Result<Vec<usize>> {
        Ok(Vec::new())
    }
    fn sample(&self, tape: &mut Tape<T>, seed: u64, shape: &[usize]) -> Result<Var> {
        let x = self.rsample(tape, seed, shape)?;
        tape.detach(x)
    }
    fn log_prob(&self, tape: &mut Tape<T>, value: Var) -> Result<Var> {
        let l = tape.ln(self.rate)?;
        let rx = tape.mul(self.rate, value)?;
        tape.sub(l, rx)
    }
    fn entropy(&self, tape: &mut Tape<T>) -> Result<Var> {
        let l = tape.ln(self.rate)?;
        let l = tape.neg(l)?;
        tape.shift(l, T::ONE)
    }
    fn mean(&self, tape: &mut Tape<T>) -> Result<Var> {
        tape.recip(self.rate)
    }
    fn variance(&self, tape: &mut Tape<T>) -> Result<Var> {
        let r = tape.recip(self.rate)?;
        tape.square(r)
    }
}

impl<T: Float> Divergence<T> for Exponential {
    fn kl(&self, tape: &mut Tape<T>, q: &Self) -> Result<Var> {
        // λq/λp − 1 − ln(λq/λp)
        let r = tape.div(q.rate, self.rate)?;
        let lr = tape.ln(r)?;
        let k = tape.sub(r, lr)?;
        tape.shift(k, T::from_f64(-1.0))
    }
}

impl<T: Float> Reparameterized<T> for Exponential {
    fn rsample(&self, tape: &mut Tape<T>, seed: u64, shape: &[usize]) -> Result<Var> {
        let b = dims(tape, self.rate)?;
        let e = noise(tape, &full(shape, &b, &[]), seed, Rng::standard_exponential)?;
        tape.div(e, self.rate)
    }
}

/// The Laplace distribution of location `loc` and scale `scale`.
#[derive(Debug, Clone, Copy)]
pub struct Laplace {
    /// The locations.
    pub loc: Var,
    /// The scales.
    pub scale: Var,
}

impl Laplace {
    /// Laplace distributions of `loc` and `scale`.
    #[must_use]
    pub fn new(loc: Var, scale: Var) -> Self {
        Self { loc, scale }
    }
}

impl<T: Float> Distribution<T> for Laplace {
    fn batch_shape(&self, tape: &Tape<T>) -> Result<Vec<usize>> {
        batch_of(tape, &[self.loc, self.scale])
    }
    fn event_shape(&self, _: &Tape<T>) -> Result<Vec<usize>> {
        Ok(Vec::new())
    }
    fn sample(&self, tape: &mut Tape<T>, seed: u64, shape: &[usize]) -> Result<Var> {
        let x = self.rsample(tape, seed, shape)?;
        tape.detach(x)
    }
    fn log_prob(&self, tape: &mut Tape<T>, value: Var) -> Result<Var> {
        let d = tape.sub(value, self.loc)?;
        let d = tape.abs(d)?;
        let d = tape.div(d, self.scale)?;
        let ls = tape.ln(self.scale)?;
        let l = tape.add(d, ls)?;
        let l = tape.neg(l)?;
        tape.shift(l, T::from_f64(-std::f64::consts::LN_2))
    }
    fn entropy(&self, tape: &mut Tape<T>) -> Result<Var> {
        let b = self.batch_shape(tape)?;
        let ls = tape.ln(self.scale)?;
        let e = tape.shift(ls, T::from_f64(1.0 + std::f64::consts::LN_2))?;
        tape.expand(e, &b)
    }
    fn mean(&self, tape: &mut Tape<T>) -> Result<Var> {
        let b = self.batch_shape(tape)?;
        tape.expand(self.loc, &b)
    }
    fn variance(&self, tape: &mut Tape<T>) -> Result<Var> {
        let b = self.batch_shape(tape)?;
        let v = tape.square(self.scale)?;
        let v = tape.scale(v, T::from_f64(2.0))?;
        tape.expand(v, &b)
    }
}

impl<T: Float> Reparameterized<T> for Laplace {
    fn rsample(&self, tape: &mut Tape<T>, seed: u64, shape: &[usize]) -> Result<Var> {
        let b = self.batch_shape(tape)?;
        // −sign(u)·ln(1 − 2|u|) for u uniform on (−½, ½).
        let e = noise(tape, &full(shape, &b, &[]), seed, |r| {
            let u = r.next_f64_open() - 0.5;
            -u.signum() * (-2.0 * u.abs()).ln_1p()
        })?;
        let e = tape.mul(e, self.scale)?;
        tape.add(e, self.loc)
    }
}

impl<T: Float> Divergence<T> for Laplace {
    fn kl(&self, tape: &mut Tape<T>, q: &Self) -> Result<Var> {
        // ln(bq/bp) + |μp − μq|/bq + (bp/bq)·e^(−|μp − μq|/bp) − 1
        let r = tape.div(q.scale, self.scale)?;
        let lr = tape.ln(r)?;
        let d = tape.sub(self.loc, q.loc)?;
        let d = tape.abs(d)?;
        let a = tape.div(d, q.scale)?;
        let e = tape.div(d, self.scale)?;
        let e = tape.neg(e)?;
        let e = tape.exp(e)?;
        let e = tape.div(e, r)?;
        let k = tape.add(lr, a)?;
        let k = tape.add(k, e)?;
        tape.shift(k, T::from_f64(-1.0))
    }
}

/// The Bernoulli distribution: 1 with a chance of `σ(logits)`, else 0.
#[derive(Debug, Clone, Copy)]
pub struct Bernoulli {
    /// The log odds.
    pub logits: Var,
}

impl Bernoulli {
    /// Bernoulli distributions of log odds `logits`.
    #[must_use]
    pub fn from_logits(logits: Var) -> Self {
        Self { logits }
    }

    /// Bernoulli distributions of chances `probs`.
    ///
    /// # Errors
    ///
    /// If `probs` is not on `tape`.
    pub fn new<T: Float>(tape: &mut Tape<T>, probs: Var) -> Result<Self> {
        let lp = tape.ln(probs)?;
        let q = tape.neg(probs)?;
        let q = tape.shift(q, T::ONE)?;
        let lq = tape.ln(q)?;
        Ok(Self {
            logits: tape.sub(lp, lq)?,
        })
    }

    /// The chances of 1.
    ///
    /// # Errors
    ///
    /// If the logits are not on `tape`.
    pub fn probs<T: Float>(&self, tape: &mut Tape<T>) -> Result<Var> {
        tape.sigmoid(self.logits)
    }
}

impl<T: Float> Distribution<T> for Bernoulli {
    fn batch_shape(&self, tape: &Tape<T>) -> Result<Vec<usize>> {
        dims(tape, self.logits)
    }
    fn event_shape(&self, _: &Tape<T>) -> Result<Vec<usize>> {
        Ok(Vec::new())
    }
    fn sample(&self, tape: &mut Tape<T>, seed: u64, shape: &[usize]) -> Result<Var> {
        let b = dims(tape, self.logits)?;
        let p = self.probs(tape)?;
        let p = tape.expand(p, &full(shape, &b, &[]))?;
        let mut rng = Rng::seed_from_u64(seed);
        let ps: Vec<f64> = tape.value(p)?.data().iter().map(|v| v.to_f64()).collect();
        let out = full(shape, &b, &[]);
        tape.input_fn(&out, |i| {
            if ps.get(i).is_some_and(|&p| rng.next_f64() < p) {
                T::ONE
            } else {
                T::ZERO
            }
        })
    }
    fn log_prob(&self, tape: &mut Tape<T>, value: Var) -> Result<Var> {
        // x·l − softplus(l)
        let xl = tape.mul(value, self.logits)?;
        let s = tape.softplus(self.logits)?;
        tape.sub(xl, s)
    }
    fn entropy(&self, tape: &mut Tape<T>) -> Result<Var> {
        // softplus(l) − σ(l)·l
        let s = tape.softplus(self.logits)?;
        let p = self.probs(tape)?;
        let pl = tape.mul(p, self.logits)?;
        tape.sub(s, pl)
    }
    fn mean(&self, tape: &mut Tape<T>) -> Result<Var> {
        self.probs(tape)
    }
    fn variance(&self, tape: &mut Tape<T>) -> Result<Var> {
        let p = self.probs(tape)?;
        let q = tape.neg(p)?;
        let q = tape.shift(q, T::ONE)?;
        tape.mul(p, q)
    }
}

impl<T: Float> Divergence<T> for Bernoulli {
    fn kl(&self, tape: &mut Tape<T>, q: &Self) -> Result<Var> {
        // p(ln p − ln q) + (1 − p)(ln(1 − p) − ln(1 − q))
        let p = self.probs(tape)?;
        let (lp, lq) = (
            log_sigmoid(tape, self.logits)?,
            log_sigmoid(tape, q.logits)?,
        );
        let (np, nq) = (tape.neg(self.logits)?, tape.neg(q.logits)?);
        let (lnp, lnq) = (log_sigmoid(tape, np)?, log_sigmoid(tape, nq)?);
        let a = tape.sub(lp, lq)?;
        let a = tape.mul(p, a)?;
        let b = tape.sub(lnp, lnq)?;
        let pb = tape.mul(p, b)?;
        let b = tape.sub(b, pb)?;
        tape.add(a, b)
    }
}

/// The categorical distribution over the last axis of `logits`: class `k`
/// with a chance of `softmax(logits)[k]`. Values are class numbers.
#[derive(Debug, Clone, Copy)]
pub struct Categorical {
    /// Log chances up to a constant, `[.., classes]`.
    pub logits: Var,
}

impl Categorical {
    /// Categorical distributions of `logits`, `[.., classes]`.
    #[must_use]
    pub fn from_logits(logits: Var) -> Self {
        Self { logits }
    }

    /// Categorical distributions of chances `probs`, `[.., classes]`, which
    /// need not add up to 1.
    ///
    /// # Errors
    ///
    /// If `probs` is not on `tape`.
    pub fn new<T: Float>(tape: &mut Tape<T>, probs: Var) -> Result<Self> {
        Ok(Self {
            logits: tape.ln(probs)?,
        })
    }

    fn classes<T: Float>(&self, tape: &Tape<T>) -> Result<(usize, usize)> {
        let d = dims(tape, self.logits)?;
        match d.last() {
            Some(&k) if k > 0 => Ok((d.len() - 1, k)),
            _ => Err(StatError::InvalidParameter(
                "categorical logits take an axis of classes",
            )),
        }
    }

    fn log_probs<T: Float>(&self, tape: &mut Tape<T>) -> Result<Var> {
        let (axis, _) = self.classes(tape)?;
        tape.log_softmax(self.logits, axis)
    }

    /// The chances of the classes.
    ///
    /// # Errors
    ///
    /// If the logits have no axis.
    pub fn probs<T: Float>(&self, tape: &mut Tape<T>) -> Result<Var> {
        let (axis, _) = self.classes(tape)?;
        tape.softmax(self.logits, axis)
    }
}

impl<T: Float> Distribution<T> for Categorical {
    fn batch_shape(&self, tape: &Tape<T>) -> Result<Vec<usize>> {
        let d = dims(tape, self.logits)?;
        Ok(all_but(&d, 1).to_vec())
    }
    fn event_shape(&self, _: &Tape<T>) -> Result<Vec<usize>> {
        Ok(Vec::new())
    }
    fn sample(&self, tape: &mut Tape<T>, seed: u64, shape: &[usize]) -> Result<Var> {
        let (_, k) = self.classes(tape)?;
        let b = self.batch_shape(tape)?;
        let p = self.probs(tape)?;
        let ps: Vec<f64> = tape.value(p)?.data().iter().map(|v| v.to_f64()).collect();
        let rows = (ps.len() / k).max(1);
        let mut rng = Rng::seed_from_u64(seed);
        tape.input_fn(&full(shape, &b, &[]), |i| {
            let mut u = rng.next_f64();
            let mut pick = k - 1;
            for (c, &q) in ps.iter().skip(i % rows * k).take(k).enumerate() {
                if u < q {
                    pick = c;
                    break;
                }
                u -= q;
            }
            #[allow(clippy::cast_precision_loss)]
            T::from_f64(pick as f64)
        })
    }
    fn log_prob(&self, tape: &mut Tape<T>, value: Var) -> Result<Var> {
        let (_, k) = self.classes(tape)?;
        let lp = self.log_probs(tape)?;
        let mut d = dims(tape, value)?;
        let picked: Vec<usize> = tape
            .value(value)?
            .data()
            .iter()
            .map(|v| {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let c = v.to_f64().max(0.0) as usize;
                c
            })
            .collect();
        if picked.iter().any(|&c| c >= k) {
            return Err(StatError::InvalidParameter("a class past the last"));
        }
        d.push(k);
        let mask = tape.input_fn(&d, |i| {
            if picked.get(i / k) == Some(&(i % k)) {
                T::ONE
            } else {
                T::ZERO
            }
        })?;
        let m = tape.mul(lp, mask)?;
        sum_last(tape, m)
    }
    fn entropy(&self, tape: &mut Tape<T>) -> Result<Var> {
        let lp = self.log_probs(tape)?;
        let p = tape.exp(lp)?;
        let pl = tape.mul(p, lp)?;
        let s = sum_last(tape, pl)?;
        tape.neg(s)
    }
    fn mean(&self, tape: &mut Tape<T>) -> Result<Var> {
        let (_, k) = self.classes(tape)?;
        let p = self.probs(tape)?;
        #[allow(clippy::cast_precision_loss)]
        let c = tape.input_fn(&[k], |i| T::from_f64(i as f64))?;
        let pc = tape.mul(p, c)?;
        sum_last(tape, pc)
    }
    fn variance(&self, tape: &mut Tape<T>) -> Result<Var> {
        let (_, k) = self.classes(tape)?;
        let p = self.probs(tape)?;
        #[allow(clippy::cast_precision_loss)]
        let c = tape.input_fn(&[k], |i| T::from_f64(i as f64))?;
        let c2 = tape.square(c)?;
        let pc = tape.mul(p, c)?;
        let m = sum_last(tape, pc)?;
        let pc2 = tape.mul(p, c2)?;
        let m2 = sum_last(tape, pc2)?;
        let mm = tape.square(m)?;
        tape.sub(m2, mm)
    }
}

impl<T: Float> Divergence<T> for Categorical {
    fn kl(&self, tape: &mut Tape<T>, q: &Self) -> Result<Var> {
        let (lp, lq) = (self.log_probs(tape)?, q.log_probs(tape)?);
        let p = tape.exp(lp)?;
        let d = tape.sub(lp, lq)?;
        let pd = tape.mul(p, d)?;
        sum_last(tape, pd)
    }
}

/// The Poisson distribution of rate `rate`.
#[derive(Debug, Clone, Copy)]
pub struct Poisson {
    /// The rates.
    pub rate: Var,
}

impl Poisson {
    /// Poisson distributions of `rate`.
    #[must_use]
    pub fn new(rate: Var) -> Self {
        Self { rate }
    }
}

impl<T: Float> Distribution<T> for Poisson {
    fn batch_shape(&self, tape: &Tape<T>) -> Result<Vec<usize>> {
        dims(tape, self.rate)
    }
    fn event_shape(&self, _: &Tape<T>) -> Result<Vec<usize>> {
        Ok(Vec::new())
    }
    fn sample(&self, tape: &mut Tape<T>, seed: u64, shape: &[usize]) -> Result<Var> {
        let b = dims(tape, self.rate)?;
        let r = tape.expand(self.rate, &full(shape, &b, &[]))?;
        let r = tape.detach(r)?;
        tape.rand_poisson(r, seed)
    }
    fn log_prob(&self, tape: &mut Tape<T>, value: Var) -> Result<Var> {
        // x ln λ − λ − ln Γ(x + 1)
        let l = tape.ln(self.rate)?;
        let xl = tape.mul(value, l)?;
        let x1 = tape.shift(value, T::ONE)?;
        let g = tape.lgamma(x1)?;
        let a = tape.sub(xl, self.rate)?;
        tape.sub(a, g)
    }
    fn entropy(&self, tape: &mut Tape<T>) -> Result<Var> {
        // −Σₖ p(k) ln p(k), over counts far enough past the largest rate.
        let b = dims(tape, self.rate)?;
        let top = tape
            .value(self.rate)?
            .data()
            .iter()
            .fold(0f64, |m, v| m.max(v.to_f64()));
        if !top.is_finite() {
            return Err(StatError::NaNInput);
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let n = (top + 12.0 * top.sqrt() + 20.0).ceil() as usize;
        let mut kd = vec![n];
        kd.extend(std::iter::repeat_n(1, b.len()));
        #[allow(clippy::cast_precision_loss)]
        let k = tape.input_fn(&kd, |i| T::from_f64(i as f64))?;
        let lp = self.log_prob(tape, k)?;
        let p = tape.exp(lp)?;
        let pl = tape.mul(p, lp)?;
        let s = tape.sum(pl, 0, false)?;
        tape.neg(s)
    }
    fn mean(&self, _: &mut Tape<T>) -> Result<Var> {
        Ok(self.rate)
    }
    fn variance(&self, _: &mut Tape<T>) -> Result<Var> {
        Ok(self.rate)
    }
}

impl<T: Float> Divergence<T> for Poisson {
    fn kl(&self, tape: &mut Tape<T>, q: &Self) -> Result<Var> {
        // λp (ln λp − ln λq) − λp + λq
        let (lp, lq) = (tape.ln(self.rate)?, tape.ln(q.rate)?);
        let d = tape.sub(lp, lq)?;
        let k = tape.mul(self.rate, d)?;
        let d = tape.sub(q.rate, self.rate)?;
        tape.add(k, d)
    }
}

/// The gamma distribution of shape `concentration` (α) and rate `rate` (β),
/// density `β^α x^(α−1) e^(−βx) / Γ(α)`.
#[derive(Debug, Clone, Copy)]
pub struct Gamma {
    /// The shapes α.
    pub concentration: Var,
    /// The rates β.
    pub rate: Var,
}

impl Gamma {
    /// Gamma distributions of shapes `concentration` and rates `rate`.
    #[must_use]
    pub fn new(concentration: Var, rate: Var) -> Self {
        Self {
            concentration,
            rate,
        }
    }
}

impl<T: Float> Distribution<T> for Gamma {
    fn batch_shape(&self, tape: &Tape<T>) -> Result<Vec<usize>> {
        batch_of(tape, &[self.concentration, self.rate])
    }
    fn event_shape(&self, _: &Tape<T>) -> Result<Vec<usize>> {
        Ok(Vec::new())
    }
    fn sample(&self, tape: &mut Tape<T>, seed: u64, shape: &[usize]) -> Result<Var> {
        let x = self.rsample(tape, seed, shape)?;
        tape.detach(x)
    }
    fn log_prob(&self, tape: &mut Tape<T>, value: Var) -> Result<Var> {
        // α ln β + (α − 1) ln x − βx − ln Γ(α)
        let a = self.concentration;
        let lb = tape.ln(self.rate)?;
        let alb = tape.mul(a, lb)?;
        let a1 = tape.shift(a, T::from_f64(-1.0))?;
        let lx = tape.ln(value)?;
        let t = tape.mul(a1, lx)?;
        let bx = tape.mul(self.rate, value)?;
        let g = tape.lgamma(a)?;
        let l = tape.add(alb, t)?;
        let l = tape.sub(l, bx)?;
        tape.sub(l, g)
    }
    fn entropy(&self, tape: &mut Tape<T>) -> Result<Var> {
        // α − ln β + ln Γ(α) + (1 − α) ψ(α)
        let a = self.concentration;
        let lb = tape.ln(self.rate)?;
        let g = tape.lgamma(a)?;
        let psi = tape.digamma(a)?;
        let na = tape.neg(a)?;
        let one_a = tape.shift(na, T::ONE)?;
        let t = tape.mul(one_a, psi)?;
        let e = tape.sub(a, lb)?;
        let e = tape.add(e, g)?;
        tape.add(e, t)
    }
    fn mean(&self, tape: &mut Tape<T>) -> Result<Var> {
        tape.div(self.concentration, self.rate)
    }
    fn variance(&self, tape: &mut Tape<T>) -> Result<Var> {
        let b2 = tape.square(self.rate)?;
        tape.div(self.concentration, b2)
    }
}

impl<T: Float> Reparameterized<T> for Gamma {
    fn rsample(&self, tape: &mut Tape<T>, seed: u64, shape: &[usize]) -> Result<Var> {
        let b = self.batch_shape(tape)?;
        let a = tape.expand(self.concentration, &full(shape, &b, &[]))?;
        let g = tape.rand_gamma(a, seed)?;
        tape.div(g, self.rate)
    }
}

impl<T: Float> Divergence<T> for Gamma {
    fn kl(&self, tape: &mut Tape<T>, q: &Self) -> Result<Var> {
        // (αp − αq)ψ(αp) − ln Γ(αp) + ln Γ(αq) + αq(ln βp − ln βq) + αp(βq − βp)/βp
        let (ap, bp, aq, bq) = (self.concentration, self.rate, q.concentration, q.rate);
        let d = tape.sub(ap, aq)?;
        let psi = tape.digamma(ap)?;
        let t1 = tape.mul(d, psi)?;
        let (gp, gq) = (tape.lgamma(ap)?, tape.lgamma(aq)?);
        let r = tape.div(bp, bq)?;
        let lr = tape.ln(r)?;
        let t3 = tape.mul(aq, lr)?;
        let db = tape.sub(bq, bp)?;
        let db = tape.div(db, bp)?;
        let t4 = tape.mul(ap, db)?;
        let k = tape.sub(t1, gp)?;
        let k = tape.add(k, gq)?;
        let k = tape.add(k, t3)?;
        tape.add(k, t4)
    }
}

/// The beta distribution on `(0, 1)` of concentrations `a` and `b`.
#[derive(Debug, Clone, Copy)]
pub struct Beta {
    /// The concentrations of 1 (α).
    pub a: Var,
    /// The concentrations of 0 (β).
    pub b: Var,
}

impl Beta {
    /// Beta distributions of `a` and `b`.
    #[must_use]
    pub fn new(a: Var, b: Var) -> Self {
        Self { a, b }
    }
}

impl<T: Float> Distribution<T> for Beta {
    fn batch_shape(&self, tape: &Tape<T>) -> Result<Vec<usize>> {
        batch_of(tape, &[self.a, self.b])
    }
    fn event_shape(&self, _: &Tape<T>) -> Result<Vec<usize>> {
        Ok(Vec::new())
    }
    fn sample(&self, tape: &mut Tape<T>, seed: u64, shape: &[usize]) -> Result<Var> {
        let x = self.rsample(tape, seed, shape)?;
        tape.detach(x)
    }
    fn log_prob(&self, tape: &mut Tape<T>, value: Var) -> Result<Var> {
        // (α − 1) ln x + (β − 1) ln(1 − x) − ln Β(α, β)
        let a1 = tape.shift(self.a, T::from_f64(-1.0))?;
        let b1 = tape.shift(self.b, T::from_f64(-1.0))?;
        let lx = tape.ln(value)?;
        let nx = tape.neg(value)?;
        let nx = tape.shift(nx, T::ONE)?;
        let l1x = tape.ln(nx)?;
        let t1 = tape.mul(a1, lx)?;
        let t2 = tape.mul(b1, l1x)?;
        let lb = log_beta(tape, self.a, self.b)?;
        let l = tape.add(t1, t2)?;
        tape.sub(l, lb)
    }
    fn entropy(&self, tape: &mut Tape<T>) -> Result<Var> {
        // ln Β − (α − 1)ψ(α) − (β − 1)ψ(β) + (α + β − 2)ψ(α + β)
        let lb = log_beta(tape, self.a, self.b)?;
        let s = tape.add(self.a, self.b)?;
        let (pa, pb, ps) = (
            tape.digamma(self.a)?,
            tape.digamma(self.b)?,
            tape.digamma(s)?,
        );
        let a1 = tape.shift(self.a, T::from_f64(-1.0))?;
        let b1 = tape.shift(self.b, T::from_f64(-1.0))?;
        let s2 = tape.shift(s, T::from_f64(-2.0))?;
        let (t1, t2, t3) = (tape.mul(a1, pa)?, tape.mul(b1, pb)?, tape.mul(s2, ps)?);
        let e = tape.sub(lb, t1)?;
        let e = tape.sub(e, t2)?;
        tape.add(e, t3)
    }
    fn mean(&self, tape: &mut Tape<T>) -> Result<Var> {
        let s = tape.add(self.a, self.b)?;
        tape.div(self.a, s)
    }
    fn variance(&self, tape: &mut Tape<T>) -> Result<Var> {
        let s = tape.add(self.a, self.b)?;
        let ab = tape.mul(self.a, self.b)?;
        let s2 = tape.square(s)?;
        let s1 = tape.shift(s, T::ONE)?;
        let d = tape.mul(s2, s1)?;
        tape.div(ab, d)
    }
}

impl<T: Float> Divergence<T> for Beta {
    fn kl(&self, tape: &mut Tape<T>, q: &Self) -> Result<Var> {
        let (sp, sq) = (tape.add(self.a, self.b)?, tape.add(q.a, q.b)?);
        let whole = gap(tape, sp, sq)?;
        let a = gap(tape, self.a, q.a)?;
        let b = gap(tape, self.b, q.b)?;
        let parts = tape.add(a, b)?;
        tape.sub(parts, whole)
    }
}

/// `(p − q)·ψ(p) − ln Γ(p) + ln Γ(q)`: what one concentration adds to the
/// divergence of Dirichlet distributions, and its sum takes off.
fn gap<T: Float>(tape: &mut Tape<T>, p: Var, q: Var) -> Result<Var> {
    let d = tape.sub(p, q)?;
    let psi = tape.digamma(p)?;
    let t = tape.mul(d, psi)?;
    let (gp, gq) = (tape.lgamma(p)?, tape.lgamma(q)?);
    let g = tape.sub(gq, gp)?;
    tape.add(t, g)
}

impl<T: Float> Reparameterized<T> for Beta {
    fn rsample(&self, tape: &mut Tape<T>, seed: u64, shape: &[usize]) -> Result<Var> {
        let b = self.batch_shape(tape)?;
        let out = full(shape, &b, &[]);
        let a = tape.expand(self.a, &out)?;
        let bb = tape.expand(self.b, &out)?;
        let ga = tape.rand_gamma(a, seed)?;
        let gb = tape.rand_gamma(bb, seed ^ 0x9e37_79b9_7f4a_7c15)?;
        let s = tape.add(ga, gb)?;
        tape.div(ga, s)
    }
}

/// The Dirichlet distribution over the simplex of the last axis of
/// `concentration`.
#[derive(Debug, Clone, Copy)]
pub struct Dirichlet {
    /// The concentrations, `[.., k]`.
    pub concentration: Var,
}

impl Dirichlet {
    /// Dirichlet distributions of `concentration`, `[.., k]`.
    #[must_use]
    pub fn new(concentration: Var) -> Self {
        Self { concentration }
    }

    fn total<T: Float>(&self, tape: &mut Tape<T>) -> Result<Var> {
        let n = dims(tape, self.concentration)?.len();
        if n == 0 {
            return Err(StatError::InvalidParameter(
                "a Dirichlet takes an axis of categories",
            ));
        }
        tape.sum(self.concentration, n - 1, true)
    }
}

impl<T: Float> Distribution<T> for Dirichlet {
    fn batch_shape(&self, tape: &Tape<T>) -> Result<Vec<usize>> {
        let d = dims(tape, self.concentration)?;
        Ok(all_but(&d, 1).to_vec())
    }
    fn event_shape(&self, tape: &Tape<T>) -> Result<Vec<usize>> {
        let d = dims(tape, self.concentration)?;
        Ok(d.last().map(|&k| vec![k]).unwrap_or_default())
    }
    fn sample(&self, tape: &mut Tape<T>, seed: u64, shape: &[usize]) -> Result<Var> {
        let x = self.rsample(tape, seed, shape)?;
        tape.detach(x)
    }
    fn log_prob(&self, tape: &mut Tape<T>, value: Var) -> Result<Var> {
        // Σ (α − 1) ln x − (Σ ln Γ(α) − ln Γ(Σ α))
        let a1 = tape.shift(self.concentration, T::from_f64(-1.0))?;
        let lx = tape.ln(value)?;
        let t = tape.mul(a1, lx)?;
        let t = sum_last(tape, t)?;
        let g = tape.lgamma(self.concentration)?;
        let g = sum_last(tape, g)?;
        let a0 = self.total(tape)?;
        let a0 = sum_last(tape, a0)?;
        let g0 = tape.lgamma(a0)?;
        let l = tape.sub(t, g)?;
        tape.add(l, g0)
    }
    fn entropy(&self, tape: &mut Tape<T>) -> Result<Var> {
        // ln Β(α) + (α₀ − k)ψ(α₀) − Σ (α − 1)ψ(α)
        let a = self.concentration;
        let k = dims(tape, a)?.last().copied().unwrap_or(1);
        let g = tape.lgamma(a)?;
        let g = sum_last(tape, g)?;
        let a0 = self.total(tape)?;
        let a0 = sum_last(tape, a0)?;
        let g0 = tape.lgamma(a0)?;
        let lb = tape.sub(g, g0)?;
        let p0 = tape.digamma(a0)?;
        #[allow(clippy::cast_precision_loss)]
        let ak = tape.shift(a0, T::from_f64(-(k as f64)))?;
        let t1 = tape.mul(ak, p0)?;
        let a1 = tape.shift(a, T::from_f64(-1.0))?;
        let pa = tape.digamma(a)?;
        let t2 = tape.mul(a1, pa)?;
        let t2 = sum_last(tape, t2)?;
        let e = tape.add(lb, t1)?;
        tape.sub(e, t2)
    }
    fn mean(&self, tape: &mut Tape<T>) -> Result<Var> {
        let a0 = self.total(tape)?;
        tape.div(self.concentration, a0)
    }
    fn variance(&self, tape: &mut Tape<T>) -> Result<Var> {
        // α(α₀ − α) / (α₀²(α₀ + 1))
        let a = self.concentration;
        let a0 = self.total(tape)?;
        let d = tape.sub(a0, a)?;
        let n = tape.mul(a, d)?;
        let s2 = tape.square(a0)?;
        let s1 = tape.shift(a0, T::ONE)?;
        let den = tape.mul(s2, s1)?;
        tape.div(n, den)
    }
}

impl<T: Float> Divergence<T> for Dirichlet {
    fn kl(&self, tape: &mut Tape<T>, q: &Self) -> Result<Var> {
        let sp = sum_last(tape, self.concentration)?;
        let sq = sum_last(tape, q.concentration)?;
        let whole = gap(tape, sp, sq)?;
        let parts = gap(tape, self.concentration, q.concentration)?;
        let parts = sum_last(tape, parts)?;
        tape.sub(parts, whole)
    }
}

impl<T: Float> Reparameterized<T> for Dirichlet {
    fn rsample(&self, tape: &mut Tape<T>, seed: u64, shape: &[usize]) -> Result<Var> {
        let b = self.batch_shape(tape)?;
        let e = self.event_shape(tape)?;
        let a = tape.expand(self.concentration, &full(shape, &b, &e))?;
        let g = tape.rand_gamma(a, seed)?;
        let n = dims(tape, g)?.len();
        let s = tape.sum(g, n - 1, true)?;
        tape.div(g, s)
    }
}

/// The multivariate normal distribution of mean `loc` (`[.., d]`) and
/// covariance `L Lᵀ`, `L` the lower triangle `scale_tril` (`[.., d, d]`).
#[derive(Debug, Clone, Copy)]
pub struct MultivariateNormal {
    /// The means, `[.., d]`.
    pub loc: Var,
    /// The lower Cholesky factors of the covariances, `[.., d, d]`.
    pub scale_tril: Var,
}

impl MultivariateNormal {
    /// Of means `loc` and lower Cholesky factors `scale_tril`.
    #[must_use]
    pub fn new(loc: Var, scale_tril: Var) -> Self {
        Self { loc, scale_tril }
    }

    /// Of means `loc` and covariances `cov`, which it factors.
    ///
    /// # Errors
    ///
    /// If a covariance is not positive definite.
    pub fn with_covariance<T: Float>(tape: &mut Tape<T>, loc: Var, cov: Var) -> Result<Self> {
        Ok(Self {
            loc,
            scale_tril: tape.cholesky(cov)?,
        })
    }

    fn size<T: Float>(&self, tape: &Tape<T>) -> Result<usize> {
        match dims(tape, self.loc)?.last() {
            Some(&d) if d > 0 => Ok(d),
            _ => Err(StatError::InvalidParameter(
                "a multivariate normal takes an axis of features",
            )),
        }
    }

    /// `L` with zeros above its diagonal.
    fn lower<T: Float>(&self, tape: &mut Tape<T>) -> Result<Var> {
        let d = self.size(tape)?;
        let below = |i| if i / d >= i % d { T::ONE } else { T::ZERO };
        let below = tape.input_fn(&[d, d], below)?;
        tape.mul(self.scale_tril, below)
    }

    /// `Σ ln diag L`, of the batch's shape.
    fn half_log_det<T: Float>(&self, tape: &mut Tape<T>) -> Result<Var> {
        let d = self.size(tape)?;
        let eye = tape.input_fn(&[d, d], |i| if i / d == i % d { T::ONE } else { T::ZERO })?;
        let diag = tape.mul(self.scale_tril, eye)?;
        let n = dims(tape, diag)?.len();
        let diag = tape.sum(diag, n - 1, false)?;
        let l = tape.ln(diag)?;
        sum_last(tape, l)
    }

    /// `|L⁻¹ x|²` over the last axis of `x`.
    fn mahalanobis<T: Float>(&self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        let n = dims(tape, x)?.len();
        let col = tape.unsqueeze(x, n)?;
        let z = tape.triangular_solve(self.scale_tril, col, false)?;
        let z = tape.squeeze(z, n)?;
        let z2 = tape.square(z)?;
        sum_last(tape, z2)
    }
}

impl<T: Float> Distribution<T> for MultivariateNormal {
    fn batch_shape(&self, tape: &Tape<T>) -> Result<Vec<usize>> {
        let l = dims(tape, self.loc)?;
        let s = dims(tape, self.scale_tril)?;
        broadcast(all_but(&l, 1), all_but(&s, 2))
    }
    fn event_shape(&self, tape: &Tape<T>) -> Result<Vec<usize>> {
        Ok(vec![self.size(tape)?])
    }
    fn sample(&self, tape: &mut Tape<T>, seed: u64, shape: &[usize]) -> Result<Var> {
        let x = self.rsample(tape, seed, shape)?;
        tape.detach(x)
    }
    fn log_prob(&self, tape: &mut Tape<T>, value: Var) -> Result<Var> {
        let d = self.size(tape)?;
        let diff = tape.sub(value, self.loc)?;
        let m = self.mahalanobis(tape, diff)?;
        #[allow(clippy::cast_precision_loss)]
        let m = tape.shift(m, T::from_f64(d as f64 * LN_2PI))?;
        let m = tape.scale(m, T::from_f64(-0.5))?;
        let h = self.half_log_det(tape)?;
        tape.sub(m, h)
    }
    fn entropy(&self, tape: &mut Tape<T>) -> Result<Var> {
        let d = self.size(tape)?;
        let b = self.batch_shape(tape)?;
        let h = self.half_log_det(tape)?;
        #[allow(clippy::cast_precision_loss)]
        let e = tape.shift(h, T::from_f64(0.5 * d as f64 * (1.0 + LN_2PI)))?;
        tape.expand(e, &b)
    }
    fn mean(&self, tape: &mut Tape<T>) -> Result<Var> {
        let mut b = self.batch_shape(tape)?;
        b.push(self.size(tape)?);
        tape.expand(self.loc, &b)
    }
    fn variance(&self, tape: &mut Tape<T>) -> Result<Var> {
        // The diagonal of L Lᵀ: each row's sum of squares.
        let mut b = self.batch_shape(tape)?;
        b.push(self.size(tape)?);
        let l = self.lower(tape)?;
        let l2 = tape.square(l)?;
        let v = sum_last(tape, l2)?;
        tape.expand(v, &b)
    }
}

impl<T: Float> Reparameterized<T> for MultivariateNormal {
    fn rsample(&self, tape: &mut Tape<T>, seed: u64, shape: &[usize]) -> Result<Var> {
        let b = self.batch_shape(tape)?;
        let d = self.size(tape)?;
        let mut out = full(shape, &b, &[d]);
        out.push(1);
        let e = noise(tape, &out, seed, Rng::standard_normal)?;
        let l = self.lower(tape)?;
        let le = tape.matmul(l, e)?;
        let n = dims(tape, le)?.len();
        let le = tape.squeeze(le, n - 1)?;
        tape.add(le, self.loc)
    }
}

impl<T: Float> Divergence<T> for MultivariateNormal {
    fn kl(&self, tape: &mut Tape<T>, q: &Self) -> Result<Var> {
        // ½(tr(Σq⁻¹Σp) + |Lq⁻¹(μq − μp)|² − d) + ln|Lq| − ln|Lp|
        let d = self.size(tape)?;
        let l = self.lower(tape)?;
        let m = tape.triangular_solve(q.scale_tril, l, false)?;
        let m2 = tape.square(m)?;
        let t = sum_last(tape, m2)?;
        let tr = sum_last(tape, t)?;
        let diff = tape.sub(q.loc, self.loc)?;
        let z = q.mahalanobis(tape, diff)?;
        let s = tape.add(tr, z)?;
        #[allow(clippy::cast_precision_loss)]
        let s = tape.shift(s, T::from_f64(-(d as f64)))?;
        let s = tape.scale(s, T::from_f64(0.5))?;
        let (hq, hp) = (q.half_log_det(tape)?, self.half_log_det(tape)?);
        let h = tape.sub(hq, hp)?;
        tape.add(s, h)
    }
}

/// `KL(p ‖ q)` of two distributions of one family (Go mimir's `KL`).
///
/// # Errors
///
/// If their parameters do not broadcast.
pub fn kl<T: Float, D: Divergence<T>>(tape: &mut Tape<T>, p: &D, q: &D) -> Result<Var> {
    p.kl(tape, q)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::Tensor;

    fn ok<V>(r: Result<V>) -> V {
        r.unwrap_or_else(|e| panic!("{e}"))
    }

    fn vals(tape: &Tape<f64>, v: Var) -> Vec<f64> {
        ok(tape.value(v)).data().to_vec()
    }

    fn input(tape: &mut Tape<f64>, d: &[usize], v: &[f64]) -> Var {
        ok(tape.input_slice(d, v))
    }

    fn close(a: &[f64], b: &[f64], tol: f64) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() <= tol * (1.0 + y.abs()), "{a:?} {b:?}");
        }
    }

    /// Means, variances and entropies against the f64 statistics of
    /// [`crate::distributions`], and the mean of many samples.
    #[test]
    fn moments_and_entropies_are_those_of_the_families() {
        let mut tape = Tape::<f64>::new();
        let (l, s) = (
            input(&mut tape, &[2], &[0.5, -1.0]),
            input(&mut tape, &[2], &[2.0, 0.5]),
        );
        let n = Normal::new(l, s);
        let e = ok(n.entropy(&mut tape));
        close(
            &vals(&tape, e),
            &[
                0.5 + 0.5 * LN_2PI + 2f64.ln(),
                0.5 + 0.5 * LN_2PI + 0.5f64.ln(),
            ],
            1e-12,
        );
        let x = ok(n.sample(&mut tape, 3, &[20_000]));
        let m = ok(tape.mean(x, 0, false));
        close(&vals(&tape, m), &[0.5, -1.0], 0.05);
        let lp = ok(n.log_prob(&mut tape, l));
        close(
            &vals(&tape, lp),
            &[-0.5 * LN_2PI - 2f64.ln(), -0.5 * LN_2PI - 0.5f64.ln()],
            1e-12,
        );

        let (a, b) = (
            input(&mut tape, &[1], &[2.5]),
            input(&mut tape, &[1], &[1.5]),
        );
        let g = Gamma::new(a, b);
        let x = ok(g.sample(&mut tape, 5, &[40_000]));
        let m = ok(tape.mean(x, 0, false));
        close(&vals(&tape, m), &[2.5 / 1.5], 0.03);
        let v = ok(g.variance(&mut tape));
        close(&vals(&tape, v), &[2.5 / 2.25], 1e-12);
        let be = Beta::new(a, b);
        let x = ok(be.sample(&mut tape, 6, &[40_000]));
        let m = ok(tape.mean(x, 0, false));
        close(&vals(&tape, m), &[2.5 / 4.0], 0.03);

        let c = input(&mut tape, &[3], &[0.2, 0.3, 0.5]);
        let cat = ok(Categorical::new(&mut tape, c));
        let e = ok(cat.entropy(&mut tape));
        let want = -(0.2f64 * 0.2f64.ln() + 0.3 * 0.3f64.ln() + 0.5 * 0.5f64.ln());
        close(&vals(&tape, e), &[want], 1e-12);
        let x = ok(cat.sample(&mut tape, 9, &[30_000]));
        let m = ok(tape.mean(x, 0, false));
        close(&vals(&tape, m), &[1.3], 0.03);

        let r = input(&mut tape, &[1], &[3.0]);
        let p = Poisson::new(r);
        let e = ok(p.entropy(&mut tape));
        let mut h = 0.0;
        let mut pk = (-3f64).exp();
        for k in 0..60 {
            if pk > 0.0 {
                h -= pk * pk.ln();
            }
            pk *= 3.0 / f64::from(k + 1);
        }
        close(&vals(&tape, e), &[h], 1e-9);
    }

    /// Divergences of a distribution to itself are 0, and to another match
    /// their closed forms.
    #[test]
    fn divergences() {
        let mut tape = Tape::<f64>::new();
        let (l1, s1) = (
            input(&mut tape, &[1], &[0.0]),
            input(&mut tape, &[1], &[1.0]),
        );
        let (l2, s2) = (
            input(&mut tape, &[1], &[1.0]),
            input(&mut tape, &[1], &[2.0]),
        );
        let k = ok(kl(&mut tape, &Normal::new(l1, s1), &Normal::new(l2, s2)));
        close(
            &vals(&tape, k),
            &[2f64.ln() + (1.0 + 1.0) / 8.0 - 0.5],
            1e-12,
        );
        let k = ok(kl(&mut tape, &Laplace::new(l1, s1), &Laplace::new(l1, s1)));
        close(&vals(&tape, k), &[0.0], 1e-12);
        let k = ok(kl(&mut tape, &Gamma::new(s2, s1), &Gamma::new(s2, s1)));
        close(&vals(&tape, k), &[0.0], 1e-12);
        let (lo, hi, wide) = (
            input(&mut tape, &[1], &[0.0]),
            input(&mut tape, &[1], &[1.0]),
            input(&mut tape, &[1], &[4.0]),
        );
        let k = ok(kl(
            &mut tape,
            &Uniform::new(lo, hi),
            &Uniform::new(lo, wide),
        ));
        close(&vals(&tape, k), &[4f64.ln()], 1e-12);
        let k = ok(kl(
            &mut tape,
            &Uniform::new(lo, wide),
            &Uniform::new(lo, hi),
        ));
        assert!(vals(&tape, k)[0].is_infinite());
        // A multivariate normal of a diagonal covariance is its features'
        // normals side by side.
        let mu = input(&mut tape, &[2], &[0.0, 1.0]);
        let lp = input(&mut tape, &[2, 2], &[1.0, 0.0, 0.0, 2.0]);
        let mq = input(&mut tape, &[2], &[1.0, -1.0]);
        let lq = input(&mut tape, &[2, 2], &[2.0, 0.0, 0.0, 1.0]);
        let k = ok(kl(
            &mut tape,
            &MultivariateNormal::new(mu, lp),
            &MultivariateNormal::new(mq, lq),
        ));
        let one = |mp: f64, sp: f64, mq: f64, sq: f64| {
            (sq / sp).ln() + (sp * sp + (mp - mq).powi(2)) / (2.0 * sq * sq) - 0.5
        };
        close(
            &vals(&tape, k),
            &[one(0.0, 1.0, 1.0, 2.0) + one(1.0, 2.0, -1.0, 1.0)],
            1e-10,
        );
        let x = input(&mut tape, &[2], &[0.3, 0.2]);
        let m = MultivariateNormal::new(mu, lp);
        let lpm = ok(m.log_prob(&mut tape, x));
        let (n1, n2) = (Normal::new(l1, s1), Normal::new(s1, s2));
        let (a, b) = (
            input(&mut tape, &[1], &[0.3]),
            input(&mut tape, &[1], &[0.2]),
        );
        let (pa, pb) = (ok(n1.log_prob(&mut tape, a)), ok(n2.log_prob(&mut tape, b)));
        close(
            &vals(&tape, lpm),
            &[vals(&tape, pa)[0] + vals(&tape, pb)[0]],
            1e-10,
        );
    }

    /// Gradients of reparameterized samples reach the parameters: the
    /// derivative of a normal sample's mean by its location is 1.
    #[test]
    fn samples_carry_gradients() {
        let mut tape = Tape::<f64>::new();
        let loc = ok(tape.param(ok(Tensor::from_vec(&[1], vec![0.3]))));
        let scale = ok(tape.param(ok(Tensor::from_vec(&[1], vec![1.2]))));
        let conc = ok(tape.param(ok(Tensor::from_vec(&[3], vec![1.0, 2.0, 3.0]))));
        let x = ok(Normal::new(loc, scale).rsample(&mut tape, 1, &[100]));
        let m = ok(tape.mean(x, 0, false));
        let m = ok(tape.sum_all(m));
        ok(tape.backward(m));
        close(tape.grad(loc).unwrap_or(&[]), &[1.0], 1e-12);
        tape.clear_grads();
        tape.reset();
        let d = ok(Dirichlet::new(conc).rsample(&mut tape, 2, &[4]));
        let s = ok(tape.sum(d, 1, false));
        close(&vals(&tape, s), &[1.0; 4], 1e-12);
        let l = ok(tape.sum_all(d));
        ok(tape.backward(l));
        assert!(tape.grad(conc).is_some());
    }
}
