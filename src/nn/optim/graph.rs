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

//! An optimizer's step as a graph of the engine, for parameters that lie
//! over several devices.

use super::{Kind, Optimizer};
use crate::engine::{Engine, Lazy};
use crate::error::Result;

/// The numbers that change from step to step.
pub(crate) const RATES: usize = 10;

/// A parameter with what the optimizer keeps of it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Kept {
    pub(crate) w: Lazy,
    pub(crate) m: Option<Lazy>,
    pub(crate) v: Option<Lazy>,
    /// Whether no step was taken before the first of these.
    pub(crate) fresh: bool,
}

/// `x·a + y·b`.
fn mix(g: &mut Engine, x: Lazy, a: f64, y: Lazy, b: f64) -> Result<Lazy> {
    let x = g.mul_scalar(x, a as f32)?;
    let y = g.mul_scalar(y, b as f32)?;
    g.add(x, y)
}

/// `w − by·d`.
fn down(g: &mut Engine, w: Lazy, by: Lazy, d: Lazy) -> Result<Lazy> {
    let d = g.mul(by, d)?;
    g.sub(w, d)
}

/// `√x + e`.
fn root(g: &mut Engine, x: Lazy, e: Lazy) -> Result<Lazy> {
    let x = g.sqrt(x)?;
    g.add(x, e)
}

impl<T: crate::tensor::Float> Optimizer<T> {
    /// How many numbers it keeps for each of a parameter.
    pub(crate) fn needs(&self) -> usize {
        match self.kind {
            Kind::Sgd if self.momentum == 0.0 => 0,
            Kind::Sgd | Kind::Adagrad | Kind::Lion => 1,
            Kind::RmsProp if self.momentum == 0.0 => 1,
            _ => 2,
        }
    }
}

impl Optimizer<f32> {
    /// What it keeps of parameter `i`, of `n` numbers, to begin with, and
    /// whether that is nothing yet.
    pub(crate) fn kept(&self, i: usize, n: usize) -> (Vec<Vec<f32>>, bool) {
        let known = self.state.get(i).filter(|s| s.0.len() == n);
        let start = match self.kind {
            Kind::Adagrad => self.initial as f32,
            _ => 0.0,
        };
        let all = (0..self.needs()).map(|j| match known {
            Some((m, _)) if j == 0 => m.clone(),
            Some((_, v)) if v.len() == n => v.clone(),
            _ => vec![if j == 0 { start } else { 0.0 }; n],
        });
        (all.collect(), known.is_none())
    }

    /// Takes over `kept` of parameter `i`, and what `of` knows of its steps.
    pub(crate) fn keep(&mut self, of: &Self, i: usize, mut kept: Vec<Vec<f32>>) {
        (self.t, self.mu_product) = (of.t, of.mu_product);
        if self.state.len() <= i {
            self.state.resize_with(i + 1, Default::default);
        }
        let v = if kept.len() > 1 { kept.pop() } else { None };
        self.state[i] = (kept.pop().unwrap_or_default(), v.unwrap_or_default());
    }

    /// Checks the settings, counts a step and gives its numbers. `first` is
    /// whether it is the first for parameters that were fresh.
    pub(crate) fn rates(&mut self, first: bool) -> Result<[f32; RATES]> {
        self.validate()?;
        self.t += 1;
        let k = self.constants(1.0 / self.grad_scale);
        let one = |on: bool| if on { 1.0 } else { 0.0 };
        Ok([
            k.lr,
            k.decay,
            k.a,
            k.b,
            k.inv_bc1,
            k.bc2,
            k.eps,
            k.coef,
            one(k.flag),
            one(first),
        ])
    }

    /// Takes back the step that [`rates`](Self::rates) counted, before which
    /// it was as `was`.
    pub(crate) fn undo(&mut self, was: (u64, f64)) {
        (self.t, self.mu_product) = was;
    }

    /// What [`undo`](Self::undo) needs.
    pub(crate) fn count(&self) -> (u64, f64) {
        (self.t, self.mu_product)
    }

    /// What to multiply the gradients `all` with, and their norm if it
    /// matters.
    pub(crate) fn clipped(
        &self,
        g: &mut Engine,
        all: &[Lazy],
        k: &[Lazy; RATES],
    ) -> Result<(Lazy, Option<Lazy>)> {
        let coef = k[7];
        let Some(max) = self.clip else {
            return Ok((coef, None));
        };
        let mut sum = g.scalar(0.0)?;
        for &d in all {
            let d = g.mul(d, d)?;
            let d = g.sum(d, &[])?;
            let d = g.reshape(d, &[])?;
            sum = g.add(sum, d)?;
        }
        let norm = g.sqrt(sum)?;
        let norm = g.mul(norm, coef)?;
        let most = g.add_scalar(norm, 1e-6)?;
        let most = g.recip(most)?;
        let most = g.mul_scalar(most, max as f32)?;
        let one = g.scalar(1.0)?;
        let most = g.minimum(most, one)?;
        Ok((g.mul(most, coef)?, Some(norm)))
    }

    /// What the parameter and what is kept of it become, by its gradient `d`.
    /// These are the formulas of `Step::apply`, without the care for numbers
    /// too small to be normal.
    pub(crate) fn lay(
        &self,
        g: &mut Engine,
        p: Kept,
        d: Lazy,
        k: &[Lazy; RATES],
    ) -> Result<(Lazy, [Option<Lazy>; 2])> {
        let &[lr, decay, a, b, inv_bc1, bc2, eps, _, flag, first] = k;
        let (b1, b2) = (self.beta1, self.beta2);
        let (c1, c2) = (1.0 - b1, 1.0 - b2);
        let w = p.w;
        // Weights that decay by themselves leave the gradient as it is.
        let apart = matches!(self.kind, Kind::AdamW | Kind::Lion);
        let d = if apart || self.weight_decay == 0.0 {
            d
        } else {
            let pull = g.mul_scalar(w, self.weight_decay as f32)?;
            g.add(d, pull)?
        };
        let w = if apart { g.mul(w, decay)? } else { w };
        let (Some(m), v) = (p.m, p.v) else {
            return Ok((down(g, w, lr, d)?, [None, None]));
        };
        let square = |g: &mut Engine, old: Lazy| {
            let s = g.mul(d, d)?;
            mix(g, old, b2, s, c2)
        };
        match (self.kind, v) {
            (Kind::Sgd, _) => {
                let mut n = mix(g, m, self.momentum, d, 1.0 - self.dampening)?;
                if p.fresh {
                    // The first step takes the gradient whole.
                    let zero = g.scalar(0.0)?;
                    let begins = g.less(zero, first)?;
                    n = g.select(begins, d, n)?;
                }
                let u = if self.nesterov {
                    mix(g, d, 1.0, n, self.momentum)?
                } else {
                    n
                };
                Ok((down(g, w, lr, u)?, [Some(n), None]))
            }
            (Kind::Adagrad, _) => {
                let s = g.mul(d, d)?;
                let s = g.add(m, s)?;
                let r = root(g, s, eps)?;
                let u = g.div(d, r)?;
                Ok((down(g, w, a, u)?, [Some(s), None]))
            }
            (Kind::Lion, _) => {
                let u = mix(g, m, b1, d, c1)?;
                let zero = g.scalar(0.0)?;
                let (up, low) = (g.less(zero, u)?, g.less(u, zero)?);
                let (one, less) = (g.scalar(1.0)?, g.scalar(-1.0)?);
                let low = g.select(low, less, zero)?;
                let sign = g.select(up, one, low)?;
                let n = mix(g, m, b2, d, c2)?;
                Ok((down(g, w, lr, sign)?, [Some(n), None]))
            }
            (Kind::RmsProp, v) => {
                let s = square(g, m)?;
                let r = root(g, s, eps)?;
                let u = g.div(d, r)?;
                let Some(v) = v else {
                    return Ok((down(g, w, lr, u)?, [Some(s), None]));
                };
                let n = mix(g, v, self.momentum, u, 1.0)?;
                Ok((down(g, w, lr, n)?, [Some(s), Some(n)]))
            }
            (_, None) => Ok((w, [Some(m), None])),
            (Kind::Adadelta, Some(v)) => {
                let s = square(g, m)?;
                let (x, y) = (g.add(v, eps)?, g.add(s, eps)?);
                let (x, y) = (g.sqrt(x)?, g.sqrt(y)?);
                let x = g.div(x, y)?;
                let u = g.mul(x, d)?;
                let n = g.mul(u, u)?;
                let n = mix(g, v, b2, n, c2)?;
                Ok((down(g, w, lr, u)?, [Some(s), Some(n)]))
            }
            (kind, Some(v)) => {
                let m = mix(g, m, b1, d, c1)?;
                if kind == Kind::Adamax {
                    let old = g.mul_scalar(v, b2 as f32)?;
                    let new = g.abs(d)?;
                    let new = g.add(new, eps)?;
                    let n = g.maximum(old, new)?;
                    let u = g.div(m, n)?;
                    return Ok((down(g, w, a, u)?, [Some(m), Some(n)]));
                }
                let n = square(g, v)?;
                let w = match kind {
                    Kind::NAdam => {
                        let r = g.div(n, bc2)?;
                        let r = root(g, r, eps)?;
                        let (x, y) = (g.div(d, r)?, g.div(m, r)?);
                        let w = down(g, w, a, x)?;
                        down(g, w, b, y)?
                    }
                    Kind::RAdam => {
                        let mean = g.mul(m, inv_bc1)?;
                        let r = root(g, n, eps)?;
                        let r = g.div(b, r)?;
                        let u = g.mul(mean, r)?;
                        let u = g.mul(a, u)?;
                        let plain = g.mul(lr, mean)?;
                        let zero = g.scalar(0.0)?;
                        let on = g.less(zero, flag)?;
                        let u = g.select(on, u, plain)?;
                        g.sub(w, u)?
                    }
                    _ => {
                        let r = root(g, n, eps)?;
                        let u = g.div(m, r)?;
                        down(g, w, a, u)?
                    }
                };
                Ok((w, [Some(m), Some(n)]))
            }
        }
    }
}
