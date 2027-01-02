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

//! Function transforms on the tape: checkpointing, `vmap` and `scan`
//! (Go mimir's `Checkpoint`, `VMap` and `Scan`). The derivative transforms
//! (`vjp`, `jvp`, `jacobian`, `hessian`) are in `tensor::transform`.

use super::{bad, mismatch, Op, Tape, Var};
use crate::error::Result;
use crate::tensor::{Float, Shape};

/// A checkpointed function: it reads only its inputs (pass parameters in
/// as inputs), so it can run again for the gradient.
pub type CheckpointFn<T> = fn(&mut Tape<T>, &[Var]) -> Result<Var>;

/// The gradients of an operation's inputs, for [`Tape::with_gradient`]: from
/// the gradient of its result, its inputs and its result, one for each input,
/// shaped like it, where it has one. It reads nothing else.
pub type GradientFn<T> = fn(&mut Tape<T>, Var, &[Var], Var, &mut [Option<Var>]) -> Result<()>;

/// A step of [`Tape::scan_every`]: from the carry, the slices of `xs` and
/// the values of `with`, the next carry and the step's output. It reads
/// nothing else, so it can run again for the gradient.
pub type ScanFn<T> = fn(&mut Tape<T>, Var, &[Var], &[Var]) -> Result<(Var, Var)>;

/// The most inputs a checkpointed or mapped function takes.
const MAX_INPUTS: usize = 8;

/// What a checkpoint runs again for the gradient.
#[derive(Debug, Clone, Copy)]
pub(super) enum Again<T: Float> {
    /// A function of its inputs.
    Of(CheckpointFn<T>),
    /// A function with its own rule for the gradient, which alone runs again.
    Ruled(CheckpointFn<T>, GradientFn<T>),
    /// Steps of a loop over the first `xs` inputs after the carry, of which
    /// the others go to every step: the carry after them, and then the
    /// outputs stacked, all in one row.
    Steps {
        step: ScanFn<T>,
        xs: usize,
        axis: usize,
        reverse: bool,
    },
}

impl<T: Float> Again<T> {
    fn run(self, tape: &mut Tape<T>, v: &[Var], shapes: &mut [Shape; 2]) -> Result<Var> {
        match self {
            Again::Of(f) | Again::Ruled(f, _) => f(tape, v),
            Again::Steps {
                step,
                xs,
                axis,
                reverse,
            } => {
                let (init, rest) = v.split_first().ok_or(bad("a loop without a carry"))?;
                let (xs, with) = rest.split_at(xs);
                let (c, y) = tape.scan(*init, xs, axis, reverse, |t, c, x| step(t, c, x, with))?;
                *shapes = [tape.shape(c.0), tape.shape(y.0)];
                let (n, m) = (shapes[0].numel(), shapes[1].numel());
                let c = tape.reshape(c, &[n])?;
                let y = tape.reshape(y, &[m])?;
                tape.cat(&[c, y], 0)
            }
        }
    }
}

impl<T: Float> Tape<T> {
    /// `f(inputs)` without keeping its intermediate values (PyTorch's
    /// `torch.utils.checkpoint`): `f` runs on a scratch tape whose values
    /// are dropped at once, and runs again during `backward` to get the
    /// gradients of `inputs`. Memory falls from all of `f`'s activations
    /// to its output, for one more forward pass. At most 8 inputs.
    pub fn checkpoint(&mut self, f: CheckpointFn<T>, inputs: &[Var]) -> Result<Var> {
        self.forget(Again::Of(f), inputs, &mut Default::default())
    }

    /// `f(inputs)`, whose gradients are what `rule` says and not what its
    /// operations would give (PyTorch's `torch.autograd.Function`, Go mimir's
    /// `tensor.Func`): for a gradient that is worked out by hand, or one that
    /// is made up, such as one turned around. At most 8 inputs. What else the two
    /// need goes in as inputs without a gradient.
    ///
    /// ```
    /// use mimir::tensor::{Tape, Tensor, Var};
    ///
    /// # fn main() -> mimir::Result<()> {
    /// // Nothing on the way there, and the gradient turned around on the way
    /// // back, as domain-adversarial networks have it.
    /// fn same(t: &mut Tape<f32>, x: &[Var]) -> mimir::Result<Var> {
    ///     t.scale(x[0], 1.0)
    /// }
    /// fn turned(
    ///     t: &mut Tape<f32>,
    ///     g: Var,
    ///     _x: &[Var],
    ///     _y: Var,
    ///     grads: &mut [Option<Var>],
    /// ) -> mimir::Result<()> {
    ///     grads[0] = Some(t.scale(g, -1.0)?);
    ///     Ok(())
    /// }
    ///
    /// let mut tape = Tape::<f32>::new();
    /// let x = tape.param(Tensor::from_vec(&[2], vec![1.5, 2.5])?)?;
    /// let y = tape.with_gradient(same, turned, &[x])?;
    /// assert_eq!(tape.value(y)?.data(), [1.5, 2.5]);
    /// let y = tape.scale(y, 5.0)?;
    /// let loss = tape.sum_all(y)?;
    /// tape.backward(loss)?;
    /// assert_eq!(tape.grad(x), Some(&[-5.0, -5.0][..]));
    /// # Ok(())
    /// # }
    /// ```
    pub fn with_gradient(
        &mut self,
        f: CheckpointFn<T>,
        rule: GradientFn<T>,
        inputs: &[Var],
    ) -> Result<Var> {
        self.forget(Again::Ruled(f, rule), inputs, &mut Default::default())
    }

    /// The result of `f` without the values on the way to it.
    fn forget(&mut self, f: Again<T>, inputs: &[Var], shapes: &mut [Shape; 2]) -> Result<Var> {
        if inputs.len() > MAX_INPUTS {
            return Err(bad("a checkpointed function takes at most 8 inputs"));
        }
        for &v in inputs {
            self.shape_of(v)?;
        }
        let mut sub = self.sub.take().unwrap_or_default();
        let r = self.run_sub(&mut sub, f, inputs, false, shapes);
        let out = match r {
            Ok(y) => {
                let s = sub.shape(y.0);
                let buf = self.take_dirty(s.numel());
                buf.map(|mut b| {
                    b.copy_from_slice(sub.data(y.0));
                    (s, b)
                })
            }
            Err(e) => Err(e),
        };
        sub.clear_all();
        self.sub = Some(sub);
        let (s, buf) = out?;
        let at = self.ids.len();
        self.ids.extend(inputs.iter().map(|v| v.0));
        let ng = inputs.iter().any(|v| self.ng(v.0));
        Ok(self.push(
            s,
            buf,
            Op::Checkpoint {
                f,
                at,
                n: inputs.len(),
            },
            ng,
        ))
    }

    /// Copies `inputs` onto `sub` (with gradients if `grads` and they need
    /// one) and runs `f` there.
    pub(super) fn run_sub(
        &self,
        sub: &mut Tape<T>,
        f: Again<T>,
        inputs: &[Var],
        grads: bool,
        shapes: &mut [Shape; 2],
    ) -> Result<Var> {
        sub.clear_all();
        let mut ins = [Var(0); MAX_INPUTS];
        for (d, &v) in ins.iter_mut().zip(inputs) {
            *d = sub.leaf_slice(self.shape(v.0), self.data(v.0), grads && self.ng(v.0))?;
        }
        f.run(sub, &ins[..inputs.len()], shapes)
    }

    /// The gradients that `rule` gives for the `inputs` of node `i`, on `sub`.
    fn run_rule(
        &self,
        sub: &mut Tape<T>,
        rule: GradientFn<T>,
        inputs: &[Var],
        (i, dy): (usize, &[T]),
        grads: &mut [Option<Var>],
    ) -> Result<()> {
        sub.clear_all();
        let mut ins = [Var(0); MAX_INPUTS];
        for (d, &v) in ins.iter_mut().zip(inputs) {
            *d = sub.leaf_slice(self.shape(v.0), self.data(v.0), false)?;
        }
        let y = sub.leaf_slice(self.shape(i), self.data(i), false)?;
        let g = sub.leaf_slice(self.shape(i), dy, false)?;
        rule(sub, g, &ins[..inputs.len()], y, grads)?;
        for (g, v) in grads.iter().zip(inputs) {
            if let Some(g) = g {
                let (got, want) = (sub.shape_of(*g)?, self.shape(v.0));
                if got != want {
                    return Err(bad("a gradient is not shaped like its input"));
                }
            }
        }
        Ok(())
    }

    pub(super) fn back_checkpoint(
        &mut self,
        f: Again<T>,
        at: usize,
        n: usize,
        (i, dy): (usize, &[T]),
    ) -> Result<()> {
        let mut inputs = [Var(0); MAX_INPUTS];
        for (d, &i) in inputs.iter_mut().zip(&self.ids[at..at + n]) {
            *d = Var(i);
        }
        let inputs = &inputs[..n];
        let mut sub = self.sub.take().unwrap_or_default();
        let r = (|| {
            let mut ruled = [None; MAX_INPUTS];
            if let Again::Ruled(_, rule) = f {
                self.run_rule(&mut sub, rule, inputs, (i, dy), &mut ruled[..n])?;
            } else {
                let y = self.run_sub(&mut sub, f, inputs, true, &mut Default::default())?;
                if sub.ng(y.0) {
                    sub.backward_with(y, dy)?;
                }
            }
            for (j, &v) in inputs.iter().enumerate() {
                if !self.ng(v.0) {
                    continue;
                }
                let len = self.shape(v.0).numel();
                let mut g = self.take(len)?;
                let own = ruled[j].map(|g| sub.data(g.0));
                if let Some(sg) = own.or(sub.grad(Var(j))) {
                    g.copy_from_slice(sg);
                }
                self.acc(v.0, g);
            }
            Ok(())
        })();
        sub.clear_all();
        self.sub = Some(sub);
        r
    }

    /// `f` mapped over index `i` of `axis` of every input, the results
    /// stacked along `axis` (Go mimir's and JAX's `vmap`, by a loop: the
    /// gradients flow through each call). Every input needs the same
    /// length along `axis`; at most 8 inputs.
    pub fn vmap(
        &mut self,
        inputs: &[Var],
        axis: usize,
        mut f: impl FnMut(&mut Self, &[Var]) -> Result<Var>,
    ) -> Result<Var> {
        let len = self.mapped_len(inputs, axis)?;
        let mut outs = std::mem::take(&mut self.batch);
        let start = outs.len();
        let r = (|| {
            for i in 0..len {
                let mut ins = [Var(0); MAX_INPUTS];
                for (d, &v) in ins.iter_mut().zip(inputs) {
                    let s = self.narrow(v, axis, i, 1)?;
                    *d = self.squeeze(s, axis)?;
                }
                outs.push(f(self, &ins[..inputs.len()])?);
            }
            self.stack(&outs[start..], axis)
        })();
        outs.truncate(start);
        self.batch = outs;
        r
    }

    /// [`vmap`](Self::vmap) with an axis of its own for every input, for a
    /// function of several results, each stacked along its axis of
    /// `out_axes` (Go mimir's `InAxes` and `OutAxes`).
    pub fn vmap_axes(
        &mut self,
        inputs: &[Var],
        axes: &[usize],
        out_axes: &[usize],
        mut f: impl FnMut(&mut Self, &[Var]) -> Result<Vec<Var>>,
    ) -> Result<Vec<Var>> {
        if axes.len() != inputs.len() {
            return Err(mismatch(inputs.len(), axes.len()));
        }
        let mut len = None;
        for (&v, &axis) in inputs.iter().zip(axes) {
            let l = self.mapped_len(&[v], axis)?;
            if len.is_some_and(|k| k != l) {
                return Err(bad("mapped inputs differ in length along their axes"));
            }
            len = Some(l);
        }
        let len = len.ok_or_else(|| bad("map over at least one input"))?;
        let mut outs: Vec<Vec<Var>> = out_axes.iter().map(|_| Vec::with_capacity(len)).collect();
        for i in 0..len {
            let mut ins = Vec::with_capacity(inputs.len());
            for (&v, &axis) in inputs.iter().zip(axes) {
                let s = self.narrow(v, axis, i, 1)?;
                ins.push(self.squeeze(s, axis)?);
            }
            let ys = f(self, &ins)?;
            if ys.len() != outs.len() {
                return Err(mismatch(outs.len(), ys.len()));
            }
            for (o, y) in outs.iter_mut().zip(ys) {
                o.push(y);
            }
        }
        let each = outs.iter().zip(out_axes);
        each.map(|(o, &axis)| self.stack(o, axis)).collect()
    }

    /// The common length of `inputs` along `axis`.
    fn mapped_len(&self, inputs: &[Var], axis: usize) -> Result<usize> {
        if inputs.is_empty() || inputs.len() > MAX_INPUTS {
            return Err(bad("map over 1 to 8 inputs"));
        }
        let mut len = None;
        for &v in inputs {
            let s = self.shape_of(v)?;
            let d = *s.dims().get(axis).ok_or_else(|| bad("axis out of range"))?;
            if len.is_some_and(|l| l != d) {
                return Err(bad("mapped inputs differ in length along the axis"));
            }
            len = Some(d);
        }
        len.ok_or_else(|| bad("map over 1 to 8 inputs"))
    }

    /// A loop over index `t` of `axis` of `xs` (Go mimir's `Scan`, JAX's
    /// `lax.scan`): `(carry, y_t) = step(carry, x_t)` from `init`, last
    /// index first if `reverse`. Returns the final carry and the `y_t`
    /// stacked along `axis` in index order. [`scan_every`](Self::scan_every)
    /// trains on long sequences in less memory.
    pub fn scan(
        &mut self,
        init: Var,
        xs: &[Var],
        axis: usize,
        reverse: bool,
        mut step: impl FnMut(&mut Self, Var, &[Var]) -> Result<(Var, Var)>,
    ) -> Result<(Var, Var)> {
        self.shape_of(init)?;
        let len = self.mapped_len(xs, axis)?;
        if len == 0 {
            return Err(bad("scan over an empty axis"));
        }
        let mut outs = std::mem::take(&mut self.batch);
        let start = outs.len();
        let r = (|| {
            let mut carry = init;
            for k in 0..len {
                let t = if reverse { len - 1 - k } else { k };
                let mut ins = [Var(0); MAX_INPUTS];
                for (d, &v) in ins.iter_mut().zip(xs) {
                    let s = self.narrow(v, axis, t, 1)?;
                    *d = self.squeeze(s, axis)?;
                }
                let (c, y) = step(self, carry, &ins[..xs.len()])?;
                carry = c;
                outs.push(y);
            }
            if reverse {
                outs[start..].reverse();
            }
            Ok((carry, self.stack(&outs[start..], axis)?))
        })();
        outs.truncate(start);
        self.batch = outs;
        r
    }

    /// [`scan`](Self::scan) that keeps the carry at every `every`-th step
    /// and no value between (Go mimir's `ScanCheckpoint`): `backward` runs the
    /// steps of one stretch again for its gradients, so that a sequence
    /// trains in the memory of `every` steps and one carry per stretch.
    /// `step` is given the slices of `xs` and all of `with`, such as
    /// weights; at most 7 in all.
    #[allow(clippy::too_many_arguments)]
    pub fn scan_every(
        &mut self,
        every: usize,
        init: Var,
        xs: &[Var],
        with: &[Var],
        axis: usize,
        reverse: bool,
        step: ScanFn<T>,
    ) -> Result<(Var, Var)> {
        let len = self.mapped_len(xs, axis)?;
        let n = 1 + xs.len() + with.len();
        if every == 0 || len == 0 || n > MAX_INPUTS {
            return Err(bad(
                "scan_every needs steps, a stretch of at least one and at most 7 values",
            ));
        }
        self.shape_of(init)?;
        let f = Again::Steps {
            step,
            xs: xs.len(),
            axis,
            reverse,
        };
        let mut inputs = [init; MAX_INPUTS];
        for (d, &v) in inputs.iter_mut().skip(1 + xs.len()).zip(with) {
            *d = v;
        }
        let mut outs = std::mem::take(&mut self.batch);
        let first = outs.len();
        let r = (|| {
            for k in 0..len.div_ceil(every) {
                let (from, size) = (k * every, every.min(len - k * every));
                let from = if reverse { len - from - size } else { from };
                for (d, &v) in inputs.iter_mut().skip(1).zip(xs) {
                    *d = self.narrow(v, axis, from, size)?;
                }
                let mut shapes = Default::default();
                let all = self.forget(f, &inputs[..n], &mut shapes)?;
                let [c, y] = shapes;
                let carry = self.narrow(all, 0, 0, c.numel())?;
                inputs[0] = self.reshape(carry, c.dims())?;
                let ys = self.narrow(all, 0, c.numel(), y.numel())?;
                outs.push(self.reshape(ys, y.dims())?);
            }
            if reverse {
                outs[first..].reverse();
            }
            Ok((inputs[0], self.cat(&outs[first..], axis)?))
        })();
        outs.truncate(first);
        self.batch = outs;
        r
    }
}
