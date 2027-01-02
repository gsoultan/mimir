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

//! Recurrent layers: Elman RNN, LSTM and GRU with PyTorch's equations,
//! batch first (`[batch, time, features]`), any number of stacked
//! layers, in one direction or both.

use super::{last_dim, uniform, uniform_turned, Module};
use crate::error::{Result, StatError};
use crate::random::Rng;
use crate::tensor::{Float, ScanFn, Tape, Var};

/// The recurrent cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cell {
    /// `h = tanh(x W_ih + b_ih + h W_hh + b_hh)`.
    Rnn,
    /// As [`Cell::Rnn`] with ReLU in place of tanh (PyTorch's
    /// `nonlinearity="relu"`).
    RnnRelu,
    /// Long short-term memory, gates in PyTorch's order (i, f, g, o).
    Lstm,
    /// Gated recurrent unit, gates (r, z, n).
    Gru,
}

impl Cell {
    fn gates(self) -> usize {
        match self {
            Cell::Rnn | Cell::RnnRelu => 1,
            Cell::Lstm => 4,
            Cell::Gru => 3,
        }
    }
}

#[derive(Debug, Clone)]
struct Layer {
    w_ih: Var,
    w_hh: Var,
    /// The biases, if it has them.
    bias: Option<(Var, Var)>,
    inp: usize,
}

/// What a [`Recurrent`] is made of, other than its cells and their size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecurrentSpec {
    /// How many layers read each other's outputs (1).
    pub layers: usize,
    /// Whether each layer also reads the sequence from its end (no).
    pub bidirectional: bool,
    /// Whether the cells have biases (yes).
    pub bias: bool,
}

impl Default for RecurrentSpec {
    fn default() -> Self {
        Self {
            layers: 1,
            bidirectional: false,
            bias: true,
        }
    }
}

/// A stack of recurrent layers. Weights are stored transposed from
/// PyTorch's (`W_ih` is `[in, gates·hidden]`), each initialized
/// `U(−1/√hidden, 1/√hidden)`; the initial state is zero, but for
/// [`forward_from`](Self::forward_from).
#[derive(Debug, Clone)]
pub struct Recurrent {
    cell: Cell,
    hidden: usize,
    /// Layer after layer, and in each the forward direction first.
    layers: Vec<Layer>,
    /// 1, or 2 with a backward direction.
    dirs: usize,
    steps: Vec<Var>,
    /// The forward outputs while the backward ones are computed.
    fore: Option<Var>,
    /// The last states of each layer and direction.
    last: Vec<(Var, Option<Var>)>,
    /// Steps between the states that training keeps, 0 for all values.
    every: usize,
    /// What Go mimir would draw the masks between layers from.
    masks: Option<Rng>,
    /// Dropout on every layer's output but the last (PyTorch's
    /// `dropout` argument), active in training mode.
    drop: Option<super::Dropout>,
}

/// A recurrent layer of Elman cells.
pub type Rnn = Recurrent;
/// A recurrent layer of LSTM cells.
pub type Lstm = Recurrent;
/// A recurrent layer of GRU cells.
pub type Gru = Recurrent;

impl Recurrent {
    /// `layers` stacked layers of `cell`, from `input` features to
    /// `hidden`.
    pub fn new<T: Float>(
        tape: &mut Tape<T>,
        cell: Cell,
        input: usize,
        hidden: usize,
        layers: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        let spec = RecurrentSpec {
            layers,
            ..RecurrentSpec::default()
        };
        Self::with_spec(tape, cell, input, hidden, spec, rng)
    }

    /// Like [`new`](Self::new), but each layer also reads the sequence from
    /// its end (PyTorch's `bidirectional=True`, Go mimir's `Bidirectional`).
    /// The outputs are `[batch, time, 2·hidden]`, the forward direction's
    /// then the backward's, the layers above the first read these, and the
    /// last states are the two directions' side by side, `[batch,
    /// 2·hidden]`: the forward one's after the last step and the backward
    /// one's after the first.
    pub fn bidirectional<T: Float>(
        tape: &mut Tape<T>,
        cell: Cell,
        input: usize,
        hidden: usize,
        layers: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        let spec = RecurrentSpec {
            layers,
            bidirectional: true,
            ..RecurrentSpec::default()
        };
        Self::with_spec(tape, cell, input, hidden, spec, rng)
    }

    /// Layers of `cell` as `spec` says, from `input` features to `hidden`.
    pub fn with_spec<T: Float>(
        tape: &mut Tape<T>,
        cell: Cell,
        input: usize,
        hidden: usize,
        spec: RecurrentSpec,
        rng: &mut Rng,
    ) -> Result<Self> {
        let (layers, dirs) = (spec.layers, 1 + usize::from(spec.bidirectional));
        if input == 0 || hidden == 0 || layers == 0 {
            return Err(StatError::InvalidParameter(
                "input, hidden and layers must be at least 1",
            ));
        }
        let g = cell.gates() * hidden;
        let bound = 1.0 / (hidden as f64).sqrt();
        // Go mimir takes the seed of the dropout between layers first.
        let masks = rng.seeded().then(|| rng.masks());
        let mut out = Vec::with_capacity(layers * dirs);
        for l in 0..layers * dirs {
            let inp = if l < dirs { input } else { dirs * hidden };
            out.push(Layer {
                w_ih: tape.param(uniform_turned([inp, g], bound, rng)?)?,
                w_hh: tape.param(uniform_turned([hidden, g], bound, rng)?)?,
                bias: if spec.bias {
                    let b_ih = tape.param(uniform(&[g], bound, rng)?)?;
                    Some((b_ih, tape.param(uniform(&[g], bound, rng)?)?))
                } else {
                    None
                },
                inp,
            });
        }
        Ok(Self {
            cell,
            hidden,
            layers: out,
            dirs,
            steps: Vec::new(),
            fore: None,
            last: Vec::new(),
            every: 0,
            drop: None,
            masks,
        })
    }

    /// Keeps the state at every `k`-th step for the gradient and computes
    /// the steps between again (Go mimir's `StepCheckpoint`), so that a long
    /// sequence trains in the memory of `k` steps, for one more forward
    /// pass. 0, the default, keeps every value.
    #[must_use]
    pub fn with_step_checkpoint(mut self, k: usize) -> Self {
        self.every = k;
        self
    }

    /// Drops each layer's outputs but the last with probability `p` while
    /// training (PyTorch's `dropout`, Go mimir's `LayerDropout`), masks drawn
    /// from `seed`, or those of Go mimir if the layers were made with
    /// [`Rng::manual_seed`](crate::random::Rng::manual_seed).
    pub fn with_layer_dropout(mut self, p: f64, seed: u64) -> Result<Self> {
        self.drop = Some(match &self.masks {
            Some(masks) => super::Dropout::of(p, masks.clone())?,
            None => super::Dropout::new(p, seed)?,
        });
        Ok(self)
    }

    /// An Elman RNN.
    pub fn rnn<T: Float>(
        tape: &mut Tape<T>,
        input: usize,
        hidden: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        Self::new(tape, Cell::Rnn, input, hidden, 1, rng)
    }

    /// An LSTM.
    pub fn lstm<T: Float>(
        tape: &mut Tape<T>,
        input: usize,
        hidden: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        Self::new(tape, Cell::Lstm, input, hidden, 1, rng)
    }

    /// A GRU.
    pub fn gru<T: Float>(
        tape: &mut Tape<T>,
        input: usize,
        hidden: usize,
        rng: &mut Rng,
    ) -> Result<Self> {
        Self::new(tape, Cell::Gru, input, hidden, 1, rng)
    }

    /// The cell type.
    pub fn cell(&self) -> Cell {
        self.cell
    }

    /// Whether each layer reads the sequence both ways.
    pub fn is_bidirectional(&self) -> bool {
        self.dirs == 2
    }

    /// Uses `v` in place of the parameter at place `i` of
    /// [`params`](Module::params): the weights into and across the steps of
    /// each layer and direction, and then their biases, if any. It may be
    /// computed from others, such as weights that layers share.
    pub fn set_param(&mut self, i: usize, v: Var) -> Result<()> {
        let each = if self.layers.iter().any(|l| l.bias.is_some()) {
            4
        } else {
            2
        };
        let l = self.layers.get_mut(i / each);
        let l = l.ok_or(StatError::InvalidParameter("no such parameter"))?;
        match (i % each, &mut l.bias) {
            (0, _) => l.w_ih = v,
            (1, _) => l.w_hh = v,
            (2, Some(b)) => b.0 = v,
            (_, Some(b)) => b.1 = v,
            _ => {}
        }
        Ok(())
    }

    /// Runs the sequence `x` (`[batch, time, input]`) and returns the top
    /// layer's outputs (`[batch, time, hidden]`), its last hidden state
    /// (`[batch, hidden]`) and, for an LSTM, its last cell state.
    pub fn forward_full<T: Float>(
        &mut self,
        tape: &mut Tape<T>,
        x: Var,
    ) -> Result<(Var, Var, Option<Var>)> {
        let seq = self.layers(tape, x, None, None)?;
        match self.last[self.last.len().saturating_sub(self.dirs)..] {
            [(h, c)] => Ok((seq, h, c)),
            [(h0, c0), (h1, c1)] => {
                let h = tape.cat(&[h0, h1], 1)?;
                let c = match (c0, c1) {
                    (Some(a), Some(b)) => Some(tape.cat(&[a, b], 1)?),
                    _ => None,
                };
                Ok((seq, h, c))
            }
            _ => Err(StatError::EmptyInput),
        }
    }

    /// Runs the sequence `x` (`[batch, time, input]`) from given states, as
    /// PyTorch's layers do: `h` and, for an LSTM, `c` are `[layers ·
    /// directions, batch, hidden]`, the forward direction of a layer before
    /// its backward one, and zero where `None`. Returns the top layer's
    /// outputs and the last states in the same order.
    pub fn forward_from<T: Float>(
        &mut self,
        tape: &mut Tape<T>,
        x: Var,
        h: Option<Var>,
        c: Option<Var>,
    ) -> Result<(Var, Var, Option<Var>)> {
        let seq = self.layers(tape, x, h, c)?;
        let hs: Vec<Var> = self.last.iter().map(|s| s.0).collect();
        let cs: Vec<Var> = self.last.iter().filter_map(|s| s.1).collect();
        let h = tape.stack(&hs, 0)?;
        let c = if cs.is_empty() {
            None
        } else {
            Some(tape.stack(&cs, 0)?)
        };
        Ok((seq, h, c))
    }

    /// The top layer's outputs, and every layer's last states in `last`.
    fn layers<T: Float>(
        &mut self,
        tape: &mut Tape<T>,
        x: Var,
        h: Option<Var>,
        c: Option<Var>,
    ) -> Result<Var> {
        let (b, t) = match *tape.value(x)?.dims() {
            [b, t, _] => (b, t),
            _ => {
                return Err(StatError::InvalidParameter(
                    "recurrent input must be [batch, time, features]",
                ))
            }
        };
        if b == 0 || t == 0 {
            return Err(StatError::EmptyInput);
        }
        let (n, dirs) = (self.layers.len(), self.dirs);
        for v in [h, c].into_iter().flatten() {
            if tape.value(v)?.dims() != [n, b, self.hidden] {
                return Err(StatError::InvalidParameter(
                    "recurrent states must be [layers · directions, batch, hidden]",
                ));
            }
        }
        if c.is_some() && self.cell != Cell::Lstm {
            return Err(StatError::InvalidParameter("only an LSTM has cell states"));
        }
        self.last.clear();
        let mut seq = x;
        for li in 0..n {
            let l = self.layers[li].clone();
            let start = |tape: &mut Tape<T>, v: Option<Var>| match v {
                Some(v) => {
                    let s = tape.narrow(v, 0, li, 1)?;
                    tape.squeeze(s, 0)
                }
                None => tape.input_fn(&[b, self.hidden], |_| T::ZERO),
            };
            let h0 = start(tape, h)?;
            let c0 = match self.cell {
                Cell::Lstm => Some(start(tape, c)?),
                _ => None,
            };
            let (out, hn, cn) = self.run(tape, &l, seq, [b, t], li % dirs == 1, (h0, c0))?;
            self.last.push((hn, cn));
            if dirs == 1 {
                seq = out;
            } else if li % 2 == 0 {
                self.fore = Some(out);
                continue;
            } else {
                let fore = self.fore.take().ok_or(StatError::EmptyInput)?;
                seq = tape.cat(&[fore, out], 2)?;
            }
            if li + 1 < n {
                if let Some(d) = &mut self.drop {
                    seq = d.forward(tape, seq)?;
                }
            }
        }
        Ok(seq)
    }

    /// One layer in one direction over `seq`, `[b, t, in]`, from `state`:
    /// its outputs `[b, t, hidden]` in the order of time, and its last
    /// states.
    fn run<T: Float>(
        &mut self,
        tape: &mut Tape<T>,
        l: &Layer,
        seq: Var,
        [b, t]: [usize; 2],
        back: bool,
        state: (Var, Option<Var>),
    ) -> Result<(Var, Var, Option<Var>)> {
        let h = self.hidden;
        let g = self.cell.gates() * h;
        last_dim(tape, seq, l.inp)?;
        // Input projections for every step at once.
        let flat = tape.reshape(seq, &[b * t, l.inp])?;
        let mut xw = tape.matmul(flat, l.w_ih)?;
        if let Some((b_ih, _)) = l.bias {
            xw = tape.add(xw, b_ih)?;
        }
        let xw = tape.reshape(xw, &[b, t, g])?;
        if self.every > 0 && self.every < t {
            return self.stretches(tape, l, xw, back, state);
        }
        let (mut hs, mut cs) = state;
        let b_hh = l.bias.map(|b| b.1);
        self.steps.clear();
        for k in 0..t {
            let s = if back { t - 1 - k } else { k };
            let xt = tape.narrow(xw, 1, s, 1)?;
            let xt = tape.reshape(xt, &[b, g])?;
            (hs, cs) = step(tape, self.cell, xt, (hs, cs), l.w_hh, b_hh)?;
            let step = tape.reshape(hs, &[b, 1, h])?;
            self.steps.push(step);
        }
        if back {
            self.steps.reverse();
        }
        let out = if t == 1 {
            self.steps.first().copied().ok_or(StatError::EmptyInput)?
        } else {
            tape.cat(&self.steps, 1)?
        };
        Ok((out, hs, cs))
    }

    /// [`run`](Self::run) that keeps the state at every few steps alone.
    fn stretches<T: Float>(
        &self,
        tape: &mut Tape<T>,
        l: &Layer,
        xw: Var,
        back: bool,
        (h0, c0): (Var, Option<Var>),
    ) -> Result<(Var, Var, Option<Var>)> {
        let f: ScanFn<T> = match self.cell {
            Cell::Rnn => |t, c, x, w| carried(t, Cell::Rnn, c, x, w),
            Cell::RnnRelu => |t, c, x, w| carried(t, Cell::RnnRelu, c, x, w),
            Cell::Lstm => |t, c, x, w| carried(t, Cell::Lstm, c, x, w),
            Cell::Gru => |t, c, x, w| carried(t, Cell::Gru, c, x, w),
        };
        let init = match c0 {
            Some(c) => tape.cat(&[h0, c], 1)?,
            None => h0,
        };
        let with = [l.w_hh, l.bias.map_or(l.w_hh, |b| b.1)];
        let with = &with[..1 + usize::from(l.bias.is_some())];
        let (last, out) = tape.scan_every(self.every, init, &[xw], with, 1, back, f)?;
        if c0.is_none() {
            return Ok((out, last, None));
        }
        let h = tape.narrow(last, 1, 0, self.hidden)?;
        let c = tape.narrow(last, 1, self.hidden, self.hidden)?;
        Ok((out, h, Some(c)))
    }
}

/// [`step`] of a state in one value, an LSTM's hidden state before its
/// cell state.
fn carried<T: Float>(
    tape: &mut Tape<T>,
    cell: Cell,
    carry: Var,
    xs: &[Var],
    with: &[Var],
) -> Result<(Var, Var)> {
    let (&[x], [w_hh, b_hh @ ..]) = (xs, with) else {
        return Err(StatError::InvalidParameter("a step takes one input"));
    };
    if cell != Cell::Lstm {
        let (h, _) = step(tape, cell, x, (carry, None), *w_hh, b_hh.first().copied())?;
        return Ok((h, h));
    }
    let n = last_of(tape, carry)? / 2;
    let h = tape.narrow(carry, 1, 0, n)?;
    let c = tape.narrow(carry, 1, n, n)?;
    let (h, c) = step(tape, cell, x, (h, Some(c)), *w_hh, b_hh.first().copied())?;
    let c = c.ok_or(StatError::InvalidParameter("missing cell state"))?;
    Ok((tape.cat(&[h, c], 1)?, h))
}

fn last_of<T: Float>(tape: &Tape<T>, v: Var) -> Result<usize> {
    let d = tape.value(v)?.dims().last().copied();
    d.ok_or(StatError::EmptyInput)
}

/// The states after one step, from the projected input `xt` and the states
/// before it.
fn step<T: Float>(
    tape: &mut Tape<T>,
    cell: Cell,
    xt: Var,
    (hs, cs): (Var, Option<Var>),
    w_hh: Var,
    b_hh: Option<Var>,
) -> Result<(Var, Option<Var>)> {
    let h = last_of(tape, hs)?;
    let mut hw = tape.matmul(hs, w_hh)?;
    if let Some(b) = b_hh {
        hw = tape.add(hw, b)?;
    }
    Ok(match cell {
        Cell::Rnn => {
            let a = tape.add(xt, hw)?;
            (tape.tanh(a)?, None)
        }
        Cell::RnnRelu => {
            let a = tape.add(xt, hw)?;
            (tape.relu(a)?, None)
        }
        Cell::Lstm => {
            let a = tape.add(xt, hw)?;
            let i = tape.narrow(a, 1, 0, h)?;
            let i = tape.sigmoid(i)?;
            let f = tape.narrow(a, 1, h, h)?;
            let f = tape.sigmoid(f)?;
            let gg = tape.narrow(a, 1, 2 * h, h)?;
            let gg = tape.tanh(gg)?;
            let o = tape.narrow(a, 1, 3 * h, h)?;
            let o = tape.sigmoid(o)?;
            let c_prev = cs.ok_or(StatError::InvalidParameter("missing cell state"))?;
            let fc = tape.mul(f, c_prev)?;
            let ig = tape.mul(i, gg)?;
            let c = tape.add(fc, ig)?;
            let tc = tape.tanh(c)?;
            (tape.mul(o, tc)?, Some(c))
        }
        Cell::Gru => {
            let xr = tape.narrow(xt, 1, 0, h)?;
            let hr = tape.narrow(hw, 1, 0, h)?;
            let r = tape.add(xr, hr)?;
            let r = tape.sigmoid(r)?;
            let xz = tape.narrow(xt, 1, h, h)?;
            let hz = tape.narrow(hw, 1, h, h)?;
            let z = tape.add(xz, hz)?;
            let z = tape.sigmoid(z)?;
            let xn = tape.narrow(xt, 1, 2 * h, h)?;
            let hn = tape.narrow(hw, 1, 2 * h, h)?;
            let rh = tape.mul(r, hn)?;
            let n = tape.add(xn, rh)?;
            let n = tape.tanh(n)?;
            // h' = (1 − z)·n + z·h = n + z·(h − n)
            let d = tape.sub(hs, n)?;
            let zd = tape.mul(z, d)?;
            (tape.add(n, zd)?, None)
        }
    })
}

impl<T: Float> Module<T> for Recurrent {
    fn forward(&mut self, tape: &mut Tape<T>, x: Var) -> Result<Var> {
        Ok(self.forward_full(tape, x)?.0)
    }
    fn params(&self) -> Vec<Var> {
        self.layers
            .iter()
            .flat_map(|l| {
                let (i, h) = l.bias.unzip();
                [Some(l.w_ih), Some(l.w_hh), i, h].into_iter().flatten()
            })
            .collect()
    }
    fn set_training(&mut self, on: bool) {
        if let Some(d) = &mut self.drop {
            <super::Dropout as Module<T>>::set_training(d, on);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A bidirectional layer whose two directions have the same weights
    /// answers a sequence read backwards with its outputs turned around
    /// and their halves swapped; layers on top read both halves.
    #[test]
    fn reads_both_ways() {
        for cell in [Cell::Rnn, Cell::RnnRelu, Cell::Lstm, Cell::Gru] {
            let mut tape = Tape::<f64>::new();
            let mut rng = Rng::seed_from_u64(3);
            let mut r = match Recurrent::bidirectional(&mut tape, cell, 3, 4, 1, &mut rng) {
                Ok(r) => r,
                Err(e) => panic!("{e}"),
            };
            assert!(r.is_bidirectional());
            for [f, b] in r.layers.clone().as_chunks::<2>().0 {
                for (from, to) in [(f.w_ih, b.w_ih), (f.w_hh, b.w_hh)].into_iter().chain(
                    f.bias
                        .zip(b.bias)
                        .into_iter()
                        .flat_map(|(f, b)| [(f.0, b.0), (f.1, b.1)]),
                ) {
                    let v = tape
                        .value(from)
                        .map(|v| v.data().to_vec())
                        .unwrap_or_default();
                    if let Ok((w, _)) = tape.param_mut(to) {
                        w.copy_from_slice(&v);
                    }
                }
            }
            let (b, t) = (2, 5);
            let x: Vec<f64> = (0..b * t * 3)
                .map(|i| ((i * 7 % 11) as f64 - 5.0) / 5.0)
                .collect();
            let mut turned = x.clone();
            for n in 0..b {
                for s in 0..t {
                    let (at, to) = ((n * t + s) * 3, (n * t + t - 1 - s) * 3);
                    turned[to..to + 3].copy_from_slice(&x[at..at + 3]);
                }
            }
            let mut out = |x: &[f64]| -> Vec<f64> {
                let v = tape
                    .input_slice(&[b, t, 3], x)
                    .and_then(|v| r.forward_full(&mut tape, v));
                match v.and_then(|(o, _, _)| tape.value(o).map(|o| o.data().to_vec())) {
                    Ok(v) => v,
                    Err(e) => panic!("{e}"),
                }
            };
            let (y, z) = (out(&x), out(&turned));
            assert_eq!(y.len(), b * t * 8);
            for n in 0..b {
                for s in 0..t {
                    for k in 0..8 {
                        let a = y[(n * t + s) * 8 + k];
                        let c = z[(n * t + t - 1 - s) * 8 + (k + 4) % 8];
                        assert!((a - c).abs() < 1e-12, "{cell:?} {n} {s} {k}: {a} {c}");
                    }
                }
            }
            tape.reset();
            let mut two = match Recurrent::bidirectional(&mut tape, cell, 3, 4, 2, &mut rng) {
                Ok(r) => r,
                Err(e) => panic!("{e}"),
            };
            let v = tape
                .input_slice(&[b, t, 3], &x)
                .and_then(|v| two.forward_full(&mut tape, v));
            let (o, h) = match v {
                Ok((o, h, _)) => (o, h),
                Err(e) => panic!("{e}"),
            };
            let dims = |v| tape.value(v).map(|t| t.dims().to_vec()).unwrap_or_default();
            assert_eq!((dims(o), dims(h)), (vec![b, t, 8], vec![b, 8]));
            assert_eq!(<Recurrent as Module<f64>>::params(&two).len(), 16);
        }
    }
}
