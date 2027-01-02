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

//! What a tape recorded, as the graph of a `.mim` file (Go mimir's `Export`).

use super::conv::Conv3d;
use super::{bad, Binary, Conv2d, Op, Pool2d, Tape, Unary, Var};
use crate::error::{Result, StatError};
use crate::ml::saved::{attr, int, Builder, V};
use crate::tensor::Float;
use mim::graph::{AttrBuf, AttrValueBuf};
use mim::{DType, Metadata, Opcode, Value};
use std::collections::HashSet;
use std::path::Path;

/// The largest table of places that an operation may need, in elements.
const MOST: usize = 1 << 28;

/// A network on a [`Tape`] to be written as a `.mim` file, whose graph
/// computes its outputs from its inputs: [`Model`](crate::model::Model),
/// Go mimir and other runtimes of the format run it, without the code that
/// built the network.
///
/// Run the network once on inputs of the shape the file is for, in
/// inference mode (`set_training(false)`, or a dropout mask of that one run
/// is written as if it were a weight), then name its parts. Parameters
/// become weights of the file by their names; the other values that no
/// input affects become constants. Shapes are fixed at those of the run,
/// and values are 32-bit floats.
///
/// Draws of random numbers, factorizations, Fourier transforms and batch
/// statistics have no form in a graph, and are refused where an output
/// depends on an input through them.
///
/// ```
/// use mimir::model::{Feed, Model, Recorded};
/// use mimir::nn::{Activation, Linear, Module};
/// use mimir::random::Rng;
/// use mimir::tensor::Tape;
///
/// let mut tape: Tape<f32> = Tape::new();
/// let rng = &mut Rng::seed_from_u64(1);
/// let mut a = Linear::new(&mut tape, 3, 8, rng)?;
/// let mut b = Linear::new(&mut tape, 8, 2, rng)?;
///
/// let x = tape.input_slice(&[1, 3], &[0.1, 0.2, 0.3])?;
/// let h = a.forward(&mut tape, x)?;
/// let h = Activation::Gelu.forward(&mut tape, h)?;
/// let y = b.forward(&mut tape, h)?;
/// let bytes = Recorded::new()
///     .input("x", x)
///     .output("y", y)
///     .params("", &[("a.weight", a.weight), ("b.weight", b.weight)])
///     .to_mim(&tape)?;
///
/// let model = Model::from_map(mimir::map::Map::from_bytes(&bytes)?)?;
/// let mut run = model.session()?;
/// run.run(&[("x", Feed::Floats(&[0.1, 0.2, 0.3], &[1, 3]))])?;
/// for (a, b) in run.floats("y")?.iter().zip(tape.value(y)?.data()) {
///     assert!((a - b).abs() < 1e-5);
/// }
/// # Ok::<(), mimir::StatError>(())
/// ```
#[derive(Debug, Clone, Default)]
pub struct Recorded {
    inputs: Vec<(String, Var)>,
    rows: Vec<(String, Var)>,
    classes: Vec<(String, Var)>,
    outputs: Vec<(String, Var)>,
    names: Vec<(String, Var)>,
    about: Metadata,
}

impl Recorded {
    /// A network without a name for any of its values.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Makes `v`, a value put on the tape, an input of the graph.
    #[must_use]
    pub fn input(mut self, name: &str, v: Var) -> Self {
        self.inputs.push((name.to_owned(), v));
        self
    }

    /// Makes the row numbers that gave `v`, the result of
    /// [`Tape::index_select`] or [`Embedding::lookup`](crate::nn::Embedding),
    /// an input of 64-bit integers, such as the tokens of a language model.
    /// Other rows looked up, such as positions, stay as they are.
    #[must_use]
    pub fn rows(mut self, name: &str, v: Var) -> Self {
        self.rows.push((name.to_owned(), v));
        self
    }

    /// Makes the classes that gave `v`, the result of
    /// [`Tape::cross_entropy`], an input of 32-bit integers.
    #[must_use]
    pub fn classes(mut self, name: &str, v: Var) -> Self {
        self.classes.push((name.to_owned(), v));
        self
    }

    /// The inputs of whole numbers, each with the rows or classes that these
    /// choose from.
    pub(crate) fn choices(&self, tape: &Tape<f32>) -> Vec<(String, usize)> {
        let of = |(name, v): &(String, Var)| {
            let (from, axis) = match tape.nodes.get(v.0)?.op {
                Op::IndexSelect { table, .. } => (table, 0),
                Op::CrossEntropy { logits, .. } => (logits, 1),
                _ => return None,
            };
            Some((name.clone(), *tape.shape(from).dims().get(axis)?))
        };
        let all = self.rows.iter().chain(&self.classes);
        all.filter_map(of).collect()
    }

    /// The same with other names for the parameters `names`.
    pub(crate) fn renamed(&self, names: &[(&String, Var)]) -> Self {
        let mut new = self.clone();
        new.names.retain(|(_, v)| names.iter().all(|(_, n)| n != v));
        new.params("", names)
    }

    /// Makes `v` an output of the graph.
    #[must_use]
    pub fn output(mut self, name: &str, v: Var) -> Self {
        self.outputs.push((name.to_owned(), v));
        self
    }

    /// Names parameters, each after `prefix`.
    #[must_use]
    pub fn params<S: AsRef<str>>(mut self, prefix: &str, names: &[(S, Var)]) -> Self {
        let named = names.iter();
        self.names
            .extend(named.map(|(n, v)| (format!("{prefix}{}", n.as_ref()), *v)));
        self
    }

    /// Adds a text to the metadata, such as `general.name`.
    #[must_use]
    pub fn text(mut self, key: &str, value: &str) -> Self {
        self.about.insert(key, Value::String(value.to_owned()));
        self
    }

    fn graph<T: Float>(&self, tape: &Tape<T>) -> Result<Builder> {
        Ok(self.scribed(tape, Aim::File)?.0)
    }

    /// The file of a pass over several devices, with what differs from one
    /// pass to the next.
    pub(crate) fn step_of<T: Float>(&self, tape: &Tape<T>, aim: Aim) -> Result<StepFile> {
        let (b, mut of) = self.scribed(tape, aim)?;
        of.bytes = b.to_mim()?;
        Ok(of)
    }

    fn scribed<T: Float>(&self, tape: &Tape<T>, aim: Aim) -> Result<(Builder, StepFile)> {
        if T::DUAL {
            return Err(StatError::Unsupported("files of numbers with a tangent"));
        }
        let mut b = Builder::new();
        b.about(&self.about);
        let mut out = Out {
            b,
            consts: 0,
            taken: self.names.iter().map(|(n, _)| n.clone()).collect(),
        };
        let mut s = Scribe::new(tape);
        s.aim = aim;
        for (name, v) in &self.inputs {
            tape.node(*v)?;
            let dims = s.dims(v.0)?;
            s.at[v.0] = Some(out.b.given(name, &dims, DType::F32)?);
        }
        for (name, v) in &self.rows {
            tape.node(*v)?;
            let Op::IndexSelect { ids, .. } = tape.nodes[v.0].op else {
                return Err(bad("rows of a value that was not looked up"));
            };
            let n = int(tape.ids[ids])?;
            s.rows.push((v.0, out.b.given(name, &[n], DType::I64)?));
        }
        for (name, v) in &self.classes {
            tape.node(*v)?;
            let Op::CrossEntropy { ids, .. } = tape.nodes[v.0].op else {
                return Err(bad("classes of a value that is no cross-entropy"));
            };
            let n = int(tape.ids[ids])?;
            s.rows.push((v.0, out.b.given(name, &[n], DType::I32)?));
        }
        for (name, v) in &self.names {
            tape.node(*v)?;
            if s.at[v.0].is_none() {
                s.names.push((v.0, name));
            }
        }
        for (name, v) in &self.outputs {
            tape.node(*v)?;
            s.write(v.0, &mut out)?;
            out.b.output(name, s.of(v.0)?)?;
        }
        for (i, (_, stats)) in s.norms.iter().enumerate() {
            for (of, v) in ["mean", "variance"].into_iter().zip(stats) {
                out.b.output(&format!("batch.{i}.{of}"), *v)?;
            }
        }
        let of = StepFile {
            bytes: Vec::new(),
            norms: s.norms.into_iter().map(|n| n.0).collect(),
            masks: s.masks,
            fixed: s.fixed,
        };
        Ok((out.b, of))
    }

    /// The bytes of the file.
    ///
    /// # Errors
    ///
    /// [`StatError::Unsupported`] for an operation between an input and an
    /// output that a graph can't hold, [`StatError::BadModel`] if two
    /// tensors have one name, and [`StatError::InvalidParameter`] for a
    /// variable that is not on `tape`.
    pub fn to_mim<T: Float>(&self, tape: &Tape<T>) -> Result<Vec<u8>> {
        self.graph(tape)?.to_mim()
    }

    /// Writes the file: whole to a temporary one beside `path`, which then
    /// takes its place.
    ///
    /// # Errors
    ///
    /// Those of [`to_mim`](Self::to_mim), and [`StatError::Io`] if the file
    /// can't be written.
    pub fn save<T: Float>(&self, tape: &Tape<T>, path: impl AsRef<Path>) -> Result<()> {
        self.graph(tape)?.save(path)
    }
}

/// What a file is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Aim {
    /// Others, who know nothing of training.
    File,
    /// A step: batch normalizations learn, and give the mean and variance of
    /// a batch by channel as outputs after the network's own. The masks of
    /// dropout are inputs after its own.
    Step,
    /// Answers while the network trains: the running averages of batch
    /// normalizations are inputs after the network's own.
    Ask,
}

/// The file of a pass, and what it takes and gives besides the network's own.
#[derive(Debug)]
pub(crate) struct StepFile {
    pub bytes: Vec<u8>,
    pub norms: Vec<Norm>,
    /// The share of values that each mask drops.
    pub masks: Vec<f64>,
    pub fixed: Vec<Fixed>,
}

/// A batch normalization by its running averages.
#[derive(Debug, Clone)]
pub(crate) struct Fixed {
    /// Its scale, which tells it apart.
    pub gamma: Var,
    pub eps: f64,
    /// The running means, then the variances.
    pub known: Vec<f64>,
}

/// A batch normalization that learns, in the file of a step.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Norm {
    /// Its scale, which tells it apart.
    pub gamma: Var,
    pub channels: usize,
    /// The share of a batch in the running averages.
    pub momentum: f64,
    /// The values of a channel in a batch.
    pub count: usize,
}

/// The file so far.
struct Out {
    b: Builder,
    consts: usize,
    taken: HashSet<String>,
}

impl Out {
    fn name(&mut self) -> String {
        loop {
            let name = format!("const.{}", self.consts);
            self.consts += 1;
            if !self.taken.contains(&name) {
                return name;
            }
        }
    }

    /// Places in a table, as a constant.
    fn places(&mut self, dims: &[usize], at: impl IntoIterator<Item = usize>) -> Result<V> {
        let at = at.into_iter().map(|i| i32::try_from(i).map_err(|_| BIG));
        let at = at.collect::<Result<Vec<i32>>>()?;
        let name = self.name();
        self.b.ints(&name, dims, at)
    }

    fn number(&mut self, v: f64, like: V) -> Result<V> {
        let rank = self.b.dims(like).len();
        self.b.number(v, rank)
    }

    fn shift(&mut self, a: V, by: f64) -> Result<V> {
        let c = self.number(by, a)?;
        self.b.two(Opcode::ADD, a, c)
    }

    fn scale(&mut self, a: V, by: f64) -> Result<V> {
        let c = self.number(by, a)?;
        self.b.two(Opcode::MUL, a, c)
    }

    fn at_least(&mut self, a: V, low: f64) -> Result<V> {
        let c = self.number(low, a)?;
        self.b.two(Opcode::MAX, a, c)
    }

    fn neg(&mut self, a: V) -> Result<V> {
        self.b.one(Opcode::NEG, a)
    }

    /// A composite of one value that keeps its shape.
    fn map(&mut self, name: &str, a: V) -> Result<V> {
        let dims = self.b.dims(a);
        self.b.call(name, &[a], &dims, Vec::new())
    }

    fn along(&mut self, name: &str, a: V, axis: usize, more: Option<AttrBuf>) -> Result<V> {
        let dims = self.b.dims(a);
        let mut attrs = vec![attr("axis", AttrValueBuf::Int(int(axis)?))];
        attrs.extend(more);
        self.b.call(name, &[a], &dims, attrs)
    }

    fn same(&mut self, a: V, dims: &[i64]) -> Result<V> {
        if self.b.dims(a) == dims {
            return Ok(a);
        }
        self.b.reshape(a, dims)
    }

    /// `a` with dimensions of 1 before its own, `rank` in all.
    fn ranked(&mut self, a: V, rank: usize) -> Result<V> {
        let own = self.b.dims(a);
        let mut dims = vec![1; rank.saturating_sub(own.len())];
        dims.extend(own);
        self.same(a, &dims)
    }

    /// 1 and 0 for true and false.
    fn flags(&mut self, a: V) -> Result<V> {
        self.b.cast(a, DType::F32)
    }

    fn pad(&mut self, a: V, pads: &[i64], value: f64) -> Result<V> {
        if pads.iter().all(|&p| p == 0) {
            return Ok(a);
        }
        let dims = self.b.dims(a).into_iter().zip(pads.chunks(2));
        let dims: Vec<i64> = dims.map(|(d, p)| d + p.iter().sum::<i64>()).collect();
        let attrs = vec![
            attr("pads", AttrValueBuf::Ints(pads.to_vec())),
            attr("value", AttrValueBuf::Float(value)),
        ];
        self.b.op(Opcode::PAD, &[a], DType::F32, &dims, attrs)
    }

    /// `from[i]..to[i]` of each dimension.
    fn cut(&mut self, a: V, from: &[i64], to: &[i64]) -> Result<V> {
        if from.iter().all(|&f| f == 0) && self.b.dims(a) == to {
            return Ok(a);
        }
        let dims: Vec<i64> = to.iter().zip(from).map(|(t, f)| t - f).collect();
        let attrs = vec![
            attr("begin", AttrValueBuf::Ints(from.to_vec())),
            attr("end", AttrValueBuf::Ints(to.to_vec())),
        ];
        self.b.op(Opcode::SHRINK, &[a], DType::F32, &dims, attrs)
    }

    /// The slices of `a` along `axis` at the places `at`, of any rank.
    fn take(&mut self, a: V, at: V, axis: usize) -> Result<V> {
        let (own, at_dims) = (self.b.dims(a), self.b.dims(at));
        let mut dims = own[..axis].to_vec();
        dims.extend(at_dims);
        dims.extend(&own[axis + 1..]);
        let attrs = vec![attr("axis", AttrValueBuf::Int(int(axis)?))];
        self.b
            .op(Opcode::GATHER, &[a, at], DType::F32, &dims, attrs)
    }

    /// `ln Σ exp` along `axis`, which stays, with size 1.
    fn log_sum(&mut self, a: V, axis: usize) -> Result<V> {
        let top = self.b.reduce(a, true, axis)?;
        // Of nothing but −∞ the answer is that, not −∞ − −∞.
        let none = self.number(f64::NEG_INFINITY, top)?;
        let none = self.b.two(Opcode::CMPEQ, top, none)?;
        let zero = self.number(0.0, top)?;
        let top = self.b.choose(none, zero, top)?;
        let d = self.b.less(a, top)?;
        let e = self.map("exp", d)?;
        let s = self.b.reduce(e, false, axis)?;
        let s = self.map("log", s)?;
        self.b.two(Opcode::ADD, s, top)
    }

    /// Row `i` of `rows` is the sum of the rows `e` of `v` (`[edges, k]`)
    /// for which `to[e]` is `i`, or their largest values if `max`, and zero
    /// of no rows.
    fn sums(&mut self, v: V, to: &[usize], rows: usize, max: bool) -> Result<V> {
        let mut count = vec![0usize; rows];
        for &r in to {
            count[r] += 1;
        }
        let most = count.iter().copied().max().unwrap_or(0).max(1);
        let n = most.checked_mul(rows).filter(|&n| n <= MOST).ok_or(BIG)?;
        // A row after the others fills up the shorter sums.
        let mut at = vec![to.len(); n];
        count.fill(0);
        for (e, &r) in to.iter().enumerate() {
            at[r * most + count[r]] = e;
            count[r] += 1;
        }
        let (fill, none) = (if max { f64::NEG_INFINITY } else { 0.0 }, count.clone());
        let v = self.pad(v, &[0, 1, 0, 0], fill)?;
        let k = self.b.dims(v)[1];
        let at = self.places(&[rows, most], at)?;
        let each = self.take(v, at, 0)?;
        let y = self.b.reduce(each, max, 1)?;
        let y = self.b.reshape(y, &[int(rows)?, k])?;
        if !max || none.iter().all(|&c| c > 0) {
            return Ok(y);
        }
        let name = self.name();
        let none = none.iter().map(|&c| if c == 0 { 0.0 } else { 1.0 });
        let none = self.b.floats(&name, &[rows, 1], none)?;
        let zero = self.number(0.0, none)?;
        let none = self.b.two(Opcode::CMPEQ, none, zero)?;
        self.b.choose(none, zero, y)
    }

    /// The windows of `k` along `axis`, a step of `s` apart, in a dimension
    /// of their own after it.
    fn windows(&mut self, a: V, axis: usize, k: usize, s: usize, n: usize) -> Result<V> {
        let at = self.places(&[n, k], (0..n).flat_map(|o| (0..k).map(move |j| o * s + j)))?;
        self.take(a, at, axis)
    }

    fn pool(&mut self, a: V, p: Pool2d, dims: &[i64], max: bool) -> Result<V> {
        let &[n, c, oh, ow] = dims else {
            return Err(bad("pooling needs [n, c, h, w]"));
        };
        let (k, s) = (p.kernel, p.stride);
        let (kh, kw) = (int(k.0)?, int(k.1)?);
        let y = if k == s && p.padding == (0, 0) {
            let a = self.cut(a, &[0; 4], &[n, c, oh * kh, ow * kw])?;
            let a = self.b.reshape(a, &[n, c, oh, kh, ow, kw])?;
            let a = self.b.reduce(a, max, 3)?;
            self.b.reduce(a, max, 5)?
        } else {
            let (ph, pw) = (int(p.padding.0)?, int(p.padding.1)?);
            let fill = if max { f64::NEG_INFINITY } else { 0.0 };
            let a = self.pad(a, &[0, 0, 0, 0, ph, ph, pw, pw], fill)?;
            let size = |d: i64| usize::try_from(d).map_err(|_| BIG);
            let a = self.windows(a, 2, k.0, s.0, size(oh)?)?;
            let a = self.b.reduce(a, max, 3)?;
            let a = self.windows(a, 4, k.1, s.1, size(ow)?)?;
            self.b.reduce(a, max, 5)?
        };
        let y = self.b.reshape(y, dims)?;
        if max {
            return Ok(y);
        }
        #[allow(clippy::cast_precision_loss)]
        self.scale(y, 1.0 / (k.0 * k.1) as f64)
    }

    /// With zeros `[top, bottom, left, right]`.
    fn conv(&mut self, x: V, w: V, p: Conv2d, pads: [i64; 4], dims: &[i64]) -> Result<V> {
        let two = |(a, b): (usize, usize)| -> Result<AttrValueBuf> {
            Ok(AttrValueBuf::Ints(vec![int(a)?, int(b)?]))
        };
        let attrs = vec![
            attr("strides", two(p.stride)?),
            attr("dilations", two(p.dilation)?),
            attr("pads", AttrValueBuf::Ints(pads.to_vec())),
            attr("groups", AttrValueBuf::Int(int(p.groups)?)),
        ];
        self.b.call("conv2d", &[x, w], dims, attrs)
    }

    fn conv_back(&mut self, x: V, w: V, p: Conv2d, dims: &[i64]) -> Result<V> {
        let (xd, wd) = (self.b.dims(x), self.b.dims(w));
        let (&[n, c, h, wide], &[_, _, kh, kw], &[_, o, oh, ow]) = (&xd[..], &wd[..], dims) else {
            return Err(bad("conv_transpose2d needs [n, c, h, w]"));
        };
        // Zeros between the elements of `x`, then a convolution with the
        // kernels turned around.
        let (sh, sw) = (int(p.stride.0)?, int(p.stride.1)?);
        let x = self.b.reshape(x, &[n, c, h, 1, wide, 1])?;
        let x = self.pad(x, &[0, 0, 0, 0, 0, 0, 0, sh - 1, 0, 0, 0, sw - 1], 0.0)?;
        let mut x = self.b.reshape(x, &[n, c, h * sh, wide * sw])?;
        let mut w = w;
        let mut pads = [0; 4];
        let mut from = [0; 4];
        let mut full = [n, o, 0, 0];
        for (i, (k, s, d, pad, out)) in [
            (kh, h * sh, p.dilation.0, p.padding.0, oh),
            (kw, wide * sw, p.dilation.1, p.padding.1, ow),
        ]
        .into_iter()
        .enumerate()
        {
            let size = usize::try_from(k).map_err(|_| BIG)?;
            let at = self.places(&[size], (0..size).rev())?;
            w = self.take(w, at, 2 + i)?;
            let (lead, pad) = (int(d)? * (k - 1), int(pad)?);
            pads[2 * i] = (lead - pad).max(0);
            pads[2 * i + 1] = (out + pad - s).max(0);
            from[2 + i] = (pad - lead).max(0);
            full[2 + i] = s - from[2 + i] + pads[2 * i] + pads[2 * i + 1] - lead;
        }
        let w = self.b.permute(w, &[1, 0, 2, 3])?;
        x = self.cut(x, &from, &[n, c, h * sh, wide * sw])?;
        let p = Conv2d {
            stride: (1, 1),
            padding: (0, 0),
            ..p
        };
        let y = self.conv(x, w, p, pads, &full)?;
        self.cut(y, &[0; 4], dims)
    }

    /// The sum of 2-D convolutions, one for each layer of the kernels.
    fn conv3(&mut self, x: V, w: V, p: Conv3d, dims: &[i64]) -> Result<V> {
        let (xd, wd) = (self.b.dims(x), self.b.dims(w));
        let (&[n, c, _, h, wide], &[o, cw, kd, kh, kw], &[_, _, od, oh, ow]) =
            (&xd[..], &wd[..], dims)
        else {
            return Err(bad("conv3d needs [n, c, d, h, w]"));
        };
        let pd = int(p.padding.0)?;
        let x = self.pad(x, &[0, 0, 0, 0, pd, pd, 0, 0, 0, 0], 0.0)?;
        let flat = Conv2d {
            stride: (p.stride.1, p.stride.2),
            padding: (p.padding.1, p.padding.2),
            dilation: (p.dilation.1, p.dilation.2),
            groups: p.groups,
        };
        let (ph, pw) = (int(p.padding.1)?, int(p.padding.2)?);
        let deep = usize::try_from(od).map_err(|_| BIG)?;
        let mut sum = None;
        for t in 0..usize::try_from(kd).map_err(|_| BIG)? {
            let at = (0..deep).map(|i| i * p.stride.0 + t * p.dilation.0);
            let at = self.places(&[deep], at)?;
            let layer = self.take(x, at, 2)?;
            let layer = self.b.permute(layer, &[0, 2, 1, 3, 4])?;
            let layer = self.b.reshape(layer, &[n * od, c, h, wide])?;
            let t = int(t)?;
            let wt = self.cut(w, &[0, 0, t, 0, 0], &[o, cw, t + 1, kh, kw])?;
            let wt = self.b.reshape(wt, &[o, cw, kh, kw])?;
            let y = self.conv(layer, wt, flat, [ph, ph, pw, pw], &[n * od, o, oh, ow])?;
            sum = Some(match sum {
                Some(s) => self.b.two(Opcode::ADD, s, y)?,
                None => y,
            });
        }
        let y = sum.ok_or(StatError::EmptyInput)?;
        let y = self.b.reshape(y, &[n, od, o, oh, ow])?;
        self.b.permute(y, &[0, 2, 1, 3, 4])
    }

    fn unary<T: Float>(&mut self, op: Unary<T>, a: V) -> Result<V> {
        match op {
            Unary::Neg => self.neg(a),
            Unary::Abs => {
                let b = self.neg(a)?;
                self.b.two(Opcode::MAX, a, b)
            }
            Unary::Exp => self.map("exp", a),
            Unary::Expm1 => {
                let e = self.map("exp", a)?;
                self.shift(e, -1.0)
            }
            Unary::Ln => self.map("log", a),
            Unary::Ln1p => {
                let b = self.shift(a, 1.0)?;
                self.map("log", b)
            }
            Unary::Sqrt => self.b.one(Opcode::SQRT, a),
            Unary::Recip => self.b.one(Opcode::RECIP, a),
            Unary::Sin => self.b.one(Opcode::SIN, a),
            Unary::Exp2 => self.b.one(Opcode::EXP2, a),
            Unary::Log2 => self.b.one(Opcode::LOG2, a),
            Unary::Cos => self.map("cos", a),
            Unary::Tanh => self.map("tanh", a),
            Unary::Sigmoid => self.map("sigmoid", a),
            Unary::Gelu => self.map("gelu_erf", a),
            Unary::Silu => self.map("silu", a),
            Unary::Erf => self.map("erf", a),
            Unary::Relu => self.at_least(a, 0.0),
            Unary::Relu6 => {
                let b = self.at_least(a, 0.0)?;
                let b = self.neg(b)?;
                let b = self.at_least(b, -6.0)?;
                self.neg(b)
            }
            Unary::LeakyRelu(slope) => {
                let zero = self.number(0.0, a)?;
                let above = self.b.two(Opcode::CMPLT, zero, a)?;
                let low = self.scale(a, slope.to_f64())?;
                self.b.choose(above, a, low)
            }
            Unary::Square => self.b.two(Opcode::MUL, a, a),
            Unary::Softplus => {
                let size = self.unary(Unary::<T>::Abs, a)?;
                let e = self.neg(size)?;
                let e = self.map("exp", e)?;
                let e = self.unary(Unary::<T>::Ln1p, e)?;
                let top = self.at_least(a, 0.0)?;
                self.b.two(Opcode::ADD, top, e)
            }
            Unary::Pow(p) => {
                let p = self.number(p.to_f64(), a)?;
                self.b.two(Opcode::POW, a, p)
            }
            Unary::Scale(c) => self.scale(a, c.to_f64()),
            Unary::Shift(c) => self.shift(a, c.to_f64()),
            Unary::Lgamma | Unary::Digamma | Unary::Erfinv => Err(NO_FORM),
        }
    }

    fn binary(&mut self, op: Binary, a: V, b: V) -> Result<V> {
        match op {
            Binary::Add => self.b.two(Opcode::ADD, a, b),
            Binary::Sub => self.b.less(a, b),
            Binary::Mul => self.b.two(Opcode::MUL, a, b),
            Binary::Div => {
                let b = self.b.one(Opcode::RECIP, b)?;
                self.b.two(Opcode::MUL, a, b)
            }
            Binary::Maximum => self.b.two(Opcode::MAX, a, b),
            Binary::Minimum => {
                let (a, b) = (self.neg(a)?, self.neg(b)?);
                let y = self.b.two(Opcode::MAX, a, b)?;
                self.neg(y)
            }
            Binary::Pow => self.b.two(Opcode::POW, a, b),
            Binary::Fmod => {
                let q = self.binary(Binary::Div, a, b)?;
                let q = self.b.one(Opcode::TRUNC, q)?;
                let q = self.b.two(Opcode::MUL, q, b)?;
                self.b.less(a, q)
            }
            Binary::Equal => {
                let y = self.b.two(Opcode::CMPEQ, a, b)?;
                self.flags(y)
            }
            Binary::Less => {
                let y = self.b.two(Opcode::CMPLT, a, b)?;
                self.flags(y)
            }
            Binary::Greater => self.binary(Binary::Less, b, a),
        }
    }
}

const BIG: StatError = StatError::Unsupported("a network too large for a file of its graph");
const NO_FORM: StatError = StatError::Unsupported(
    "a graph of random draws, factorizations, Fourier transforms, gamma functions or \
     batch statistics (is the network in inference mode?)",
);

/// Writes the values of a tape.
struct Scribe<'a, T: Float> {
    tape: &'a Tape<T>,
    /// Those written.
    at: Vec<Option<V>>,
    /// Lookups whose row numbers are an input, and cross-entropies whose
    /// classes are.
    rows: Vec<(usize, V)>,
    names: Vec<(usize, &'a str)>,
    aim: Aim,
    /// The batch normalizations that learn, with the means and variances of a
    /// batch.
    norms: Vec<(Norm, [V; 2])>,
    masks: Vec<f64>,
    fixed: Vec<Fixed>,
}

/// Whether a graph can hold `op`.
fn has_form<T: Float>(op: &Op<T>) -> bool {
    !matches!(
        op,
        Op::Unary(Unary::Lgamma | Unary::Digamma | Unary::Erfinv, _)
            | Op::BatchNorm { train: true, .. }
            | Op::Gamma(_)
            | Op::Solve { .. }
            | Op::TriSolve { .. }
            | Op::Cholesky(_)
            | Op::Inv(_)
            | Op::Det { .. }
            | Op::Decomp { .. }
            | Op::Part { .. }
            | Op::Fft { .. }
    )
}

impl<'a, T: Float> Scribe<'a, T> {
    fn new(tape: &'a Tape<T>) -> Self {
        Self {
            tape,
            at: vec![None; tape.nodes.len()],
            rows: Vec::new(),
            names: Vec::new(),
            aim: Aim::File,
            norms: Vec::new(),
            masks: Vec::new(),
            fixed: Vec::new(),
        }
    }

    /// Whether the file can hold `op`.
    fn holds(&self, op: &Op<T>) -> bool {
        has_form(op) || self.aim == Aim::Step && matches!(op, Op::BatchNorm { .. })
    }

    fn dims(&self, i: usize) -> Result<Vec<i64>> {
        let d = self.tape.shape(i);
        d.dims().iter().map(|&d| int(d)).collect()
    }

    fn of(&self, i: usize) -> Result<V> {
        self.at[i].ok_or(bad("a value that is not written"))
    }

    /// The values that node `i` is computed from.
    fn from(&self, i: usize, out: &mut Vec<usize>) {
        out.clear();
        match &self.tape.nodes[i].op {
            Op::Leaf => {}
            &(Op::Unary(_, a)
            | Op::Sum(a, _)
            | Op::Mean(a, _)
            | Op::Max(a, _)
            | Op::LogSumExp(a, _)
            | Op::SumAll(a)
            | Op::MeanAll(a)
            | Op::Softmax(a, _)
            | Op::LogSoftmax(a, _)
            | Op::Copy(a)
            | Op::Permute(a, _)
            | Op::Expand(a)
            | Op::Narrow { a, .. }
            | Op::IndexSelect { table: a, .. }
            | Op::CrossEntropy { logits: a, .. }
            | Op::LayerNorm(a, _)
            | Op::MaxPool(a, ..)
            | Op::MaxPoolBy(a, _)
            | Op::AvgPool(a, _)
            | Op::Gather { a, .. }
            | Op::CumSum(a, _)
            | Op::LogCumSumExp(a, _)
            | Op::Var(a, _)
            | Op::Min(a, _)
            | Op::Gamma(a)
            | Op::Cholesky(a)
            | Op::Inv(a)
            | Op::Det { a, .. }
            | Op::Decomp { a, .. }
            | Op::Part { src: a, .. }
            | Op::Fft { a, .. }
            | Op::SegmentSum { v: a, .. }
            | Op::SegmentMax { v: a, .. }) => out.push(a),
            &(Op::Binary(_, a, b)
            | Op::MatMul(a, b)
            | Op::Conv2d(a, b, _)
            | Op::ConvT(a, b, _)
            | Op::Conv3d(a, b, _)
            | Op::Scatter { a, src: b, .. }
            | Op::Solve { a, b, .. }
            | Op::TriSolve { a, b, .. }) => out.extend([a, b]),
            &Op::Quantized { x, .. } => out.push(x),
            &Op::BatchNorm { x, gamma, beta, .. } => out.extend([x, gamma, beta]),
            &Op::Where { c, x, y } => out.extend([c, x, y]),
            &Op::Cat { links, len, .. } => {
                out.extend_from_slice(&self.tape.links[links..links + len]);
            }
            &Op::Checkpoint { at, n, .. } => out.extend_from_slice(&self.tape.ids[at..at + n]),
            &Op::Aggregate { x, w, .. } => {
                out.push(x);
                if w != usize::MAX {
                    out.push(w);
                }
            }
        }
    }

    /// The share of values that node `i`, a mask of dropout, drops.
    fn mask(&self, i: usize) -> Option<f64> {
        let all = self.tape.masks.iter().filter(|_| self.aim == Aim::Step);
        all.clone().find(|m| m.0 == i).map(|m| m.1)
    }

    /// Writes node `last` and all that it needs.
    fn write(&mut self, last: usize, out: &mut Out) -> Result<()> {
        let mut from = Vec::new();
        // What an input affects, and so can't be a constant.
        let mut moved = vec![false; last + 1];
        for i in 0..=last {
            self.from(i, &mut from);
            moved[i] = self.at[i].is_some()
                || self.mask(i).is_some()
                || self.rows.iter().any(|r| r.0 == i)
                || from.iter().any(|&j| moved[j]);
        }
        let mut need = vec![false; last + 1];
        need[last] = true;
        for i in (0..=last).rev() {
            if !need[i] || self.at[i].is_some() {
                continue;
            }
            let op = &self.tape.nodes[i].op;
            if !self.holds(op) {
                if moved[i] || matches!(op, Op::Gamma(_)) {
                    return Err(NO_FORM);
                }
                continue;
            }
            self.from(i, &mut from);
            from.iter().for_each(|&j| need[j] = true);
        }
        for i in (0..=last).filter(|&i| need[i]) {
            if self.at[i].is_none() {
                let v = match self.tape.nodes[i].op {
                    Op::BatchNorm { train: true, .. } if self.aim == Aim::Step => {
                        self.learned(i, out)?
                    }
                    Op::Leaf if self.mask(i).is_some() => {
                        let name = format!("mask.{}", self.masks.len());
                        self.masks.extend(self.mask(i));
                        out.b.given(&name, &self.dims(i)?, DType::F32)?
                    }
                    _ => self.node(i, out)?,
                };
                self.at[i] = Some(out.same(v, &self.dims(i)?)?);
            }
        }
        Ok(())
    }

    /// Batch normalization `i` by the mean and variance of the batch itself.
    fn learned(&mut self, i: usize, out: &mut Out) -> Result<V> {
        let (t, dims) = (self.tape, self.dims(i)?);
        let Op::BatchNorm {
            x, gamma, beta, at, ..
        } = t.nodes[i].op
        else {
            return Err(NO_FORM);
        };
        let c = t.shape(x).dims()[1];
        let count = t.shape(x).numel() / c.max(1);
        let mut wide = vec![1; dims.len()];
        wide[1] = int(c)?;
        let mean = |a: V, out: &mut Out| -> Result<V> {
            let mut a = a;
            for axis in (0..dims.len()).filter(|&d| d != 1) {
                a = out.b.reduce(a, false, axis)?;
            }
            #[allow(clippy::cast_precision_loss)]
            out.scale(a, 1.0 / count as f64)
        };
        let x = self.of(x)?;
        let mid = mean(x, out)?;
        let x = out.b.less(x, mid)?;
        let var = out.b.two(Opcode::MUL, x, x)?;
        let var = mean(var, out)?;
        let [eps, momentum] = [0, 1].map(|k| t.consts[at + 2 * c + k].to_f64());
        let inv = out.shift(var, eps)?;
        let inv = out.b.one(Opcode::SQRT, inv)?;
        let inv = out.b.one(Opcode::RECIP, inv)?;
        let x = out.b.two(Opcode::MUL, x, inv)?;
        let g = out.same(self.of(gamma)?, &wide)?;
        let x = out.b.two(Opcode::MUL, x, g)?;
        let b = out.same(self.of(beta)?, &wide)?;
        let norm = Norm {
            gamma: Var(gamma),
            channels: c,
            momentum,
            count,
        };
        self.norms.push((norm, [mid, var]));
        out.b.two(Opcode::ADD, x, b)
    }

    /// The running means of a batch normalization, and what to multiply
    /// with, as inputs.
    fn running(
        &mut self,
        gamma: usize,
        mean: &[T],
        inv: &[T],
        eps: T,
        dims: &[i64],
        out: &mut Out,
    ) -> Result<(V, V)> {
        let (k, eps) = (self.fixed.len(), eps.to_f64());
        let var = inv.iter().map(|v| v.to_f64().powi(-2) - eps);
        self.fixed.push(Fixed {
            gamma: Var(gamma),
            eps,
            known: mean.iter().map(|m| m.to_f64()).chain(var).collect(),
        });
        let mut put = |what| {
            out.b
                .given(&format!("running.{k}.{what}"), dims, DType::F32)
        };
        Ok((put("mean")?, put("scale")?))
    }

    /// The value of node `i` as it is.
    fn held(&self, i: usize, out: &mut Out) -> Result<V> {
        let data = self.tape.data(i);
        let named = self.names.iter().find(|n| n.0 == i);
        if let (None, Some(&first)) = (named, data.first()) {
            if data.iter().all(|&v| v == first) {
                return out.b.constant(first.to_f64(), &self.dims(i)?);
            }
        }
        let name = named.map_or_else(|| out.name(), |n| n.1.to_owned());
        let shape = self.tape.shape(i);
        out.b
            .floats(&name, shape.dims(), data.iter().map(|v| v.to_f64()))
    }

    fn node(&mut self, i: usize, out: &mut Out) -> Result<V> {
        let t = self.tape;
        let dims = self.dims(i)?;
        let op = &t.nodes[i].op;
        if !self.holds(op) {
            return self.held(i, out);
        }
        match *op {
            Op::Leaf => self.held(i, out),
            Op::Unary(u, a) => out.unary(u, self.of(a)?),
            Op::Binary(op, a, b) => {
                let a = out.ranked(self.of(a)?, dims.len())?;
                let b = out.ranked(self.of(b)?, dims.len())?;
                out.binary(op, a, b)
            }
            Op::MatMul(a, b) => {
                let a = out.ranked(self.of(a)?, dims.len())?;
                let b = out.ranked(self.of(b)?, dims.len())?;
                out.b.call("matmul", &[a, b], &dims, Vec::new())
            }
            Op::Quantized { x, at } => {
                let w = &t.frozen[at];
                let (n, k) = (w.rows(), w.cols());
                let mut v = vec![0.0; n * k];
                w.dequantize_into(&mut v)?;
                // Turned, for `[…, k] · [k, n]`.
                let turned = (0..k * n).map(|i| f64::from(v[i % n * k + i / n]));
                let name = out.name();
                let w = out.b.floats(&name, &[k, n], turned)?;
                let m = int(t.shape(x).numel() / k.max(1))?;
                let flat = out.same(self.of(x)?, &[m, int(k)?])?;
                out.b.product(flat, w)
            }
            Op::Sum(a, axis) => out.b.reduce(self.of(a)?, false, axis),
            Op::Max(a, axis) => out.b.reduce(self.of(a)?, true, axis),
            Op::Min(a, axis) => {
                let a = out.neg(self.of(a)?)?;
                let y = out.b.reduce(a, true, axis)?;
                out.neg(y)
            }
            Op::Mean(a, axis) => self.mean(self.of(a)?, t.shape(a).dims()[axis], axis, out),
            Op::SumAll(a) => {
                let n = t.shape(a).numel();
                let a = out.b.reshape(self.of(a)?, &[int(n)?])?;
                out.b.reduce(a, false, 0)
            }
            Op::MeanAll(a) => {
                let n = t.shape(a).numel();
                let a = out.b.reshape(self.of(a)?, &[int(n)?])?;
                self.mean(a, n, 0, out)
            }
            Op::LogSumExp(a, axis) => out.log_sum(self.of(a)?, axis),
            Op::Var(a, axis) => {
                let a = self.of(a)?;
                let mut kept = out.b.dims(a);
                kept[axis] = 1;
                let attrs = vec![
                    attr("axes", AttrValueBuf::Ints(vec![int(axis)?])),
                    attr("correction", AttrValueBuf::Int(1)),
                ];
                out.b.call("variance", &[a], &kept, attrs)
            }
            Op::Softmax(a, axis) => out.along("softmax", self.of(a)?, axis, None),
            Op::LogSoftmax(a, axis) => out.along("log_softmax", self.of(a)?, axis, None),
            Op::CumSum(a, axis) => out.along("cumsum", self.of(a)?, axis, None),
            Op::LogCumSumExp(a, axis) => {
                let n = t.shape(a).dims()[axis];
                if n.checked_mul(n).is_none_or(|n| n > MOST) {
                    return Err(BIG);
                }
                // Of each place, those up to it and −∞ for the rest.
                let mut pads = vec![0; 2 * dims.len()];
                pads[2 * axis + 1] = 1;
                let a = out.pad(self.of(a)?, &pads, f64::NEG_INFINITY)?;
                let at = (0..n).flat_map(|i| (0..n).map(move |j| if j <= i { j } else { n }));
                let at = out.places(&[n, n], at)?;
                let a = out.take(a, at, axis)?;
                out.log_sum(a, axis + 1)
            }
            Op::Copy(a) => Ok(self.of(a)?),
            Op::Permute(a, perm) => {
                let perm = perm[..dims.len()].iter().map(|&p| int(p));
                let perm = perm.collect::<Result<Vec<_>>>()?;
                out.b.permute(self.of(a)?, &perm)
            }
            Op::Expand(a) => {
                let a = out.ranked(self.of(a)?, dims.len())?;
                if out.b.dims(a) == dims {
                    return Ok(a);
                }
                out.b
                    .op(Opcode::EXPAND, &[a], DType::F32, &dims, Vec::new())
            }
            Op::Narrow { a, axis, start } => {
                let a = self.of(a)?;
                let mut from = vec![0; dims.len()];
                from[axis] = int(start)?;
                let to: Vec<i64> = dims.iter().zip(&from).map(|(d, f)| d + f).collect();
                out.cut(a, &from, &to)
            }
            Op::Cat { links, len, axis } => {
                let parts = t.links[links..links + len].iter().map(|&a| self.of(a));
                self.cat(parts.collect::<Result<_>>()?, axis, out)
            }
            Op::IndexSelect { table, ids } => {
                let at = match self.rows.iter().find(|r| r.0 == i) {
                    Some(r) => r.1,
                    None => {
                        let n = t.ids[ids];
                        out.places(&[n], t.ids[ids + 1..=ids + n].iter().copied())?
                    }
                };
                out.take(self.of(table)?, at, 0)
            }
            Op::CrossEntropy { logits, ids } => {
                let (n, k) = (t.ids[ids], t.shape(logits).dims()[1]);
                let p = out.along("log_softmax", self.of(logits)?, 1, None)?;
                let p = out.b.reshape(p, &[int(n * k)?])?;
                let at = match self.rows.iter().find(|r| r.0 == i) {
                    Some(r) => {
                        let from = out.places(&[n], (0..n).map(|r| r * k))?;
                        out.b.two(Opcode::ADD, r.1, from)?
                    }
                    None => {
                        let ids = t.ids[ids + 1..=ids + n].iter().enumerate();
                        out.places(&[n], ids.map(|(r, c)| r * k + c))?
                    }
                };
                let p = out.take(p, at, 0)?;
                let p = self.mean(p, n, 0, out)?;
                out.neg(p)
            }
            Op::LayerNorm(a, eps) => {
                let d = *dims.last().ok_or(bad("layer_norm needs a dimension"))?;
                let ones = out.b.constant(1.0, &[d])?;
                let attrs = vec![
                    attr("axis", AttrValueBuf::Int(-1)),
                    attr("epsilon", AttrValueBuf::Float(eps.to_f64())),
                ];
                out.b.call("layer_norm", &[self.of(a)?, ones], &dims, attrs)
            }
            Op::BatchNorm {
                x, gamma, beta, at, ..
            } => {
                let c = t.shape(x).dims()[1];
                let mut each = vec![1; dims.len()];
                each[1] = c;
                let wide = each.iter().map(|&d| int(d)).collect::<Result<Vec<_>>>()?;
                let (mean, inv) = t.consts[at..at + 2 * c].split_at(c);
                let (mean, inv) = if self.aim == Aim::Ask {
                    self.running(gamma, mean, inv, t.consts[at + 2 * c], &wide, out)?
                } else {
                    (self.table(mean, &each, out)?, self.table(inv, &each, out)?)
                };
                let x = out.b.less(self.of(x)?, mean)?;
                let x = out.b.two(Opcode::MUL, x, inv)?;
                let g = out.same(self.of(gamma)?, &wide)?;
                let x = out.b.two(Opcode::MUL, x, g)?;
                let b = out.same(self.of(beta)?, &wide)?;
                out.b.two(Opcode::ADD, x, b)
            }
            Op::Conv2d(x, w, p) => {
                let (ph, pw) = (int(p.padding.0)?, int(p.padding.1)?);
                out.conv(self.of(x)?, self.of(w)?, p, [ph, ph, pw, pw], &dims)
            }
            Op::ConvT(x, w, p) => out.conv_back(self.of(x)?, self.of(w)?, p, &dims),
            Op::Conv3d(x, w, p) => out.conv3(self.of(x)?, self.of(w)?, p, &dims),
            Op::MaxPool(a, _, p) | Op::MaxPoolBy(a, p) => out.pool(self.of(a)?, p, &dims, true),
            Op::AvgPool(a, p) => out.pool(self.of(a)?, p, &dims, false),
            Op::Gather { a, at } => {
                let n = t.shape(a).numel();
                let a = out.b.reshape(self.of(a)?, &[int(n)?])?;
                let s = t.shape(i);
                let at = out.places(&[s.numel()], t.ids[at..at + s.numel()].iter().copied())?;
                out.take(a, at, 0)
            }
            Op::Scatter { a, src, at, add } => {
                let (n, k) = (t.shape(a).numel(), t.shape(src).numel());
                let to = &t.ids[at..at + k];
                let a = out.b.reshape(self.of(a)?, &[int(n)?])?;
                if add {
                    let src = out.b.reshape(self.of(src)?, &[int(k)?, 1])?;
                    let sum = out.sums(src, to, n, false)?;
                    let sum = out.b.reshape(sum, &[int(n)?])?;
                    return out.b.two(Opcode::ADD, a, sum);
                }
                let src = out.b.reshape(self.of(src)?, &[int(k)?])?;
                let at = out.places(&[k], to.iter().copied())?;
                let attrs = vec![attr("axis", AttrValueBuf::Int(0))];
                let flat = [int(n)?];
                out.b
                    .op(Opcode::SCATTER, &[a, at, src], DType::F32, &flat, attrs)
            }
            Op::Where { c, x, y } => {
                let c = out.ranked(self.of(c)?, dims.len())?;
                let x = out.ranked(self.of(x)?, dims.len())?;
                let y = out.ranked(self.of(y)?, dims.len())?;
                let zero = out.number(0.0, c)?;
                let no = out.b.two(Opcode::CMPEQ, c, zero)?;
                out.b.choose(no, y, x)
            }
            Op::Aggregate { x, w, at, e, heads } => {
                let from = out.places(&[e], t.ids[at..at + e].iter().copied())?;
                let mut v = out.take(self.of(x)?, from, 0)?;
                if w != usize::MAX {
                    let (e, h) = (int(e)?, int(heads)?);
                    let f = t.shape(x).dims()[1];
                    v = out.b.reshape(v, &[e, h, int(f / heads.max(1))?])?;
                    let w = out.b.reshape(self.of(w)?, &[e, h, 1])?;
                    v = out.b.two(Opcode::MUL, v, w)?;
                    v = out.b.reshape(v, &[e, int(f)?])?;
                }
                out.sums(v, &t.ids[at + e..at + 2 * e], t.shape(i).dims()[0], false)
            }
            Op::SegmentSum { v, at, e } => {
                let to = &t.ids[at..at + e];
                out.sums(self.of(v)?, to, t.shape(i).dims()[0], false)
            }
            Op::SegmentMax { v, at, e } => {
                let to = &t.ids[at..at + e];
                out.sums(self.of(v)?, to, t.shape(i).dims()[0], true)
            }
            Op::Checkpoint { f, at, n } => {
                let given = &t.ids[at..at + n];
                let inputs: Vec<Var> = given.iter().map(|&i| Var(i)).collect();
                let mut sub = Tape::new();
                let y = t.run_sub(&mut sub, f, &inputs, false, &mut Default::default())?;
                let mut s = Scribe::new(&sub);
                for (k, &g) in given.iter().enumerate() {
                    s.at[k] = Some(self.of(g)?);
                }
                s.write(y.0, out)?;
                s.of(y.0)
            }
            _ => Err(NO_FORM),
        }
    }

    fn table(&self, v: &[T], dims: &[usize], out: &mut Out) -> Result<V> {
        let name = out.name();
        out.b.floats(&name, dims, v.iter().map(|v| v.to_f64()))
    }

    fn mean(&self, a: V, n: usize, axis: usize, out: &mut Out) -> Result<V> {
        let s = out.b.reduce(a, false, axis)?;
        #[allow(clippy::cast_precision_loss)]
        out.scale(s, 1.0 / n as f64)
    }

    /// `parts` one after another along `axis`, joined two by two.
    fn cat(&self, mut parts: Vec<V>, axis: usize, out: &mut Out) -> Result<V> {
        while parts.len() > 1 {
            let mut next = Vec::with_capacity(parts.len().div_ceil(2));
            for two in parts.chunks(2) {
                let &[a, b] = two else {
                    next.extend_from_slice(two);
                    continue;
                };
                let (n, m) = (out.b.dims(a)[axis], out.b.dims(b)[axis]);
                let mut pads = vec![0; 2 * out.b.dims(a).len()];
                pads[2 * axis + 1] = m;
                let a = out.pad(a, &pads, 0.0)?;
                pads[2 * axis + 1] = 0;
                pads[2 * axis] = n;
                let b = out.pad(b, &pads, 0.0)?;
                next.push(out.b.two(Opcode::ADD, a, b)?);
            }
            parts = next;
        }
        parts.first().copied().ok_or(StatError::EmptyInput)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::map::Map;
    use crate::model::{Feed, Model};
    use crate::random::Rng;
    use crate::tensor::{Conv1d, Tensor};

    /// What a file of `f` answers, next to what the tape did.
    fn same<T: Float>(
        name: &str,
        shapes: &[&[usize]],
        f: impl FnOnce(&mut Tape<T>, &[Var]) -> Result<Vec<Var>>,
    ) -> Result<()> {
        let mut rng = Rng::seed_from_u64(7);
        let mut tape = Tape::<T>::new();
        let mut xs = Vec::new();
        let mut fed: Vec<Vec<f32>> = Vec::new();
        for s in shapes {
            let t = Tensor::<f32>::randn(s, &mut rng)?;
            let v: Vec<T> = t
                .data()
                .iter()
                .map(|&v| T::from_f64(f64::from(v)))
                .collect();
            xs.push(tape.input_slice(s, &v)?);
            fed.push(t.data().to_vec());
        }
        let ys = f(&mut tape, &xs)?;
        let mut r = Recorded::new();
        for (i, &x) in xs.iter().enumerate() {
            r = r.input(&format!("x{i}"), x);
        }
        for (i, &y) in ys.iter().enumerate() {
            r = r.output(&format!("y{i}"), y);
        }
        let model = Model::from_map(Map::from_bytes(&r.to_mim(&tape)?)?)?;
        let mut run = model.session()?;
        let names: Vec<String> = (0..xs.len()).map(|i| format!("x{i}")).collect();
        let feeds: Vec<(&str, Feed<'_>)> = names
            .iter()
            .zip(&fed)
            .zip(shapes)
            .map(|((n, v), s)| (n.as_str(), Feed::Floats(v, s)))
            .collect();
        run.run(&feeds)?;
        for (i, &y) in ys.iter().enumerate() {
            let got = run.floats(&format!("y{i}"))?;
            let want = tape.value(y)?.data();
            assert_eq!(got.len(), want.len(), "{name} {i}");
            for (k, (g, w)) in got.iter().zip(want).enumerate() {
                let (g, w) = (f64::from(*g), w.to_f64());
                assert!(
                    (g - w).abs() <= 2e-5 * (1.0 + w.abs()) || g == w || g.is_nan() && w.is_nan(),
                    "{name}: output {i} at {k} is {g}, not {w}"
                );
            }
        }
        Ok(())
    }

    fn ok(r: Result<()>) {
        if let Err(e) = r {
            panic!("{e}");
        }
    }

    type Unary = fn(&mut Tape<f32>, Var) -> Result<Var>;

    #[test]
    fn a_file_answers_as_elementwise_functions_do() {
        ok(same::<f32>("unary", &[&[3, 5]], |t, x| {
            let x = x[0];
            let up = t.softplus(x)?;
            let fs: Vec<Unary> = vec![
                Tape::neg,
                Tape::abs,
                Tape::exp,
                Tape::expm1,
                Tape::sin,
                Tape::cos,
                Tape::tanh,
                Tape::sigmoid,
                Tape::relu,
                Tape::relu6,
                Tape::gelu,
                Tape::silu,
                Tape::erf,
                Tape::square,
                Tape::softplus,
                Tape::exp2,
                |t, x| t.leaky_relu(x, 0.1),
                |t, x| t.scale(x, 3.0),
                |t, x| t.shift(x, -2.0),
            ];
            let mut out = Vec::new();
            for f in fs {
                out.push(f(t, x)?);
            }
            let fs: Vec<Unary> = vec![
                Tape::ln,
                Tape::ln1p,
                Tape::log2,
                Tape::sqrt,
                Tape::recip,
                |t, x| t.powf(x, 1.7),
            ];
            for f in fs {
                out.push(f(t, up)?);
            }
            Ok(out)
        }));
        ok(same::<f64>(
            "binary",
            &[&[2, 3, 4], &[3, 1], &[4]],
            |t, x| {
                let (a, b, c) = (x[0], x[1], x[2]);
                let up = t.softplus(a)?;
                Ok(vec![
                    t.add(a, b)?,
                    t.sub(b, a)?,
                    t.mul(a, c)?,
                    t.div(a, b)?,
                    t.maximum(a, c)?,
                    t.minimum(a, b)?,
                    t.pow(up, b)?,
                    t.fmod(a, b)?,
                    t.less(a, b)?,
                    t.greater(a, c)?,
                    t.equal(a, a)?,
                    t.where_(b, a, c)?,
                ])
            },
        ));
    }

    #[test]
    fn a_file_answers_as_reductions_and_views_do() {
        ok(same::<f32>("reductions", &[&[2, 5, 3]], |t, x| {
            let x = x[0];
            let few = t.narrow(x, 1, 1, 3)?;
            let turned = t.permute(x, &[2, 0, 1])?;
            let low = t.narrow(x, 2, 0, 1)?;
            Ok(vec![
                t.sum(x, 1, true)?,
                t.sum(x, 0, false)?,
                t.mean(x, 2, false)?,
                t.max(x, 1, false)?,
                t.min(x, 1, true)?,
                t.var(x, 1, false)?,
                t.logsumexp(x, 1, false)?,
                t.sum_all(x)?,
                t.mean_all(x)?,
                t.softmax(x, 1)?,
                t.log_softmax(x, 2)?,
                t.cumsum(x, 1)?,
                t.logcumsumexp(x, 1)?,
                t.cat(&[few, x, x], 1)?,
                t.reshape(turned, &[6, 5])?,
                t.expand(low, &[4, 2, 5, 3])?,
                t.layer_norm(x, 1e-5)?,
                few,
                x,
            ])
        }));
        ok(same::<f64>("places", &[&[4, 3], &[2, 3]], |t, x| {
            let (a, b) = (x[0], x[1]);
            let at = t.input_slice(&[2, 3], &[0.0, 3.0, 1.0, 2.0, 3.0, 1.0])?;
            let flat = t.narrow(b, 0, 0, 1)?;
            let flat = t.reshape(flat, &[3, 1])?;
            Ok(vec![
                t.gather(a, 0, at)?,
                t.scatter(a, 0, at, b)?,
                t.scatter_add(a, 0, at, b)?,
                t.index_select(a, &[2, 0, 2])?,
                t.cross_entropy(a, &[0, 2, 1, 1])?,
                t.aggregate(a, None, &[0, 1, 2, 3, 0], &[1, 1, 1, 0, 2], 4)?,
                t.aggregate(a, Some(flat), &[3, 1, 2], &[0, 2, 2], 3)?,
                t.segment_sum(a, &[1, 1, 0, 1], 3)?,
                t.checkpoint(|t, v| t.mul(v[0], v[0]), &[a])?,
            ])
        }));
    }

    #[test]
    fn a_file_answers_as_convolutions_do() {
        let p = |s, p, d, groups| Conv2d {
            stride: (s, 1),
            padding: (p, 2),
            dilation: (1, d),
            groups,
        };
        let pool = |k, s, p| Pool2d {
            kernel: (k, 2),
            stride: (s, 2),
            padding: (p, 0),
        };
        ok(same::<f32>(
            "pictures",
            &[&[2, 4, 7, 9], &[6, 2, 3, 2], &[4, 3, 3, 4]],
            |t, x| {
                let batch = (&[0.5, -1.0, 0.0, 2.0][..], &[1.0, 2.0, 0.5, 0.1][..]);
                let g = t.input_slice(&[4], &[1.0, 2.0, 3.0, -1.0])?;
                let b = t.input_slice(&[4], &[0.0, 1.0, 0.5, 0.0])?;
                Ok(vec![
                    t.conv2d(x[0], x[1], p(2, 1, 2, 2))?,
                    t.conv_transpose2d(x[0], x[2], p(2, 1, 1, 1), (1, 0))?,
                    t.conv_transpose2d(x[0], x[2], p(1, 2, 2, 1), (0, 0))?,
                    t.conv_transpose2d(x[0], x[2], p(3, 3, 1, 1), (0, 0))?,
                    t.max_pool2d(x[0], pool(2, 2, 0))?,
                    t.max_pool2d(x[0], pool(3, 2, 1))?,
                    t.avg_pool2d(x[0], pool(2, 2, 0))?,
                    t.avg_pool2d(x[0], pool(3, 1, 1))?,
                    t.batch_norm(x[0], g, b, 1e-5, Some(batch), &mut [])?,
                ])
            },
        ));
        ok(same::<f64>(
            "lines and boxes",
            &[&[2, 4, 9], &[3, 4, 3], &[1, 2, 5, 6, 4], &[4, 1, 2, 3, 2]],
            |t, x| {
                let box_ = Conv3d {
                    stride: (2, 1, 1),
                    padding: (1, 0, 1),
                    dilation: (2, 2, 1),
                    groups: 2,
                };
                Ok(vec![
                    t.conv1d(x[0], x[1], Conv1d::new(2, 1))?,
                    t.conv3d(x[2], x[3], box_)?,
                ])
            },
        ));
    }

    #[test]
    fn a_language_model_takes_its_tokens() {
        ok((|| {
            let mut tape = Tape::<f32>::new();
            let mut rng = Rng::seed_from_u64(1);
            let words = crate::nn::Embedding::new(&mut tape, 11, 8, &mut rng)?;
            let mut block = crate::nn::DecoderBlock::gpt2(&mut tape, 8, 2, &mut rng)?;
            let mut run = |tape: &mut Tape<f32>, ids: &[usize]| -> Result<(Var, Var)> {
                let e = words.lookup(tape, ids)?;
                let x = tape.reshape(e, &[1, ids.len(), 8])?;
                let y = block.step(tape, x, None)?;
                let y = tape.reshape(y, &[ids.len(), 8])?;
                let head = tape.transpose(words.weight, 0, 1)?;
                Ok((e, tape.matmul(y, head)?))
            };
            let (e, y) = run(&mut tape, &[1, 2, 3, 4])?;
            let bytes = Recorded::new()
                .rows("tokens", e)
                .output("logits", y)
                .params("", &[("words", words.weight)])
                .to_mim(&tape)?;
            let model = Model::from_map(Map::from_bytes(&bytes)?)?;
            let mut file = model.session()?;
            file.run(&[("tokens", Feed::Ints(&[9, 0, 5, 9], &[4]))])?;
            tape.reset();
            let (_, y) = run(&mut tape, &[9, 0, 5, 9])?;
            for (a, b) in file.floats("logits")?.iter().zip(tape.value(y)?.data()) {
                assert!((a - b).abs() < 1e-4 * (1.0 + b.abs()), "{a} {b}");
            }
            Ok(())
        })());
    }

    #[test]
    fn says_what_a_graph_cannot_hold() {
        ok((|| {
            let mut t = Tape::<f64>::new();
            let x = t.input_slice(&[2, 2], &[2.0, 0.5, 0.5, 1.0])?;
            let eye = t.input_slice(&[2, 2], &[4.0, 0.0, 0.0, 9.0])?;
            let y = t.cholesky(x)?;
            let r = Recorded::new().input("x", x).output("y", y).to_mim(&t);
            assert!(matches!(r, Err(StatError::Unsupported(_))));
            // One of a value that no input affects is a constant.
            let root = t.cholesky(eye)?;
            let z = t.matmul(x, root)?;
            let bytes = Recorded::new().input("x", x).output("z", z).to_mim(&t)?;
            let model = Model::from_map(Map::from_bytes(&bytes)?)?;
            let mut run = model.session()?;
            run.run(&[("x", Feed::Floats(&[1.0, 2.0, 3.0, 4.0], &[2, 2]))])?;
            assert_eq!(run.floats("z")?, [2.0, 6.0, 6.0, 12.0]);
            Ok(())
        })());
    }
}
