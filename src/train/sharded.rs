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

//! Training a network over several devices (Go mimir's `train.Sharded` and its
//! rules in `nn`).

use crate::engine::{Dims, Engine, Lazy, Mesh, MeshStep, Spec};
use crate::error::{Result, StatError};
use crate::map::Map;
use crate::model::{Feed, Model, Recorded};
use crate::nn::optim::{Kept, Optimizer, RATES};
use crate::nn::{
    DecoderBlock, FeedForward, GatedMlp, LayerState, Linear, Mlp, Module, MultiheadAttention,
    SelfAttention, TransformerBlock,
};
use crate::tensor::{Norm, Tape, Var};
use std::collections::HashMap;

fn bad<T>(what: &'static str) -> Result<T> {
    Err(StatError::InvalidParameter(what))
}

/// How the parameters of a network lie on the devices of a [`Mesh`]: whole on
/// every one, unless told otherwise.
#[derive(Clone, Debug, Default)]
pub struct Layouts {
    of: HashMap<Var, Spec>,
    rest: Option<String>,
}

impl Layouts {
    /// Every parameter whole on every device: with a batch that is split,
    /// data parallelism.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Parameter `p` as `spec` says.
    #[must_use]
    pub fn put(mut self, p: Var, spec: Spec) -> Self {
        self.of.insert(p, spec);
        self
    }

    /// Splits every parameter without a layout of its own over `axis`, along
    /// its first dimension that divides evenly, as fully sharded data
    /// parallelism and `ZeRO-3` do: no device holds the whole network, nor
    /// what the optimizer keeps of it.
    #[must_use]
    pub fn fully_sharded(mut self, axis: &str) -> Self {
        self.rest = Some(axis.to_owned());
        self
    }

    /// Megatron-LM's tensor parallelism over `axis` of `mesh` for `layers`:
    /// each device has some of the heads of an attention and some of the
    /// hidden features of a feed-forward layer, and only the results are added
    /// up. A layer whose heads or features do not divide evenly stays whole.
    #[must_use]
    pub fn tensor_parallel(mut self, mesh: &Mesh, axis: &str, layers: &[&dyn Divisible]) -> Self {
        let n = mesh.size(axis);
        let mut put = |parts: u64, into: &[&Linear], out: &Linear| {
            if n < 2 || !parts.is_multiple_of(n as u64) {
                return;
            }
            for l in into {
                self.of.insert(l.weight, Spec::over(&["", axis]));
                if let Some(b) = l.bias {
                    self.of.insert(b, Spec::over(&[axis]));
                }
            }
            self.of.insert(out.weight, Spec::over(&[axis]));
        };
        for l in layers {
            l.divide(&mut put);
        }
        self
    }

    fn spec(&self, mesh: &Mesh, p: Var, shape: &[usize]) -> Spec {
        match (self.of.get(&p), &self.rest) {
            (Some(s), _) => s.clone(),
            (None, Some(axis)) => mesh.fully_shard(axis, shape),
            _ => Spec::whole(),
        }
    }
}

/// A layer that [`Layouts::tensor_parallel`] can divide.
pub trait Divisible {
    /// Calls `put` for every set of linear layers that share their features:
    /// how many parts these have (heads, or single features), the layers that
    /// make them, and the one that takes them.
    fn divide(&self, put: &mut dyn FnMut(u64, &[&Linear], &Linear));
}

/// The features a layer makes.
fn width(l: &Linear) -> u64 {
    l.features().1 as u64
}

impl Divisible for Mlp {
    fn divide(&self, put: &mut dyn FnMut(u64, &[&Linear], &Linear)) {
        put(width(&self.up), &[&self.up], &self.down);
    }
}

impl Divisible for GatedMlp {
    fn divide(&self, put: &mut dyn FnMut(u64, &[&Linear], &Linear)) {
        put(width(&self.up), &[&self.gate, &self.up], &self.down);
    }
}

impl Divisible for SelfAttention {
    fn divide(&self, put: &mut dyn FnMut(u64, &[&Linear], &Linear)) {
        put(
            self.groups() as u64,
            &[&self.q, &self.k, &self.v],
            &self.out,
        );
    }
}

impl Divisible for MultiheadAttention {
    fn divide(&self, put: &mut dyn FnMut(u64, &[&Linear], &Linear)) {
        put(self.heads() as u64, &[&self.q, &self.k, &self.v], &self.out);
    }
}

impl Divisible for DecoderBlock {
    fn divide(&self, put: &mut dyn FnMut(u64, &[&Linear], &Linear)) {
        self.attn.divide(put);
        match &self.ff {
            FeedForward::Plain(m) => m.divide(put),
            FeedForward::Gated(m) => m.divide(put),
        }
    }
}

impl Divisible for TransformerBlock {
    fn divide(&self, put: &mut dyn FnMut(u64, &[&Linear], &Linear)) {
        self.attn.divide(put);
        put(width(&self.ff1), &[&self.ff1], &self.ff2);
    }
}

/// A parameter on the devices.
struct Param {
    of: Var,
    name: String,
    shape: Vec<usize>,
    at: Kept,
}

/// The graph of a step for inputs of some shapes.
struct Plan {
    model: Model,
    shapes: Vec<Dims>,
    /// Of every input of whole numbers, how many there are to choose from.
    most: Vec<Option<usize>>,
    /// The batch normalizations that learn, in the order of the last outputs,
    /// each with the number of its averages.
    norms: Vec<(usize, Norm)>,
    made: Option<Made>,
}

/// What the steps do to the running averages of a batch normalization: they
/// become `keep` times what they were, and `add`.
struct Averages {
    gamma: Var,
    keep: f64,
    /// The means, then the variances.
    add: Vec<f64>,
}

/// A step that ran, and runs again with other numbers.
struct Made {
    ins: Vec<Lazy>,
    rates: [Lazy; RATES],
    loss: Lazy,
    norm: Option<Lazy>,
    /// The mean and variance of the batch by batch normalization.
    stats: Vec<[Lazy; 2]>,
    step: MeshStep,
}

/// Trains a network over the devices of a [`Mesh`], in the manner of
/// `jax.sharding`: the parameters lie on them as [`Layouts`] says, a batch is
/// split over the axis of the mesh that is named `data`, if it has one, and
/// every parameter is updated where its parts are.
///
/// It takes the network from what a tape recorded: run it once on a batch with
/// its loss, and name the inputs. The steps are those that the tape and the
/// optimizer would take, on batches of that shape; [`also`](Self::also) adds
/// another shape. Masks of dropout would be those of that one run, so turn
/// dropout off. Batch normalization goes by the mean and variance of the whole
/// batch, over all devices, and [`give_back_states`](Self::give_back_states)
/// brings its running averages up to date. What one network gains from more cores it has on a
/// tape already, so this is for several GPUs ([`Mesh::on`]), and for networks
/// that one device has no room for.
///
/// ```
/// use mimir::engine::Mesh;
/// use mimir::model::{Feed, Recorded};
/// use mimir::nn::{optim::Optimizer, Activation, Mlp, Module};
/// use mimir::random::Rng;
/// use mimir::tensor::Tape;
/// use mimir::train::{Layouts, Sharded};
///
/// let mut tape = Tape::new();
/// let mut net = Mlp::new(&mut tape, 2, 16, Activation::Tanh, &mut Rng::seed_from_u64(1))?;
/// let (x, y) = ([0., 0., 0., 1., 1., 0., 1., 1.], [0, 1, 1, 0]);
///
/// // One run on the tape, to tell what a step computes.
/// let input = tape.input_slice(&[4, 2], &x)?;
/// let logits = net.forward(&mut tape, input)?;
/// let loss = tape.cross_entropy(logits, &[0; 4])?;
/// let step = Recorded::new().input("x", input).classes("y", loss).output("loss", loss);
///
/// let mesh = Mesh::new(&[2, 2], &["data", "model"])?;
/// let how = Layouts::new().tensor_parallel(&mesh, "model", &[&net]);
/// let mut opt = Optimizer::adam(0.05);
/// let mut all = Sharded::new(mesh, &tape, &step, &opt, &how)?;
/// let mut last = 1.0;
/// for _ in 0..200 {
///     last = all.step(&[("x", Feed::Floats(&x, &[4, 2])), ("y", Feed::Ints(&y, &[4]))])?;
/// }
/// assert!(last < 0.05);
/// // The network as it is now, and the optimizer with it.
/// all.give_back(&mut tape, &mut opt)?;
/// # Ok::<(), mimir::StatError>(())
/// ```
pub struct Sharded {
    mesh: Mesh,
    opt: Optimizer<f32>,
    params: Vec<Param>,
    plans: Vec<Plan>,
    averages: Vec<Averages>,
    /// The mean or variance of a batch.
    stat: Vec<f32>,
    /// Whether no step was taken yet.
    first: bool,
}

impl std::fmt::Debug for Sharded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sharded")
            .field("mesh", &self.mesh)
            .field("params", &self.params.len())
            .field("steps", &self.opt.steps())
            .finish_non_exhaustive()
    }
}

impl Sharded {
    /// Puts the trainable parameters of `tape` on `mesh`, each as `layouts`
    /// says, with what `opt` keeps of it, to take the steps that `net` tells:
    /// its first output is the loss.
    ///
    /// # Errors
    ///
    /// Those of [`Recorded::to_mim`], and [`StatError::InvalidParameter`] if a
    /// parameter does not split as told.
    pub fn new(
        mesh: Mesh,
        tape: &Tape<f32>,
        net: &Recorded,
        opt: &Optimizer<f32>,
        layouts: &Layouts,
    ) -> Result<Self> {
        let mut s = Self {
            mesh,
            opt: opt.clone(),
            params: Vec::new(),
            plans: Vec::new(),
            averages: Vec::new(),
            stat: Vec::new(),
            first: true,
        };
        for p in tape.params().filter(|&p| tape.is_trainable(p)) {
            let t = tape.value(p)?;
            let spec = layouts.spec(&s.mesh, p, t.dims());
            let (kept, fresh) = opt.kept(p.index(), t.data().len());
            let mut put = |v: &[f32]| s.mesh.shard(v, t.dims(), &spec);
            let w = put(t.data())?;
            let mut kept = kept.iter().map(|v| put(v));
            let at = Kept {
                w,
                m: kept.next().transpose()?,
                v: kept.next().transpose()?,
                fresh,
            };
            s.params.push(Param {
                of: p,
                name: format!("sharded.{}", p.index()),
                shape: t.dims().to_vec(),
                at,
            });
        }
        s.also(tape, net)?;
        Ok(s)
    }

    /// Takes steps on batches of another shape too: those of `net`, which
    /// recorded the same network.
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new).
    pub fn also(&mut self, tape: &Tape<f32>, net: &Recorded) -> Result<()> {
        let names: Vec<_> = self.params.iter().map(|p| (&p.name, p.of)).collect();
        let (bytes, norms) = net.renamed(&names).step_of(tape)?;
        let model = Model::from_map(Map::from_bytes(&bytes)?)?;
        let shapes = model.inputs().iter().map(|i| {
            let size = |d: &crate::model::Dim| match d {
                crate::model::Dim::Size(n) => *n,
                crate::model::Dim::Symbol { .. } => 0,
            };
            Dims::new(&i.shape.iter().map(size).collect::<Vec<_>>())
        });
        let choices = net.choices(tape);
        let most = model.inputs().iter().map(|i| {
            let of = choices.iter().find(|c| c.0 == i.name);
            of.map(|c| c.1)
        });
        let norms = norms.into_iter().map(|n| {
            let known = self.averages.iter().position(|a| a.gamma == n.gamma);
            let i = known.unwrap_or_else(|| {
                self.averages.push(Averages {
                    gamma: n.gamma,
                    keep: 1.0,
                    add: vec![0.0; 2 * n.channels],
                });
                self.averages.len() - 1
            });
            self.stat.resize(self.stat.len().max(n.channels), 0.0);
            (i, n)
        });
        self.plans.push(Plan {
            norms: norms.collect(),
            shapes: shapes.collect::<Result<_>>()?,
            most: most.collect(),
            model,
            made: None,
        });
        Ok(())
    }

    /// Takes a step on a batch, given by the names of the inputs, and returns
    /// its loss before the step.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if an input is missing, of another type
    /// or of a shape that was not recorded, if it names a row or a class that
    /// there is not, or if the optimizer's settings are wrong; [`StatError::NaNInput`] if it clips gradients that are not
    /// finite. The parameters are then as before. If a device fails, they are
    /// lost.
    pub fn step(&mut self, inputs: &[(&str, Feed<'_>)]) -> Result<f64> {
        let fits = |p: &Plan| -> Option<Vec<usize>> {
            let all = p.model.inputs().iter().zip(&p.shapes);
            let at = all.map(|(info, shape)| {
                let i = inputs.iter().position(|x| x.0 == info.name)?;
                (inputs[i].1.shape() == shape.as_slice()).then_some(i)
            });
            at.collect::<Option<Vec<_>>>()
                .filter(|at| at.len() == inputs.len())
        };
        let found = self.plans.iter().enumerate();
        let Some((i, order)) = found.filter_map(|(i, p)| Some((i, fits(p)?))).next() else {
            return bad("no step was recorded for inputs of these names and shapes");
        };
        let inputs: Vec<_> = order.iter().map(|&i| inputs[i].1).collect();
        let all = self.plans[i].shapes.iter().zip(&self.plans[i].most);
        for (x, (shape, most)) in inputs.iter().zip(all) {
            let (fits, n) = match (*x, *most) {
                (Feed::Floats(v, _), None) => (true, v.len()),
                (Feed::Ints(v, _), Some(most)) => {
                    let known = |&x: &i32| usize::try_from(x).is_ok_and(|x| x < most);
                    (v.iter().all(known), v.len())
                }
                _ => return bad("an input has the wrong type"),
            };
            if !fits {
                return bad("there is no such row or class");
            }
            if n != shape.numel() {
                return Err(StatError::DimensionMismatch {
                    expected: shape.numel(),
                    found: n,
                });
            }
        }
        let was = self.opt.count();
        let rates = self.opt.rates(self.first)?;
        let r = self.run(i, &inputs, &rates);
        match r {
            Ok(_) => self.first = false,
            Err(_) => self.opt.undo(was),
        }
        r
    }

    fn run(&mut self, i: usize, inputs: &[Feed<'_>], rates: &[f32; RATES]) -> Result<f64> {
        let mesh = &mut self.mesh;
        if let Some(made) = &mut self.plans[i].made {
            for (&t, x) in made.ins.iter().zip(inputs) {
                match *x {
                    Feed::Floats(v, _) => mesh.set(t, v)?,
                    Feed::Ints(v, _) => mesh.set_i32(t, v)?,
                }
            }
            for (&t, &v) in made.rates.iter().zip(rates) {
                mesh.set(t, &[v])?;
            }
            mesh.replay(&mut made.step)?;
        } else {
            let mark = mesh.graph().mark();
            match lay(
                mesh,
                &self.opt,
                &self.params,
                &self.plans[i].model,
                self.plans[i].norms.len(),
                inputs,
                rates,
            ) {
                Ok(made) => self.plans[i].made = Some(made),
                Err(e) => {
                    mesh.graph().release(mark)?;
                    return Err(e);
                }
            }
        }
        let Some(made) = &self.plans[i].made else {
            return Err(StatError::EmptyInput);
        };
        let mut out = [0.0];
        if let Some(norm) = made.norm {
            self.mesh.read_into(norm, &mut out)?;
            if !out[0].is_finite() {
                return Err(StatError::NaNInput);
            }
        }
        self.mesh.read_into(made.loss, &mut out)?;
        for (stats, (i, n)) in made.stats.iter().zip(&self.plans[i].norms) {
            let all = &mut self.averages[*i];
            all.keep *= 1.0 - n.momentum;
            // The variance of a batch is biased, that of the averages not.
            #[allow(clippy::cast_precision_loss)]
            let unbias = n.count as f64 / (n.count - 1) as f64;
            let parts = all.add.chunks_mut(n.channels.max(1));
            for ((&t, k), add) in stats.iter().zip([1.0, unbias]).zip(parts) {
                let stat = &mut self.stat[..n.channels];
                self.mesh.read_into(t, stat)?;
                for (a, &v) in add.iter_mut().zip(stat.iter()) {
                    *a = (1.0 - n.momentum) * *a + n.momentum * k * f64::from(v);
                }
            }
        }
        Ok(f64::from(out[0]))
    }

    /// Writes the parameters back to `tape`, and what the optimizer keeps of
    /// them to `opt`, which then go on as if they had taken the steps.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if `tape` is of another network, or a
    /// device failed.
    pub fn give_back(&mut self, tape: &mut Tape<f32>, opt: &mut Optimizer<f32>) -> Result<()> {
        for p in &self.params {
            if tape.value(p.of)?.dims() != p.shape {
                return bad("the tape is of another network");
            }
        }
        for p in &self.params {
            self.mesh.read_into(p.at.w, tape.param_mut(p.of)?.0)?;
            let kept = [p.at.m, p.at.v].into_iter().flatten();
            let kept = kept
                .map(|t| self.mesh.read(t))
                .collect::<Result<Vec<_>>>()?;
            opt.keep(&self.opt, p.of.index(), kept);
        }
        Ok(())
    }

    /// Brings the running averages of the batch normalizations of `net`, the
    /// network whose run was recorded, to where the steps since the last call
    /// take them.
    pub fn give_back_states(&mut self, net: &mut (impl Module<f32> + ?Sized)) {
        net.states(&mut |s| {
            let LayerState::BatchNorm(b) = s else { return };
            let Some(all) = self.averages.iter_mut().find(|a| a.gamma == b.gamma) else {
                return;
            };
            let (mean, var) = b.running_mut();
            let keep = std::mem::replace(&mut all.keep, 1.0);
            for (r, a) in mean.iter_mut().chain(var).zip(&mut all.add) {
                *r = keep * *r + std::mem::take(a);
            }
        });
    }

    /// Sets the learning rate of the next steps.
    pub fn set_lr(&mut self, lr: f64) {
        self.opt.set_lr(lr);
    }

    /// The devices, which tell their memory and what they sent each other.
    #[must_use]
    pub fn mesh(&self) -> &Mesh {
        &self.mesh
    }
}

/// Lays the graph of a step on the devices and takes it.
fn lay(
    mesh: &mut Mesh,
    opt: &Optimizer<f32>,
    params: &[Param],
    model: &Model,
    norms: usize,
    inputs: &[Feed<'_>],
    rates: &[f32; RATES],
) -> Result<Made> {
    let mut ins = Vec::with_capacity(inputs.len());
    for x in inputs {
        let n = mesh.size("data");
        let rows = x.shape().first().copied().unwrap_or(0);
        let spec = if n > 1 && rows > 0 && rows % n == 0 {
            Spec::over(&["data"])
        } else {
            Spec::whole()
        };
        ins.push(match *x {
            Feed::Floats(v, s) => mesh.shard(v, s, &spec)?,
            Feed::Ints(v, s) => mesh.shard_i32(v, s, &spec)?,
        });
    }
    let mut k = [ins.first().copied().ok_or(StatError::EmptyInput)?; RATES];
    for (k, &v) in k.iter_mut().zip(rates) {
        *k = mesh.shard(&[v], &[], &Spec::whole())?;
    }
    let mut used = vec![false; params.len()];
    let outs = model.lay(mesh, &ins, &mut |name| {
        let i = params.iter().position(|p| p.name == name)?;
        used[i] = true;
        Some(params[i].at.w)
    })?;
    let g = mesh.graph();
    let loss = *outs.first().ok_or(StatError::EmptyInput)?;
    if g.shape(loss)?.numel() != 1 {
        return bad("the first output is one number, the loss");
    }
    let loss = g.reshape(loss, &[])?;
    // As on a tape, a parameter that the loss does not read stays as it is.
    let learns: Vec<Kept> = params
        .iter()
        .zip(used)
        .filter_map(|(p, used)| used.then_some(p.at))
        .collect();
    let d = mesh.grad(loss, &learns.iter().map(|p| p.w).collect::<Vec<_>>())?;
    let g = mesh.graph();
    let (coef, norm) = opt.clipped(g, &d, &k)?;
    let fine = match norm {
        Some(n) => {
            let most = g.scalar(f32::INFINITY)?;
            Some(g.less(n, most)?)
        }
        None => None,
    };
    let keep = |g: &mut Engine, new: Lazy, old: Lazy| match fine {
        Some(fine) => g.select(fine, new, old),
        None => Ok(new),
    };
    for (p, d) in learns.into_iter().zip(d) {
        let g = mesh.graph();
        let d = g.mul(d, coef)?;
        let (w, [m, v]) = opt.lay(g, p, d, &k)?;
        for (old, new) in [(Some(p.w), Some(w)), (p.m, m), (p.v, v)] {
            if let (Some(old), Some(new)) = (old, new) {
                let new = keep(mesh.graph(), new, old)?;
                mesh.assign(old, new)?;
            }
        }
    }
    let mut stats = Vec::with_capacity(norms);
    let moved = outs[outs.len().saturating_sub(2 * norms)..].as_chunks::<2>();
    for two in moved.0 {
        let mut flat = *two;
        for t in &mut flat {
            let g = mesh.graph();
            let n = g.shape(*t)?.numel();
            *t = g.reshape(*t, &[n])?;
        }
        stats.push(flat);
    }
    let targets = std::iter::once(loss).chain(norm);
    let targets: Vec<Lazy> = targets.chain(stats.iter().copied().flatten()).collect();
    Ok(Made {
        step: mesh.record(&targets)?,
        ins,
        rates: k,
        loss,
        norm,
        stats,
    })
}
