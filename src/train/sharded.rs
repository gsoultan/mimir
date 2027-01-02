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

use crate::engine::{Dims, Lazy, Mesh, MeshStep, Spec};
use crate::error::{Result, StatError};
use crate::map::Map;
use crate::model::{Feed, Model, Recorded};
use crate::nn::optim::{Kept, Optimizer, RATES};
use crate::nn::{
    DecoderBlock, FeedForward, GatedMlp, LayerState, Linear, Mlp, Module, MultiheadAttention,
    SelfAttention, TransformerBlock,
};
use crate::tensor::{Aim, Fixed, Norm, Tape, Var};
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
    spec: Spec,
    at: Kept,
    /// The optimizer that moves it.
    by: usize,
}

/// A recorded pass over inputs of some shapes.
struct Plan {
    model: Model,
    shapes: Vec<Dims>,
    /// Of every input of whole numbers, how many there are to choose from.
    most: Vec<Option<usize>>,
    /// The batch normalizations that learn, in the order of the last outputs,
    /// each with the number of its averages.
    norms: Vec<(usize, Norm)>,
    /// The share of values that each mask of dropout drops. The masks are the
    /// inputs after the network's own.
    masks: Vec<f64>,
    /// The batch normalizations that go by running averages, which are the
    /// inputs after the network's own, each with the number of its averages.
    fixed: Vec<(usize, Fixed)>,
    /// The parameters that the first output reads.
    used: Vec<bool>,
    /// A whole step, a part of one, and a pass for its statistics or answers.
    whole: Option<Made>,
    part: Option<Made>,
    pass: Option<Made>,
}

/// What the steps do to the running averages of a batch normalization: they
/// become `keep` times what they were, and `add`.
#[derive(Clone)]
struct Averages {
    gamma: Var,
    keep: f64,
    /// The means, then the variances.
    add: Vec<f64>,
    /// What they are now, if a pass asked for them.
    now: Vec<f64>,
}

impl Averages {
    /// Takes in those of a batch, for a share `momentum`.
    fn learn(&mut self, which: usize, momentum: f64, unbias: f64, batch: &[f32]) {
        let n = batch.len();
        for all in [&mut self.add, &mut self.now] {
            let Some(all) = all.get_mut(which * n..(which + 1) * n) else {
                continue;
            };
            for (a, &v) in all.iter_mut().zip(batch) {
                *a = (1.0 - momentum) * *a + momentum * unbias * f64::from(v);
            }
        }
    }
}

/// A pass that ran, and runs again with other numbers.
struct Made {
    ins: Vec<Lazy>,
    /// The mean and the scale of each batch normalization that goes by
    /// running averages.
    fixed: Vec<[Lazy; 2]>,
    /// The numbers of each optimizer.
    rates: Vec<[Lazy; RATES]>,
    /// Of a part, the share of the batch, and above 0 for the first one.
    share: Option<[Lazy; 2]>,
    /// The network's own outputs.
    outs: Vec<Lazy>,
    /// The norms of the gradients, where they matter.
    norms: Vec<Lazy>,
    /// The mean and variance of the batch by batch normalization.
    stats: Vec<[Lazy; 2]>,
    /// What its seeds count from.
    seed: u64,
    step: MeshStep,
}

/// The step that ends a batch in parts, for the parameters `used`.
struct Last {
    used: Vec<bool>,
    made: Made,
}

/// Which of the passes of a plan.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Way {
    Whole,
    Part,
    Pass,
}

/// The numbers of a pass.
struct With<'a> {
    inputs: &'a [Feed<'a>],
    rates: &'a [[f32; RATES]],
    share: [f32; 2],
    seed: u64,
}

/// Trains a network over the devices of a [`Mesh`], in the manner of
/// `jax.sharding`: the parameters lie on them as [`Layouts`] says, a batch is
/// split over the axis of the mesh that is named `data`, if it has one, and
/// every parameter is updated where its parts are.
///
/// It takes the network from what a tape recorded: run it once on a batch with
/// its loss, and name the inputs. The steps are those that the tape and the
/// optimizer would take, on batches of that shape; [`also`](Self::also) adds
/// another shape, and [`step_in_parts`](Self::step_in_parts) takes a batch that
/// the devices have no room for.
///
/// Dropout draws new masks at every step, on the devices. Batch normalization
/// goes by the mean and variance of the whole batch, over all devices, and
/// [`give_back_states`](Self::give_back_states) brings the running averages of
/// the layers up to date. [`ask`](Self::ask) gives the answers of the network
/// as it is now, from a recording that [`also_ask`](Self::also_ask) added.
///
/// What one network gains from more cores it has on a tape already, so this is
/// for GPUs ([`Mesh::on`]), and for networks that one device has no room for.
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
    opts: Vec<Optimizer<f32>>,
    params: Vec<Param>,
    plans: Vec<Plan>,
    asks: Vec<Plan>,
    /// The gradients of the parts so far, of each parameter.
    sums: Vec<Lazy>,
    lasts: Vec<Last>,
    averages: Vec<Averages>,
    /// Those before a batch in parts.
    before: Vec<Averages>,
    /// The mean or variance of a batch.
    stat: Vec<f32>,
    rates: Vec<[f32; RATES]>,
    counts: Vec<(u64, f64)>,
    /// Whether no step was taken yet.
    first: bool,
    seed: u64,
    /// The passes for statistics alone.
    passes: u64,
}

impl std::fmt::Debug for Sharded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sharded")
            .field("mesh", &self.mesh)
            .field("params", &self.params.len())
            .field("steps", &self.opts.first().map(Optimizer::steps))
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
        let all: Vec<Var> = tape.params().filter(|&p| tape.is_trainable(p)).collect();
        Self::grouped(mesh, tape, net, &[(opt, &all)], layouts)
    }

    /// The same with an optimizer for each group of parameters, such as a
    /// slower one for the layers that come from a network trained before.
    /// Each clips the gradients of its own. The trainable parameters of no
    /// group stay as they are.
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new), and [`StatError::InvalidParameter`] if a
    /// parameter is frozen or in two groups, or there is no group.
    pub fn grouped(
        mesh: Mesh,
        tape: &Tape<f32>,
        net: &Recorded,
        groups: &[(&Optimizer<f32>, &[Var])],
        layouts: &Layouts,
    ) -> Result<Self> {
        if groups.is_empty() {
            return bad("there is no optimizer");
        }
        let mut s = Self {
            mesh,
            opts: groups.iter().map(|g| g.0.clone()).collect(),
            params: Vec::new(),
            plans: Vec::new(),
            asks: Vec::new(),
            sums: Vec::new(),
            lasts: Vec::new(),
            averages: Vec::new(),
            before: Vec::new(),
            stat: Vec::new(),
            rates: Vec::new(),
            counts: Vec::new(),
            first: true,
            seed: 0,
            passes: 0,
        };
        for (by, (opt, vars)) in groups.iter().enumerate() {
            for &p in *vars {
                if !tape.is_trainable(p) || tape.params().all(|q| q != p) {
                    return bad("a parameter of a group is frozen");
                }
                if s.params.iter().any(|q| q.of == p) {
                    return bad("a parameter is in two groups");
                }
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
                    spec,
                    at,
                    by,
                });
            }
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
        let plan = self.plan(tape, net, Aim::Step)?;
        self.plans.push(plan);
        Ok(())
    }

    /// Lets [`ask`](Self::ask) run `net`, which recorded the same network in
    /// inference mode (`set_training(false)`), on batches of its shape. The
    /// loss need not be among its outputs.
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new).
    pub fn also_ask(&mut self, tape: &Tape<f32>, net: &Recorded) -> Result<()> {
        let plan = self.plan(tape, net, Aim::Ask)?;
        self.asks.push(plan);
        Ok(())
    }

    fn plan(&mut self, tape: &Tape<f32>, net: &Recorded, aim: Aim) -> Result<Plan> {
        let names: Vec<_> = self.params.iter().map(|p| (&p.name, p.of)).collect();
        let file = net.renamed(&names).step_of(tape, aim)?;
        let model = Model::from_map(Map::from_bytes(&file.bytes)?)?;
        let own = model.inputs().len() - file.masks.len() - 2 * file.fixed.len();
        let shapes = model.inputs()[..own].iter().map(|i| {
            let size = |d: &crate::model::Dim| match d {
                crate::model::Dim::Size(n) => *n,
                crate::model::Dim::Symbol { .. } => 0,
            };
            Dims::new(&i.shape.iter().map(size).collect::<Vec<_>>())
        });
        let shapes = shapes.collect::<Result<_>>()?;
        let choices = net.choices(tape);
        let most = model.inputs()[..own].iter().map(|i| {
            let of = choices.iter().find(|c| c.0 == i.name);
            of.map(|c| c.1)
        });
        let most = most.collect();
        let norms = file.norms.into_iter();
        let norms = norms.map(|n| (self.averages_of(n.gamma, n.channels), n));
        let norms = norms.collect();
        let fixed = file.fixed.into_iter().map(|f| {
            let i = self.averages_of(f.gamma, f.known.len() / 2);
            let a = &mut self.averages[i];
            if a.now.is_empty() {
                // The recording has what they were at the last call of
                // `give_back_states`.
                let now = f.known.iter().zip(&a.add);
                a.now = now.map(|(k, add)| a.keep * k + add).collect();
            }
            (i, f)
        });
        Ok(Plan {
            fixed: fixed.collect(),
            norms,
            shapes,
            most,
            masks: file.masks,
            used: Vec::new(),
            whole: None,
            part: None,
            pass: None,
            model,
        })
    }

    /// The number of the averages that belong to `gamma`.
    fn averages_of(&mut self, gamma: Var, channels: usize) -> usize {
        self.stat.resize(self.stat.len().max(channels), 0.0);
        let known = self.averages.iter().position(|a| a.gamma == gamma);
        known.unwrap_or_else(|| {
            self.averages.push(Averages {
                gamma,
                keep: 1.0,
                add: vec![0.0; 2 * channels],
                now: Vec::new(),
            });
            self.averages.len() - 1
        })
    }

    /// Takes a step on a batch, given by the names of the inputs, and returns
    /// its loss before the step.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if an input is missing, of another type
    /// or of a shape that was not recorded, if it names a row or a class that
    /// there is not, or if the optimizer's settings are wrong;
    /// [`StatError::NaNInput`] if it clips gradients that are not finite;
    /// [`StatError::MemoryBudget`] if a device has too little memory. The
    /// parameters are then as before. If a device fails, they are lost.
    pub fn step(&mut self, inputs: &[(&str, Feed<'_>)]) -> Result<f64> {
        self.step_in_parts(&[inputs])
    }

    /// The same for a batch in parts, one after another, which add up to one
    /// step: for a batch that the devices have no memory for at once. Each
    /// part counts by its rows, the first dimension of its first input, and
    /// has the shape of a recording. Batch normalization learns from each part
    /// by itself.
    ///
    /// # Errors
    ///
    /// As [`step`](Self::step).
    pub fn step_in_parts(&mut self, parts: &[&[(&str, Feed<'_>)]]) -> Result<f64> {
        let rows = |p: &&[(&str, Feed<'_>)]| {
            let first = p.first().and_then(|x| x.1.shape().first());
            first.copied().unwrap_or(1)
        };
        let all: usize = parts.iter().map(rows).sum();
        if parts.is_empty() || parts.len() > 1 && all == 0 {
            return Err(StatError::EmptyInput);
        }
        let found = parts.iter().map(|p| fit(&self.plans, p));
        let found = found.collect::<Result<Vec<_>>>()?;
        self.counts.clear();
        self.counts.extend(self.opts.iter().map(Optimizer::count));
        // Another batch, other masks; the same step, the same ones.
        let at = self.opts.first().map_or(0, Optimizer::steps);
        self.rates.clear();
        let mut r = Ok(0.0);
        for o in &mut self.opts {
            match o.rates(self.first) {
                Ok(k) => self.rates.push(k),
                Err(e) => r = Err(e),
            }
        }
        if parts.len() > 1 {
            self.before.clone_from(&self.averages);
        }
        if r.is_ok() {
            r = self.take_step(parts, &found, at, all, &rows);
        }
        if r.is_ok() {
            self.first = false;
        } else {
            for (o, &was) in self.opts.iter_mut().zip(&self.counts) {
                o.undo(was);
            }
            if parts.len() > 1 {
                self.averages.clone_from(&self.before);
            }
        }
        r
    }

    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    fn take_step(
        &mut self,
        parts: &[&[(&str, Feed<'_>)]],
        found: &[(usize, Vec<usize>)],
        at: u64,
        all: usize,
        rows: &impl Fn(&&[(&str, Feed<'_>)]) -> usize,
    ) -> Result<f64> {
        let rates = std::mem::take(&mut self.rates);
        let mut sum = 0.0;
        let mut r = Ok(());
        let many = if parts.len() > 1 {
            self.params.len()
        } else {
            0
        };
        let mut used = vec![false; many];
        for (k, (part, (i, order))) in parts.iter().zip(found).enumerate() {
            let inputs: Vec<_> = order.iter().map(|&i| part[i].1).collect();
            let share = if parts.len() > 1 {
                rows(part) as f32 / all as f32
            } else {
                1.0
            };
            let with = With {
                inputs: &inputs,
                rates: &rates,
                share: [share, if k == 0 { 1.0 } else { 0.0 }],
                seed: self.seed ^ (at << 20).wrapping_add((k as u64) << 10),
            };
            let way = if parts.len() > 1 {
                Way::Part
            } else {
                Way::Whole
            };
            r = self.run(*i, way, &with, None);
            if r.is_err() {
                break;
            }
            let plan = &self.plans[*i];
            used.iter_mut().zip(&plan.used).for_each(|(a, b)| *a |= b);
            let made = if parts.len() > 1 {
                &plan.part
            } else {
                &plan.whole
            };
            let mut loss = [0.0];
            if let Some(&l) = made.as_ref().and_then(|m| m.outs.first()) {
                self.mesh.read_into(l, &mut loss)?;
            }
            sum += f64::from(loss[0] * share);
        }
        if r.is_ok() && parts.len() > 1 {
            r = self.end(&used, &rates);
        }
        self.rates = rates;
        r.map(|()| sum)
    }

    /// Runs the network that [`also_ask`](Self::also_ask) recorded for inputs
    /// of these shapes, with the parameters and the running averages of batch
    /// normalization as they are now, and writes its outputs to `out`, in the
    /// order they were recorded. Nothing learns.
    ///
    /// # Errors
    ///
    /// As [`step`](Self::step), and [`StatError::DimensionMismatch`] if an
    /// output has another size. Nothing changes.
    pub fn ask(&mut self, inputs: &[(&str, Feed<'_>)], out: &mut [&mut [f32]]) -> Result<()> {
        let (i, order) = fit(&self.asks, inputs)?;
        let inputs: Vec<_> = order.iter().map(|&i| inputs[i].1).collect();
        let with = With {
            inputs: &inputs,
            rates: &[],
            share: [1.0; 2],
            seed: 0,
        };
        std::mem::swap(&mut self.plans, &mut self.asks);
        let r = self.run(i, Way::Pass, &with, None);
        std::mem::swap(&mut self.plans, &mut self.asks);
        r?;
        let Some(made) = &self.asks[i].pass else {
            return Err(StatError::EmptyInput);
        };
        if made.outs.len() != out.len() {
            return Err(StatError::DimensionMismatch {
                expected: made.outs.len(),
                found: out.len(),
            });
        }
        for (&t, to) in made.outs.iter().zip(out) {
            self.mesh.read_into(t, to)?;
        }
        Ok(())
    }

    /// Runs the network over a batch of a step, as in training, only for
    /// batch normalization: its running averages take a share `momentum` of
    /// those of the batch. With `1/k` for batch `k` they end as the plain
    /// averages of all batches, as with
    /// [`Trainer::precise_batch_norm`](super::Trainer::precise_batch_norm).
    ///
    /// # Errors
    ///
    /// As [`step`](Self::step), and [`StatError::InvalidParameter`] unless
    /// `momentum` is from 0 to 1. Nothing changes.
    pub fn average(&mut self, inputs: &[(&str, Feed<'_>)], momentum: f64) -> Result<()> {
        if !(0.0..=1.0).contains(&momentum) {
            return bad("the momentum must be from 0 to 1");
        }
        let (i, order) = fit(&self.plans, inputs)?;
        if self.plans[i].norms.is_empty() {
            return Ok(());
        }
        let inputs: Vec<_> = order.iter().map(|&i| inputs[i].1).collect();
        self.passes += 1;
        let with = With {
            inputs: &inputs,
            rates: &[],
            share: [1.0; 2],
            seed: self.seed ^ (1 << 63 | self.passes << 20),
        };
        self.run(i, Way::Pass, &with, Some(momentum))
    }

    /// Runs plan `i`, and takes in the statistics of its batch.
    fn run(&mut self, i: usize, way: Way, with: &With<'_>, momentum: Option<f64>) -> Result<()> {
        if way == Way::Part && self.sums.is_empty() {
            for p in &self.params {
                let zeros = vec![0.0; p.shape.iter().product()];
                self.sums.push(self.mesh.shard(&zeros, &p.shape, &p.spec)?);
            }
        }
        let (mesh, plan) = (&mut self.mesh, &mut self.plans[i]);
        let made = match way {
            Way::Whole => &mut plan.whole,
            Way::Part => &mut plan.part,
            Way::Pass => &mut plan.pass,
        };
        if let Some(made) = made {
            for (&t, x) in made.ins.iter().zip(with.inputs) {
                match *x {
                    Feed::Floats(v, _) => mesh.set(t, v)?,
                    Feed::Ints(v, _) => mesh.set_i32(t, v)?,
                }
            }
            for (at, (a, f)) in made.fixed.iter().zip(&plan.fixed) {
                let now = &self.averages[*a].now;
                for (which, &t) in at.iter().enumerate() {
                    let v = scaled(now, which, f.eps, &mut self.stat);
                    mesh.set(t, v)?;
                }
            }
            if let Some(at) = made.share {
                for (t, v) in at.into_iter().zip(with.share) {
                    mesh.set(t, &[v])?;
                }
            }
            made.again(mesh, with.rates, with.seed)?;
        } else {
            let mark = mesh.graph().mark();
            let on = On {
                opts: &self.opts,
                params: &self.params,
                sums: &self.sums,
                averages: &self.averages,
            };
            match lay(mesh, &on, plan, way, with) {
                Ok((made, used)) => {
                    plan.used = used;
                    *(match way {
                        Way::Whole => &mut plan.whole,
                        Way::Part => &mut plan.part,
                        Way::Pass => &mut plan.pass,
                    }) = Some(made);
                }
                Err(e) => {
                    mesh.graph().release(mark)?;
                    return Err(e);
                }
            }
        }
        let plan = &self.plans[i];
        let made = match way {
            Way::Whole => &plan.whole,
            Way::Part => &plan.part,
            Way::Pass => &plan.pass,
        };
        let Some(made) = made else {
            return Err(StatError::EmptyInput);
        };
        finite(&mut self.mesh, &made.norms)?;
        for (stats, (i, n)) in made.stats.iter().zip(&plan.norms) {
            let all = &mut self.averages[*i];
            let momentum = momentum.unwrap_or(n.momentum);
            all.keep *= 1.0 - momentum;
            // The variance of a batch is biased, that of the averages not.
            #[allow(clippy::cast_precision_loss)]
            let unbias = n.count as f64 / (n.count - 1) as f64;
            for (which, (&t, k)) in stats.iter().zip([1.0, unbias]).enumerate() {
                let stat = &mut self.stat[..n.channels];
                self.mesh.read_into(t, stat)?;
                all.learn(which, momentum, k, stat);
            }
        }
        Ok(())
    }

    /// Takes the step that the gradients of the parts add up to.
    fn end(&mut self, used: &[bool], rates: &[[f32; RATES]]) -> Result<()> {
        let mesh = &mut self.mesh;
        let known = self.lasts.iter().position(|l| l.used == used);
        let i = if let Some(i) = known {
            self.lasts[i].made.again(mesh, rates, 0)?;
            i
        } else {
            let mark = mesh.graph().mark();
            let all = self.params.iter().zip(&self.sums).zip(used);
            let learns = all.filter(|(_, &used)| used);
            let learns: Vec<_> = learns.map(|((p, &d), _)| (p.by, p.at, d)).collect();
            match last(mesh, &self.opts, &learns, rates) {
                Ok(made) => self.lasts.push(Last {
                    used: used.to_vec(),
                    made,
                }),
                Err(e) => {
                    mesh.graph().release(mark)?;
                    return Err(e);
                }
            }
            self.lasts.len() - 1
        };
        finite(&mut self.mesh, &self.lasts[i].made.norms)
    }

    /// Writes the parameters back to `tape`, and what the optimizer keeps of
    /// them to `opt`, which then go on as if they had taken the steps. A new
    /// `Sharded` from both goes on to the bit, dropout included.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if `tape` is of another network, there
    /// is more than one optimizer, or a device failed.
    pub fn give_back(&mut self, tape: &mut Tape<f32>, opt: &mut Optimizer<f32>) -> Result<()> {
        self.give_back_groups(tape, &mut [opt])
    }

    /// The same with an optimizer for each group of
    /// [`grouped`](Self::grouped).
    ///
    /// # Errors
    ///
    /// As [`give_back`](Self::give_back).
    pub fn give_back_groups(
        &mut self,
        tape: &mut Tape<f32>,
        opts: &mut [&mut Optimizer<f32>],
    ) -> Result<()> {
        self.same(tape, opts.len())?;
        for p in &self.params {
            self.mesh.read_into(p.at.w, tape.param_mut(p.of)?.0)?;
            let kept = [p.at.m, p.at.v].into_iter().flatten();
            let kept = kept
                .map(|t| self.mesh.read(t))
                .collect::<Result<Vec<_>>>()?;
            opts[p.by].keep(&self.opts[p.by], p.of.index(), kept);
        }
        Ok(())
    }

    fn same(&self, tape: &Tape<f32>, opts: usize) -> Result<()> {
        if opts != self.opts.len() {
            return bad("there are as many optimizers as groups");
        }
        for p in &self.params {
            if tape.value(p.of)?.dims() != p.shape {
                return bad("the tape is of another network");
            }
        }
        Ok(())
    }

    /// Puts the parameters of `tape` on the devices again, with what `opt`
    /// keeps of them, such as the means of several machines. The steps
    /// recorded so far go on with them.
    ///
    /// # Errors
    ///
    /// As [`give_back`](Self::give_back).
    pub fn take(&mut self, tape: &Tape<f32>, opt: &Optimizer<f32>) -> Result<()> {
        self.take_groups(tape, &[opt])
    }

    /// The same with an optimizer for each group of
    /// [`grouped`](Self::grouped).
    ///
    /// # Errors
    ///
    /// As [`give_back`](Self::give_back).
    pub fn take_groups(&mut self, tape: &Tape<f32>, opts: &[&Optimizer<f32>]) -> Result<()> {
        self.same(tape, opts.len())?;
        let mut first = false;
        for p in &mut self.params {
            let data = tape.value(p.of)?.data();
            self.mesh.set(p.at.w, data)?;
            let (kept, fresh) = opts[p.by].kept(p.of.index(), data.len());
            let at = [p.at.m, p.at.v].into_iter().flatten();
            if at.clone().count() != kept.len() {
                return bad("the optimizer is of another kind");
            }
            for (t, v) in at.zip(&kept) {
                self.mesh.set(t, v)?;
            }
            first |= fresh;
            if fresh && !p.at.fresh {
                // The steps were recorded for one that knows its parameter.
                p.at.fresh = true;
                self.lasts.clear();
                for plan in &mut self.plans {
                    (plan.whole, plan.part) = (None, None);
                }
            }
        }
        self.first = first;
        self.opts = opts.iter().map(|&o| o.clone()).collect();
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
            let (mean, var) = b.running();
            let exact = mean.iter().chain(var);
            all.now.iter_mut().zip(exact).for_each(|(a, &r)| *a = r);
        });
    }

    /// Goes on from the running averages of `net`, as [`take`](Self::take)
    /// does from its parameters.
    pub fn take_states(&mut self, net: &mut (impl Module<f32> + ?Sized)) {
        net.states(&mut |s| {
            let LayerState::BatchNorm(b) = s else { return };
            let Some(all) = self.averages.iter_mut().find(|a| a.gamma == b.gamma) else {
                return;
            };
            all.keep = 1.0;
            all.add.fill(0.0);
            let (mean, var) = b.running();
            let exact = mean.iter().chain(var);
            all.now.iter_mut().zip(exact).for_each(|(a, &r)| *a = r);
        });
    }

    /// Sets the learning rate of the next steps, of every group.
    pub fn set_lr(&mut self, lr: f64) {
        self.opts.iter_mut().for_each(|o| o.set_lr(lr));
    }

    /// Sets the learning rate of the next steps of group `group`, if there is
    /// one.
    pub fn set_group_lr(&mut self, group: usize, lr: f64) {
        if let Some(o) = self.opts.get_mut(group) {
            o.set_lr(lr);
        }
    }

    /// Sets what the masks of dropout are drawn from, besides the number of
    /// the step.
    pub fn set_seed(&mut self, seed: u64) {
        // Apart from each other, however near the seeds are.
        self.seed = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) << 20 >> 1;
    }

    /// Limits the memory of each device to `bytes`: a step that needs more is
    /// a [`StatError::MemoryBudget`], and nothing changes.
    pub fn limit_memory(&mut self, bytes: usize) {
        self.mesh.set_memory_limit(bytes);
    }

    /// The devices, which tell their memory and what they sent each other.
    #[must_use]
    pub fn mesh(&self) -> &Mesh {
        &self.mesh
    }
}

/// The recording for `inputs`, and which of these each of its own is.
fn fit(plans: &[Plan], inputs: &[(&str, Feed<'_>)]) -> Result<(usize, Vec<usize>)> {
    let fits = |p: &Plan| -> Option<Vec<usize>> {
        let all = p.model.inputs().iter().zip(&p.shapes);
        let at = all.map(|(info, shape)| {
            let i = inputs.iter().position(|x| x.0 == info.name)?;
            (inputs[i].1.shape() == shape.as_slice()).then_some(i)
        });
        at.collect::<Option<Vec<_>>>()
            .filter(|at| at.len() == inputs.len())
    };
    let found = plans.iter().enumerate();
    let Some((i, order)) = found.filter_map(|(i, p)| Some((i, fits(p)?))).next() else {
        return bad("no step was recorded for inputs of these names and shapes");
    };
    let all = plans[i].shapes.iter().zip(&plans[i].most);
    for (x, (shape, most)) in order.iter().map(|&i| inputs[i].1).zip(all) {
        let (fits, n) = match (x, *most) {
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
    Ok((i, order))
}

/// Whether the norms of the gradients are numbers.
fn finite(mesh: &mut Mesh, norms: &[Lazy]) -> Result<()> {
    for &t in norms {
        let mut norm = [0.0];
        mesh.read_into(t, &mut norm)?;
        if !norm[0].is_finite() {
            return Err(StatError::NaNInput);
        }
    }
    Ok(())
}

/// The running means of `now`, or what its variances make to multiply with.
#[allow(clippy::cast_possible_truncation)]
fn scaled<'a>(now: &[f64], which: usize, eps: f64, to: &'a mut [f32]) -> &'a [f32] {
    let n = now.len() / 2;
    let of = now[which * n..].iter().take(n);
    for (to, &v) in to.iter_mut().zip(of) {
        *to = if which == 0 {
            v as f32
        } else {
            (1.0 / (v + eps).sqrt()) as f32
        };
    }
    &to[..n]
}

impl Made {
    /// Runs again, with the inputs set.
    fn again(&mut self, mesh: &mut Mesh, rates: &[[f32; RATES]], seed: u64) -> Result<()> {
        let all = self.rates.iter().flatten().zip(rates.iter().flatten());
        for (&t, &v) in all {
            mesh.set(t, &[v])?;
        }
        if seed != self.seed {
            mesh.reseed(&mut self.step, seed.wrapping_sub(self.seed));
            self.seed = seed;
        }
        mesh.replay(&mut self.step)
    }
}

/// What a pass is laid on.
struct On<'a> {
    opts: &'a [Optimizer<f32>],
    params: &'a [Param],
    sums: &'a [Lazy],
    averages: &'a [Averages],
}

/// Lays the graph of a pass on the devices and runs it. Also tells which
/// parameters it read.
#[allow(clippy::cast_possible_truncation)]
fn lay(
    mesh: &mut Mesh,
    on: &On<'_>,
    plan: &Plan,
    way: Way,
    with: &With<'_>,
) -> Result<(Made, Vec<bool>)> {
    let whole = Spec::whole();
    let mut ins = Vec::with_capacity(with.inputs.len() + plan.masks.len());
    for x in with.inputs {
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
    let own = ins.len();
    let extra = plan.model.inputs()[own..].iter().map(|i| {
        let size = |d: &crate::model::Dim| match d {
            crate::model::Dim::Size(n) => *n,
            crate::model::Dim::Symbol { .. } => 0,
        };
        i.shape.iter().map(size).collect::<Vec<_>>()
    });
    let mut extra = extra.collect::<Vec<_>>().into_iter();
    for (k, (&p, dims)) in plan.masks.iter().zip(extra.by_ref()).enumerate() {
        let g = mesh.graph();
        let at = g.rand(with.seed.wrapping_add(k as u64), &dims)?;
        let keep = g.scalar((1.0 - p) as f32)?;
        let keep = g.less(at, keep)?;
        let (more, none) = (g.scalar((1.0 / (1.0 - p)) as f32)?, g.scalar(0.0)?);
        ins.push(g.select(keep, more, none)?);
    }
    let mut fixed = Vec::with_capacity(plan.fixed.len());
    for (a, f) in &plan.fixed {
        let mut at = [None; 2];
        for (which, (at, dims)) in at.iter_mut().zip(extra.by_ref()).enumerate() {
            let now = &on.averages[*a].now;
            let mut v = vec![0.0; now.len() / 2];
            *at = Some(mesh.shard(scaled(now, which, f.eps, &mut v), &dims, &whole)?);
        }
        if let [Some(mean), Some(scale)] = at {
            ins.extend([mean, scale]);
            fixed.push([mean, scale]);
        }
    }
    let mut used = vec![false; on.params.len()];
    let mut outs = plan.model.lay(mesh, &ins, &mut |name| {
        let i = on.params.iter().position(|p| p.name == name)?;
        used[i] = true;
        Some(on.params[i].at.w)
    })?;
    ins.truncate(own);
    let mut stats = Vec::with_capacity(plan.norms.len());
    let moved = outs.split_off(outs.len().saturating_sub(2 * plan.norms.len()));
    for two in moved.as_chunks::<2>().0 {
        let mut flat = *two;
        for t in &mut flat {
            let g = mesh.graph();
            let n = g.shape(*t)?.numel();
            *t = g.reshape(*t, &[n])?;
        }
        stats.push(flat);
    }
    let (mut rates, mut norms, mut share) = (Vec::new(), Vec::new(), None);
    if way != Way::Pass {
        let loss = outs.first_mut().ok_or(StatError::EmptyInput)?;
        let g = mesh.graph();
        if g.shape(*loss)?.numel() != 1 {
            return bad("the first output is one number, the loss");
        }
        *loss = g.reshape(*loss, &[])?;
        let loss = *loss;
        outs.truncate(1);
        // As on a tape, a parameter that the loss does not read stays as it is.
        let all = || on.params.iter().enumerate();
        let learns: Vec<_> = all().filter(|(i, _)| used[*i]).collect();
        let to: Vec<Lazy> = learns.iter().map(|(_, p)| p.at.w).collect();
        let d = mesh.grad(loss, &to)?;
        if way == Way::Whole {
            rates = put(mesh, with.rates)?;
            let learns = learns.iter().zip(d).map(|((_, p), d)| (p.by, p.at, d));
            norms = update(mesh, on.opts, &learns.collect::<Vec<_>>(), &rates)?;
        } else {
            let [part, first] = with.share.map(|v| mesh.shard(&[v], &[], &whole));
            let (part, first) = (part?, first?);
            share = Some([part, first]);
            let mut d = d.into_iter();
            for ((i, _), &sum) in all().zip(on.sums) {
                let g = mesh.graph();
                let zero = g.scalar(0.0)?;
                let begins = g.less(zero, first)?;
                let new = if used[i] {
                    let d = d.next().ok_or(StatError::EmptyInput)?;
                    let d = g.mul(d, part)?;
                    let more = g.add(sum, d)?;
                    g.select(begins, d, more)?
                } else {
                    g.select(begins, zero, sum)?
                };
                mesh.assign(sum, new)?;
            }
        }
    }
    let targets = if plan.norms.is_empty() || way != Way::Pass {
        outs.clone()
    } else {
        // Only the statistics are asked for.
        outs.clear();
        Vec::new()
    };
    let targets = targets.into_iter().chain(norms.iter().copied());
    let targets: Vec<Lazy> = targets.chain(stats.iter().copied().flatten()).collect();
    let made = Made {
        step: mesh.record(&targets)?,
        ins,
        fixed,
        rates,
        share,
        outs,
        norms,
        stats,
        seed: with.seed,
    };
    Ok((made, used))
}

/// The numbers of the optimizers on the devices.
fn put(mesh: &mut Mesh, rates: &[[f32; RATES]]) -> Result<Vec<[Lazy; RATES]>> {
    let mut all = Vec::with_capacity(rates.len());
    for of in rates {
        let mut k = of.iter().map(|&v| mesh.shard(&[v], &[], &Spec::whole()));
        let first = k.next().ok_or(StatError::EmptyInput)??;
        let mut at = [first; RATES];
        for (at, k) in at[1..].iter_mut().zip(k) {
            *at = k?;
        }
        all.push(at);
    }
    Ok(all)
}

/// Assigns what the parameters, each with its optimizer and its gradient,
/// become, unless a norm that matters is no number. Returns these.
fn update(
    mesh: &mut Mesh,
    opts: &[Optimizer<f32>],
    learns: &[(usize, Kept, Lazy)],
    rates: &[[Lazy; RATES]],
) -> Result<Vec<Lazy>> {
    let (mut coefs, mut norms) = (Vec::with_capacity(opts.len()), Vec::new());
    let g = mesh.graph();
    let mut fine = None;
    for (by, (opt, k)) in opts.iter().zip(rates).enumerate() {
        let own = learns.iter().filter(|l| l.0 == by);
        let (coef, norm) = opt.clipped(g, &own.map(|l| l.2).collect::<Vec<_>>(), k)?;
        coefs.push(coef);
        if let Some(n) = norm {
            norms.push(n);
            let most = g.scalar(f32::INFINITY)?;
            let ok = g.less(n, most)?;
            fine = Some(match fine {
                Some(all) => g.minimum(all, ok)?,
                None => ok,
            });
        }
    }
    for &(by, p, d) in learns {
        let g = mesh.graph();
        let d = g.mul(d, coefs[by])?;
        let (w, [m, v]) = opts[by].lay(g, p, d, &rates[by])?;
        for (old, new) in [(Some(p.w), Some(w)), (p.m, m), (p.v, v)] {
            if let (Some(old), Some(new)) = (old, new) {
                let new = match fine {
                    Some(fine) => mesh.graph().select(fine, new, old)?,
                    None => new,
                };
                mesh.assign(old, new)?;
            }
        }
    }
    Ok(norms)
}

/// Takes a step by the gradients `learns`.
fn last(
    mesh: &mut Mesh,
    opts: &[Optimizer<f32>],
    learns: &[(usize, Kept, Lazy)],
    rates: &[[f32; RATES]],
) -> Result<Made> {
    let rates = put(mesh, rates)?;
    let norms = update(mesh, opts, learns, &rates)?;
    Ok(Made {
        step: mesh.record(&norms)?,
        ins: Vec::new(),
        fixed: Vec::new(),
        rates,
        share: None,
        outs: Vec::new(),
        norms,
        stats: Vec::new(),
        seed: 0,
    })
}
