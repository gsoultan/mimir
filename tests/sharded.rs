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

//! Training over several devices takes the steps that one takes on a tape.
#![allow(clippy::cast_precision_loss)]

use mimir::engine::{Mesh, Spec};
use mimir::model::{Feed, Recorded};
use mimir::nn::optim::Optimizer;
use mimir::nn::{
    Activation, DecoderBlock, Embedding, Linear, Mlp, Module, RotaryEmbedding, TransformerBlock,
};
use mimir::random::Rng;
use mimir::tensor::{Tape, Var};
use mimir::train::{Divisible, Layouts, Sharded};
use mimir::StatError;
use std::error::Error;

type Done = Result<(), Box<dyn Error>>;

const BATCH: usize = 8;
const LENGTH: usize = 6;
const VOCAB: usize = 12;
const WIDTH: usize = 16;

/// A small language model of each kind of block.
struct Net {
    embed: Embedding,
    gpt2: DecoderBlock,
    llama: DecoderBlock,
    bert: TransformerBlock,
    head: Linear,
}

impl Net {
    fn new(tape: &mut Tape<f32>) -> mimir::Result<Self> {
        let rng = &mut Rng::seed_from_u64(3);
        let rope = RotaryEmbedding::new(WIDTH / 4, 10_000.0)?;
        Ok(Self {
            embed: Embedding::new(tape, VOCAB, WIDTH, rng)?,
            gpt2: DecoderBlock::gpt2(tape, WIDTH, 4, rng)?,
            llama: DecoderBlock::llama(tape, WIDTH, 4, 2, 24, rope, 1e-6, rng)?,
            bert: TransformerBlock::new(tape, WIDTH, 4, 32, rng)?,
            head: Linear::new(tape, WIDTH, VOCAB, rng)?,
        })
    }

    fn layers(&self) -> [&dyn Divisible; 3] {
        [&self.gpt2, &self.llama, &self.bert]
    }

    /// The loss, and the lookup that the tokens gave.
    fn loss(&mut self, tape: &mut Tape<f32>, x: &[usize], y: &[usize]) -> mimir::Result<[Var; 2]> {
        let first = self.embed.lookup(tape, x)?;
        let h = tape.reshape(first, &[x.len() / LENGTH, LENGTH, WIDTH])?;
        let h = self.gpt2.forward(tape, h)?;
        let h = self.llama.forward(tape, h)?;
        let h = self.bert.forward(tape, h)?;
        let h = self.head.forward(tape, h)?;
        let h = tape.reshape(h, &[x.len(), VOCAB])?;
        Ok([tape.cross_entropy(h, y)?, first])
    }
}

fn batch(step: u64, rows: usize) -> (Vec<usize>, Vec<usize>) {
    let mut rng = Rng::seed_from_u64(step + 90);
    let mut draw = || {
        (0..rows * LENGTH)
            .filter_map(|_| rng.index(VOCAB))
            .collect::<Vec<_>>()
    };
    (draw(), draw())
}

/// Takes `n` steps on a tape.
fn steps(
    tape: &mut Tape<f32>,
    opt: &mut Optimizer<f32>,
    loss: &mut dyn FnMut(&mut Tape<f32>) -> mimir::Result<[Var; 3]>,
    n: usize,
) -> mimir::Result<()> {
    for _ in 0..n {
        tape.reset();
        let [l, ..] = loss(tape)?;
        tape.zero_grad();
        tape.backward(l)?;
        opt.step(tape)?;
    }
    Ok(())
}

/// The losses and parameters after `steps` steps on a tape.
fn alone(opt: &Optimizer<f32>, steps: u64) -> mimir::Result<(Vec<f64>, Tape<f32>, Optimizer<f32>)> {
    let (mut tape, mut opt) = (Tape::new(), opt.clone());
    let mut net = Net::new(&mut tape)?;
    let mut losses = Vec::new();
    for s in 0..steps {
        let (x, y) = batch(s, BATCH);
        losses.push(step(&mut net, &mut tape, &mut opt, &x, &y)?);
    }
    tape.reset();
    Ok((losses, tape, opt))
}

fn step(
    net: &mut Net,
    tape: &mut Tape<f32>,
    opt: &mut Optimizer<f32>,
    x: &[usize],
    y: &[usize],
) -> mimir::Result<f64> {
    tape.reset();
    let [l, _] = net.loss(tape, x, y)?;
    tape.zero_grad();
    tape.backward(l)?;
    opt.step(tape)?;
    Ok(f64::from(tape.value(l)?.data()[0]))
}

fn recorded(net: &mut Net, tape: &mut Tape<f32>, rows: usize) -> mimir::Result<Recorded> {
    tape.reset();
    let zeros = vec![0; rows * LENGTH];
    let [l, first] = net.loss(tape, &zeros, &zeros)?;
    Ok(Recorded::new()
        .rows("x", first)
        .classes("y", l)
        .output("loss", l))
}

fn ints(v: &[usize]) -> Vec<i32> {
    v.iter().map(|&v| i32::try_from(v).unwrap_or(0)).collect()
}

fn take(all: &mut Sharded, s: u64, rows: usize) -> mimir::Result<f64> {
    let (x, y) = batch(s, rows);
    let n = [x.len()];
    let (x, y) = (ints(&x), ints(&y));
    all.step(&[("y", Feed::Ints(&y, &n)), ("x", Feed::Ints(&x, &n))])
}

/// The farthest that parameters lie apart, relative to the largest of each.
fn apart(a: &Tape<f32>, b: &Tape<f32>) -> mimir::Result<f32> {
    let mut worst = 0f32;
    for p in a.params() {
        let (x, y) = (a.value(p)?.data(), b.value(p)?.data());
        let size = x.iter().fold(1e-3f32, |m, v| m.max(v.abs()));
        let off = x.iter().zip(y).map(|(x, y)| (x - y).abs());
        worst = worst.max(off.fold(0.0, f32::max) / size);
    }
    Ok(worst)
}

#[test]
fn every_layout_takes_the_steps_of_one_device() -> Done {
    // The gradient of the bias of the keys is zero but for rounding, which
    // Adam would blow up to whole steps if `eps` were as small as usual.
    let opt = Optimizer::adamw(0.01).eps(1e-4);
    let opt = opt.weight_decay(0.05).clip_grad_norm(0.5);
    let (losses, want, _) = alone(&opt, 4)?;
    let mut memory = Vec::new();
    for (name, shape) in [
        ("data", [4, 1]),
        ("model", [1, 2]),
        ("both", [2, 2]),
        ("sharded", [4, 1]),
        ("sharded and model", [2, 2]),
    ] {
        let mut tape = Tape::new();
        let mut net = Net::new(&mut tape)?;
        let mesh = Mesh::new(&shape, &["data", "model"])?;
        let mut how = Layouts::new().tensor_parallel(&mesh, "model", &net.layers());
        if name.starts_with("sharded") {
            how = how.fully_sharded("data");
        }
        let net = recorded(&mut net, &mut tape, BATCH)?;
        let mut all = Sharded::new(mesh, &tape, &net, &opt, &how)?;
        for (s, want) in losses.iter().enumerate() {
            let got = take(&mut all, s as u64, BATCH)?;
            assert!(
                (got - want).abs() < 1e-4 * want.abs(),
                "{name}: {got} {want}"
            );
        }
        tape.reset();
        let mut back = opt.fresh();
        all.give_back(&mut tape, &mut back)?;
        let off = apart(&want, &tape)?;
        assert!(off < 5e-4, "{name}: {off}");
        assert_eq!(back.steps(), 4);
        let sent = all.mesh().traffic();
        assert!(sent.all_reduces + sent.reduce_scatters > 0, "{name}");
        if name == "sharded" {
            assert!(sent.reduce_scatters > 0 && sent.all_gathers > 0);
        }
        memory.push(all.mesh().memory());
    }
    assert!(memory[3] < memory[0], "{memory:?}");
    Ok(())
}

#[test]
fn every_optimizer_takes_the_steps_of_a_tape() -> Done {
    type Adam = Optimizer<f32>;
    for (name, opt) in [
        ("sgd", Adam::sgd(0.1).weight_decay(0.01)),
        ("momentum", Adam::sgd(0.05).momentum(0.9).dampening(0.1)),
        ("nesterov", Adam::sgd(0.05).momentum(0.9).nesterov(true)),
        ("adam", Adam::adam(0.01).weight_decay(0.01)),
        ("rmsprop", Adam::rmsprop(0.003)),
        ("rmsprop with momentum", Adam::rmsprop(0.003).momentum(0.5)),
        (
            "adagrad",
            Adam::adagrad(0.02).lr_decay(0.1).initial_accumulator(0.1),
        ),
        ("adadelta", Adam::adadelta(1.0)),
        ("adamax", Adam::adamax(0.01)),
        ("nadam", Adam::nadam(0.01)),
        ("radam", Adam::radam(0.01).betas(0.9, 0.6)),
        ("lion", Adam::lion(0.001).weight_decay(0.1)),
    ] {
        let run = |sharded: bool| -> mimir::Result<(Tape<f32>, Adam)> {
            let (mut tape, mut opt) = (Tape::new(), opt.clone());
            let mut net = Mlp::new(
                &mut tape,
                4,
                8,
                Activation::Tanh,
                &mut Rng::seed_from_u64(5),
            )?;
            let mut rng = Rng::seed_from_u64(6);
            let mut draw = |k: f32| {
                (0..32)
                    .map(|_| k * rng.standard_normal() as f32)
                    .collect::<Vec<_>>()
            };
            let (x, y) = (draw(1.0), draw(3.0));
            let mut loss = |tape: &mut Tape<f32>| -> mimir::Result<[Var; 3]> {
                let (x, y) = (
                    tape.input_slice(&[8, 4], &x)?,
                    tape.input_slice(&[8, 4], &y)?,
                );
                let h = net.forward(tape, x)?;
                Ok([mimir::nn::loss::mse(tape, h, y)?, x, y])
            };
            // Two steps on the tape, then four of each kind, and one more on
            // the tape with what came back.
            for before in [0, 2] {
                steps(&mut tape, &mut opt, &mut loss, before)?;
                if !sharded {
                    steps(&mut tape, &mut opt, &mut loss, 4)?;
                    continue;
                }
                tape.reset();
                let [l, x_in, y_in] = loss(&mut tape)?;
                let rec = Recorded::new()
                    .input("x", x_in)
                    .input("y", y_in)
                    .output("loss", l);
                let mesh = Mesh::new(&[2], &["data"])?;
                let how = Layouts::new().fully_sharded("data");
                let mut all = Sharded::new(mesh, &tape, &rec, &opt, &how)?;
                for _ in 0..4 {
                    all.step(&[
                        ("x", Feed::Floats(&x, &[8, 4])),
                        ("y", Feed::Floats(&y, &[8, 4])),
                    ])?;
                }
                tape.reset();
                all.give_back(&mut tape, &mut opt)?;
            }
            steps(&mut tape, &mut opt, &mut loss, 1)?;
            tape.reset();
            Ok((tape, opt))
        };
        let ((a, one), (b, two)) = (run(false)?, run(true)?);
        let off = apart(&a, &b)?;
        assert!(off < 1e-3, "{name}: {off}");
        assert_eq!(one.steps(), two.steps());
    }
    Ok(())
}

#[test]
fn batches_of_two_shapes_take_turns_without_new_memory() -> Done {
    let mut tape = Tape::new();
    let mut net = Net::new(&mut tape)?;
    let mut opt = Optimizer::adam(0.01);
    let whole = recorded(&mut net, &mut tape, BATCH)?;
    let mesh = Mesh::new(&[2], &["data"])?;
    let mut all = Sharded::new(mesh, &tape, &whole, &opt, &Layouts::new())?;
    // Three rows do not divide by two: each device then takes them all.
    let last = recorded(&mut net, &mut tape, 3)?;
    all.also(&tape, &last)?;
    let mut held = Vec::new();
    for s in 0..90 {
        for (turn, rows) in [(0, BATCH), (1, 3)] {
            let got = take(&mut all, 2 * s + turn, rows)?;
            let (x, y) = batch(2 * s + turn, rows);
            let want = step(&mut net, &mut tape, &mut opt, &x, &y)?;
            assert!((got - want).abs() < 1e-4 * want, "{got} {want}");
        }
        held.push(all.mesh().memory());
    }
    // The two steps share buffers, which find their places in some rounds.
    let most = held[60..].iter().max();
    assert_eq!(most, held.get(60), "{held:?}");
    // A class too many.
    let wrong = ints(&[0, VOCAB, 0]);
    let wrong: Vec<i32> = (0..3 * LENGTH).map(|i| wrong[i % 3]).collect();
    let (fine, n) = (vec![0; wrong.len()], [wrong.len()]);
    for (x, y) in [(&wrong, &fine), (&fine, &wrong)] {
        let step = all.step(&[("x", Feed::Ints(x, &n)), ("y", Feed::Ints(y, &n))]);
        assert!(step.is_err());
    }
    Ok(())
}

#[test]
fn what_does_not_fit_is_refused_and_changes_nothing() -> Done {
    let mut tape = Tape::<f32>::new();
    let net = Linear::new(&mut tape, 2, 3, &mut Rng::seed_from_u64(1))?;
    let mut net2 = net.clone();
    let x = tape.input_slice(&[4, 2], &[1.0; 8])?;
    let h = net2.forward(&mut tape, x)?;
    let sum = tape.sum_all(h)?;
    let opt = Optimizer::sgd(0.1).clip_grad_norm(1.0);
    let rec = Recorded::new().input("x", x).output("loss", sum);
    let mesh = || Mesh::new(&[2], &["data"]);
    // Three features do not split in two, and a picture is no loss.
    let odd = Layouts::new().put(net.weight, Spec::over(&["", "data"]));
    assert!(Sharded::new(mesh()?, &tape, &rec, &opt, &odd).is_err());
    let wide = Recorded::new().input("x", x).output("h", h);
    let mut all = Sharded::new(mesh()?, &tape, &wide, &opt, &Layouts::new())?;
    assert!(all
        .step(&[("x", Feed::Floats(&[1.0; 8], &[4, 2]))])
        .is_err());

    let mut all = Sharded::new(mesh()?, &tape, &rec, &opt, &Layouts::new())?;
    for (name, feed) in [
        ("x", Feed::Floats(&[1.0; 6], &[3, 2])),
        ("z", Feed::Floats(&[1.0; 8], &[4, 2])),
        ("x", Feed::Ints(&[1; 8], &[4, 2])),
        ("x", Feed::Floats(&[1.0; 7], &[4, 2])),
    ] {
        assert!(all.step(&[(name, feed)]).is_err());
    }
    assert!(all.step(&[]).is_err());
    let good = all.step(&[("x", Feed::Floats(&[1.0; 8], &[4, 2]))])?;
    let (mut a, mut b) = (Tape::new(), opt.fresh());
    Linear::new(&mut a, 2, 3, &mut Rng::seed_from_u64(1))?;
    all.give_back(&mut a, &mut b)?;
    let mut bad = [1.0; 8];
    bad[3] = f32::NAN;
    let got = all.step(&[("x", Feed::Floats(&bad, &[4, 2]))]);
    assert_eq!(got, Err(StatError::NaNInput));
    all.set_lr(f64::NAN);
    assert!(all
        .step(&[("x", Feed::Floats(&[1.0; 8], &[4, 2]))])
        .is_err());
    all.set_lr(0.1);
    let before: Vec<Vec<f32>> = a
        .params()
        .map(|p| a.value(p).map(|t| t.data().to_vec()))
        .collect::<Result<_, _>>()?;
    all.give_back(&mut a, &mut b)?;
    for (p, was) in a.params().zip(&before) {
        assert_eq!(a.value(p)?.data(), &was[..]);
    }
    assert_eq!(b.steps(), 1);
    assert!(all.step(&[("x", Feed::Floats(&[1.0; 8], &[4, 2]))])? < good);
    // Another network's tape.
    let mut other = Tape::new();
    Linear::new(&mut other, 3, 3, &mut Rng::seed_from_u64(1))?;
    assert!(all.give_back(&mut other, &mut b).is_err());
    Ok(())
}
