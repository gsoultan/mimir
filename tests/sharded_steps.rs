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

//! What a trainer over several devices does besides plain steps: answers,
//! statistics, dropout, batches in parts, groups, and going on.
#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]

use mimir::engine::{gpus, Device, Mesh};
use mimir::model::{Feed, Recorded};
use mimir::nn::optim::Optimizer;
use mimir::nn::{loss, Activation, BatchNorm, Dropout, LayerState, Linear, Module, Sequential};
use mimir::random::Rng;
use mimir::tensor::{Tape, Var};
use mimir::train::{load_checkpoint, save_checkpoint, Layouts, Sharded};
use mimir::StatError;
use std::cell::Cell;
use std::error::Error;
use std::sync::OnceLock;

#[cfg(target_os = "linux")]
#[path = "fake_gpu/build.rs"]
mod build;

type Done = Result<(), Box<dyn Error>>;

const ROWS: usize = 16;
const IN: usize = 6;
const OUT: usize = 3;

fn draw(seed: u64, n: usize) -> Vec<f32> {
    let mut r = Rng::seed_from_u64(seed);
    (0..n).map(|_| r.standard_normal() as f32).collect()
}

/// A network with batch normalization, or dropout, or neither.
fn net(tape: &mut Tape<f32>, norm: bool, drop: f64) -> mimir::Result<Sequential<f32>> {
    let rng = &mut Rng::seed_from_u64(5);
    let mut net = Sequential::new().add(Linear::new(tape, IN, 12, rng)?);
    if norm {
        net = net.add(BatchNorm::new_1d(tape, 12)?);
    }
    net = net.add(Activation::Tanh);
    if drop > 0.0 {
        net = net.add(Dropout::new(drop, 1)?);
    }
    Ok(net.add(Linear::new(tape, 12, OUT, rng)?))
}

fn recorded(
    net: &mut Sequential<f32>,
    tape: &mut Tape<f32>,
    rows: usize,
) -> mimir::Result<Recorded> {
    tape.reset();
    let was = states(net);
    let x = tape.input_slice(&[rows, IN], &draw(1, rows * IN))?;
    let y = tape.input_slice(&[rows, OUT], &vec![0.0; rows * OUT])?;
    let out = net.forward(tape, x)?;
    let l = loss::mse(tape, out, y)?;
    put(net, &was);
    Ok(Recorded::new()
        .input("x", x)
        .input("y", y)
        .output("loss", l))
}

fn answers(
    net: &mut Sequential<f32>,
    tape: &mut Tape<f32>,
    rows: usize,
) -> mimir::Result<Recorded> {
    tape.reset();
    net.set_training(false);
    let x = tape.input_slice(&[rows, IN], &draw(1, rows * IN))?;
    let out = net.forward(tape, x)?;
    net.set_training(true);
    Ok(Recorded::new().input("x", x).output("out", out))
}

fn states(net: &mut Sequential<f32>) -> Vec<f64> {
    let mut all = Vec::new();
    net.states(&mut |s| {
        if let LayerState::BatchNorm(b) = s {
            all.extend_from_slice(b.running().0);
            all.extend_from_slice(b.running().1);
        }
    });
    all
}

fn put(net: &mut Sequential<f32>, to: &[f64]) {
    let mut to = to.iter();
    net.states(&mut |s| {
        if let LayerState::BatchNorm(b) = s {
            let (m, v) = b.running_mut();
            m.iter_mut()
                .chain(v)
                .zip(&mut to)
                .for_each(|(a, &b)| *a = b);
        }
    });
}

/// A batch: inputs and targets.
struct Lot {
    x: Vec<f32>,
    y: Vec<f32>,
    dims: [[usize; 2]; 2],
}

impl Lot {
    fn new(seed: u64, rows: usize) -> Self {
        Self {
            x: draw(seed, rows * IN),
            y: draw(seed + 1000, rows * OUT),
            dims: [[rows, IN], [rows, OUT]],
        }
    }

    /// Rows `from..to`.
    fn part(&self, from: usize, to: usize) -> Self {
        Self {
            x: self.x[from * IN..to * IN].to_vec(),
            y: self.y[from * OUT..to * OUT].to_vec(),
            dims: [[to - from, IN], [to - from, OUT]],
        }
    }

    fn feed(&self) -> [(&str, Feed<'_>); 2] {
        [
            ("x", Feed::Floats(&self.x, &self.dims[0])),
            ("y", Feed::Floats(&self.y, &self.dims[1])),
        ]
    }

    fn step(
        &self,
        net: &mut Sequential<f32>,
        tape: &mut Tape<f32>,
        opts: &mut [(&mut Optimizer<f32>, &[Var])],
    ) -> mimir::Result<f64> {
        tape.reset();
        let x = tape.input_slice(&self.dims[0], &self.x)?;
        let y = tape.input_slice(&self.dims[1], &self.y)?;
        let out = net.forward(tape, x)?;
        let l = loss::mse(tape, out, y)?;
        let v = f64::from(tape.value(l)?.item()?);
        tape.zero_grad();
        tape.backward(l)?;
        let all: Vec<Var> = tape.params().collect();
        for (o, own) in opts {
            for &p in &all {
                tape.set_trainable(p, own.contains(&p))?;
            }
            o.step(tape)?;
        }
        for &p in &all {
            tape.set_trainable(p, true)?;
        }
        Ok(v)
    }
}

fn mesh(n: usize) -> mimir::Result<Mesh> {
    Mesh::on(&vec![ON.get(); n], &[n], &["data"])
}

thread_local! {
    /// The device of the test.
    static ON: Cell<Device> = const { Cell::new(Device::Cpu) };
}

/// Runs a test on the processor, and on a GPU or what stands in for one.
fn each(test: impl Fn() -> Done) -> Done {
    static GPU: OnceLock<Option<Device>> = OnceLock::new();
    let gpu = *GPU.get_or_init(|| {
        #[cfg(target_os = "linux")]
        if gpus().is_empty() {
            let exe = std::env::current_exe().ok()?;
            build::build(&exe.parent()?.join("fake_gpu"))?;
            return Some(Device::Cuda(0));
        }
        gpus().first().copied()
    });
    for d in std::iter::once(Device::Cpu).chain(gpu) {
        ON.set(d);
        test()?;
    }
    Ok(())
}

fn close(a: &[f32], b: &[f32], by: f32) {
    assert_eq!(a.len(), b.len());
    for (a, b) in a.iter().zip(b) {
        assert!((a - b).abs() <= by * (1.0 + a.abs()), "{a} {b}");
    }
}

fn weights(tape: &Tape<f32>) -> mimir::Result<Vec<f32>> {
    let mut all = Vec::new();
    for p in tape.params() {
        all.extend_from_slice(tape.value(p)?.data());
    }
    Ok(all)
}

#[test]
fn answers_go_by_the_averages_of_now() -> Done {
    each(|| {
        for n in [1, 2, 4] {
            let mut opt = Optimizer::adam(0.02);
            let mut tape = Tape::new();
            let mut net = net(&mut tape, true, 0.3)?;
            let step = recorded(&mut net, &mut tape, ROWS)?;
            let mut all = Sharded::new(mesh(n)?, &tape, &step, &opt, &Layouts::new())?;
            all.step(&Lot::new(1, ROWS).feed())?;
            // Recorded after a step: the averages of the recording are older.
            let ask = answers(&mut net, &mut tape, 10)?;
            all.also_ask(&tape, &ask)?;
            let x = draw(77, 10 * IN);
            let feed = [("x", Feed::Floats(&x, &[10, IN]))];
            let (mut got, mut again) = (vec![0.0; 10 * OUT], vec![0.0; 10 * OUT]);
            for s in 0..5 {
                all.ask(&feed, &mut [&mut got])?;
                all.ask(&feed, &mut [&mut again])?;
                assert_eq!(got, again);
                if s % 2 == 0 {
                    all.give_back_states(&mut net);
                    all.ask(&feed, &mut [&mut again])?;
                    close(&got, &again, 1e-6);
                }
                all.give_back(&mut tape, &mut opt)?;
                all.give_back_states(&mut net);
                tape.reset();
                net.set_training(false);
                let at = tape.input_slice(&[10, IN], &x)?;
                let want = net.forward(&mut tape, at)?;
                net.set_training(true);
                close(tape.value(want)?.data(), &got, 2e-5);
                all.step(&Lot::new(s + 2, ROWS).feed())?;
            }
            // What does not fit is refused.
            assert!(all.ask(&feed, &mut [&mut got[1..]]).is_err());
            assert!(all.ask(&feed, &mut []).is_err());
            assert!(all.ask(&Lot::new(1, 10).feed(), &mut [&mut got]).is_err());
        }
        Ok(())
    })
}

#[test]
fn a_pass_learns_averages_alone() -> Done {
    each(|| {
        let mut tape = Tape::new();
        let mut alone = net(&mut tape, true, 0.0)?;
        for k in 1..=4u32 {
            alone.states(&mut |s| {
                if let LayerState::BatchNorm(b) = s {
                    b.set_momentum(1.0 / f64::from(k));
                }
            });
            tape.reset();
            let x = tape.input_slice(&[ROWS, IN], &draw(u64::from(k), ROWS * IN))?;
            alone.forward(&mut tape, x)?;
        }
        let want = states(&mut alone);
        for n in [1, 2] {
            let mut opt = Optimizer::adam(0.02);
            let mut tape = Tape::new();
            let mut net = net(&mut tape, true, 0.0)?;
            let step = recorded(&mut net, &mut tape, ROWS)?;
            let mut all = Sharded::new(mesh(n)?, &tape, &step, &opt, &Layouts::new())?;
            let was = weights(&tape)?;
            for k in 1..=4u32 {
                all.average(&Lot::new(u64::from(k), ROWS).feed(), 1.0 / f64::from(k))?;
            }
            assert!(all.average(&Lot::new(1, ROWS).feed(), 1.5).is_err());
            all.give_back_states(&mut net);
            for (a, b) in want.iter().zip(states(&mut net)) {
                assert!((a - b).abs() < 1e-6, "{a} {b}");
            }
            all.give_back(&mut tape, &mut opt)?;
            assert_eq!(was, weights(&tape)?);
            assert_eq!(opt.steps(), 0);
        }
        Ok(())
    })
}

#[test]
fn every_step_has_masks_of_its_own() -> Done {
    each(|| {
        let run = |n: usize, seed: u64| -> mimir::Result<Vec<f64>> {
            let mut tape = Tape::new();
            let mut net = net(&mut tape, false, 0.5)?;
            let step = recorded(&mut net, &mut tape, ROWS)?;
            // Nothing learns, so only the masks tell the losses apart.
            let opt = Optimizer::sgd(0.0);
            let mut all = Sharded::new(mesh(n)?, &tape, &step, &opt, &Layouts::new())?;
            all.set_seed(seed);
            let lot = Lot::new(3, ROWS);
            (0..400).map(|_| all.step(&lot.feed())).collect()
        };
        let one = run(1, 7)?;
        let mut apart = one.clone();
        apart.sort_by(f64::total_cmp);
        apart.dedup();
        assert!(apart.len() > 390, "{}", apart.len());
        for (a, b) in one.iter().zip(run(2, 7)?) {
            assert!((a - b).abs() < 1e-5);
        }
        assert_ne!(one, run(1, 8)?);
        // On average they are those of the masks that a tape draws.
        let mut tape = Tape::new();
        let mut net = net(&mut tape, false, 0.5)?;
        let (lot, mut opt) = (Lot::new(3, ROWS), Optimizer::sgd(0.0));
        let all: Vec<Var> = tape.params().collect();
        let mut sum = 0.0;
        for _ in 0..400 {
            sum += lot.step(&mut net, &mut tape, &mut [(&mut opt, &all)])?;
        }
        let (a, b) = (one.iter().sum::<f64>() / 400.0, sum / 400.0);
        assert!((a - b).abs() < 0.03 * b, "{a} {b}");
        Ok(())
    })
}

#[test]
fn parts_add_up_to_a_step() -> Done {
    each(|| {
        for opt in [
            Optimizer::adam(0.02).clip_grad_norm(0.5),
            Optimizer::sgd(0.05)
                .momentum(0.9)
                .weight_decay(0.01)
                .clip_grad_norm(9.0),
        ] {
            for n in [1, 2] {
                let run = |split: bool| -> mimir::Result<(Vec<f64>, Vec<f32>)> {
                    let (mut tape, mut opt) = (Tape::new(), opt.clone());
                    let mut net = net(&mut tape, false, 0.0)?;
                    let step = recorded(&mut net, &mut tape, ROWS)?;
                    let mut all = Sharded::new(mesh(n)?, &tape, &step, &opt, &Layouts::new())?;
                    for rows in [6, 4] {
                        let step = recorded(&mut net, &mut tape, rows)?;
                        all.also(&tape, &step)?;
                    }
                    let mut losses = Vec::new();
                    for s in 0..6 {
                        let lot = Lot::new(s, ROWS);
                        if !split {
                            losses.push(all.step(&lot.feed())?);
                            continue;
                        }
                        let parts = [lot.part(0, 6), lot.part(6, 12), lot.part(12, 16)];
                        let parts = parts.each_ref().map(Lot::feed);
                        let parts = parts.each_ref().map(|p| &p[..]);
                        if s == 3 {
                            // A part that fails leaves everything as it was.
                            let mut off = lot.part(12, 16);
                            off.x[3] = f32::NAN;
                            let off = off.feed();
                            let r = all.step_in_parts(&[parts[0], parts[1], &off]);
                            assert!(matches!(r, Err(StatError::NaNInput)));
                        }
                        losses.push(all.step_in_parts(&parts)?);
                    }
                    all.give_back(&mut tape, &mut opt)?;
                    Ok((losses, weights(&tape)?))
                };
                let (whole, split) = (run(false)?, run(true)?);
                for (a, b) in whole.0.iter().zip(&split.0) {
                    assert!((a - b).abs() < 1e-5, "{a} {b}");
                }
                close(&whole.1, &split.1, 2e-5);
            }
        }
        Ok(())
    })
}

#[test]
fn too_little_memory_says_so_and_parts_fit() -> Done {
    each(|| {
        let (rows, parts) = (1024, 16);
        let opt = Optimizer::adam(0.01);
        let mut tape = Tape::new();
        let mut net = net(&mut tape, false, 0.0)?;
        let step = recorded(&mut net, &mut tape, rows)?;
        let mut all = Sharded::new(mesh(2)?, &tape, &step, &opt, &Layouts::new())?;
        let step = recorded(&mut net, &mut tape, rows / parts)?;
        all.also(&tape, &step)?;
        all.limit_memory(40_000);
        let lot = Lot::new(1, rows);
        for _ in 0..2 {
            let r = all.step(&lot.feed());
            assert!(matches!(r, Err(StatError::MemoryBudget)), "{r:?}");
        }
        let each = rows / parts;
        let split: Vec<Lot> = (0..parts)
            .map(|k| lot.part(k * each, (k + 1) * each))
            .collect();
        let split: Vec<_> = split.iter().map(Lot::feed).collect();
        let split: Vec<&[(&str, Feed<'_>)]> = split.iter().map(|p| &p[..]).collect();
        let mut last = f64::MAX;
        for _ in 0..5 {
            let l = all.step_in_parts(&split)?;
            assert!(l < last);
            last = l;
        }
        Ok(())
    })
}

#[test]
fn groups_learn_at_rates_of_their_own() -> Done {
    each(|| {
        let all_vars = |t: &Tape<f32>| t.params().collect::<Vec<Var>>();
        let new = || {
            let slow = Optimizer::adam(0.002).clip_grad_norm(0.1);
            let fast = Optimizer::adam(0.02).clip_grad_norm(0.2);
            (slow, fast)
        };
        let mut want = Tape::new();
        let mut one = net(&mut want, false, 0.0)?;
        let vars = all_vars(&want);
        let (a, b) = vars.split_at(2);
        let (mut slow, mut fast) = new();
        for s in 0..6 {
            let opts = &mut [(&mut slow, a), (&mut fast, b)];
            Lot::new(s, ROWS).step(&mut one, &mut want, opts)?;
        }
        for split in [false, true] {
            let mut tape = Tape::new();
            let mut net = net(&mut tape, false, 0.0)?;
            let (mut slow, mut fast) = new();
            let step = recorded(&mut net, &mut tape, ROWS)?;
            let groups = [(&slow, a), (&fast, b)];
            let mut all = Sharded::grouped(mesh(2)?, &tape, &step, &groups, &Layouts::new())?;
            let step = recorded(&mut net, &mut tape, ROWS / 2)?;
            all.also(&tape, &step)?;
            for s in 0..6 {
                let lot = Lot::new(s, ROWS);
                if split {
                    let (p, q) = (lot.part(0, ROWS / 2), lot.part(ROWS / 2, ROWS));
                    all.step_in_parts(&[&p.feed(), &q.feed()])?;
                } else {
                    all.step(&lot.feed())?;
                }
            }
            assert!(all.give_back(&mut tape, &mut slow).is_err());
            all.give_back_groups(&mut tape, &mut [&mut slow, &mut fast])?;
            close(&weights(&want)?, &weights(&tape)?, 3e-5);
            // A parameter of two groups, and of none.
            let twice = [(&slow, a), (&fast, a)];
            assert!(Sharded::grouped(mesh(1)?, &tape, &step, &twice, &Layouts::new()).is_err());
            let some = [(&slow, a)];
            let mut some = Sharded::grouped(mesh(1)?, &tape, &step, &some, &Layouts::new())?;
            let was = weights(&tape)?;
            some.step(&Lot::new(1, ROWS / 2).feed())?;
            some.give_back(&mut tape, &mut slow)?;
            let now = weights(&tape)?;
            let first = IN * 12 + 12;
            assert_ne!(was[..first], now[..first]);
            assert_eq!(was[first..], now[first..]);
        }
        Ok(())
    })
}

#[test]
fn training_goes_on_to_the_bit() -> Done {
    each(|| {
        let dir = std::env::temp_dir().join(format!("mimir-sharded-{}", std::process::id()));
        for opt in [
            Optimizer::adam(0.02),
            Optimizer::sgd(0.05).momentum(0.9).dampening(0.1),
            Optimizer::nadam(0.01),
            Optimizer::lion(0.001),
        ] {
            let go = |all: &mut Sharded, from: u64, to: u64| -> mimir::Result<Vec<f64>> {
                (from..to)
                    .map(|s| all.step(&Lot::new(s, ROWS).feed()))
                    .collect()
            };
            let begin = |opt: &Optimizer<f32>| -> mimir::Result<(Tape<f32>, Sequential<f32>, Sharded, Recorded)> {
            let mut tape = Tape::new();
            let mut net = net(&mut tape, true, 0.2)?;
            let step = recorded(&mut net, &mut tape, ROWS)?;
            let all = Sharded::new(mesh(2)?, &tape, &step, opt, &Layouts::new())?;
            Ok((tape, net, all, step))
        };
            let (mut tape, mut whole, mut all, _) = begin(&opt)?;
            let want = go(&mut all, 0, 8)?;
            let mut kept = opt.clone();
            all.give_back(&mut tape, &mut kept)?;
            all.give_back_states(&mut whole);
            let (end, averages) = (weights(&tape)?, states(&mut whole));

            // Half of the steps, a checkpoint, and the other half by another.
            let (mut tape, mut half, mut all, _) = begin(&opt)?;
            let mut got = go(&mut all, 0, 4)?;
            let mut kept = opt.clone();
            all.give_back(&mut tape, &mut kept)?;
            all.give_back_states(&mut half);
            save_checkpoint(&dir, &mut half, &tape, &kept, 4)?;

            let (mut tape, mut rest, mut other, _) = begin(&opt)?;
            go(&mut other, 20, 22)?;
            let mut kept = opt.clone();
            assert_eq!(
                load_checkpoint(&dir, &mut rest, &mut tape, &mut kept)?,
                Some(4)
            );
            other.take(&tape, &kept)?;
            other.take_states(&mut rest);
            got.extend(go(&mut other, 4, 8)?);
            assert_eq!(want, got);
            other.give_back(&mut tape, &mut kept)?;
            other.give_back_states(&mut rest);
            assert_eq!(end, weights(&tape)?);
            for (a, b) in averages.iter().zip(states(&mut rest)) {
                assert!((a - b).abs() < 1e-12);
            }
        }
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    })
}
