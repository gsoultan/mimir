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

//! Networks that learn to make more of what they are shown: a generative
//! adversarial network (Goodfellow et al. 2014), a variational autoencoder
//! (Kingma & Welling 2014) and a diffusion model (Ho et al. 2020). They draw
//! MNIST's digits, and the last one also two moons of points:
//!
//! ```text
//! cargo run --release --example generators -- gan|vae|diffusion|moons
//!     [mnist=data/mnist] [out=NAME.png] [epochs=N] [batch=N] [rate=X]
//!     [hidden=N] [seed=1] [steps=N] [ddim=STRIDE]
//! ```
//!
//! After every epoch the picture `out` shows what it makes. MNIST is
//! downloaded into its directory if it is not there. `ddim` draws with every
//! `STRIDE`-th step of the diffusion alone.

mod common;

use common::Options;
use mimir::data::{download_mnist, mnist};
use mimir::distributions::tape::{kl, Bernoulli, Distribution, Normal, Reparameterized};
use mimir::nn::{loss, optim::Optimizer, shuffled, Activation, Linear, Module, Sequential};
use mimir::random::Rng;
use mimir::tensor::{Tape, Tensor, Var};
use mimir::{Result, StatError};
use std::time::Instant;

const SIDE: usize = 28;
const PIXELS: usize = SIDE * SIDE;
/// The digits of a picture, in rows of 8.
const DIGITS: usize = 64;

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let o = Options::read();
    let seed: u64 = o.get("seed", 1);
    let task = o.word(0).to_owned();
    let out: String = o.get("out", format!("{task}.png"));
    let images = || -> Result<(Tensor<f32>, Tensor<f32>)> {
        let dir: String = o.get("mnist", "data/mnist".into());
        download_mnist(&dir)?;
        let (train, test) = mnist(&dir)?;
        let flat = |x: &Tensor<f32>| Tensor::from_vec(&[x.dims()[0], PIXELS], x.data().to_vec());
        Ok((flat(train.x())?, flat(test.x())?))
    };
    match task.as_str() {
        "gan" => gan(&o, &signed(images()?.0), &out, seed)?,
        "vae" => vae(&o, &images()?, &out, seed)?,
        "diffusion" => diffusion(&o, &signed(images()?.0), &out, seed)?,
        "moons" => diffusion(&o, &moons(8192, 0.05, seed)?, &out, seed)?,
        _ => println!("generators gan|vae|diffusion|moons [key=value]..."),
    }
    Ok(())
}

/// Pixels of `[0, 1]` in `[-1, 1]`.
fn signed(mut x: Tensor<f32>) -> Tensor<f32> {
    x.data_mut().iter_mut().for_each(|v| *v = 2.0 * *v - 1.0);
    x
}

/// Standard normal noise `[n, d]`.
fn noise(tape: &mut Tape<f32>, rng: &mut Rng, n: usize, d: usize) -> Result<Var> {
    tape.input_fn(&[n, d], |_| rng.standard_normal() as f32)
}

fn item(tape: &Tape<f32>, v: Var) -> Result<f64> {
    let first = tape.value(v)?.data().first();
    first.map(|&v| f64::from(v)).ok_or(StatError::EmptyInput)
}

/// Passes over `n` examples in batches of `batch`, each pass in an order of
/// its own, and prints the means of what `step` gives for the rows of each.
/// After a pass, `step` gets no rows.
fn epochs(
    (n, batch, count): (usize, usize, usize),
    names: &[&str],
    seed: u64,
    mut step: impl FnMut(Option<&[usize]>) -> Result<Vec<f64>>,
) -> Result<()> {
    let mut rng = Rng::seed_from_u64(!seed);
    for epoch in 1..=count {
        let clock = Instant::now();
        let (mut sum, mut steps) = (vec![0.0; names.len()], 0.0);
        for rows in shuffled(n, &mut rng).chunks_exact(batch) {
            for (s, v) in sum.iter_mut().zip(step(Some(rows))?) {
                *s += v;
            }
            steps += 1.0;
        }
        print!("epoch {epoch:3}");
        for (name, s) in names.iter().zip(&sum) {
            print!("  {name} {:.3}", s / steps);
        }
        println!("  {:.1} s", clock.elapsed().as_secs_f64());
        step(None)?;
    }
    Ok(())
}

// ----- the adversaries ---------------------------------------------------

/// Three layers, with leaky ReLUs between them.
fn perceptron(tape: &mut Tape<f32>, widths: [usize; 4], rng: &mut Rng) -> Result<Sequential<f32>> {
    let [a, b, c, d] = widths;
    Ok(Sequential::new()
        .add(Linear::new(tape, a, b, rng)?)
        .add(Activation::LeakyRelu(0.2))
        .add(Linear::new(tape, b, c, rng)?)
        .add(Activation::LeakyRelu(0.2))
        .add(Linear::new(tape, c, d, rng)?))
}

/// One network makes pictures of noise, and the other tells them from real
/// ones: each learns from the other, with Adam as DCGAN sets it.
fn gan(o: &Options, x: &Tensor<f32>, out: &str, seed: u64) -> Result<()> {
    let (batch, rate, hidden) = (
        o.get("batch", 64),
        o.get("rate", 2e-4),
        o.get("hidden", 256),
    );
    let codes: usize = o.get("noise", 64);
    let mut rng = Rng::seed_from_u64(seed);
    let tape = &mut Tape::new();
    let mut maker =
        perceptron(tape, [codes, hidden, 2 * hidden, PIXELS], &mut rng)?.add(Activation::Tanh);
    let mut judge = perceptron(tape, [PIXELS, 2 * hidden, hidden, 1], &mut rng)?;
    let (made_by, judged_by) = (maker.params(), judge.params());
    let adam = || Optimizer::adam(rate).betas(0.5, 0.999);
    let (mut make, mut tell) = (adam(), adam());
    // Only one of the two learns at a time.
    let turn = |tape: &mut Tape<f32>, maker: bool| -> Result<()> {
        tape.reset();
        tape.zero_grad();
        let all = made_by.iter().map(|&p| (p, maker));
        let mut all = all.chain(judged_by.iter().map(|&p| (p, !maker)));
        all.try_for_each(|(p, on)| tape.set_trainable(p, on))
    };
    let runs = (x.dims()[0], batch, o.get("epochs", 20));
    epochs(runs, &["discriminator", "generator"], seed, |rows| {
        let Some(rows) = rows else {
            tape.reset();
            let z = noise(tape, &mut Rng::seed_from_u64(seed), DIGITS, codes)?;
            let made = maker.forward(tape, z)?;
            grid(out, tape.value(made)?.data(), -1.0, 1.0)?;
            return Ok(Vec::new());
        };
        turn(tape, false)?;
        let real = tape.input_rows(x, rows)?;
        let z = noise(tape, &mut rng, batch, codes)?;
        let made = maker.forward(tape, z)?;
        let both = tape.cat(&[real, made], 0)?;
        let odds = judge.forward(tape, both)?;
        let y = tape.input_fn(&[2 * batch, 1], |i| if i < batch { 1.0 } else { 0.0 })?;
        let l = loss::bce_with_logits(tape, odds, y)?;
        let l = tape.scale(l, 2.0)?;
        tape.backward(l)?;
        let told = item(tape, l)?;
        tell.step(tape)?;

        turn(tape, true)?;
        let z = noise(tape, &mut rng, batch, codes)?;
        let made = maker.forward(tape, z)?;
        let odds = judge.forward(tape, made)?;
        let y = tape.input_fn(&[batch, 1], |_| 1.0)?;
        let l = loss::bce_with_logits(tape, odds, y)?;
        tape.backward(l)?;
        let fooled = item(tape, l)?;
        make.step(tape)?;
        Ok(vec![told, fooled])
    })
}

// ----- the autoencoder ---------------------------------------------------

/// An encoder from a picture to a normal distribution of codes, and a decoder
/// from a code to the chance of each pixel.
struct Vae {
    encode: Linear,
    loc: Linear,
    scale: Linear,
    decode: Linear,
    out: Linear,
}

impl Vae {
    fn new(tape: &mut Tape<f32>, hidden: usize, codes: usize, rng: &mut Rng) -> Result<Self> {
        Ok(Self {
            encode: Linear::new(tape, PIXELS, hidden, rng)?,
            loc: Linear::new(tape, hidden, codes, rng)?,
            scale: Linear::new(tape, hidden, codes, rng)?,
            decode: Linear::new(tape, codes, hidden, rng)?,
            out: Linear::new(tape, hidden, PIXELS, rng)?,
        })
    }

    /// The log odds of the pixels for codes `z`.
    fn odds(&mut self, tape: &mut Tape<f32>, z: Var) -> Result<Var> {
        let h = self.decode.forward(tape, z)?;
        let h = tape.relu(h)?;
        self.out.forward(tape, h)
    }

    /// The mean over pictures `x` of a lower bound of their log chance,
    /// `E[ln p(x | z)] − KL(q(z | x) ‖ N(0, 1))`, from one code of each.
    fn bound(&mut self, tape: &mut Tape<f32>, x: Var, seed: u64) -> Result<Var> {
        let h = self.encode.forward(tape, x)?;
        let h = tape.relu(h)?;
        let loc = self.loc.forward(tape, h)?;
        let scale = self.scale.forward(tape, h)?;
        let codes = Normal::new(loc, tape.exp(scale)?);
        let z = codes.rsample(tape, seed, &[])?;
        let odds = self.odds(tape, z)?;
        let fit = Bernoulli::from_logits(odds).log_prob(tape, x)?;
        let fit = tape.sum(fit, 1, false)?;
        let (zero, one) = (tape.input_fn(&[1], |_| 0.0)?, tape.input_fn(&[1], |_| 1.0)?);
        let far = kl(tape, &codes, &Normal::new(zero, one))?;
        let far = tape.sum(far, 1, false)?;
        let bound = tape.sub(fit, far)?;
        tape.mean(bound, 0, false)
    }
}

fn vae(o: &Options, (x, test): &(Tensor<f32>, Tensor<f32>), out: &str, seed: u64) -> Result<()> {
    let (batch, codes) = (o.get("batch", 128), o.get("codes", 20));
    let mut rng = Rng::seed_from_u64(seed);
    let tape = &mut Tape::new();
    let mut net = Vae::new(tape, o.get("hidden", 400), codes, &mut rng)?;
    let mut adam = Optimizer::adam(o.get("rate", 1e-3));
    let runs = (x.dims()[0], batch, o.get("epochs", 10));
    epochs(runs, &["bound"], seed, |rows| {
        tape.reset();
        let Some(rows) = rows else {
            let x = tape.input(test)?;
            let bound = net.bound(tape, x, !seed)?;
            println!("    of digits it has not seen {:.3}", item(tape, bound)?);
            tape.reset();
            let z = noise(tape, &mut Rng::seed_from_u64(seed), DIGITS, codes)?;
            let odds = net.odds(tape, z)?;
            let chance = tape.sigmoid(odds)?;
            grid(out, tape.value(chance)?.data(), 0.0, 1.0)?;
            return Ok(Vec::new());
        };
        tape.zero_grad();
        let x = tape.input_rows(x, rows)?;
        let bound = net.bound(tape, x, seed + adam.steps())?;
        let l = tape.neg(bound)?;
        tape.backward(l)?;
        adam.step(tape)?;
        Ok(vec![item(tape, bound)?])
    })
}

// ----- the diffusion -----------------------------------------------------

/// Noise is added to an example in steps, and the network learns to take it
/// away: from `x` at step `t` it tells the velocity `√ā·noise − √(1−ā)·x₀` of
/// Salimans & Ho (2022), with `ā` the share of the example that is left.
struct Diffusion {
    time: [Linear; 2],
    input: Linear,
    hidden: [Linear; 2],
    out: Linear,
    width: usize,
    waves: usize,
    /// The noise that each step adds, and what is left after it.
    beta: Vec<f64>,
    left: Vec<f64>,
}

impl Diffusion {
    fn new(
        tape: &mut Tape<f32>,
        [width, hidden, waves, steps]: [usize; 4],
        rng: &mut Rng,
    ) -> Result<Self> {
        let scale = 1000.0 / steps as f64;
        let (low, high) = (1e-4 * scale, (0.02 * scale).min(0.999));
        let at = |t: usize| t as f64 / (steps.max(2) - 1) as f64;
        let beta: Vec<f64> = (0..steps).map(|t| low + (high - low) * at(t)).collect();
        let mut rest = 1.0;
        let left = beta.iter().map(|b| {
            rest *= 1.0 - b;
            rest
        });
        let mut layer = |a, b| Linear::new(tape, a, b, rng);
        Ok(Self {
            left: left.collect(),
            beta,
            time: [layer(waves, hidden)?, layer(hidden, hidden)?],
            input: layer(width, hidden)?,
            hidden: [layer(hidden, hidden)?, layer(hidden, hidden)?],
            out: layer(hidden, width)?,
            width,
            waves,
        })
    }

    /// The velocity of each row of `x` at its step of `steps`.
    fn velocity(&mut self, tape: &mut Tape<f32>, x: Var, steps: &[usize]) -> Result<Var> {
        // The step as sines and cosines, from fast ones to slow ones.
        let (d, half) = (self.waves, self.waves / 2);
        let t = tape.input_fn(&[steps.len(), d], |i| {
            let (row, k) = (i / d, i % d);
            let slow = (k % half) as f64 / (half.max(2) - 1) as f64;
            let angle = steps[row] as f64 * 10_000f64.powf(-slow);
            (if k < half { angle.sin() } else { angle.cos() }) as f32
        })?;
        let t = self.time[0].forward(tape, t)?;
        let t = tape.silu(t)?;
        let t = self.time[1].forward(tape, t)?;
        let h = self.input.forward(tape, x)?;
        let h = tape.add(h, t)?;
        let mut h = tape.silu(h)?;
        for layer in &mut self.hidden {
            let r = tape.add(h, t)?;
            let r = layer.forward(tape, r)?;
            let r = tape.silu(r)?;
            h = tape.add(h, r)?;
        }
        self.out.forward(tape, h)
    }

    /// The error of the velocities of `x` with noise of a random step added.
    fn loss(&mut self, tape: &mut Tape<f32>, x: Var, rng: &mut Rng) -> Result<Var> {
        let n = tape.value(x)?.dims()[0];
        let steps: Vec<usize> = (0..n)
            .map(|_| rng.index(self.beta.len()).unwrap_or(0))
            .collect();
        let eps = noise(tape, rng, n, self.width)?;
        let a = tape.input_fn(&[n, 1], |i| self.left[steps[i]].sqrt() as f32)?;
        let b = tape.input_fn(&[n, 1], |i| (1.0 - self.left[steps[i]]).sqrt() as f32)?;
        let mut mix = |p, q, r, s, minus: bool| -> Result<Var> {
            let (u, v) = (tape.mul(p, q)?, tape.mul(r, s)?);
            if minus {
                tape.sub(u, v)
            } else {
                tape.add(u, v)
            }
        };
        let noisy = mix(x, a, eps, b, false)?;
        let want = mix(eps, a, x, b, true)?;
        let v = self.velocity(tape, noisy, &steps)?;
        loss::mse(tape, v, want)
    }

    /// `n` examples made of noise, through every step or, with `stride` above
    /// 0, every `stride`-th and without more noise (Song et al. 2021).
    fn sample(
        &mut self,
        tape: &mut Tape<f32>,
        n: usize,
        stride: usize,
        seed: u64,
    ) -> Result<Vec<f32>> {
        let mut rng = Rng::seed_from_u64(seed);
        let mut normal = || rng.standard_normal();
        let mut x: Vec<f32> = (0..n * self.width).map(|_| normal() as f32).collect();
        for t in (0..self.beta.len()).rev().step_by(stride.max(1)) {
            tape.reset();
            let xv = tape.input_slice(&[n, self.width], &x)?;
            let v = self.velocity(tape, xv, &vec![t; n])?;
            let left = self.left[t];
            let before = t.checked_sub(stride.max(1)).map_or(1.0, |s| self.left[s]);
            let (a, b) = (left.sqrt(), (1.0 - left).sqrt());
            for (x, &v) in x.iter_mut().zip(tape.value(v)?.data()) {
                let (now, v) = (f64::from(*x), f64::from(v));
                // The example it seems to come from, kept in its range.
                let x0 = (a * now - b * v).clamp(-1.0, 1.0);
                *x = if stride > 0 {
                    let eps = (now - a * x0) / b;
                    before.sqrt() * x0 + (1.0 - before).sqrt() * eps
                } else {
                    let (beta, rest) = (self.beta[t], 1.0 - left);
                    let mean = beta * before.sqrt() / rest * x0
                        + (1.0 - before) * (1.0 - beta).sqrt() / rest * now;
                    let spread = (beta * (1.0 - before) / rest).sqrt();
                    mean + if t > 0 { spread * normal() } else { 0.0 }
                } as f32;
            }
        }
        Ok(x)
    }
}

fn diffusion(o: &Options, x: &Tensor<f32>, out: &str, seed: u64) -> Result<()> {
    let &[n, width] = x.dims() else {
        return Err(StatError::EmptyInput);
    };
    let points = width == 2;
    let or = |a, b| if points { a } else { b };
    let batch = o.get("batch", or(256, 128));
    let sizes = [
        width,
        o.get("hidden", or(128, 1024)),
        o.get("waves", or(32, 128)),
        o.get("steps", or(100, 500)),
    ];
    let stride: usize = o.get("ddim", 0);
    let mut rng = Rng::seed_from_u64(seed);
    let mut tape = Tape::new();
    let mut net = Diffusion::new(&mut tape, sizes, &mut rng)?;
    let mut adam = Optimizer::adam(o.get("rate", if points { 3e-3 } else { 5e-4 }));
    // The running average of the weights draws better than those of any step.
    let all: Vec<Var> = tape.params().collect();
    let mut average: Vec<Vec<f32>> = Vec::new();
    for &p in &all {
        average.push(tape.value(p)?.data().to_vec());
    }
    let count = o.get("epochs", or(200, 20));
    epochs((n, batch, count), &["loss"], seed, |rows| {
        let Some(rows) = rows else {
            return Ok(Vec::new());
        };
        tape.reset();
        tape.zero_grad();
        let x = tape.input_rows(x, rows)?;
        let l = net.loss(&mut tape, x, &mut rng)?;
        tape.backward(l)?;
        adam.step(&mut tape)?;
        let s = adam.steps() as f64;
        let keep = ((1.0 + s) / (10.0 + s)).min(0.999) as f32;
        for (&p, average) in all.iter().zip(&mut average) {
            for (a, &w) in average.iter_mut().zip(tape.value(p)?.data()) {
                *a = keep * *a + (1.0 - keep) * w;
            }
        }
        Ok(vec![item(&tape, l)?])
    })?;
    for (&p, average) in all.iter().zip(&average) {
        tape.param_mut(p)?.0.copy_from_slice(average);
    }
    let clock = Instant::now();
    let made = net.sample(&mut tape, or(2000, DIGITS), stride, seed)?;
    println!("drawn in {:.2} s", clock.elapsed().as_secs_f64());
    if points {
        scatter(out, &made)?;
    } else {
        grid(out, &made, -1.0, 1.0)?;
    }
    Ok(())
}

/// Points of two half circles that reach into one another.
fn moons(n: usize, spread: f64, seed: u64) -> Result<Tensor<f32>> {
    let mut rng = Rng::seed_from_u64(seed);
    let mut xy = Vec::with_capacity(2 * n);
    for i in 0..n {
        let (y, x) = (std::f64::consts::PI * rng.next_f64()).sin_cos();
        let (x, y) = if i % 2 == 1 {
            (1.0 - x, 0.5 - y)
        } else {
            (x, y)
        };
        for (v, middle) in [(x, 0.5), (y, 0.25)] {
            xy.push(((v + spread * rng.standard_normal() - middle) / 1.8) as f32);
        }
    }
    Tensor::from_vec(&[n, 2], xy)
}

// ----- pictures ----------------------------------------------------------

/// Writes digits of values from `low` to `high` in rows of 8.
fn grid(path: &str, images: &[f32], low: f32, high: f32) -> std::io::Result<()> {
    let (step, rows) = (SIDE + 2, images.len() / PIXELS / 8);
    let (w, h) = (8 * step + 2, rows * step + 2);
    let mut gray = vec![0u8; w * h];
    for (i, image) in images.as_chunks::<PIXELS>().0.iter().enumerate() {
        let (top, left) = (2 + i / 8 * step, 2 + i % 8 * step);
        for (j, v) in image.iter().enumerate() {
            let at = (top + j / SIDE) * w + left + j % SIDE;
            gray[at] = (255.0 * (v - low) / (high - low)).clamp(0.0, 255.0) as u8;
        }
    }
    png(path, w, &gray)
}

/// Writes points of `[-1, 1]²`.
fn scatter(path: &str, xy: &[f32]) -> std::io::Result<()> {
    const W: usize = 400;
    let mut gray = vec![255u8; W * W];
    for p in xy.as_chunks::<2>().0 {
        let at = |v: f32| (((v + 1.0) / 2.0 * W as f32) as usize).clamp(1, W - 2);
        let (x, y) = (at(p[0]), W - 1 - at(p[1]));
        for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            gray[(y - dy) * W + x - dx] = 40;
        }
    }
    png(path, W, &gray)
}

/// Writes a PNG of gray pixels in rows of `w`, without compression.
fn png(path: &str, w: usize, gray: &[u8]) -> std::io::Result<()> {
    let rows = gray
        .chunks_exact(w)
        .flat_map(|r| std::iter::once(0).chain(r.iter().copied()));
    let raw: Vec<u8> = rows.collect();
    let mut z = vec![0x78, 0x01];
    let parts = raw.chunks(0xFFFF);
    let last = parts.len().saturating_sub(1);
    for (i, part) in parts.enumerate() {
        let n = part.len() as u16;
        z.push(u8::from(i == last));
        z.extend(n.to_le_bytes());
        z.extend((!n).to_le_bytes());
        z.extend(part);
    }
    let (a, b) = raw.iter().fold((1u32, 0u32), |(a, b), &v| {
        let a = (a + u32::from(v)) % 65_521;
        (a, (b + a) % 65_521)
    });
    z.extend((b << 16 | a).to_be_bytes());
    let mut head = Vec::new();
    head.extend((w as u32).to_be_bytes());
    head.extend(((gray.len() / w) as u32).to_be_bytes());
    head.extend([8, 0, 0, 0, 0]);
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    for (name, data) in [(b"IHDR", &head), (b"IDAT", &z), (b"IEND", &Vec::new())] {
        out.extend((data.len() as u32).to_be_bytes());
        let from = out.len();
        out.extend(name);
        out.extend(data);
        let crc = out[from..].iter().fold(!0u32, |c, &v| {
            (0..8).fold(c ^ u32::from(v), |c, _| (c >> 1) ^ (0xEDB8_8320 * (c & 1)))
        });
        out.extend((!crc).to_be_bytes());
    }
    std::fs::write(path, out)
}
