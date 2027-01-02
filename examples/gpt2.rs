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

//! Trains GPT-2 (Radford et al. 2019) on a text, a byte a token, and writes
//! more of it.
//!
//! ```text
//! curl -O https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
//! cargo run --release --example gpt2 -- train input.txt [model=gpt2.bin]
//!     [size=small] [context=128] [batch=16] [steps=1000] [rate=0.001]
//!     [warmup=100] [clip=1] [decay=0.1] [every=50] [tests=8] [seed=1]
//! cargo run --release --example gpt2 -- write [model=gpt2.bin] [prompt=ROMEO:]
//!     [tokens=500] [temperature=0.8] [top_k=40] [seed=1]
//! ```
//!
//! `size` is `tiny`, `small`, `base` or `gpt2`, GPT-2's smallest. It saves the
//! model at every line that it prints, and starts from it if it is there.

mod common;

use common::Options;
use mimir::llm::Sampler;
use mimir::nn::optim::{schedule, Optimizer};
use mimir::nn::{checkpoint, DecoderBlock, KvCache, LayerNorm, Module};
use mimir::random::Rng;
use mimir::tensor::{Tape, Tensor, Var};
use mimir::{Result, StatError};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::time::Instant;

const VOCAB: usize = 256;

/// Width, heads and blocks.
fn size(name: &str) -> Option<[usize; 3]> {
    Some(match name {
        "tiny" => [64, 4, 2],
        "small" => [128, 4, 4],
        "base" => [256, 8, 6],
        "gpt2" => [768, 12, 12],
        _ => return None,
    })
}

struct Gpt2 {
    tape: Tape<f32>,
    shape: [usize; 4],
    /// The vector of each token, which also give the logits.
    tokens: Var,
    /// The vector of each place in the text.
    places: Var,
    blocks: Vec<DecoderBlock>,
    norm: LayerNorm,
}

impl Gpt2 {
    fn new(shape: [usize; 4], seed: u64) -> Result<Self> {
        let [width, heads, blocks, context] = shape;
        let mut rng = Rng::seed_from_u64(seed);
        let mut tape = Tape::new();
        let mut table = |tape: &mut Tape<f32>, n: usize| -> Result<Var> {
            let all = (0..n * width).map(|_| 0.02 * rng.standard_normal() as f32);
            tape.param(Tensor::from_vec(&[n, width], all.collect())?)
        };
        let (tokens, places) = (table(&mut tape, VOCAB)?, table(&mut tape, context)?);
        let blocks = (0..blocks).map(|_| DecoderBlock::gpt2(&mut tape, width, heads, &mut rng));
        let blocks = blocks.collect::<Result<_>>()?;
        let norm = LayerNorm::new(&mut tape, width)?;
        Ok(Self {
            tape,
            shape,
            tokens,
            places,
            blocks,
            norm,
        })
    }

    /// The logits after each of `ids`, `[batch · length, 256]`, which are
    /// texts of one length; or after what `caches` hold, for one text.
    fn run(&mut self, ids: &[usize], batch: usize, caches: &mut [KvCache<f32>]) -> Result<Var> {
        let (tape, width) = (&mut self.tape, self.shape[0]);
        tape.reset();
        let (length, from) = (ids.len() / batch, caches.first().map_or(0, KvCache::len));
        let places: Vec<usize> = (0..ids.len()).map(|i| from + i % length).collect();
        let x = tape.index_select(self.tokens, ids)?;
        let p = tape.index_select(self.places, &places)?;
        let x = tape.add(x, p)?;
        let mut x = tape.reshape(x, &[batch, length, width])?;
        let mut caches = caches.iter_mut();
        for block in &mut self.blocks {
            x = block.step(tape, x, caches.next())?;
        }
        let x = self.norm.forward(tape, x)?;
        let x = tape.reshape(x, &[ids.len(), width])?;
        let table = tape.transpose(self.tokens, 0, 1)?;
        tape.matmul(x, table)
    }

    fn item(&self, v: Var) -> Result<f64> {
        let first = self.tape.value(v)?.data().first();
        first.map(|&v| f64::from(v)).ok_or(StatError::EmptyInput)
    }

    /// Saves the shape and the weights, in a file that takes the old one's
    /// place once it is whole.
    fn save(&self, path: &str) -> Result<()> {
        let part = format!("{path}.part");
        let mut w = BufWriter::new(std::fs::File::create(&part)?);
        for n in self.shape {
            w.write_all(&(n as u32).to_le_bytes())?;
        }
        checkpoint::save(&self.tape, &mut w)?;
        w.flush()?;
        Ok(std::fs::rename(part, path)?)
    }

    fn open(path: &str) -> Result<Self> {
        let mut r = BufReader::new(std::fs::File::open(path)?);
        let mut shape = [0; 4];
        for n in &mut shape {
            let mut b = [0; 4];
            r.read_exact(&mut b)?;
            *n = u32::from_le_bytes(b) as usize;
        }
        if shape.iter().any(|n| !(1..1 << 16).contains(n)) {
            return Err(StatError::BadModel("no model that this program saved"));
        }
        let mut model = Self::new(shape, 0)?;
        checkpoint::load(&mut model.tape, &mut r)?;
        Ok(model)
    }

    /// Writes `count` tokens after `prompt`. The last half of the text stays
    /// when it does not fit in the context.
    fn write(&mut self, prompt: &str, count: usize, pick: &mut Sampler) -> Result<()> {
        let [width, heads, blocks, context] = self.shape;
        let cache = || KvCache::new(1, heads, context, width / heads);
        let mut caches = (0..blocks).map(|_| cache()).collect::<Result<Vec<_>>>()?;
        let mut text: Vec<usize> = prompt.bytes().map(usize::from).collect();
        let mut new = text[text.len().saturating_sub(context)..].to_vec();
        let (mut out, clock) = (std::io::stdout().lock(), Instant::now());
        out.write_all(prompt.as_bytes())?;
        for _ in 0..count {
            if caches[0].len() + new.len() > context {
                caches.iter_mut().for_each(KvCache::clear);
                new = text[text.len() - context / 2..].to_vec();
            }
            let logits = self.run(&new, 1, &mut caches)?;
            let last = self.tape.value(logits)?.data();
            let token = pick.sample(&last[last.len() - VOCAB..])?;
            text.push(token);
            new = vec![token];
            out.write_all(&[token as u8])?;
            out.flush()?;
        }
        let rate = count as f64 / clock.elapsed().as_secs_f64();
        Ok(writeln!(out, "\n({count} tokens, {rate:.0} a second)")?)
    }
}

fn train(o: &Options, file: &str) -> Result<Gpt2> {
    let text = std::fs::read(o.word(1))?;
    let (batch, context) = (o.get("batch", 16), o.get("context", 128));
    let (steps, rate, warm) = (
        o.get("steps", 1000),
        o.get("rate", 1e-3),
        o.get("warmup", 100),
    );
    let (every, tests): (usize, usize) = (o.get("every", 50), o.get("tests", 8));
    let seed = o.get("seed", 1);
    let shape = size(&o.get("size", "small".to_owned()));
    let [width, heads, blocks] = shape.ok_or(StatError::InvalidParameter("size"))?;
    let mut model = if Path::new(file).exists() {
        println!("going on with {file}");
        Gpt2::open(file)?
    } else {
        Gpt2::new([width, heads, blocks, context], seed)?
    };
    let context = model.shape[3];
    // A tenth of the text is to test on.
    let (learn, test) = text.split_at(text.len() - text.len() / 10);
    if test.len() <= context + 1 {
        return Err(StatError::InvalidParameter("a longer text"));
    }
    let weights: usize = model
        .tape
        .params()
        .map(|p| model.tape.value(p).map_or(0, |t| t.data().len()))
        .sum();
    println!(
        "{} tokens, {weights} weights, {batch} texts of {context} a step",
        text.len()
    );
    let mut adam = Optimizer::adamw(rate)
        .weight_decay(o.get("decay", 0.1))
        .clip_grad_norm(o.get("clip", 1.0));
    let draw = |from: &[u8], rng: &mut Rng| {
        let (mut x, mut y) = (Vec::new(), Vec::new());
        for _ in 0..batch {
            let at = rng.index(from.len() - context).unwrap_or(0);
            x.extend(from[at..at + context].iter().map(|&b| usize::from(b)));
            y.extend(from[at + 1..=at + context].iter().map(|&b| usize::from(b)));
        }
        (x, y)
    };
    let (mut rng, mut clock) = (Rng::seed_from_u64(seed + 1), Instant::now());
    let (mut sum, mut count) = (0.0, 0);
    for step in 0..steps {
        adam.set_lr(if step < warm {
            schedule::warmup(rate, 0.0, warm, step + 1)
        } else {
            schedule::cosine(rate, rate / 10.0, steps - warm, step - warm)
        });
        let (x, y) = draw(learn, &mut rng);
        let logits = model.run(&x, batch, &mut [])?;
        let l = model.tape.cross_entropy(logits, &y)?;
        model.tape.zero_grad();
        model.tape.backward(l)?;
        adam.step(&mut model.tape)?;
        sum += model.item(l)?;
        count += 1;
        if (step + 1) % every == 0 || step + 1 == steps {
            let speed = (count * batch * context) as f64 / clock.elapsed().as_secs_f64();
            // The same texts at every test.
            let mut same = Rng::seed_from_u64(seed + 2);
            let mut unseen = 0.0;
            for _ in 0..tests {
                let (x, y) = draw(test, &mut same);
                let logits = model.run(&x, batch, &mut [])?;
                let l = model.tape.cross_entropy(logits, &y)?;
                unseen += model.item(l)? / tests as f64;
            }
            println!(
                "step {:5}  loss {:.3}  on text it has not seen {unseen:.3}  {speed:.0} tokens a second",
                step + 1,
                sum / count as f64
            );
            model.save(file)?;
            (sum, count, clock) = (0.0, 0, Instant::now());
        }
    }
    Ok(model)
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let o = Options::read();
    let file: String = o.get("model", "gpt2.bin".into());
    let mut model = match o.word(0) {
        "train" => train(&o, &file)?,
        "write" => Gpt2::open(&file)?,
        _ => {
            println!("gpt2 train TEXT|write [key=value]...");
            return Ok(());
        }
    };
    let mut pick = Sampler::new(
        o.get("temperature", 0.8),
        o.get("top_k", 40),
        1.0,
        o.get("seed", 1),
    )?;
    let prompt: String = o.get("prompt", "\n".into());
    model.write(&prompt, o.get("tokens", 500), &mut pick)?;
    Ok(())
}
