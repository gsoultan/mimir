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

//! Tells the topic of scientific papers from their words and from what they
//! cite, with the graph network of Kipf & Welling (2017): two convolutions
//! over the citations, of which 20 papers of each topic have a label.
//!
//! ```text
//! cargo run --release --example papers -- [epochs=200] [hidden=16] [rate=0.01] [seed=1]
//! ```
//!
//! The papers are made up, with the numbers of the Cora data set.

mod common;

use common::Options;
use mimir::nn::{optim::Optimizer, Dropout, GcnConv, Graph, Module};
use mimir::random::Rng;
use mimir::tensor::{Tape, Tensor, Var};
use mimir::{Result, StatError};
use std::time::Instant;

const PAPERS: usize = 2708;
const LINKS: usize = 5278;
const WORDS: usize = 1433;
const TOPICS: usize = 7;
/// The share of citations within a topic, and of a paper's words that are
/// from its topic's own.
const WITHIN: f64 = 0.75;
const FOCUS: f64 = 0.3;
const WORDS_PER_PAPER: usize = 18;
/// Labels of each topic, and papers to choose the epoch by and to test on.
const LABELS: usize = 20;
const CHOOSE: usize = 500;
const TEST: usize = 1000;

struct Papers {
    graph: Graph,
    /// Each paper's words, which sum to 1.
    words: Tensor<f32>,
    topic: Vec<usize>,
    learn: Vec<usize>,
    choose: Vec<usize>,
    test: Vec<usize>,
}

fn papers(seed: u64) -> Result<Papers> {
    let mut rng = Rng::seed_from_u64(seed);
    let mut below = |n: usize| rng.index(n).unwrap_or(0);
    let topic: Vec<usize> = (0..PAPERS).map(|_| below(TOPICS)).collect();
    let mut of_topic = vec![Vec::new(); TOPICS];
    for (p, &t) in topic.iter().enumerate() {
        of_topic[t].push(p);
    }
    let (mut from, mut to) = (Vec::new(), Vec::new());
    let share = |below: &mut dyn FnMut(usize) -> usize| below(1 << 20) as f64 / f64::from(1 << 20);
    while from.len() < 2 * LINKS {
        let a = below(PAPERS);
        let b = if share(&mut below) < WITHIN {
            let same = &of_topic[topic[a]];
            same[below(same.len())]
        } else {
            below(PAPERS)
        };
        if a != b {
            // A citation joins both papers.
            from.extend([a, b]);
            to.extend([b, a]);
        }
    }
    let own = WORDS / TOPICS;
    let mut words = vec![0f32; PAPERS * WORDS];
    for (row, &t) in words.as_chunks_mut::<WORDS>().0.iter_mut().zip(&topic) {
        for _ in 0..=below(2 * WORDS_PER_PAPER) {
            let special = share(&mut below) < FOCUS;
            let w = if special {
                t * own + below(own)
            } else {
                below(WORDS)
            };
            row[w] = 1.0;
        }
        let sum: f32 = row.iter().sum();
        row.iter_mut().for_each(|v| *v /= sum);
    }
    let learn: Vec<usize> = (of_topic.iter())
        .flat_map(|all| all.iter().take(LABELS).copied())
        .collect();
    let mut rest = rng.permutation(PAPERS);
    rest.retain(|p| !learn.contains(p));
    Ok(Papers {
        graph: Graph::new(PAPERS, &from, &to)?,
        words: Tensor::from_vec(&[PAPERS, WORDS], words)?,
        topic,
        learn,
        test: rest[CHOOSE..CHOOSE + TEST].to_vec(),
        choose: rest[..CHOOSE].to_vec(),
    })
}

/// Two convolutions, with a ReLU and dropout between them.
struct Network {
    first: GcnConv,
    second: GcnConv,
    drop: Dropout,
}

impl Network {
    fn run(&mut self, tape: &mut Tape<f32>, papers: &Papers, training: bool) -> Result<Var> {
        <Dropout as Module<f32>>::set_training(&mut self.drop, training);
        tape.reset();
        let x = tape.input(&papers.words)?;
        let h = self.first.convolve(tape, &papers.graph, x)?;
        let h = tape.relu(h)?;
        let h = self.drop.forward(tape, h)?;
        self.second.convolve(tape, &papers.graph, h)
    }
}

/// The share of papers `of` whose largest logit is their topic's.
fn right(tape: &Tape<f32>, logits: Var, papers: &Papers, of: &[usize]) -> Result<f64> {
    let rows = tape.value(logits)?.data().as_chunks::<TOPICS>().0;
    let best = |r: &[f32]| (0..TOPICS).fold(0, |b, i| if r[i] > r[b] { i } else { b });
    let n = of
        .iter()
        .filter(|&&p| best(&rows[p]) == papers.topic[p])
        .count();
    Ok(n as f64 / of.len() as f64)
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let o = Options::read();
    let (epochs, hidden) = (o.get("epochs", 200), o.get("hidden", 16));
    let (rate, seed) = (o.get("rate", 0.01), o.get("seed", 1));
    let papers = papers(seed)?;
    let (n, links) = (papers.learn.len(), papers.graph.edges() / 2);
    println!("{PAPERS} papers of {TOPICS} topics, {links} citations, {WORDS} words, {n} labels");
    let mut rng = Rng::seed_from_u64(seed);
    let mut tape = Tape::new();
    let mut net = Network {
        first: GcnConv::new(&mut tape, WORDS, hidden, &mut rng)?,
        second: GcnConv::new(&mut tape, hidden, TOPICS, &mut rng)?,
        drop: Dropout::new(0.5, seed)?,
    };
    // Only the first layer's weights decay.
    let layers = [net.first.params(), net.second.params()];
    let mut steps = [
        Optimizer::adam(rate).weight_decay(5e-4),
        Optimizer::adam(rate),
    ];
    let y: Vec<usize> = papers.learn.iter().map(|&p| papers.topic[p]).collect();
    let (mut best, clock) = ((0.0, 0.0, 0), Instant::now());
    for epoch in 1..=epochs {
        let logits = net.run(&mut tape, &papers, true)?;
        let known = tape.index_select(logits, &papers.learn)?;
        let l = tape.cross_entropy(known, &y)?;
        tape.zero_grad();
        tape.backward(l)?;
        let l = tape.value(l)?.data().first().copied();
        let l = l.ok_or(StatError::EmptyInput)?;
        for (i, step) in steps.iter_mut().enumerate() {
            for (j, &p) in layers
                .iter()
                .enumerate()
                .flat_map(|(j, l)| l.iter().map(move |p| (j, p)))
            {
                tape.set_trainable(p, i == j)?;
            }
            step.step(&mut tape)?;
        }
        for &p in layers.iter().flatten() {
            tape.set_trainable(p, true)?;
        }
        let logits = net.run(&mut tape, &papers, false)?;
        let chosen = right(&tape, logits, &papers, &papers.choose)?;
        if chosen > best.0 {
            best = (chosen, right(&tape, logits, &papers, &papers.test)?, epoch);
        }
        if epoch % 20 == 0 || epoch == epochs {
            println!("epoch {epoch:3}  loss {l:.4}  right {:.1}%", 100.0 * chosen);
        }
    }
    println!(
        "right for {:.1}% of the test papers at epoch {}, in {:.2} s",
        100.0 * best.1,
        best.2,
        clock.elapsed().as_secs_f64()
    );
    Ok(())
}
