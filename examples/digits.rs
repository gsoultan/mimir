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

//! Reads handwritten digits: trains a network of full layers or of
//! convolutions on MNIST, which it downloads if it is not there.
//!
//! ```text
//! cargo run --release --example digits -- mlp|cnn [mnist=data/mnist]
//!     [epochs=3] [batch=128] [rate=0.001] [keep=DIR] [seed=42]
//! ```
//!
//! With `keep`, it saves itself after every epoch and goes on from there.

mod common;

use common::Options;
use mimir::data::{download_mnist, mnist};
use mimir::nn::optim::{schedule, Optimizer};
use mimir::nn::{Activation, Conv2dLayer, Linear, Module, Sequential};
use mimir::random::Rng;
use mimir::tensor::{Conv2d, Pool2d, Tape};
use mimir::train::{cross_entropy, Accuracy, Trainer};
use mimir::Result;

fn mlp(tape: &mut Tape<f32>, rng: &mut Rng) -> Result<Sequential<f32>> {
    Ok(Sequential::new()
        .add(Activation::Flatten)
        .add(Linear::new(tape, 28 * 28, 256, rng)?)
        .add(Activation::Relu)
        .add(Linear::new(tape, 256, 10, rng)?))
}

fn cnn(tape: &mut Tape<f32>, rng: &mut Rng) -> Result<Sequential<f32>> {
    let same = Conv2d::new(1, 1);
    Ok(Sequential::new()
        .add(Conv2dLayer::with_spec(
            tape,
            1,
            32,
            (3, 3),
            same,
            true,
            rng,
        )?)
        .add(Activation::Relu)
        .add(Activation::MaxPool(Pool2d::new(2)))
        .add(Conv2dLayer::with_spec(
            tape,
            32,
            64,
            (3, 3),
            same,
            true,
            rng,
        )?)
        .add(Activation::Relu)
        .add(Activation::MaxPool(Pool2d::new(2)))
        .add(Activation::Flatten)
        .add(Linear::new(tape, 64 * 7 * 7, 128, rng)?)
        .add(Activation::Relu)
        .add(Linear::new(tape, 128, 10, rng)?))
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let o = Options::read();
    let seed = o.get("seed", 42);
    let (batch, epochs, rate) = (o.get("batch", 128), o.get("epochs", 3), o.get("rate", 1e-3));
    let (mut tape, mut rng) = (Tape::new(), Rng::seed_from_u64(seed));
    let mut net = match o.word(0) {
        "mlp" => mlp(&mut tape, &mut rng)?,
        "cnn" => cnn(&mut tape, &mut rng)?,
        _ => {
            println!("digits mlp|cnn [key=value]...");
            return Ok(());
        }
    };
    let dir: String = o.get("mnist", "data/mnist".into());
    download_mnist(&dir)?;
    let (train, test) = mnist(&dir)?;
    let (mut train, mut test) = (train.batch(batch).shuffle(seed), test.batch(batch));
    let weights: usize = net.params().len();
    println!(
        "{} digits, a network of {weights} sets of weights",
        train.len()
    );
    let keep: String = o.get("keep", String::new());
    let mut trainer = Trainer::new(cross_entropy)
        .epochs(epochs)
        .schedule(move |epoch| schedule::cosine(rate, 0.0, epochs, epoch))
        .eval(&mut test)
        .metric(Accuracy::new())
        .progress(std::io::stdout());
    if !keep.is_empty() {
        trainer = trainer.checkpoint(keep);
    }
    let mut adam = Optimizer::adamw(rate).weight_decay(0.01);
    trainer.fit(&mut net, &mut tape, &mut adam, &mut train)?;
    Ok(())
}
