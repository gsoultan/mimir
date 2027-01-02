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

//! Learns to balance a pole on a cart by trying, with deep Q-learning (Mnih
//! et al. 2015) or proximal policy optimization (Schulman et al. 2017), then
//! plays 20 games: one ends after 500 steps, or when the pole falls.
//!
//! ```text
//! cargo run --release --example games -- dqn|ppo [steps=N] [rate=X] [seed=N]
//! ```

mod common;

use common::Options;
use mimir::rl::{evaluate, train_dqn, train_ppo, CartPole, DqnConfig, Policy, PpoConfig};
use std::time::Instant;

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let o = Options::read();
    let clock = Instant::now();
    // A line for every 10,000 steps, with the mean of the last 20 games.
    let (mut last, mut next) = (Vec::new(), 10_000);
    let mut progress = move |steps: usize, reward: f64| {
        last.push(reward);
        if steps >= next {
            let tail = &last[last.len().saturating_sub(20)..];
            let mean = tail.iter().sum::<f64>() / tail.len() as f64;
            println!("{steps:7} steps  {mean:5.0} a game");
            next += 10_000;
        }
    };
    let mut player: Box<dyn Policy> = match o.word(0) {
        "dqn" => {
            let c = DqnConfig::default();
            let c = DqnConfig {
                steps: o.get("steps", c.steps),
                lr: o.get("rate", c.lr),
                seed: o.get("seed", c.seed),
                ..c
            };
            Box::new(train_dqn(&mut CartPole::new(), &c, &mut progress)?)
        }
        "ppo" => {
            let c = PpoConfig::default();
            let c = PpoConfig {
                steps: o.get("steps", c.steps),
                lr: o.get("rate", c.lr),
                seed: o.get("seed", c.seed),
                ..c
            };
            Box::new(train_ppo(|_| CartPole::new(), &c, &mut progress)?)
        }
        _ => {
            println!("games dqn|ppo [key=value]...");
            return Ok(());
        }
    };
    println!("learned in {:.1} s", clock.elapsed().as_secs_f64());
    let mean = evaluate(&mut *player, &mut CartPole::new(), 20, 1_000_000)?;
    println!("{mean:.1} steps a game, of 500");
    Ok(())
}
