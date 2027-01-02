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

//! Fails when a benchmark got slower: reads what `ci/benchpair.sh` wrote of the
//! base branch and of a pull request, and tells of each benchmark the median of
//! its runs. One that takes more than `LIMIT` percent longer (20 if none is
//! given), and whose runs differ with p below 0.05, is a slowdown. Shared
//! machines vary by several percent, so smaller changes pass.
//!
//! ```text
//! cargo run --release --example benchgate -- BASE.txt HEAD.txt [LIMIT]
//! ```

use mimir::descriptive::median;
use mimir::hypothesis::{mannwhitneyu, Alternative, Method};
use std::collections::BTreeMap;
use std::process::ExitCode;

type Runs = BTreeMap<String, Vec<f64>>;

/// The times of each benchmark, in seconds, of lines such as
/// `ml/ols_fit   12.30 ms  [..]`.
fn read(path: &str) -> Result<Runs, Box<dyn std::error::Error>> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut all = Runs::new();
    for line in text.lines() {
        let mut words = line.split_whitespace();
        let (Some(name), Some(time), Some(unit)) = (words.next(), words.next(), words.next())
        else {
            continue;
        };
        let unit = match unit {
            "ns" => 1e-9,
            "µs" => 1e-6,
            "ms" => 1e-3,
            "s" => 1.0,
            _ => continue,
        };
        if let Ok(t) = time.parse::<f64>() {
            all.entry(name.to_owned()).or_default().push(t * unit);
        }
    }
    Ok(all)
}

fn main() -> Result<ExitCode, Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [base, head, rest @ ..] = args.as_slice() else {
        println!("benchgate BASE.txt HEAD.txt [LIMIT]");
        return Ok(ExitCode::from(2));
    };
    let limit: f64 = rest.first().map_or(Ok(20.0), |l| l.parse())?;
    let (base, head) = (read(base)?, read(head)?);
    let (mut slower, mut logs) = (Vec::new(), Vec::new());
    println!(
        "{:<48} {:>12} {:>12} {:>8}  p",
        "benchmark", "base, µs", "now, µs", "change"
    );
    for (name, now) in &head {
        let new = median(now)?;
        let Some(was) = base.get(name) else {
            println!("{name:<48} {:>12} {:>12.3} {:>8}", "", new * 1e6, "new");
            continue;
        };
        let old = median(was)?;
        let change = 100.0 * (new / old - 1.0);
        // Times that are all the same say nothing.
        let p =
            mannwhitneyu(now, was, Alternative::TwoSided, Method::Auto).map_or(1.0, |t| t.p_value);
        println!(
            "{name:<48} {:>12.3} {:>12.3} {change:>+7.1}%  {p:.3}",
            old * 1e6,
            new * 1e6
        );
        logs.push((new / old).ln());
        if change > limit && p < 0.05 {
            slower.push((name, change));
        }
    }
    if !logs.is_empty() {
        let mean = 100.0 * ((logs.iter().sum::<f64>() / logs.len() as f64).exp() - 1.0);
        println!("{:<48} {:>12} {:>12} {mean:>+7.1}%", "all", "", "");
    }
    for (name, change) in &slower {
        println!("slower: {name} by {change:.1}%");
    }
    Ok(ExitCode::from(u8::from(!slower.is_empty())))
}
