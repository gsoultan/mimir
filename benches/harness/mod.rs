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

//! A tiny benchmark harness built only on `std`, so mimir has no
//! third-party crates, not even as dev-dependencies.
//!
//! Each benchmark warms up, picks an iteration count that makes one sample
//! last about [`SAMPLE_TARGET`], takes samples until [`MEASURE`] has passed,
//! and prints the median, fastest and slowest time per iteration. The median
//! resists noise from other processes better than the mean.
//!
//! Usage: `cargo bench` runs everything; `cargo bench -- median` runs only
//! benchmarks whose name contains `median`. Without `--bench` (for example
//! under `cargo test --benches`), each benchmark runs once as a smoke test.
//! `MIMIR_BENCH_MS=200` takes samples for 200 milliseconds in place of a
//! second, which is enough where `ci/benchpair.sh` runs each several times.

use std::hint::black_box;
use std::time::{Duration, Instant};

const WARM_UP: Duration = Duration::from_millis(300);
const MEASURE: Duration = Duration::from_secs(1);
const SAMPLE_TARGET: Duration = Duration::from_millis(10);
const MIN_SAMPLES: usize = 10;

/// Runs and reports benchmarks.
pub struct Bencher {
    filter: Option<String>,
    measure: bool,
    group: String,
    time: Duration,
}

impl Bencher {
    /// Reads the name filter and the `--bench` flag from the command line.
    pub fn from_args() -> Self {
        let mut filter = None;
        let mut measure = false;
        for arg in std::env::args().skip(1) {
            if arg == "--bench" {
                measure = true;
            } else if !arg.starts_with('-') {
                filter = Some(arg);
            }
        }
        Self {
            filter,
            measure,
            group: String::new(),
            time: std::env::var("MIMIR_BENCH_MS")
                .ok()
                .and_then(|ms| ms.parse().ok())
                .map_or(MEASURE, Duration::from_millis),
        }
    }

    /// Sets the prefix for the names of the benchmarks that follow.
    pub fn group(&mut self, name: &str) {
        self.group = name.to_owned();
    }

    /// Times `f`. `elements` is the number of items one call processes,
    /// used to print throughput; pass 0 to skip it.
    pub fn run<R>(&mut self, name: &str, elements: u64, mut f: impl FnMut() -> R) {
        let full = format!("{}/{}", self.group, name);
        if self.filter.as_deref().is_some_and(|p| !full.contains(p)) {
            return;
        }
        if !self.measure {
            black_box(f());
            println!("{full:<44} ok");
            return;
        }

        // Warm up and estimate the cost of one call.
        let warm_up = WARM_UP.min(self.time / 4);
        let least = if self.time < MEASURE { 3 } else { MIN_SAMPLES };
        let start = Instant::now();
        let mut calls: u64 = 0;
        while calls == 0 || start.elapsed() < warm_up {
            black_box(f());
            calls += 1;
        }
        let per_call = start.elapsed().as_secs_f64() / calls as f64;
        let iters = ((SAMPLE_TARGET.as_secs_f64() / per_call) as u64).max(1);

        // Measure.
        let mut samples = Vec::new();
        let start = Instant::now();
        while samples.len() < least || start.elapsed() < self.time {
            let t = Instant::now();
            for _ in 0..iters {
                black_box(f());
            }
            samples.push(t.elapsed().as_secs_f64() / iters as f64);
        }
        samples.sort_by(f64::total_cmp);
        let median = samples[samples.len() / 2];
        let (lo, hi) = (samples[0], samples[samples.len() - 1]);

        let rate = if elements > 0 {
            format!("  {:>9.1} Melem/s", elements as f64 / median / 1e6)
        } else {
            String::new()
        };
        println!(
            "{full:<44} {:>11}  [{} .. {}]{rate}",
            fmt_time(median),
            fmt_time(lo),
            fmt_time(hi)
        );
    }
}

fn fmt_time(secs: f64) -> String {
    match secs {
        s if s < 1e-6 => format!("{:.1} ns", s * 1e9),
        s if s < 1e-3 => format!("{:.2} µs", s * 1e6),
        s if s < 1.0 => format!("{:.2} ms", s * 1e3),
        s => format!("{s:.2} s"),
    }
}
