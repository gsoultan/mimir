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

//! An epoch over as many rows as one likes takes the memory of its first
//! steps:
//!
//! ```text
//! MIMIR_SCALE_ROWS=1000000000 cargo test --release --test scale -- --nocapture
//! ```
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![allow(clippy::cast_precision_loss)]

use mimir::data::{Stream, Synthetic};
use mimir::nn::{optim::Optimizer, Activation, Linear, Sequential};
use mimir::random::Rng;
use mimir::tensor::Tape;
use mimir::train::{self, Trainer};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::{Cell, RefCell};
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

/// How much memory may grow over the epoch.
const MARGIN: usize = 1 << 20;
/// The same for what the system counts, which sees pages and not buffers.
const PAGES_MARGIN: usize = 64 << 20;

struct Held;

static BYTES: AtomicUsize = AtomicUsize::new(0);

// SAFETY: delegates every call to the system allocator unchanged; it only
// counts bytes on the side.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for Held {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        BYTES.fetch_add(layout.size(), Relaxed);
        // SAFETY: same contract as the caller's.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        BYTES.fetch_sub(layout.size(), Relaxed);
        // SAFETY: same contract as the caller's.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Held = Held;

/// The memory of the process that is in use, where Linux tells it.
fn resident() -> usize {
    let s = std::fs::read_to_string("/proc/self/statm").unwrap_or_default();
    let pages = s.split(' ').nth(1).and_then(|p| p.parse::<usize>().ok());
    pages.unwrap_or(0) * 4096
}

#[test]
fn memory_is_flat_over_many_rows() {
    let rows = match std::env::var("MIMIR_SCALE_ROWS") {
        Ok(n) => n.parse().expect("MIMIR_SCALE_ROWS is a number of rows"),
        Err(_) => 1_000_000u64,
    };
    const FEATURES: usize = 32;
    const BATCH: usize = 8192;
    let steps = usize::try_from(rows).unwrap() / BATCH;
    assert!(steps >= 10, "{rows} rows are too few");
    let mut data = Stream::new(Synthetic::new(rows, FEATURES, 256, 1))
        .batch(BATCH)
        .shuffle(1)
        .drop_last()
        .classes();
    let mut tape = Tape::new();
    let rng = &mut Rng::seed_from_u64(1);
    let mut net = Sequential::new()
        .add(Linear::new(&mut tape, FEATURES, 64, rng).unwrap())
        .add(Activation::Relu)
        .add(Linear::new(&mut tape, 64, 2, rng).unwrap());

    let (late, taken) = (Cell::new(0.0), Cell::new(0));
    let seen = RefCell::new(Vec::with_capacity(4));
    let at = [steps / 10, steps * 4 / 10, steps * 7 / 10, steps - 1];
    let clock = Instant::now();
    Trainer::new(train::cross_entropy)
        .epochs(1)
        .on_step(|s| {
            if at.contains(&s.index) {
                seen.borrow_mut().push((BYTES.load(Relaxed), resident()));
            }
            if s.index >= steps - steps / 10 {
                late.set(late.get() + s.loss);
            }
            taken.set(taken.get() + 1);
            Ok(ControlFlow::Continue(()))
        })
        .fit(&mut net, &mut tape, &mut Optimizer::adam(1e-3), &mut data)
        .unwrap();
    let secs = clock.elapsed().as_secs_f64();
    let loss = late.get() / (steps / 10) as f64;
    let seen = seen.into_inner();
    println!(
        "{rows} rows in {secs:.1} s, {:.0} a second, loss {loss:.3} at the end, bytes held and resident {seen:?}",
        rows as f64 / secs
    );
    assert_eq!(taken.get(), steps);
    assert!(loss < 0.25, "{loss}");
    for s in &seen[1..] {
        assert!(s.0 <= seen[0].0 + MARGIN, "{seen:?}");
        assert!(s.1 <= seen[0].1 + PAGES_MARGIN, "{seen:?}");
    }
}
