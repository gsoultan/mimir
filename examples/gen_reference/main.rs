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

//! Generates mimir's reference test tables in pure Rust, using the
//! crate's own 512-bit [`BigFloat`](mimir::bigfloat) arithmetic as the
//! oracle. No Python, no third-party crates.
//!
//! ```text
//! cargo run --release --features bigfloat --example gen_reference -- data \
//!     > tests/reference/data.rs
//! cargo run --release --features bigfloat --example gen_reference -- distributions \
//!     > tests/reference/distributions.rs
//! cargo run --release --features bigfloat --example gen_reference -- resampling \
//!     > tests/reference/resampling.rs
//! cargo run --release --features bigfloat --example gen_reference -- hypothesis \
//!     > tests/reference/hypothesis.rs
//! cargo run --release --features bigfloat --example gen_reference -- hypothesis_extra \
//!     > tests/reference/hypothesis_extra.rs
//! cargo run --release --features bigfloat --example gen_reference -- hypothesis_more \
//!     > tests/reference/hypothesis_more.rs
//! rustfmt --edition 2021 tests/reference/*.rs
//! ```
//!
//! Every expected value is computed at 512 bits and rounded once to `f64`,
//! so the tables hold the correctly rounded answers. Where a table
//! reproduces another library's *definition* (NumPy's quantile methods and
//! histogram bin rules, Python's `statistics` module), the definition is
//! followed exactly, including its `f64` index arithmetic, and only the
//! interpolation is done in high precision.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::too_many_lines,
    clippy::cast_possible_wrap,
    clippy::unreachable
)]

mod data;
mod dist;
mod hyp_inputs;
mod hypothesis;
mod hypothesis_extra;
mod hypothesis_more;
mod inputs;
mod mp;
mod resampling;

fn main() {
    let which = std::env::args().nth(1).unwrap_or_default();
    match which.as_str() {
        "data" => data::run(),
        "distributions" => dist::run(),
        "resampling" => resampling::run(),
        "hypothesis" => hypothesis::run(),
        "hypothesis_extra" => hypothesis_extra::run(),
        "hypothesis_more" => hypothesis_more::run(),
        _ => {
            eprintln!("usage: gen_reference data|distributions|resampling|hypothesis|hypothesis_extra|hypothesis_more");
            std::process::exit(2);
        }
    }
}
