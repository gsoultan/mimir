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

//! # mimir
//!
//! Machine learning and statistics for Rust, written from scratch: models for
//! tables, networks, language models, pictures and sound, and what a library
//! of statistics offers.
//!
//! - Models for tables: [`tree`] (boosted trees, random forests), [`linear`],
//!   [`svm`], [`neighbors`], [`bayes`], [`cluster`], [`decompose`], all of them
//!   and networks for tables and pictures in [`ml`]; [`automl`] chooses among
//!   them, [`metrics`] scores them, [`preprocessing`] scales and splits.
//! - Networks: [`tensor`] differentiates, [`nn`] has layers, losses and
//!   optimizers, [`train`] the loop, [`data`] the batches, [`engine`] the lazy
//!   graphs, GPUs and meshes of devices, [`backend`] the choice of a device.
//! - Language, sound and pictures: [`llm`], [`text`], [`audio`], [`vision`];
//!   [`model`] runs and writes `.mim` files.
//! - Tasks: [`forecast`], [`recommend`], [`rules`], [`survival`], [`rl`].
//! - Statistics: [`descriptive`], [`distributions`], [`hypothesis`],
//!   [`resampling`], [`density`], [`special`], [`numeric`], [`linalg`],
//!   [`random`]. Together they have everything in Python's `statistics`
//!   module; `docs/PYTHON_PARITY.md` compares them with `scipy.stats` and
//!   `statsmodels`.
//!
//! ## Design rules
//!
//! - **No panics on bad input.** Fallible functions return
//!   [`Result<T, StatError>`](StatError). Operator overloads on
//!   [`Matrix`](linalg::Matrix) are the one documented exception, mirroring
//!   `std`; use the `try_*`/`matmul` methods for the fallible forms.
//! - **NaN is rejected, not propagated.** Data containing `NaN` gives
//!   [`StatError::NaNInput`]. Special functions that take a single number
//!   behave like `f64` methods and return `NaN` outside their domain.
//! - **Plain inputs.** Functions take `&[f64]`, so they work with whatever
//!   the application already has.
//! - **Reproducible randomness.** Anything random takes an explicit
//!   [`Rng`](random::Rng), so the same seed gives the same result.
//! - **Checked against exact references.** The test suite compares results
//!   with values computed at 512 bits by mimir's own arbitrary-precision
//!   arithmetic (the `bigfloat` feature) and rounded once to `f64`. The
//!   generator is pure Rust (`examples/gen_reference`); no Python or other
//!   tool is involved.
//!
//! ## Example
//!
//! ```
//! use mimir::prelude::*;
//!
//! let latency = [12.1, 15.3, 11.8, 40.2, 13.0];
//! let summary = describe(&latency).unwrap();
//! assert_eq!(summary.count, 5);
//! let p90 = quantile(&latency, 0.9).unwrap();
//! assert!(p90 > 15.3);
//!
//! let mut online = OnlineStats::new();
//! for x in latency {
//!     online.push(x).unwrap();
//! }
//! assert!((online.mean() - summary.mean).abs() < 1e-12);
//! ```

// `unsafe` is denied everywhere except the few kernel modules that opt in
// with `#![allow(unsafe_code)]`: SIMD kernels today (`tensor::gemm`,
// `tensor::gemm64`, `tensor::conv`, `tensor::qkernel`, `tensor::strips`,
// `tensor::tiles`, `engine::eval`, `ml::tree::simd`), numbers that start on a
// cache line (`tensor::aligned`), file mappings (`map`) and the drivers of GPUs
// (`engine::gpu`: its `mem`, `cu` and `metal`, and the trait they share).
// Each such module documents why it needs it, checks
// bounds at its safe boundary and carries a `// SAFETY:` note on every
// block.
#![deny(unsafe_code)]

mod alternative;
pub mod audio;
pub mod automl;
#[cfg(feature = "bigfloat")]
pub mod bigfloat;
pub mod codec;
pub mod data;
pub mod density;
pub mod descriptive;
pub mod distributions;
mod eft;
pub mod engine;
mod error;
mod families;
pub mod forecast;
#[cfg(doc)]
pub mod from_go;
pub mod hypothesis;
pub mod linalg;
pub mod llm;
pub mod map;
pub mod metrics;
pub mod ml;
pub mod model;
pub mod nn;
pub mod numeric;
pub mod parquet;
pub mod preprocessing;
pub mod random;
pub mod recommend;
pub mod resampling;
pub mod rl;
pub mod rules;
pub mod special;
pub mod survival;
pub mod tensor;
pub mod text;
pub mod train;
pub mod vision;
pub mod watch;

pub use alternative::Alternative;
/// The error of every fallible call, by another name.
pub use error::StatError as Error;
pub use error::{Result, StatError};
pub use families::{backend, bayes, cluster, decompose, linear, neighbors, svm, tree};

/// The most commonly used items, for `use mimir::prelude::*`.
pub mod prelude {
    pub use crate::descriptive::{
        correlation, covariance, describe, kurtosis, mean, median, quantile, quantile_with,
        skewness, std_dev, variance, OnlineStats, QuantileMethod, Summary,
    };
    pub use crate::distributions::{Continuous, Discrete};
    pub use crate::error::{Result, StatError};
    pub use crate::linalg::Matrix;
    pub use crate::ml::{Predict, PredictProba, Transform};
    pub use crate::random::Rng;
}
