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

//! McNemar's test of marginal homogeneity for paired binary data.

use super::Table2x2;
use crate::distributions::{Binomial, ChiSquared, Continuous, Discrete};
use crate::error::Result;

/// How [`mcnemar`] computes its p-value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum McNemarMethod {
    /// Exact binomial test on the discordant pairs (statsmodels
    /// `mcnemar(exact=True)`, the default there too).
    #[default]
    Exact,
    /// χ² with one degree of freedom, no continuity correction
    /// (statsmodels `exact=False, correction=False`).
    ChiSquare,
    /// χ² with Edwards' continuity correction (statsmodels
    /// `exact=False, correction=True`, R's `mcnemar.test`).
    ChiSquareCorrected,
}

/// The result of [`mcnemar`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct McNemarTest {
    /// For [`McNemarMethod::Exact`] the smaller discordant count
    /// `min(b, c)`; otherwise the χ² statistic.
    pub statistic: f64,
    /// Two-sided p-value.
    pub p_value: f64,
}

/// McNemar's test that the two margins of a paired 2×2 table agree
/// (statsmodels `statsmodels.stats.contingency_tables.mcnemar`).
///
/// `table[0][1]` (b) and `table[1][0]` (c) are the discordant pairs; the
/// diagonal does not enter the test. The exact p-value is
/// `min(1, 2·P(X ≤ min(b, c)))` for `X ~ Binomial(b + c, ½)`; the χ²
/// statistic is `(|b − c| − corr)² / (b + c)`.
///
/// With the correction and `b == c` the statistic is 0 (as in R), where
/// statsmodels reports `1/(b + c)`. Without discordant pairs the exact
/// p-value is 1 and the χ² statistic and p-value are `NaN`. Never fails,
/// never allocates.
///
/// ```
/// use mimir::hypothesis::{mcnemar, McNemarMethod};
///
/// let t = mcnemar([[794, 86], [150, 570]], McNemarMethod::ChiSquareCorrected).unwrap();
/// assert!((t.statistic - 16.817_796_610_169_49).abs() < 1e-12);
/// assert!(t.p_value < 1e-4);
/// ```
pub fn mcnemar(table: Table2x2, method: McNemarMethod) -> Result<McNemarTest> {
    let [[_, b], [c, _]] = table;
    let n = b.saturating_add(c);
    match method {
        McNemarMethod::Exact => {
            let m = b.min(c);
            let p = if n == 0 || b == c {
                1.0
            } else {
                (2.0 * Binomial::new(n, 0.5)?.cdf(m)).min(1.0)
            };
            Ok(McNemarTest {
                statistic: m as f64,
                p_value: p,
            })
        }
        McNemarMethod::ChiSquare | McNemarMethod::ChiSquareCorrected => {
            if n == 0 {
                return Ok(McNemarTest {
                    statistic: f64::NAN,
                    p_value: f64::NAN,
                });
            }
            let d = b.abs_diff(c);
            let corr = u64::from(method == McNemarMethod::ChiSquareCorrected && d > 0);
            let num = (d - corr) as f64;
            let statistic = num * num / n as f64;
            Ok(McNemarTest {
                statistic,
                p_value: ChiSquared::new(1.0)?.sf(statistic),
            })
        }
    }
}
