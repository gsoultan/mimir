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

//! The alternative hypothesis of a test, shared by the hypothesis tests and resampling.

/// Which alternative hypothesis a test's p-value is for, as in SciPy's `alternative=` argument.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Alternative {
    /// The statistic differs from its null value in either direction (`"two-sided"`).
    #[default]
    TwoSided,
    /// The statistic is smaller than under the null hypothesis (`"less"`).
    Less,
    /// The statistic is larger than under the null hypothesis (`"greater"`).
    Greater,
}
