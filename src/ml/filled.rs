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

//! Models that learn from rows with missing values by filling them.

use super::saved::{Builder, Describe, Restore, Tables, DAMAGED, GAPS, OTHER};
use super::{check_len, Predict, PredictProba, Transform};
use crate::error::{Result, StatError};
use crate::linalg::Matrix;
use crate::model::Model;
use crate::preprocessing::{fill_missing, present_means};
use std::cell::RefCell;

/// A model that takes each missing value, NaN, as the mean of the values that
/// its column has, to learn and to answer. So a model that needs every value
/// works on rows that lack some. Trees don't need it: they learn which way
/// missing values go.
///
/// The means go into the model's file with it, so the file answers rows with
/// missing values too, in [`TableModel`](super::TableModel) as well.
///
/// Answering allocates nothing once each thread has the space for a copy of
/// the rows, which rows without missing values don't need.
///
/// ```
/// use mimir::linalg::Matrix;
/// use mimir::ml::{Filled, LinearRegression, Predict};
///
/// # fn main() -> mimir::Result<()> {
/// let x = Matrix::from_rows(&[vec![1.0, 2.0], vec![f64::NAN, 4.0], vec![3.0, 5.0], vec![5.0, 1.0]])?;
/// let y = [1.0, 3.0, 3.0, 5.0];
/// let m = Filled::fit(&x, |x| LinearRegression::new().fit(x, &y))?;
/// assert_eq!(m.fill(), [3.0, 3.0]);
/// assert!((m.predict(&x)?[1] - 3.0).abs() < 1e-9);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Filled<M> {
    model: M,
    fill: Vec<f64>,
}

thread_local! {
    static SPACE: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

impl<M> Filled<M> {
    /// Fills the missing values of a copy of `x`, and learns from it with
    /// `fit`. A column without values counts as 0.
    ///
    /// # Errors
    ///
    /// Those of `fit`, and as [`present_means`].
    pub fn fit(x: &Matrix, fit: impl FnOnce(&Matrix) -> Result<M>) -> Result<Self> {
        let fill = present_means(x)?;
        let mut whole = x.clone();
        fill_missing(&mut whole, &fill)?;
        let model = fit(&whole)?;
        Ok(Self { model, fill })
    }

    /// What a missing value of each column counts as.
    pub fn fill(&self) -> &[f64] {
        &self.fill
    }

    /// The model, which needs every value.
    pub fn model(&self) -> &M {
        &self.model
    }

    /// The model alone.
    pub fn into_model(self) -> M {
        self.model
    }

    /// Gives `run` the rows, filled if they have to be.
    fn with<R>(&self, x: &Matrix, run: impl FnOnce(&Matrix) -> Result<R>) -> Result<R> {
        check_len(self.fill.len(), x.cols())?;
        if !x.as_slice().iter().any(|v| v.is_nan()) {
            return run(x);
        }
        // Taken, not borrowed, so that a model that fills too finds it free.
        let mut space = SPACE.with(RefCell::take);
        space.clear();
        space
            .try_reserve(x.as_slice().len())
            .map_err(|_| StatError::MemoryBudget)?;
        space.extend_from_slice(x.as_slice());
        let mut whole = Matrix::from_vec(x.rows(), x.cols(), space)?;
        fill_missing(&mut whole, &self.fill)?;
        let done = run(&whole);
        SPACE.with(|s| s.replace(whole.into_vec()));
        done
    }
}

impl<M: Predict> Predict for Filled<M> {
    type Output = M::Output;

    fn predict_into(&self, x: &Matrix, out: &mut [M::Output]) -> Result<()> {
        self.with(x, |x| self.model.predict_into(x, out))
    }
}

impl<M: PredictProba> PredictProba for Filled<M> {
    fn n_classes(&self) -> usize {
        self.model.n_classes()
    }

    fn predict_proba_into(&self, x: &Matrix, out: &mut Matrix) -> Result<()> {
        self.with(x, |x| self.model.predict_proba_into(x, out))
    }
}

impl<M: Transform> Transform for Filled<M> {
    fn output_cols(&self) -> usize {
        self.model.output_cols()
    }

    fn transform_into(&self, x: &Matrix, out: &mut Matrix) -> Result<()> {
        self.with(x, |x| self.model.transform_into(x, out))
    }
}

impl<M: Describe> Describe for Filled<M> {
    fn describe(&self, b: &mut Builder) -> Result<()> {
        b.gaps(&self.fill);
        self.model.describe(b)
    }
}

/// Reads linear models of Go mimir too, which fill missing values.
impl<M: Restore> Restore for Filled<M> {
    fn restore(model: &Model) -> Result<Self> {
        let t = Tables::any(model)?;
        let name = [GAPS, "Fill"].into_iter().find(|n| t.len(n).is_some());
        let name = name.ok_or(OTHER)?;
        let len = t.len(name).filter(|&d| d > 0).ok_or(DAMAGED)?;
        Ok(Self {
            fill: t.floats(name, len)?,
            model: M::restore(model)?,
        })
    }
}
