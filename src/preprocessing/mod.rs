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

//! Preparing tables for models: scalers, train/test splits and
//! cross-validation folds, as in scikit-learn's `preprocessing` and
//! `model_selection`.
//!
//! Splits and folds work on row *indices*, so no rows are copied; use
//! [`take_rows`] (or [`take_rows_into`], which reuses a buffer) when a
//! model needs the rows themselves.

use crate::error::{Result, StatError};
use crate::linalg::Matrix;
use crate::ml::{check_out, check_predict, check_train, try_vec, Transform};
use crate::random::Rng;

/// The mean of the values of each column that are not missing, NaN; 0 of a
/// column without any.
///
/// # Errors
///
/// [`StatError::EmptyInput`] without rows or columns, and
/// [`StatError::InvalidParameter`] if a value is infinite.
pub fn present_means(x: &Matrix) -> Result<Vec<f64>> {
    if x.rows() == 0 || x.cols() == 0 {
        return Err(StatError::EmptyInput);
    }
    if x.as_slice().iter().any(|v| v.is_infinite()) {
        return Err(StatError::InvalidParameter("values must not be infinite"));
    }
    let (mut mean, mut seen) = (try_vec(x.cols(), 0.0)?, try_vec(x.cols(), 0.0)?);
    for i in 0..x.rows() {
        let to = mean.iter_mut().zip(seen.iter_mut());
        for ((m, n), v) in to.zip(x.row(i)).filter(|(_, v)| !v.is_nan()) {
            *n += 1.0;
            *m += (v - *m) / *n;
        }
    }
    Ok(mean)
}

/// Puts `with`, a number for each column, where `x` has no value, NaN. Never
/// allocates.
///
/// # Errors
///
/// [`StatError::DimensionMismatch`] if `with` has not as many numbers.
pub fn fill_missing(x: &mut Matrix, with: &[f64]) -> Result<()> {
    crate::ml::check_len(x.cols(), with.len())?;
    for row in x.as_mut_slice().chunks_exact_mut(with.len().max(1)) {
        for (v, f) in row.iter_mut().zip(with) {
            if v.is_nan() {
                *v = *f;
            }
        }
    }
    Ok(())
}

/// Standardizes each column to mean 0 and standard deviation 1
/// (population form), like scikit-learn's `StandardScaler`. A constant
/// column keeps scale 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StandardScaler {
    with_mean: bool,
    with_std: bool,
}

impl Default for StandardScaler {
    fn default() -> Self {
        Self::new()
    }
}

impl StandardScaler {
    /// Centers and scales.
    pub fn new() -> Self {
        Self {
            with_mean: true,
            with_std: true,
        }
    }

    /// Whether to subtract the mean (default `true`).
    pub fn with_mean(mut self, yes: bool) -> Self {
        self.with_mean = yes;
        self
    }

    /// Whether to divide by the standard deviation (default `true`).
    pub fn with_std(mut self, yes: bool) -> Self {
        self.with_std = yes;
        self
    }

    /// Learns each column's mean and standard deviation in one pass
    /// (Welford's updates).
    pub fn fit(&self, x: &Matrix) -> Result<FittedStandardScaler> {
        check_train(x)?;
        let d = x.cols();
        let mut mean = try_vec(d, 0.0)?;
        let mut m2 = try_vec(d, 0.0)?;
        for i in 0..x.rows() {
            let n = (i + 1) as f64;
            for ((m, s), v) in mean.iter_mut().zip(m2.iter_mut()).zip(x.row(i)) {
                let delta = v - *m;
                *m += delta / n;
                *s += delta * (v - *m);
            }
        }
        let n = x.rows() as f64;
        Ok(self.made(mean, m2.iter().map(|s| (s / n).sqrt())))
    }

    /// As [`fit`](Self::fit), from the values that are not missing, NaN. A
    /// column without values gets mean 0 and scale 1.
    ///
    /// # Errors
    ///
    /// As [`present_means`].
    pub fn fit_present(&self, x: &Matrix) -> Result<FittedStandardScaler> {
        let mean = present_means(x)?;
        let (mut m2, mut seen) = (try_vec(x.cols(), 0.0)?, try_vec(x.cols(), 0.0)?);
        for i in 0..x.rows() {
            let to = m2.iter_mut().zip(seen.iter_mut()).zip(&mean);
            for (((s, n), m), v) in to.zip(x.row(i)).filter(|(_, v)| !v.is_nan()) {
                *s += (v - m) * (v - m);
                *n += 1.0;
            }
        }
        let spread = m2
            .iter()
            .zip(&seen)
            .map(|(s, n)| (s / f64::max(*n, 1.0)).sqrt());
        Ok(self.made(mean, spread))
    }

    fn made(&self, mut mean: Vec<f64>, spread: impl Iterator<Item = f64>) -> FittedStandardScaler {
        let scale = spread
            .map(|sd| if sd > 0.0 && self.with_std { sd } else { 1.0 })
            .collect();
        if !self.with_mean {
            mean.iter_mut().for_each(|m| *m = 0.0);
        }
        FittedStandardScaler { mean, scale }
    }
}

/// A fitted [`StandardScaler`]: `(x − mean) / scale`.
#[derive(Debug, Clone, PartialEq)]
pub struct FittedStandardScaler {
    /// Subtracted from each column (0 when fitted without centering).
    pub mean: Vec<f64>,
    /// Each column is divided by this (1 for constant columns).
    pub scale: Vec<f64>,
}

impl FittedStandardScaler {
    /// Scales `x` in place. Never allocates.
    pub fn transform_in_place(&self, x: &mut Matrix) -> Result<()> {
        check_predict(x, self.mean.len())?;
        for i in 0..x.rows() {
            for ((v, m), s) in x.row_mut(i).iter_mut().zip(&self.mean).zip(&self.scale) {
                *v = (*v - m) / s;
            }
        }
        Ok(())
    }

    /// As [`transform_in_place`](Self::transform_in_place), and a missing
    /// value, NaN, becomes 0, which the mean does too. Never allocates.
    pub fn transform_present_in_place(&self, x: &mut Matrix) -> Result<()> {
        fill_missing(x, &self.mean)?;
        self.transform_in_place(x)
    }

    /// Undoes [`transform_in_place`](Self::transform_in_place). Never allocates.
    pub fn inverse_transform_in_place(&self, x: &mut Matrix) -> Result<()> {
        check_predict(x, self.mean.len())?;
        for i in 0..x.rows() {
            for ((v, m), s) in x.row_mut(i).iter_mut().zip(&self.mean).zip(&self.scale) {
                *v = *v * s + m;
            }
        }
        Ok(())
    }
}

impl Transform for FittedStandardScaler {
    fn output_cols(&self) -> usize {
        self.mean.len()
    }

    fn transform_into(&self, x: &Matrix, out: &mut Matrix) -> Result<()> {
        check_predict(x, self.mean.len())?;
        check_out(out, x.rows(), self.mean.len())?;
        out.as_mut_slice().copy_from_slice(x.as_slice());
        self.transform_in_place(out)
    }
}

/// Rescales each column to `[0, 1]` from its training minimum and maximum,
/// like scikit-learn's `MinMaxScaler`. A constant column maps to 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MinMaxScaler;

impl MinMaxScaler {
    /// A new scaler.
    pub fn new() -> Self {
        Self
    }

    /// Learns each column's minimum and range.
    pub fn fit(&self, x: &Matrix) -> Result<FittedMinMaxScaler> {
        check_train(x)?;
        let mut min = x.row(0).to_vec();
        let mut max = min.clone();
        for i in 1..x.rows() {
            for ((lo, hi), v) in min.iter_mut().zip(max.iter_mut()).zip(x.row(i)) {
                *lo = lo.min(*v);
                *hi = hi.max(*v);
            }
        }
        let scale = min
            .iter()
            .zip(&max)
            .map(|(lo, hi)| if hi > lo { 1.0 / (hi - lo) } else { 0.0 })
            .collect();
        Ok(FittedMinMaxScaler { min, scale })
    }
}

/// A fitted [`MinMaxScaler`]: `(x − min) · scale`.
#[derive(Debug, Clone, PartialEq)]
pub struct FittedMinMaxScaler {
    /// Each column's training minimum.
    pub min: Vec<f64>,
    /// `1 / (max − min)`, or 0 for a constant column.
    pub scale: Vec<f64>,
}

impl FittedMinMaxScaler {
    /// Scales `x` in place. Never allocates.
    pub fn transform_in_place(&self, x: &mut Matrix) -> Result<()> {
        check_predict(x, self.min.len())?;
        for i in 0..x.rows() {
            for ((v, m), s) in x.row_mut(i).iter_mut().zip(&self.min).zip(&self.scale) {
                *v = (*v - m) * s;
            }
        }
        Ok(())
    }
}

impl Transform for FittedMinMaxScaler {
    fn output_cols(&self) -> usize {
        self.min.len()
    }

    fn transform_into(&self, x: &Matrix, out: &mut Matrix) -> Result<()> {
        check_predict(x, self.min.len())?;
        check_out(out, x.rows(), self.min.len())?;
        out.as_mut_slice().copy_from_slice(x.as_slice());
        self.transform_in_place(out)
    }
}

// ---------------------------------------------------------------------------
// Splitting

/// Shuffled row indices split into `(train, test)`, with
/// `⌈test_fraction · n⌉` test rows (at least one of each when `n ≥ 2`).
pub fn train_test_split(
    n: usize,
    test_fraction: f64,
    rng: &mut Rng,
) -> Result<(Vec<usize>, Vec<usize>)> {
    if !(test_fraction > 0.0 && test_fraction < 1.0) {
        return Err(StatError::InvalidParameter(
            "test_fraction must be in (0, 1)",
        ));
    }
    if n < 2 {
        return Err(StatError::NotEnoughData { needed: 2, got: n });
    }
    let test = ((test_fraction * n as f64).ceil() as usize).clamp(1, n - 1);
    let mut idx = rng.permutation(n);
    let train = idx.split_off(test);
    Ok((train, idx))
}

/// `k` cross-validation folds over `n` rows as `(train, test)` index
/// pairs. Each row is in exactly one test fold; fold sizes differ by at
/// most one. Rows are shuffled first when `rng` is given.
pub fn k_fold(n: usize, k: usize, rng: Option<&mut Rng>) -> Result<Vec<(Vec<usize>, Vec<usize>)>> {
    if k < 2 {
        return Err(StatError::InvalidParameter("k must be >= 2"));
    }
    if n < k {
        return Err(StatError::NotEnoughData { needed: k, got: n });
    }
    let order = match rng {
        Some(r) => r.permutation(n),
        None => (0..n).collect(),
    };
    let mut folds = Vec::with_capacity(k);
    let (base, extra) = (n / k, n % k);
    let mut start = 0;
    for f in 0..k {
        let size = base + usize::from(f < extra);
        let test = order[start..start + size].to_vec();
        let mut train = Vec::with_capacity(n - size);
        train.extend_from_slice(&order[..start]);
        train.extend_from_slice(&order[start + size..]);
        folds.push((train, test));
        start += size;
    }
    Ok(folds)
}

/// Like [`k_fold`], but each fold keeps every class's share of rows: the
/// rows of each class are dealt round-robin across the folds.
pub fn stratified_k_fold(
    y: &[usize],
    k: usize,
    rng: Option<&mut Rng>,
) -> Result<Vec<(Vec<usize>, Vec<usize>)>> {
    let n = y.len();
    if k < 2 {
        return Err(StatError::InvalidParameter("k must be >= 2"));
    }
    if n < k {
        return Err(StatError::NotEnoughData { needed: k, got: n });
    }
    let mut order: Vec<usize> = match rng {
        Some(r) => r.permutation(n),
        None => (0..n).collect(),
    };
    // Stable sort by class keeps the (shuffled) order within each class.
    order.sort_by_key(|&i| y[i]);
    let mut fold_of = try_vec(n, 0usize)?;
    for (pos, &i) in order.iter().enumerate() {
        fold_of[i] = pos % k;
    }
    let mut folds: Vec<(Vec<usize>, Vec<usize>)> =
        (0..k).map(|_| (Vec::new(), Vec::new())).collect();
    for &i in &order {
        let f = fold_of[i];
        for (g, fold) in folds.iter_mut().enumerate() {
            if g == f {
                fold.1.push(i);
            } else {
                fold.0.push(i);
            }
        }
    }
    Ok(folds)
}

/// Trains and scores a model of any kind `k` times: the `n` rows are
/// shuffled by `seed` into `k` folds of about equal size ([`k_fold`]), and
/// for each `score` gets the rows to learn from and those to score the
/// result on. Returns the `k` scores.
///
/// ```
/// use mimir::ml::{LinearRegression, Predict};
/// use mimir::preprocessing::{cross_validate, take, take_rows};
/// use mimir::linalg::Matrix;
///
/// let x = Matrix::from_vec(40, 1, (0..40).map(f64::from).collect())?;
/// let y: Vec<f64> = (0..40).map(|i| 3.0 * f64::from(i) + 1.0).collect();
/// let scores = cross_validate(40, 5, 7, |learn, held| {
///     let model = LinearRegression::new().fit(&take_rows(&x, learn)?, &take(&y, learn)?)?;
///     let (p, y) = (model.predict(&take_rows(&x, held)?)?, take(&y, held)?);
///     Ok(p.iter().zip(&y).map(|(p, y)| (p - y).abs()).sum::<f64>())
/// })?;
/// assert_eq!(scores.len(), 5);
/// assert!(scores.iter().all(|s| *s < 1e-6));
/// # Ok::<(), mimir::StatError>(())
/// ```
///
/// # Errors
///
/// As [`k_fold`], and the first error of `score`.
pub fn cross_validate<S>(
    n: usize,
    k: usize,
    seed: u64,
    mut score: impl FnMut(&[usize], &[usize]) -> Result<S>,
) -> Result<Vec<S>> {
    let folds = k_fold(n, k, Some(&mut Rng::seed_from_u64(seed)))?;
    folds
        .iter()
        .map(|(learn, held)| score(learn, held))
        .collect()
}

/// The rows of `x` at `indices`, in that order.
pub fn take_rows(x: &Matrix, indices: &[usize]) -> Result<Matrix> {
    let mut out = Matrix::try_zeros(indices.len(), x.cols())?;
    take_rows_into(x, indices, &mut out)?;
    Ok(out)
}

/// Copies the rows of `x` at `indices` into `out` (`indices.len() ×
/// x.cols()`). Never allocates.
pub fn take_rows_into(x: &Matrix, indices: &[usize], out: &mut Matrix) -> Result<()> {
    check_out(out, indices.len(), x.cols())?;
    for (r, &i) in indices.iter().enumerate() {
        if i >= x.rows() {
            return Err(StatError::InvalidParameter("row index out of range"));
        }
        out.row_mut(r).copy_from_slice(x.row(i));
    }
    Ok(())
}

/// The entries of `values` at `indices`, in that order.
pub fn take<T: Copy>(values: &[T], indices: &[usize]) -> Result<Vec<T>> {
    let mut out = Vec::with_capacity(indices.len());
    for &i in indices {
        out.push(
            *values
                .get(i)
                .ok_or(StatError::InvalidParameter("index out of range"))?,
        );
    }
    Ok(out)
}
