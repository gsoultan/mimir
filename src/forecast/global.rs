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

//! A global gradient-boosted forecaster.

use super::{check_series, default_holdout, scale};
use crate::error::{Result, StatError};
use crate::linalg::Matrix;
use crate::ml::{
    try_vec, with_scratch, FittedGradientBoostingRegressor, GradientBoostingRegressor,
};
use crate::random::Rng;

/// One gradient-boosted model over the recent values of many series at
/// once, as the global models that win forecasting contests do (Go mimir's
/// `forecast.Fit`). Each step reads, from its series scaled by its mean
/// absolute value:
///
/// - the last `lags` values,
/// - their mean,
/// - its position in the season as a sine and a cosine (with a season),
/// - its inputs: columns known ahead, such as a promotion flag or
///   [`event_columns`](super::event_columns).
///
/// The last `holdout` steps of each series validate the boosting, which
/// stops early when more trees stop helping. Forecasts run one step at a
/// time, feeding each back as the latest value.
#[derive(Debug, Clone, PartialEq)]
pub struct GlobalForecaster {
    lags: usize,
    season: usize,
    holdout: usize,
    booster: GradientBoostingRegressor,
}

impl Default for GlobalForecaster {
    fn default() -> Self {
        Self::new()
    }
}

impl GlobalForecaster {
    /// No season, automatic lags and hold-out, and Go mimir's boosting: up to
    /// 1000 trees, learning rate 0.05, leaves of at least 5 rows' weight,
    /// stopping after 50 rounds without gain.
    pub fn new() -> Self {
        Self {
            lags: 0,
            season: 0,
            holdout: 0,
            booster: GradientBoostingRegressor::new(1000)
                .learning_rate(0.05)
                .min_child_weight(5.0)
                .early_stopping(50),
        }
    }

    /// How many of the latest values each step reads. 0 is for twice the
    /// season, and at least 14, but no more than a third of the longest series,
    /// so that short ones, such as those of quarters or years, leave steps to
    /// learn from.
    pub fn lags(mut self, n: usize) -> Self {
        self.lags = n;
        self
    }

    /// The cycle length in steps (0 for none).
    pub fn season(mut self, m: usize) -> Self {
        self.season = m;
        self
    }

    /// Steps held out at the end of each series (0: a tenth, between 1
    /// and the season or 14).
    pub fn holdout(mut self, n: usize) -> Self {
        self.holdout = n;
        self
    }

    /// The boosting to use.
    pub fn booster(mut self, b: GradientBoostingRegressor) -> Self {
        self.booster = b;
        self
    }

    /// Learns from `series`, with `inputs[i]` holding the input columns of
    /// each step of series `i` (`steps × inputs`, at least as many rows as
    /// the series) when given.
    pub fn fit<S: AsRef<[f64]>>(
        &self,
        series: &[S],
        inputs: Option<&[Matrix]>,
        rng: &mut Rng,
    ) -> Result<FittedGlobalForecaster> {
        if series.is_empty() {
            return Err(StatError::EmptyInput);
        }
        let longest = series.iter().map(|s| s.as_ref().len()).max().unwrap_or(0);
        if longest < 3 {
            return Err(StatError::NotEnoughData {
                needed: 3,
                got: longest,
            });
        }
        for s in series {
            check_series(s.as_ref())?;
        }
        let lags = if self.lags == 0 {
            (2 * self.season).max(14).min((longest / 3).max(4))
        } else {
            self.lags
        }
        .min(longest - 2);
        let n_in = match inputs {
            Some(ins) => {
                if ins.len() != series.len() {
                    return Err(StatError::DimensionMismatch {
                        expected: series.len(),
                        found: ins.len(),
                    });
                }
                let c = ins.first().map_or(0, Matrix::cols);
                for (m, s) in ins.iter().zip(series) {
                    if m.cols() != c || m.rows() < s.as_ref().len() {
                        return Err(StatError::InvalidParameter(
                            "inputs need the same columns for every series and a row per step",
                        ));
                    }
                    crate::ml::check_finite(m.as_slice())?;
                }
                c
            }
            None => 0,
        };
        let f = features(lags, self.season, n_in);
        let hold = if self.holdout == 0 {
            default_holdout(longest, self.season)
        } else {
            self.holdout
        };
        let (mut train, mut ty, mut val, mut vy) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut naive, mut naive_n) = (0.0, 0usize);
        let mut row = vec![0.0; f];
        for (si, s) in series.iter().enumerate() {
            let s = s.as_ref();
            let k = scale(s);
            let z: Vec<f64> = s.iter().map(|v| v / k).collect();
            let cut = z.len().saturating_sub(hold).max(1);
            for t in lags..z.len() {
                let input = inputs.map(|ins| ins[si].row(t));
                write_row(&mut row, |l| z[t - l], t, lags, self.season, input);
                if t < cut {
                    train.extend_from_slice(&row);
                    ty.push(z[t]);
                } else {
                    val.extend_from_slice(&row);
                    vy.push(z[t]);
                    let back = if self.season > 0 && t >= self.season {
                        self.season
                    } else {
                        1
                    };
                    naive += (z[t - back] - z[t]).abs();
                    naive_n += 1;
                }
            }
        }
        if ty.len() < 2 {
            return Err(StatError::NotEnoughData {
                needed: 2,
                got: ty.len(),
            });
        }
        let x = Matrix::from_vec(ty.len(), f, train)?;
        let xv = if vy.is_empty() {
            None
        } else {
            Some(Matrix::from_vec(vy.len(), f, val)?)
        };
        let booster = match &xv {
            None => self.booster.fit(&x, &ty, rng)?,
            Some(xv) => self.booster.fit_with_validation(&x, &ty, xv, &vy, rng)?,
        };
        let mut model = FittedGlobalForecaster {
            lags,
            season: self.season,
            inputs: n_in,
            booster,
            error: 0.0,
            naive: if naive_n > 0 {
                naive / naive_n as f64
            } else {
                0.0
            },
        };
        if let Some(xv) = &xv {
            let mut p = try_vec(vy.len(), 0.0)?;
            crate::ml::Predict::predict_into(&model.booster, xv, &mut p)?;
            model.error =
                p.iter().zip(&vy).map(|(a, b)| (a - b).abs()).sum::<f64>() / vy.len() as f64;
        }
        Ok(model)
    }
}

/// The number of features a step reads.
fn features(lags: usize, season: usize, inputs: usize) -> usize {
    lags + 1 + inputs + if season > 0 { 2 } else { 0 }
}

/// Writes the features of step `t` into `row`; `lag(l)` is the scaled
/// value `l` steps back.
#[inline]
fn write_row(
    row: &mut [f64],
    lag: impl Fn(usize) -> f64,
    t: usize,
    lags: usize,
    season: usize,
    input: Option<&[f64]>,
) {
    let mut sum = 0.0;
    for l in 1..=lags {
        let v = lag(l);
        row[l - 1] = v;
        sum += v;
    }
    row[lags] = sum / lags as f64;
    let mut at = lags + 1;
    if season > 0 {
        let a = 2.0 * std::f64::consts::PI * (t % season) as f64 / season as f64;
        row[at] = a.sin();
        row[at + 1] = a.cos();
        at += 2;
    }
    if let Some(input) = input {
        row[at..at + input.len()].copy_from_slice(input);
    }
}

/// A fitted [`GlobalForecaster`].
#[derive(Debug, Clone, PartialEq)]
pub struct FittedGlobalForecaster {
    lags: usize,
    season: usize,
    inputs: usize,
    booster: FittedGradientBoostingRegressor,
    error: f64,
    naive: f64,
}

impl FittedGlobalForecaster {
    /// The lags each step reads.
    pub fn lags(&self) -> usize {
        self.lags
    }

    /// The number of input columns each step reads.
    pub fn n_inputs(&self) -> usize {
        self.inputs
    }

    /// The boosted trees, which answer a step's scaled value.
    pub fn booster(&self) -> &FittedGradientBoostingRegressor {
        &self.booster
    }

    /// The mean absolute one-step error on the held-out steps (scaled), and
    /// that of the naive forecast (a season back, or the last value):
    /// `error / naive < 1` beats it.
    pub fn errors(&self) -> (f64, f64) {
        (self.error, self.naive)
    }

    /// What [`booster`](Self::booster) reads for the step after `history`,
    /// and the scale of its answer: for serving one step from the booster's
    /// own file. `next` holds that step's inputs when the model reads
    /// inputs.
    ///
    /// # Errors
    ///
    /// As [`forecast`](Self::forecast).
    pub fn row(&self, history: &[f64], next: &[f64]) -> Result<(Vec<f64>, f64)> {
        check_series(history)?;
        let n = history.len();
        if n < self.lags {
            return Err(StatError::NotEnoughData {
                needed: self.lags,
                got: n,
            });
        }
        if next.len() != self.inputs {
            return Err(StatError::DimensionMismatch {
                expected: self.inputs,
                found: next.len(),
            });
        }
        crate::ml::check_finite(next)?;
        let k = scale(history);
        let mut row = try_vec(features(self.lags, self.season, self.inputs), 0.0)?;
        let lag = |l: usize| history[n - l] / k;
        write_row(&mut row, lag, n, self.lags, self.season, Some(next));
        Ok((row, k))
    }

    /// The next `out.len()` values of a series whose values so far are
    /// `history` (at least `lags` of them), into `out`. `next` holds the
    /// inputs of the steps to come (a row each) when the model reads
    /// inputs. Allocates nothing for up to 64 lags and features.
    pub fn forecast_into(
        &self,
        history: &[f64],
        next: Option<&Matrix>,
        out: &mut [f64],
    ) -> Result<()> {
        check_series(history)?;
        if history.len() < self.lags {
            return Err(StatError::NotEnoughData {
                needed: self.lags,
                got: history.len(),
            });
        }
        if self.inputs > 0 {
            let next = next.ok_or(StatError::InvalidParameter(
                "the model reads inputs: give next",
            ))?;
            if next.cols() != self.inputs || next.rows() < out.len() {
                return Err(StatError::InvalidParameter(
                    "next needs a row of the model's inputs per step",
                ));
            }
            crate::ml::check_finite(next.as_slice())?;
        }
        let k = scale(history);
        let lags = self.lags;
        let f = features(lags, self.season, self.inputs);
        let n = history.len();
        with_scratch(lags + f, 0.0, |buf| -> Result<()> {
            let (window, row) = buf.split_at_mut(lags);
            // window[t % lags] holds the scaled value of step t.
            for t in n - lags..n {
                window[t % lags] = history[t] / k;
            }
            for (s, o) in out.iter_mut().enumerate() {
                let t = n + s;
                let input = if self.inputs > 0 {
                    next.map(|m| m.row(s))
                } else {
                    None
                };
                write_row(row, |l| window[(t - l) % lags], t, lags, self.season, input);
                let v = self.booster.predict_one(row)?;
                window[t % lags] = v;
                *o = v * k;
            }
            Ok(())
        })?
    }

    /// The next `steps` values (see [`forecast_into`](Self::forecast_into)).
    pub fn forecast(
        &self,
        history: &[f64],
        next: Option<&Matrix>,
        steps: usize,
    ) -> Result<Vec<f64>> {
        let mut out = try_vec(steps, 0.0)?;
        self.forecast_into(history, next, &mut out)?;
        Ok(out)
    }

    /// The mean squared error of one-step forecasts of the last `steps`
    /// values of `series`, each from the values before it (with
    /// `inputs`, a row per step, when the model reads inputs): the error
    /// variance [`Reconciliation::MinT`](super::Reconciliation::MinT)
    /// weighs a node by.
    pub fn variance(&self, series: &[f64], inputs: Option<&Matrix>, steps: usize) -> Result<f64> {
        let start = series.len().saturating_sub(steps).max(self.lags).max(1);
        if start >= series.len() {
            return Err(StatError::NotEnoughData {
                needed: self.lags + 1,
                got: series.len(),
            });
        }
        let mut s = 0.0;
        let mut one = [0.0];
        for t in start..series.len() {
            let next = match inputs {
                Some(m) => {
                    if m.rows() <= t {
                        return Err(StatError::InvalidParameter("inputs need a row per step"));
                    }
                    Some(Matrix::from_vec(1, m.cols(), m.row(t).to_vec())?)
                }
                None => None,
            };
            self.forecast_into(&series[..t], next.as_ref(), &mut one)?;
            let e = one[0] - series[t];
            s += e * e;
        }
        Ok(s / (series.len() - start) as f64)
    }
}
