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

//! Loss functions on the tape, each the mean over the batch with
//! PyTorch's formula (Go mimir's `nn/loss`). Targets that are values are
//! passed as tape inputs ([`Tape::input`]); class targets as indices.

use crate::error::{Result, StatError};
use crate::tensor::{Float, Tape, Var};

fn same_shape<T: Float>(tape: &Tape<T>, a: Var, b: Var) -> Result<()> {
    let (sa, sb) = (tape.value(a)?.shape(), tape.value(b)?.shape());
    if sa != sb {
        return Err(StatError::DimensionMismatch {
            expected: sa.numel(),
            found: sb.numel(),
        });
    }
    if sa.numel() == 0 {
        return Err(StatError::EmptyInput);
    }
    Ok(())
}

fn rows_cols<T: Float>(tape: &Tape<T>, x: Var, targets: &[usize]) -> Result<(usize, usize)> {
    let s = tape.value(x)?.shape();
    let (n, c) = match *s.dims() {
        [n, c] => (n, c),
        _ => return Err(StatError::InvalidParameter("expected [n, classes]")),
    };
    if targets.len() != n {
        return Err(StatError::DimensionMismatch {
            expected: n,
            found: targets.len(),
        });
    }
    if n == 0 || c == 0 {
        return Err(StatError::EmptyInput);
    }
    if targets.iter().any(|&t| t >= c) {
        return Err(StatError::InvalidParameter("target class out of range"));
    }
    Ok((n, c))
}

/// A `[n, c]` one-hot mask of `targets` times `w`.
fn one_hot<T: Float>(
    tape: &mut Tape<T>,
    n: usize,
    c: usize,
    targets: &[usize],
    w: T,
) -> Result<Var> {
    tape.input_fn(&[n, c], |i| {
        if targets.get(i / c) == Some(&(i % c)) {
            w
        } else {
            T::ZERO
        }
    })
}

/// Cross-entropy of `logits` (`[n, c]`) against class indices, with
/// label smoothing `eps` in `[0, 1]`: each target becomes `1 − eps` on
/// its class plus `eps / c` everywhere (`CrossEntropyLoss`).
pub fn cross_entropy<T: Float>(
    tape: &mut Tape<T>,
    logits: Var,
    targets: &[usize],
    eps: f64,
) -> Result<Var> {
    if !(0.0..=1.0).contains(&eps) {
        return Err(StatError::InvalidParameter(
            "label smoothing must be in [0, 1]",
        ));
    }
    if eps == 0.0 {
        return tape.cross_entropy(logits, targets);
    }
    let (n, c) = rows_cols(tape, logits, targets)?;
    let lp = tape.log_softmax(logits, 1)?;
    let (on, off) = (
        T::from_f64(1.0 - eps + eps / c as f64),
        T::from_f64(eps / c as f64),
    );
    let w = tape.input_fn(&[n, c], |i| {
        if targets.get(i / c) == Some(&(i % c)) {
            on
        } else {
            off
        }
    })?;
    let p = tape.mul(lp, w)?;
    let s = tape.sum_all(p)?;
    tape.scale(s, T::from_f64(-1.0 / n as f64))
}

/// Negative log-likelihood of log-probabilities `logp` (`[n, c]`) at the
/// target classes (`NLLLoss`).
pub fn nll<T: Float>(tape: &mut Tape<T>, logp: Var, targets: &[usize]) -> Result<Var> {
    let (n, c) = rows_cols(tape, logp, targets)?;
    let w = one_hot(tape, n, c, targets, T::from_f64(-1.0 / n as f64))?;
    let p = tape.mul(logp, w)?;
    tape.sum_all(p)
}

/// Binary cross-entropy on logits `x` against targets `y` in `[0, 1]`,
/// computed stably as `softplus(x) − x·y` (`BCEWithLogitsLoss`).
pub fn bce_with_logits<T: Float>(tape: &mut Tape<T>, x: Var, y: Var) -> Result<Var> {
    let e = bce_logits_each(tape, x, y)?;
    tape.mean_all(e)
}

fn bce_logits_each<T: Float>(tape: &mut Tape<T>, x: Var, y: Var) -> Result<Var> {
    same_shape(tape, x, y)?;
    let sp = tape.softplus(x)?;
    let xy = tape.mul(x, y)?;
    tape.sub(sp, xy)
}

/// Binary cross-entropy on probabilities `p` against targets `y`, each
/// log clamped at −100 as PyTorch does (`BCELoss`).
pub fn bce<T: Float>(tape: &mut Tape<T>, p: Var, y: Var) -> Result<Var> {
    same_shape(tape, p, y)?;
    let floor = tape.input_fn(&[], |_| T::from_f64(-100.0))?;
    let lp = tape.ln(p)?;
    let lp = tape.maximum(lp, floor)?;
    let q = tape.neg(p)?;
    let q = tape.shift(q, T::ONE)?;
    let lq = tape.ln(q)?;
    let lq = tape.maximum(lq, floor)?;
    // y·lp + (1 − y)·lq = lq + y·(lp − lq)
    let d = tape.sub(lp, lq)?;
    let yd = tape.mul(y, d)?;
    let s = tape.add(lq, yd)?;
    let m = tape.mean_all(s)?;
    tape.neg(m)
}

/// Mean squared error (`MSELoss`).
pub fn mse<T: Float>(tape: &mut Tape<T>, pred: Var, y: Var) -> Result<Var> {
    same_shape(tape, pred, y)?;
    let d = tape.sub(pred, y)?;
    let s = tape.square(d)?;
    tape.mean_all(s)
}

/// Mean absolute error (`L1Loss`).
pub fn l1<T: Float>(tape: &mut Tape<T>, pred: Var, y: Var) -> Result<Var> {
    same_shape(tape, pred, y)?;
    let d = tape.sub(pred, y)?;
    let a = tape.abs(d)?;
    tape.mean_all(a)
}

/// Huber loss with threshold `delta` > 0: `½d²` below it, `delta(|d| −
/// ½delta)` above (`HuberLoss`).
pub fn huber<T: Float>(tape: &mut Tape<T>, pred: Var, y: Var, delta: f64) -> Result<Var> {
    if !(delta > 0.0 && delta.is_finite()) {
        return Err(StatError::InvalidParameter("delta must be positive"));
    }
    same_shape(tape, pred, y)?;
    let d = tape.sub(pred, y)?;
    let a = tape.abs(d)?;
    let dv = tape.input_fn(&[], |_| T::from_f64(delta))?;
    // With q = min(|d|, δ): ½q² + δ(|d| − q).
    let q = tape.minimum(a, dv)?;
    let q2 = tape.square(q)?;
    let q2 = tape.scale(q2, T::from_f64(0.5))?;
    let r = tape.sub(a, q)?;
    let r = tape.scale(r, T::from_f64(delta))?;
    let s = tape.add(q2, r)?;
    tape.mean_all(s)
}

/// Smooth L1 loss with threshold `beta` > 0: Huber divided by `beta`
/// (`SmoothL1Loss`).
pub fn smooth_l1<T: Float>(tape: &mut Tape<T>, pred: Var, y: Var, beta: f64) -> Result<Var> {
    let h = huber(tape, pred, y, beta)?;
    tape.scale(h, T::from_f64(1.0 / beta))
}

/// KL divergence `Σ p (ln p − input)` of target probabilities `p` from
/// log-probabilities `logq` (`[n, …]`), divided by the batch size `n`
/// (`KLDivLoss(reduction="batchmean")`); terms with `p = 0` count 0.
pub fn kl_div<T: Float>(tape: &mut Tape<T>, logq: Var, p: Var) -> Result<Var> {
    same_shape(tape, logq, p)?;
    let pv = tape.value(p)?;
    let n = pv.dims().first().copied().unwrap_or(1).max(1);
    if pv.data().iter().any(|&v| v < T::ZERO || !v.is_finite()) {
        return Err(StatError::InvalidParameter(
            "target probabilities must be finite and >= 0",
        ));
    }
    let ent: f64 = pv
        .data()
        .iter()
        .map(|&v| {
            let v = v.to_f64();
            if v > 0.0 {
                v * v.ln()
            } else {
                0.0
            }
        })
        .sum();
    let pq = tape.mul(p, logq)?;
    let s = tape.sum_all(pq)?;
    let s = tape.scale(s, T::from_f64(-1.0 / n as f64))?;
    tape.shift(s, T::from_f64(ent / n as f64))
}

/// Poisson negative log-likelihood with log-rate input:
/// `mean(eˣ − y·x)` (`PoissonNLLLoss(log_input=True)`).
pub fn poisson_nll<T: Float>(tape: &mut Tape<T>, log_rate: Var, y: Var) -> Result<Var> {
    same_shape(tape, log_rate, y)?;
    let e = tape.exp(log_rate)?;
    let yx = tape.mul(y, log_rate)?;
    let d = tape.sub(e, yx)?;
    tape.mean_all(d)
}

/// Gaussian negative log-likelihood `½(ln v + (y − μ)²/v)` with the
/// variance clamped at `eps` (1e-6 in PyTorch) (`GaussianNLLLoss`).
pub fn gaussian_nll<T: Float>(
    tape: &mut Tape<T>,
    mu: Var,
    var: Var,
    y: Var,
    eps: f64,
) -> Result<Var> {
    same_shape(tape, mu, y)?;
    same_shape(tape, mu, var)?;
    let e = tape.input_fn(&[], |_| T::from_f64(eps))?;
    let v = tape.maximum(var, e)?;
    let lv = tape.ln(v)?;
    let d = tape.sub(y, mu)?;
    let d2 = tape.square(d)?;
    let r = tape.div(d2, v)?;
    let s = tape.add(lv, r)?;
    let m = tape.mean_all(s)?;
    tape.scale(m, T::from_f64(0.5))
}

/// Hinge loss `mean(max(0, 1 − y·s))` for labels in {−1, 1}.
pub fn hinge<T: Float>(tape: &mut Tape<T>, scores: Var, y: Var) -> Result<Var> {
    same_shape(tape, scores, y)?;
    let m = tape.mul(scores, y)?;
    let m = tape.neg(m)?;
    let m = tape.shift(m, T::ONE)?;
    let r = tape.relu(m)?;
    tape.mean_all(r)
}

/// Sigmoid focal loss (Lin et al.; torchvision's `sigmoid_focal_loss`
/// with mean reduction): binary cross-entropy weighted by `(1 − p_t)^γ`
/// and `α_t`. `alpha < 0` turns the class weighting off.
pub fn focal<T: Float>(
    tape: &mut Tape<T>,
    logits: Var,
    y: Var,
    alpha: f64,
    gamma: f64,
) -> Result<Var> {
    if !(gamma >= 0.0 && gamma.is_finite()) || alpha > 1.0 {
        return Err(StatError::InvalidParameter(
            "gamma must be >= 0 and alpha <= 1",
        ));
    }
    let ce = bce_logits_each(tape, logits, y)?;
    let p = tape.sigmoid(logits)?;
    // 1 − p_t = p + y − 2py
    let py = tape.mul(p, y)?;
    let py2 = tape.scale(py, T::from_f64(2.0))?;
    let s = tape.add(p, y)?;
    let one_pt = tape.sub(s, py2)?;
    let w = if gamma == 0.0 {
        None
    } else {
        Some(tape.powf(one_pt, T::from_f64(gamma))?)
    };
    let mut l = match w {
        Some(w) => tape.mul(ce, w)?,
        None => ce,
    };
    if alpha >= 0.0 {
        // α_t = α·y + (1 − α)(1 − y) = (1 − α) + (2α − 1)·y
        let at = tape.scale(y, T::from_f64(2.0 * alpha - 1.0))?;
        let at = tape.shift(at, T::from_f64(1.0 - alpha))?;
        l = tape.mul(l, at)?;
    }
    tape.mean_all(l)
}

/// Margin ranking loss `mean(max(0, −y(x1 − x2) + margin))`
/// (`MarginRankingLoss`).
pub fn margin_ranking<T: Float>(
    tape: &mut Tape<T>,
    x1: Var,
    x2: Var,
    y: Var,
    margin: f64,
) -> Result<Var> {
    same_shape(tape, x1, x2)?;
    same_shape(tape, x1, y)?;
    let d = tape.sub(x1, x2)?;
    let d = tape.mul(d, y)?;
    let d = tape.neg(d)?;
    let d = tape.shift(d, T::from_f64(margin))?;
    let r = tape.relu(d)?;
    tape.mean_all(r)
}

/// Euclidean distance between rows of `[n, d]` values, with `1e-6` added
/// to each difference as `pairwise_distance` does.
fn pair_dist<T: Float>(tape: &mut Tape<T>, a: Var, b: Var) -> Result<Var> {
    let d = tape.sub(a, b)?;
    let d = tape.shift(d, T::from_f64(1e-6))?;
    let d = tape.square(d)?;
    let s = tape.sum(d, 1, false)?;
    tape.sqrt(s)
}

/// Triplet margin loss on `[n, d]` anchors, positives and negatives:
/// `mean(max(0, ‖a − p‖ − ‖a − n‖ + margin))` (`TripletMarginLoss`).
pub fn triplet<T: Float>(tape: &mut Tape<T>, a: Var, p: Var, n: Var, margin: f64) -> Result<Var> {
    same_shape(tape, a, p)?;
    same_shape(tape, a, n)?;
    if tape.value(a)?.dims().len() != 2 {
        return Err(StatError::InvalidParameter("triplet needs [n, d] inputs"));
    }
    let dp = pair_dist(tape, a, p)?;
    let dn = pair_dist(tape, a, n)?;
    let d = tape.sub(dp, dn)?;
    let d = tape.shift(d, T::from_f64(margin))?;
    let r = tape.relu(d)?;
    tape.mean_all(r)
}

/// Cosine embedding loss on `[n, d]` pairs with labels `y` in {−1, 1}:
/// `1 − cos` for 1, `max(0, cos − margin)` for −1
/// (`CosineEmbeddingLoss`).
pub fn cosine_embedding<T: Float>(
    tape: &mut Tape<T>,
    x1: Var,
    x2: Var,
    y: &[i8],
    margin: f64,
) -> Result<Var> {
    same_shape(tape, x1, x2)?;
    let n = match *tape.value(x1)?.dims() {
        [n, _] => n,
        _ => {
            return Err(StatError::InvalidParameter(
                "cosine_embedding needs [n, d] inputs",
            ))
        }
    };
    if y.len() != n {
        return Err(StatError::DimensionMismatch {
            expected: n,
            found: y.len(),
        });
    }
    if y.iter().any(|&v| v != 1 && v != -1) {
        return Err(StatError::InvalidParameter("labels must be 1 or -1"));
    }
    let p = tape.mul(x1, x2)?;
    let dot = tape.sum(p, 1, false)?;
    let s1 = tape.square(x1)?;
    let s1 = tape.sum(s1, 1, false)?;
    let s1 = tape.shift(s1, T::from_f64(1e-12))?;
    let s2 = tape.square(x2)?;
    let s2 = tape.sum(s2, 1, false)?;
    let s2 = tape.shift(s2, T::from_f64(1e-12))?;
    let den = tape.mul(s1, s2)?;
    let den = tape.sqrt(den)?;
    let cos = tape.div(dot, den)?;
    // y = 1: 1 − cos; y = −1: relu(cos − margin).
    let pos = tape.input_fn(&[n], |i| {
        if y.get(i) == Some(&1) {
            T::ONE
        } else {
            T::ZERO
        }
    })?;
    let neg = tape.input_fn(&[n], |i| {
        if y.get(i) == Some(&1) {
            T::ZERO
        } else {
            T::ONE
        }
    })?;
    let a = tape.neg(cos)?;
    let a = tape.shift(a, T::ONE)?;
    let a = tape.mul(a, pos)?;
    let b = tape.shift(cos, T::from_f64(-margin))?;
    let b = tape.relu(b)?;
    let b = tape.mul(b, neg)?;
    let s = tape.add(a, b)?;
    tape.mean_all(s)
}

/// Dice loss `1 − (2Σpy + s)/(Σp + Σy + s)` for probabilities `p` and
/// targets `y`, with smoothing `s` (1 is usual).
pub fn dice<T: Float>(tape: &mut Tape<T>, p: Var, y: Var, smooth: f64) -> Result<Var> {
    same_shape(tape, p, y)?;
    let py = tape.mul(p, y)?;
    let inter = tape.sum_all(py)?;
    let num = tape.scale(inter, T::from_f64(2.0))?;
    let num = tape.shift(num, T::from_f64(smooth))?;
    let sp = tape.sum_all(p)?;
    let sy = tape.sum_all(y)?;
    let den = tape.add(sp, sy)?;
    let den = tape.shift(den, T::from_f64(smooth))?;
    let r = tape.div(num, den)?;
    let r = tape.neg(r)?;
    tape.shift(r, T::ONE)
}

/// 1 where `targets` (one class for each of `n·rest` places) name the
/// class of a place of logits `[n, c, rest...]`, else 0; and `n·rest`.
fn class_mask<T: Float>(
    tape: &mut Tape<T>,
    logits: Var,
    targets: &[usize],
) -> Result<(Var, usize)> {
    let dims = tape.value(logits)?.dims().to_vec();
    let (n, c) = match dims[..] {
        [n, c, ..] if n > 0 && c > 0 => (n, c),
        _ => {
            return Err(StatError::InvalidParameter(
                "logits must be [n, classes, ...]",
            ))
        }
    };
    let rest: usize = dims[2..].iter().product();
    if targets.len() != n * rest {
        return Err(StatError::DimensionMismatch {
            expected: n * rest,
            found: targets.len(),
        });
    }
    if targets.iter().any(|&t| t >= c) {
        return Err(StatError::InvalidParameter(
            "a target class is out of range",
        ));
    }
    let mask = tape.input_fn(&dims, |i| {
        let (row, class, at) = (i / (c * rest), i / rest % c, i % rest);
        if targets.get(row * rest + at) == Some(&class) {
            T::ONE
        } else {
            T::ZERO
        }
    })?;
    Ok((mask, n * rest))
}

/// The focal loss of Lin et al. over classes (Go mimir's `Focal`): the
/// cross-entropy of logits `[n, c, ...]` against one class for each place,
/// `[n, ...]`, scaled by `(1 − p)^γ`, `p` the chance of the right class, so
/// that what a model already gets right counts less. `gamma` 0 is the
/// cross-entropy; 2 is usual.
pub fn focal_classes<T: Float>(
    tape: &mut Tape<T>,
    logits: Var,
    targets: &[usize],
    gamma: f64,
) -> Result<Var> {
    if !(gamma >= 0.0 && gamma.is_finite()) {
        return Err(StatError::InvalidParameter("gamma must be >= 0"));
    }
    let (mask, places) = class_mask(tape, logits, targets)?;
    let lp = tape.log_softmax(logits, 1)?;
    let right = tape.mul(lp, mask)?;
    let logp = tape.sum(right, 1, false)?;
    let l = if gamma == 0.0 {
        logp
    } else {
        let p = tape.exp(logp)?;
        let q = tape.neg(p)?;
        let q = tape.shift(q, T::ONE)?;
        let w = tape.powf(q, T::from_f64(gamma))?;
        tape.mul(w, logp)?
    };
    let s = tape.sum_all(l)?;
    #[allow(clippy::cast_precision_loss)]
    tape.scale(s, T::from_f64(-1.0 / places as f64))
}

/// 1 less the Dice coefficient of segmentation logits `[n, c, ...]` and one
/// class for each place, `[n, ...]`, averaged over classes (Go mimir's
/// `Dice`): the overlap of each class's area as the softmax gives it and
/// as it is, which U-Net and its kind learn from. A class in neither
/// overlaps fully.
pub fn dice_classes<T: Float>(tape: &mut Tape<T>, logits: Var, targets: &[usize]) -> Result<Var> {
    let (mask, _) = class_mask(tape, logits, targets)?;
    let dims = tape.value(logits)?.dims().to_vec();
    let (n, c, rest) = (dims[0], dims[1], dims[2..].iter().product::<usize>());
    let p = tape.softmax(logits, 1)?;
    let p = tape.reshape(p, &[n, c, rest])?;
    let t = tape.reshape(mask, &[n, c, rest])?;
    let per = |tape: &mut Tape<T>, x: Var| -> Result<Var> {
        let x = tape.sum(x, 2, false)?;
        tape.sum(x, 0, false)
    };
    let pt = tape.mul(p, t)?;
    let inter = per(tape, pt)?;
    let sp = per(tape, p)?;
    let st = per(tape, t)?;
    let num = tape.scale(inter, T::from_f64(2.0))?;
    let num = tape.shift(num, T::ONE)?;
    let den = tape.add(sp, st)?;
    let den = tape.shift(den, T::ONE)?;
    let r = tape.div(num, den)?;
    let m = tape.mean_all(r)?;
    let m = tape.neg(m)?;
    tape.shift(m, T::ONE)
}

/// 1 less the Dice coefficient of mask logits and masks of 0 and 1 of the
/// same shape (Go mimir's `BinaryDice`): [`dice`] of their sigmoid, smoothed
/// by 1.
pub fn dice_with_logits<T: Float>(tape: &mut Tape<T>, logits: Var, y: Var) -> Result<Var> {
    let p = tape.sigmoid(logits)?;
    dice(tape, p, y, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn value(tape: &Tape<f64>, v: Result<Var>) -> f64 {
        match v.and_then(|v| tape.value(v).map(|t| t.data()[0])) {
            Ok(v) => v,
            Err(e) => panic!("{e}"),
        }
    }

    #[test]
    fn focal_over_classes_is_cross_entropy_at_gamma_zero() {
        let mut tape = Tape::<f64>::new();
        let data = [1.0, -0.5, 0.2, 0.3, 0.9, -1.2];
        let x = tape
            .input_slice(&[2, 3], &data)
            .unwrap_or_else(|e| panic!("{e}"));
        let ce = tape.cross_entropy(x, &[2, 1]);
        let ce = value(&tape, ce);
        let f = focal_classes(&mut tape, x, &[2, 1], 0.0);
        assert!((value(&tape, f) - ce).abs() < 1e-12);
        // With γ = 2 each row counts (1 − p)² of its part.
        let f = focal_classes(&mut tape, x, &[2, 1], 2.0);
        let mut want = 0.0;
        for (row, &k) in data.chunks(3).zip(&[2usize, 1]) {
            let z: f64 = row.iter().map(|v| v.exp()).sum();
            let p = row[k].exp() / z;
            want -= (1.0 - p).powi(2) * p.ln() / 2.0;
        }
        assert!((value(&tape, f) - want).abs() < 1e-12);
    }

    #[test]
    fn dice_over_classes_counts_each_class_alike() {
        let mut tape = Tape::<f64>::new();
        // Two pictures of two places, three classes; logits that are sure.
        let mut data = vec![-20.0; 12];
        let targets = [0, 1, 1, 1];
        for (at, &k) in targets.iter().enumerate() {
            let (n, r) = (at / 2, at % 2);
            data[n * 6 + k * 2 + r] = 20.0;
        }
        let x = tape
            .input_slice(&[2, 3, 2], &data)
            .unwrap_or_else(|e| panic!("{e}"));
        let d = dice_classes(&mut tape, x, &targets);
        assert!(value(&tape, d).abs() < 1e-6);
        // Each place wrong: class 2 is in neither and overlaps fully.
        let wrong = [1, 0, 0, 0];
        let d = dice_classes(&mut tape, x, &wrong);
        let want = 1.0 - (1.0 / 5.0 + 1.0 / 5.0 + 1.0) / 3.0;
        assert!((value(&tape, d) - want).abs() < 1e-6, "{}", value(&tape, d));
        assert!(dice_classes(&mut tape, x, &[0, 1, 3, 0]).is_err());
    }
}
