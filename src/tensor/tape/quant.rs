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

//! Products with block-quantized weights, through which gradients flow to
//! the values but not the weights, so that a small adapter trains on top
//! of a quantized model (QLoRA).

use std::sync::Arc;

use super::{bad, mismatch, Op, Tape, Var};
use crate::error::Result;
use crate::tensor::{kernels as k, Float, QMatrix};

/// Rows of weights decoded at a time.
const ROWS: usize = 64;

impl<T: Float> Tape<T> {
    /// `x · wᵀ` for quantized weights `w` (`[out, in]`), which stay as they
    /// are: `[…, in] → […, out]`. Of `f32` values it computes what
    /// [`qmatmul`](crate::tensor::quant::qmatmul) does, rounding `x` to
    /// whole numbers too; of others it decodes the weights. Its gradient is
    /// that of the product with the decoded weights.
    pub fn matmul_quantized(&mut self, x: Var, w: &Arc<QMatrix>) -> Result<Var> {
        let s = self.shape_of(x)?;
        let Some(axis) = s.ndim().checked_sub(1) else {
            return Err(bad("a product needs at least one dimension"));
        };
        let (rows, cols) = (w.rows(), w.cols());
        if s.dims()[axis] != cols {
            return Err(mismatch(cols, s.dims()[axis]));
        }
        let so = s.with_axis(axis, Some(rows))?;
        let m = so.numel().checked_div(rows).unwrap_or(0);
        let mut out = self.take_dirty(so.numel())?;
        let mut scratch = std::mem::take(&mut self.qscratch);
        let done = T::quantized(self.data(x.0), m, w, &mut out, &mut scratch);
        self.qscratch = scratch;
        if !done? {
            let mut part = self.take_dirty(ROWS * cols)?;
            let mut column = self.take_dirty(ROWS * cols)?;
            let mut y = self.take_dirty(ROWS * m)?;
            for first in (0..rows).step_by(ROWS) {
                let n = ROWS.min(rows - first);
                decode(w, first, &mut part[..n * cols], &mut self.decoded)?;
                k::transpose(&part[..n * cols], n, cols, &mut column[..n * cols]);
                let a = self.data(x.0);
                k::gemm(a, &column[..n * cols], &mut y[..n * m], cols, n, false);
                for (o, y) in out.chunks_exact_mut(rows).zip(y.chunks_exact(n)) {
                    o[first..first + n].copy_from_slice(y);
                }
            }
            [part, column, y].into_iter().for_each(|b| self.give(b));
        }
        let at = self.frozen.len();
        self.frozen.push(Arc::clone(w));
        let ng = self.nodes[x.0].needs_grad;
        Ok(self.push(so, out, Op::Quantized { x: x.0, at }, ng))
    }

    /// The gradient `dy · w` of `x`.
    pub(super) fn back_quantized(&mut self, x: usize, at: usize, dy: &[T]) -> Result<()> {
        let w = Arc::clone(&self.frozen[at]);
        let (rows, cols) = (w.rows(), w.cols());
        let m = dy.len().checked_div(rows).unwrap_or(0);
        let mut g = self.take(m * cols)?;
        let mut part = self.take_dirty(ROWS * cols)?;
        let mut y = self.take_dirty(ROWS * m)?;
        for first in (0..rows).step_by(ROWS) {
            let n = ROWS.min(rows - first);
            decode(&w, first, &mut part[..n * cols], &mut self.decoded)?;
            for (y, d) in y.chunks_exact_mut(n).zip(dy.chunks_exact(rows)) {
                y.copy_from_slice(&d[first..first + n]);
            }
            k::gemm(&y[..n * m], &part[..n * cols], &mut g, n, cols, true);
        }
        self.give(part);
        self.give(y);
        self.acc(x, g);
        Ok(())
    }
}

/// The rows of `w` from `first` on, as many as `out` holds.
fn decode<T: Float>(w: &QMatrix, first: usize, out: &mut [T], row: &mut Vec<f32>) -> Result<()> {
    row.resize(w.cols(), 0.0);
    for (r, out) in out.chunks_exact_mut(w.cols().max(1)).enumerate() {
        w.row_into(first + r, row)?;
        for (o, &v) in out.iter_mut().zip(row.iter()) {
            *o = T::from_f64(f64::from(v));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::Rng;
    use crate::tensor::QType;

    /// The product and its gradient are those of the decoded weights, for
    /// more rows than are decoded at a time.
    #[test]
    fn multiplies_as_the_decoded_weights_do() -> Result<()> {
        let mut rng = Rng::seed_from_u64(5);
        let (rows, cols, m) = (100, 256, 6);
        let v: Vec<f32> = (0..rows * cols)
            .map(|_| rng.standard_normal() as f32)
            .collect();
        let x: Vec<f64> = (0..m * cols).map(|_| rng.standard_normal()).collect();
        let g: Vec<f64> = (0..m * rows).map(|_| rng.standard_normal()).collect();
        for qt in [QType::Q8_0, QType::Q4K, QType::Q6K] {
            let w = Arc::new(QMatrix::quantize(qt, &v, rows, cols)?);
            let mut plain = vec![0f32; rows * cols];
            w.dequantize_into(&mut plain)?;
            let mut tape = Tape::<f64>::new();
            let xv = tape.param(crate::tensor::Tensor::from_vec(&[2, 3, cols], x.clone())?)?;
            let y = tape.matmul_quantized(xv, &w)?;
            assert_eq!(tape.value(y)?.dims(), &[2, 3, rows]);
            tape.backward_with(y, &g)?;
            for r in 0..m {
                for i in 0..rows {
                    let want: f64 = (0..cols)
                        .map(|k| x[r * cols + k] * f64::from(plain[i * cols + k]))
                        .sum();
                    assert!((tape.value(y)?.data()[r * rows + i] - want).abs() < 1e-9);
                }
                for k in 0..cols {
                    let want: f64 = (0..rows)
                        .map(|i| g[r * rows + i] * f64::from(plain[i * cols + k]))
                        .sum();
                    let got = tape.grad(xv).map_or(0.0, |g| g[r * cols + k]);
                    assert!((got - want).abs() < 1e-9, "{got} {want}");
                }
            }
            // Single precision rounds the values too.
            let mut small = Tape::<f32>::new();
            let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
            let xv = small.input_slice(&[m, cols], &x32)?;
            let z = small.matmul_quantized(xv, &w)?;
            for (a, b) in small.value(z)?.data().iter().zip(tape.value(y)?.data()) {
                assert!((f64::from(*a) - b).abs() < 1.0, "{a} {b}");
            }
        }
        Ok(())
    }
}
