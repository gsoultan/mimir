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

//! Products of `f32` matrices on the matrix units of x86 processors, which
//! round both to 16-bit floats (`bf16`) first. They are off until asked for:
//! their answers differ from those of whole `f32`s in the third digit.

use super::gemm::{with_scratch, Mat, PACK_A, PACK_B};
use super::tiles::{halve, have, pair, product, Parts, Rows, SIDE, WIDE};
use crate::error::Result;
use looma::prelude::*;
use std::sync::atomic::{AtomicU8, Ordering};

const UNSET: u8 = 0;
const OFF: u8 = 1;
const ON: u8 = 2;

static WANTED: AtomicU8 = AtomicU8::new(UNSET);

/// Sets whether products of `f32` matrices on the CPU may round both to
/// 16-bit floats ([`Bf16`](super::Bf16)) and add up in 32 bits, which takes
/// a fraction of the time on processors with matrix units (AMX: Intel Xeon
/// from Sapphire Rapids on). Returns whether this one has them: without them
/// products stay in 32 bits either way.
///
/// It is off at first, unless the environment variable
/// `MIMIR_MATMUL_PRECISION` is `bf16`.
///
/// ```
/// let units = mimir::tensor::set_matmul_bf16(true);
/// assert_eq!(mimir::tensor::matmul_bf16(), units);
/// mimir::tensor::set_matmul_bf16(false);
/// assert!(!mimir::tensor::matmul_bf16());
/// ```
pub fn set_matmul_bf16(on: bool) -> bool {
    WANTED.store(if on { ON } else { OFF }, Ordering::Relaxed);
    have()
}

/// Whether products of `f32` matrices round both to 16-bit floats:
/// [`set_matmul_bf16`] asked for it and the processor has the units.
#[must_use]
pub fn matmul_bf16() -> bool {
    let now = match WANTED.load(Ordering::Relaxed) {
        UNSET => {
            let on = std::env::var_os("MIMIR_MATMUL_PRECISION").is_some_and(|v| v == "bf16");
            let to = if on { ON } else { OFF };
            // What was set in the meantime stays.
            match WANTED.compare_exchange(UNSET, to, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => to,
                Err(now) => now,
            }
        }
        now => now,
    };
    now == ON && have()
}

/// The columns of the first matrix that are multiplied at once.
const DEEP: usize = 1024;
/// The rows of a task.
const TALL: usize = 4 * WIDE;

/// Whether a product of this size gains by the units.
pub(super) fn suits([m, k, n]: [usize; 3]) -> bool {
    m >= SIDE && n >= SIDE && k >= WIDE && matmul_bf16()
}

/// Row `i` of `a` from column `j` on, `n` elements, in `room` if they are
/// not next to each other.
fn row<'a>(a: &Mat<'a>, i: usize, j: usize, n: usize, room: &'a mut [f32]) -> &'a [f32] {
    let at = a.from(i, j);
    if at.cs == 1 {
        return at.data.get(at.off..at.off + n).unwrap_or(&[]);
    }
    for (x, to) in room[..n].iter_mut().enumerate() {
        *to = at.data[at.from(0, x).off];
    }
    &room[..n]
}

/// `c (+)= a · b`, as [`gemm`](super::gemm::gemm), which checked that the
/// matrices lie in their memory.
pub(super) fn gemm(
    a: Mat<'_>,
    b: Mat<'_>,
    c: &mut [f32],
    ldc: usize,
    [m, k, n]: [usize; 3],
    acc: bool,
    threads: usize,
) -> Result<()> {
    let strips = n.div_ceil(WIDE);
    for k0 in (0..k).step_by(DEEP) {
        let kc = DEEP.min(k - k0);
        let wide = kc.next_multiple_of(WIDE);
        // Rows of pairs in a strip, and its size.
        let rows = wide / 2;
        let size = rows * WIDE;
        let acc = acc || k0 > 0;
        with_scratch(&PACK_B, strips * size, |packed| {
            let pack = |q: usize, strip: &mut [f32]| {
                let (j, cols) = (q * WIDE, WIDE.min(n - q * WIDE));
                let (mut r0, mut r1) = ([0.0; WIDE], [0.0; WIDE]);
                for r in 0..rows {
                    let zero: &[f32] = &[0.0; WIDE];
                    let (i, zero) = (2 * r, &zero[..cols]);
                    let x = if i < kc {
                        row(&b, k0 + i, j, cols, &mut r0)
                    } else {
                        zero
                    };
                    let y = if i + 1 < kc {
                        row(&b, k0 + i + 1, j, cols, &mut r1)
                    } else {
                        zero
                    };
                    pair(x, y, strip, [r, rows]);
                }
            };
            if threads > 1 {
                packed
                    .par_chunks_mut(size)
                    .enumerate()
                    .for_each(|(q, s)| pack(q, s));
            } else {
                let each = packed.chunks_mut(size).enumerate();
                each.for_each(|(q, s)| pack(q, s));
            }
            let packed: &[f32] = packed;
            let task = |t: usize, c: &mut [f32]| -> Result<()> {
                let first = t * TALL;
                let mc = TALL.min(m - first);
                let tall = mc.next_multiple_of(WIDE);
                // Two halves to the room of an `f32`, then a row of `a` and a
                // strip of the result where they need one.
                let half = tall * wide / 2;
                with_scratch(&PACK_A, half + DEEP + tall * WIDE, |s| {
                    let (halves, rest) = s.split_at_mut(half);
                    let (line, part) = rest.split_at_mut(DEEP);
                    halves.fill(0.0);
                    for i in 0..mc {
                        halve(row(&a, first + i, k0, kc, line), halves, i * wide);
                    }
                    let from = Parts {
                        rows: Rows {
                            halves,
                            at: 0,
                            apart: wide,
                        },
                        next: SIDE * wide,
                        k: wide,
                        runs: 1,
                        far: 0,
                    };
                    for (q, strip) in packed.chunks(size).enumerate() {
                        let (j, cols) = (q * WIDE, WIDE.min(n - q * WIDE));
                        if cols == WIDE && mc == tall {
                            product(tall, from, (strip, [0, rows]), (&mut c[j..], ldc), acc);
                            continue;
                        }
                        product(tall, from, (strip, [0, rows]), (part, WIDE), false);
                        for (c, p) in c.chunks_mut(ldc).zip(part.chunks(WIDE)).take(mc) {
                            let (c, p) = (&mut c[j..j + cols], &p[..cols]);
                            if acc {
                                c.iter_mut().zip(p).for_each(|(c, p)| *c += p);
                            } else {
                                c.copy_from_slice(p);
                            }
                        }
                    }
                })
            };
            let end = (m * ldc).min(c.len());
            let c = &mut c[..end];
            if threads > 1 && m > TALL {
                c.par_chunks_mut(ldc * TALL)
                    .enumerate()
                    .try_for_each(|(t, c)| task(t, c))
            } else {
                let mut parts = c.chunks_mut(ldc * TALL).enumerate();
                parts.try_for_each(|(t, c)| task(t, c))
            }
        })??;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random::Rng;

    #[test]
    fn products_are_those_of_whole_numbers() {
        if !have() {
            return;
        }
        let mut rng = Rng::seed_from_u64(3);
        // Small whole numbers, which halves hold exactly.
        let mut some = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| (rng.standard_normal() as f32 * 4.0).round())
                .collect()
        };
        for s in [[16, 32, 16], [33, 70, 45], [130, 1100, 64], [300, 64, 100]] {
            let [m, k, n] = s;
            let (a, b) = (some(m * k), some(k * n));
            let (at, bt) = (Mat::rows(&a, m).t(), Mat::rows(&b, k).t());
            for (a, b) in [(Mat::rows(&a, k), Mat::rows(&b, n)), (at, bt)] {
                for acc in [false, true] {
                    let ldc = n + 3;
                    let mut c = vec![1.0; m * ldc];
                    gemm(a, b, &mut c, ldc, s, acc, 4).unwrap();
                    for i in 0..m {
                        for j in 0..n {
                            let get = |x: &Mat<'_>, i, j| x.data[x.from(i, j).off];
                            let sum: f32 = (0..k).map(|l| get(&a, i, l) * get(&b, l, j)).sum();
                            let want = if acc { sum + 1.0 } else { sum };
                            assert_eq!(c[i * ldc + j], want, "{s:?} {i} {j}");
                        }
                        assert!(c[i * ldc + n..(i + 1) * ldc].iter().all(|&v| v == 1.0));
                    }
                }
            }
        }
    }
}
