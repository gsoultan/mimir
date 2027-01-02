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

//! What matrices are factored in: [`dense`]'s `f64`, or a [`Dual`] of it,
//! which carries the derivative of each factor along with the factor.

use super::{dense, Dual, Float};
use crate::error::{Result, StatError};

/// The factorizations and solutions of [`dense`], in the layouts it has.
#[allow(clippy::too_many_arguments)]
pub trait Solve: Float {
    /// Factors `a` as `P·A = L·U` in place, and returns the sign of `P`.
    fn lu(a: &mut [Self], n: usize, perm: &mut [Self], par: bool) -> Self;
    /// `A·X = B` from the factors of `a`.
    fn lu_solve(
        lu: &[Self],
        perm: &[Self],
        n: usize,
        b: &mut [Self],
        k: usize,
        tmp: &mut [Self],
        par: bool,
    ) -> Result<()>;
    /// `Aᵀ·X = B` from the factors of `a`.
    fn lu_solve_t(
        lu: &[Self],
        perm: &[Self],
        n: usize,
        b: &mut [Self],
        k: usize,
        tmp: &mut [Self],
        par: bool,
    ) -> Result<()>;
    /// `op(A)·X = B` of a triangle.
    fn tri_solve(
        a: &[Self],
        n: usize,
        b: &mut [Self],
        k: usize,
        upper: bool,
        trans: bool,
        par: bool,
    ) -> Result<()>;
    /// The lower Cholesky factor, in place.
    fn cholesky(a: &mut [Self], n: usize, par: bool) -> Result<()>;
    /// `A = Q·R`, from `Aᵀ` to `Qᵀ` and `R`.
    fn qr(
        at: &mut [Self],
        m: usize,
        n: usize,
        qt: &mut [Self],
        r: &mut [Self],
        tau: &mut [Self],
        par: bool,
    );
    /// Eigenvalues, and eigenvectors as rows.
    fn eigh(a: &mut [Self], n: usize, w: &mut [Self], vt: &mut [Self], e: &mut [Self], par: bool);
    /// The singular value decomposition of a tall matrix, from `Aᵀ`.
    fn svd_tall(
        at: &mut [Self],
        m: usize,
        n: usize,
        s: &mut [Self],
        ut: &mut [Self],
        vt: &mut [Self],
        e: &mut [Self],
        par: bool,
    );
}

impl Solve for f64 {
    fn lu(a: &mut [f64], n: usize, perm: &mut [f64], par: bool) -> f64 {
        dense::lu(a, n, perm, par)
    }
    fn lu_solve(
        lu: &[f64],
        perm: &[f64],
        n: usize,
        b: &mut [f64],
        k: usize,
        tmp: &mut [f64],
        par: bool,
    ) -> Result<()> {
        dense::lu_solve(lu, perm, n, b, k, tmp, par)
    }
    fn lu_solve_t(
        lu: &[f64],
        perm: &[f64],
        n: usize,
        b: &mut [f64],
        k: usize,
        tmp: &mut [f64],
        par: bool,
    ) -> Result<()> {
        dense::lu_solve_t(lu, perm, n, b, k, tmp, par)
    }
    fn tri_solve(
        a: &[f64],
        n: usize,
        b: &mut [f64],
        k: usize,
        upper: bool,
        trans: bool,
        par: bool,
    ) -> Result<()> {
        dense::tri_solve(a, n, b, k, upper, trans, par)
    }
    fn cholesky(a: &mut [f64], n: usize, par: bool) -> Result<()> {
        dense::cholesky(a, n, par)
    }
    fn qr(
        at: &mut [f64],
        m: usize,
        n: usize,
        qt: &mut [f64],
        r: &mut [f64],
        tau: &mut [f64],
        par: bool,
    ) {
        dense::qr(at, m, n, qt, r, tau, par);
    }
    fn eigh(a: &mut [f64], n: usize, w: &mut [f64], vt: &mut [f64], e: &mut [f64], par: bool) {
        dense::eigh(a, n, w, vt, e, par);
    }
    fn svd_tall(
        at: &mut [f64],
        m: usize,
        n: usize,
        s: &mut [f64],
        ut: &mut [f64],
        vt: &mut [f64],
        e: &mut [f64],
        par: bool,
    ) {
        dense::svd_tall(at, m, n, s, ut, vt, e, par);
    }
}

/// Whether the value is 0, whatever its tangent.
fn nil<F: Float>(v: F) -> bool {
    v.to_f64() == 0.0
}

/// Solves `A·X = B` in place by rows, for the lower or the upper triangle of
/// the matrix with the elements `a(i, j)`, with ones on its diagonal if `unit`.
fn substitute<F: Float>(
    a: impl Fn(usize, usize) -> F,
    n: usize,
    lower: bool,
    unit: bool,
    x: &mut [F],
    k: usize,
) -> Result<()> {
    for step in 0..n {
        let i = if lower { step } else { n - 1 - step };
        let done = if lower { 0..i } else { i + 1..n };
        for j in done {
            let f = a(i, j);
            for c in 0..k {
                let v = x[j * k + c];
                x[i * k + c] -= f * v;
            }
        }
        if !unit {
            let d = a(i, i);
            if nil(d) {
                return Err(StatError::InvalidParameter("matrix is singular"));
            }
            for v in &mut x[i * k..(i + 1) * k] {
                *v /= d;
            }
        }
    }
    Ok(())
}

/// `a·bᵀ` for the `p` rows of `a` and the `q` rows of `b`, of `r` each.
fn by_rows<F: Float>(a: &[F], b: &[F], [p, q, r]: [usize; 3]) -> Vec<F> {
    let at = |i: usize| {
        let (x, y) = (&a[i / q * r..][..r], &b[i % q * r..][..r]);
        x.iter().zip(y).map(|(&x, &y)| x * y).sum()
    };
    (0..p * q).map(at).collect()
}

/// The values of `x`, and its tangents.
fn apart<F: Float>(x: &[Dual<F>]) -> (Vec<F>, Vec<F>) {
    x.iter().map(|v| (v.re, v.du)).unzip()
}

fn joined<F: Float>(out: &mut [Dual<F>], re: &[F], du: &[F]) {
    for ((o, &re), &du) in out.iter_mut().zip(re).zip(du) {
        *o = Dual { re, du };
    }
}

/// `x / (b − a)`, and 0 where there is nothing to divide: what turns toward
/// each other at the same value and does not matter stays where it is.
pub(crate) fn over_gap<F: Float>(x: F, a: F, b: F) -> F {
    if x == F::ZERO {
        x
    } else {
        x / (b - a)
    }
}

impl<F: Solve> Solve for Dual<F> {
    fn lu(a: &mut [Self], n: usize, perm: &mut [Self], _: bool) -> Self {
        let mut sign = Self::ONE;
        for (i, p) in perm.iter_mut().enumerate() {
            *p = Self::from_f64(i as f64);
        }
        for c in 0..n {
            let size = |r: usize| a[r * n + c].abs();
            let best = (c..n).fold(c, |b, r| if size(r) > size(b) { r } else { b });
            if best != c {
                for j in 0..n {
                    a.swap(best * n + j, c * n + j);
                }
                perm.swap(best, c);
                sign = -sign;
            }
            let d = a[c * n + c];
            if nil(d) {
                continue;
            }
            for r in c + 1..n {
                let f = a[r * n + c] / d;
                a[r * n + c] = f;
                for j in c + 1..n {
                    let u = a[c * n + j];
                    a[r * n + j] -= f * u;
                }
            }
        }
        sign
    }

    fn lu_solve(
        lu: &[Self],
        perm: &[Self],
        n: usize,
        b: &mut [Self],
        k: usize,
        tmp: &mut [Self],
        _: bool,
    ) -> Result<()> {
        for i in 0..n {
            let p = perm[i].to_f64() as usize;
            tmp[i * k..(i + 1) * k].copy_from_slice(&b[p * k..(p + 1) * k]);
        }
        let a = |i: usize, j: usize| lu[i * n + j];
        substitute(a, n, true, true, tmp, k)?;
        substitute(a, n, false, false, tmp, k)?;
        b[..n * k].copy_from_slice(&tmp[..n * k]);
        Ok(())
    }

    fn lu_solve_t(
        lu: &[Self],
        perm: &[Self],
        n: usize,
        b: &mut [Self],
        k: usize,
        tmp: &mut [Self],
        _: bool,
    ) -> Result<()> {
        tmp[..n * k].copy_from_slice(&b[..n * k]);
        let a = |i: usize, j: usize| lu[j * n + i];
        substitute(a, n, true, false, tmp, k)?;
        substitute(a, n, false, true, tmp, k)?;
        for i in 0..n {
            let p = perm[i].to_f64() as usize;
            b[p * k..(p + 1) * k].copy_from_slice(&tmp[i * k..(i + 1) * k]);
        }
        Ok(())
    }

    fn tri_solve(
        a: &[Self],
        n: usize,
        b: &mut [Self],
        k: usize,
        upper: bool,
        trans: bool,
        _: bool,
    ) -> Result<()> {
        let at = |i: usize, j: usize| if trans { a[j * n + i] } else { a[i * n + j] };
        substitute(at, n, upper == trans, false, b, k)
    }

    fn cholesky(a: &mut [Self], n: usize, _: bool) -> Result<()> {
        for j in 0..n {
            for i in j..n {
                let less: Self = (0..j).map(|t| a[i * n + t] * a[j * n + t]).sum();
                let v = a[i * n + j] - less;
                a[i * n + j] = if i > j {
                    v / a[j * n + j]
                } else if v > Self::ZERO && v.is_finite() {
                    v.sqrt()
                } else {
                    return Err(StatError::InvalidParameter(
                        "matrix is not positive definite",
                    ));
                };
            }
            a[j * n + j + 1..(j + 1) * n].fill(Self::ZERO);
        }
        Ok(())
    }

    fn qr(
        at: &mut [Self],
        m: usize,
        n: usize,
        qt: &mut [Self],
        r: &mut [Self],
        _: &mut [Self],
        par: bool,
    ) {
        let k = m.min(n);
        let (mut a, da) = apart(&at[..n * m]);
        let mut tau = vec![F::ZERO; k];
        let (mut q, mut up) = (vec![F::ZERO; k * m], vec![F::ZERO; k * n]);
        F::qr(&mut a, m, n, &mut q, &mut up, &mut tau, par);
        // B = dA·R⁻¹ over the first k columns, and C = Qᵀ·B: what is below
        // its diagonal is how Q turns, W = −Wᵀ.
        let mut b = da[..k * m].to_vec();
        for j in 0..k {
            for i in 0..j {
                let f = up[i * n + j];
                for p in 0..m {
                    let v = b[i * m + p];
                    b[j * m + p] -= v * f;
                }
            }
            b[j * m..(j + 1) * m]
                .iter_mut()
                .for_each(|v| *v /= up[j * n + j]);
        }
        let c = by_rows(&q, &b, [k, k, m]);
        let turn = |i: usize, j: usize| match i.cmp(&j) {
            std::cmp::Ordering::Greater => c[i * k + j],
            std::cmp::Ordering::Less => -c[j * k + i],
            std::cmp::Ordering::Equal => F::ZERO,
        };
        // dQ = Q·W + B − Q·C, and dR = Qᵀ·dA − W·R.
        let mut dq = b;
        for j in 0..k {
            for i in 0..k {
                let f = turn(i, j) - c[i * k + j];
                for p in 0..m {
                    dq[j * m + p] += q[i * m + p] * f;
                }
            }
        }
        let mut dr = by_rows(&q, &da, [k, n, m]);
        for i in 0..k {
            for j in 0..n {
                let less: F = (0..k).map(|t| turn(i, t) * up[t * n + j]).sum();
                let v = &mut dr[i * n + j];
                *v = if j < i { F::ZERO } else { *v - less };
            }
        }
        joined(qt, &q, &dq);
        joined(r, &up, &dr);
    }

    fn eigh(a: &mut [Self], n: usize, w: &mut [Self], vt: &mut [Self], _: &mut [Self], par: bool) {
        // What is above the diagonal is not read.
        for i in 0..n {
            for j in i + 1..n {
                a[i * n + j] = a[j * n + i];
            }
        }
        let (mut a, da) = apart(&a[..n * n]);
        let (mut ev, mut e) = (vec![F::ZERO; n], vec![F::ZERO; n]);
        let mut v = vec![F::ZERO; n * n];
        F::eigh(&mut a, n, &mut ev, &mut v, &mut e, par);
        // In the eigenvectors' own axes: the diagonal moves the values, the
        // rest turns the vectors.
        let m = by_rows(&by_rows(&v, &da, [n, n, n]), &v, [n, n, n]);
        let mut dv = vec![F::ZERO; n * n];
        for j in 0..n {
            for i in (0..n).filter(|&i| i != j) {
                let f = over_gap(m[i * n + j], ev[i], ev[j]);
                for p in 0..n {
                    dv[j * n + p] += v[i * n + p] * f;
                }
            }
        }
        let dw: Vec<F> = (0..n).map(|i| m[i * n + i]).collect();
        joined(w, &ev, &dw);
        joined(vt, &v, &dv);
    }

    fn svd_tall(
        at: &mut [Self],
        m: usize,
        n: usize,
        s: &mut [Self],
        ut: &mut [Self],
        vt: &mut [Self],
        _: &mut [Self],
        par: bool,
    ) {
        let (mut a, da) = apart(&at[..n * m]);
        let (mut sv, mut e) = (vec![F::ZERO; n], vec![F::ZERO; n]);
        let (mut u, mut v) = (vec![F::ZERO; n * m], vec![F::ZERO; n * n]);
        F::svd_tall(&mut a, m, n, &mut sv, &mut u, &mut v, &mut e, par);
        // dA·V by columns, and P = Uᵀ·dA·V.
        let mut av = vec![F::ZERO; n * m];
        for j in 0..n {
            for c in 0..n {
                let f = v[j * n + c];
                for p in 0..m {
                    av[j * m + p] += da[c * m + p] * f;
                }
            }
        }
        let pr = by_rows(&u, &av, [n, n, m]);
        let (mut du, mut dv) = (av, vec![F::ZERO; n * n]);
        for j in 0..n {
            // What of dA·V is outside of U turns U by its share of s.
            for i in 0..n {
                for p in 0..m {
                    du[j * m + p] -= u[i * m + p] * pr[i * n + j];
                }
            }
            for d in &mut du[j * m..(j + 1) * m] {
                *d = if nil(sv[j]) { F::ZERO } else { *d / sv[j] };
            }
            for i in (0..n).filter(|&i| i != j) {
                let (pij, pji) = (pr[i * n + j], pr[j * n + i]);
                let (si, sj) = (sv[i], sv[j]);
                let left = over_gap(pij * sj + si * pji, si * si, sj * sj);
                let right = over_gap(si * pij + pji * sj, si * si, sj * sj);
                for p in 0..m {
                    du[j * m + p] += u[i * m + p] * left;
                }
                for p in 0..n {
                    dv[j * n + p] += v[i * n + p] * right;
                }
            }
        }
        let ds: Vec<F> = (0..n).map(|i| pr[i * n + i]).collect();
        joined(s, &sv, &ds);
        joined(ut, &u, &du);
        joined(vt, &v, &dv);
    }
}
