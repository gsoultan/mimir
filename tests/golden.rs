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

//! Values and gradients against the ones that PyTorch, or NumPy in double
//! precision, computed (`testdata/golden`, or the folder `MIMIR_GOLDEN_DIR`,
//! written by `tools/golden/gen.py`), in single and in double precision; and
//! the same values from the file that [`Recorded`] writes of each computation.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::unreadable_literal
)]

use std::collections::BTreeMap;
use std::sync::Arc;

use mimir::distributions::tape as dist;
use mimir::distributions::tape::Distribution;
use mimir::map::Map;
use mimir::model::{Feed, Model, Recorded};
use mimir::nn::optim::{schedule, Optimizer};
use mimir::nn::{
    self, decoder, Activation, BatchNorm, Cell, DotProduct, GatConv, GcnConv, Graph, LayerNorm,
    Linear, Module, MultiheadAttention, Recurrent, RecurrentSpec, RmsNorm, SageConv,
    TransformerBlock,
};
use mimir::random::Rng;
use mimir::tensor::{self, Conv2d, Dual, Float, Pool2d, QMatrix, QType, Tape, Tensor, Var};
use mimir::StatError;

type Result<T> = std::result::Result<T, StatError>;

/// A tensor of a file.
#[derive(Clone, Default)]
struct Array {
    dims: Vec<usize>,
    v: Vec<f64>,
    raw: Vec<u8>,
}

impl Array {
    fn tensor<T: Float>(&self) -> Result<Tensor<T>> {
        let v = self.v.iter().map(|&v| T::from_f64(v)).collect();
        Tensor::from_vec(&self.dims, v)
    }

    fn places(&self) -> Vec<usize> {
        self.v.iter().map(|&v| v as usize).collect()
    }
}

#[derive(Default)]
struct Case {
    inputs: Vec<Array>,
    parts: BTreeMap<String, Array>,
}

/// The cases of a file, whose tensors are named `<case>/<part>`.
fn load(name: &str) -> BTreeMap<String, Case> {
    let ours = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/golden");
    let dir = std::env::var("MIMIR_GOLDEN_DIR").unwrap_or_else(|_| ours.to_owned());
    let path = format!("{dir}/{name}.mim");
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let f = mim::File::parse(&bytes).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut cases: BTreeMap<String, Case> = BTreeMap::new();
    for t in f.tensors() {
        let (case, part) = t
            .name
            .split_once('/')
            .unwrap_or_else(|| panic!("{}", t.name));
        let raw = f.tensor_data(&t).to_vec();
        let v = match t.dtype {
            mim::DType::F32 => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f64::from(f32::from_le_bytes(*b)))
                .collect(),
            mim::DType::I32 => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f64::from(i32::from_le_bytes(*b)))
                .collect(),
            _ => Vec::new(),
        };
        let dims = t.shape.dims().iter().map(|&d| d as usize).collect();
        let c = cases.entry(case.to_owned()).or_default();
        c.parts.insert(part.to_owned(), Array { dims, v, raw });
    }
    for c in cases.values_mut() {
        while let Some(a) = c.parts.remove(&format!("in{}", c.inputs.len())) {
            c.inputs.push(a);
        }
    }
    cases
}

/// How far a value may be from the stored one.
#[derive(Clone, Copy)]
struct Tol(f64, f64);

/// Shapes have to agree but for dimensions of 1.
fn same(what: &str, want: &Array, dims: &[usize], got: &[f64], tol: Tol) {
    let plain = |d: &[usize]| d.iter().copied().filter(|&d| d != 1).collect::<Vec<_>>();
    assert_eq!(plain(dims), plain(&want.dims), "{what}: shape");
    for (i, (&g, &w)) in got.iter().zip(&want.v).enumerate() {
        let ok = if w.is_nan() {
            g.is_nan()
        } else {
            g == w || (g - w).abs() <= tol.0 + tol.1 * w.abs()
        };
        assert!(ok, "{what}[{i}]: {g}, not {w}");
    }
}

fn is<T: Float>(what: &str, want: &Array, t: &Tape<T>, v: Var, tol: Tol) -> Result<()> {
    let v = t.value(v)?;
    let got: Vec<f64> = v.data().iter().map(|v| v.to_f64()).collect();
    same(what, want, v.dims(), &got, tol);
    Ok(())
}

/// A computation of a case on a tape from its inputs, which are parameters,
/// or `None` if its file has a case that is not one of them.
type Run<T> = fn(&str, &mut Tape<T>, &[Var], &Case) -> Result<Option<Var>>;

/// Checks every case of a file but those of `except`: the value, the
/// gradients and, in single precision, the value from a written file.
/// Returns how many files there were.
fn check<T: Float>(file: &str, except: &[&str], run: Run<T>, tol: Tol) -> usize {
    let mut written = 0;
    let cases = load(file);
    assert!(!cases.is_empty());
    for (name, c) in &cases {
        if except.iter().any(|e| name.starts_with(e)) {
            continue;
        }
        let what = format!("{file}/{name}");
        match one(&what, name, c, run, tol) {
            Ok(w) => written += usize::from(w),
            Err(e) => panic!("{what}: {e}"),
        }
    }
    written
}

fn one<T: Float>(what: &str, name: &str, c: &Case, run: Run<T>, tol: Tol) -> Result<bool> {
    let mut t = Tape::<T>::new();
    let inputs = c.inputs.iter().map(|a| t.param(a.tensor()?));
    let inputs = inputs.collect::<Result<Vec<Var>>>()?;
    let y = run(name, &mut t, &inputs, c)?;
    let y = y.unwrap_or_else(|| panic!("{what} is not checked"));
    is(what, &c.parts["out"], &t, y, tol)?;
    if let Some(g) = c.parts.get("gout") {
        let seed: Vec<T> = g.v.iter().map(|&v| T::from_f64(v)).collect();
        t.backward_with(y, &seed)?;
        for (i, &v) in inputs.iter().enumerate() {
            let Some(want) = c.parts.get(&format!("grad{i}")) else {
                continue;
            };
            let got = t.grad(v).map_or_else(Vec::new, <[T]>::to_vec);
            let got: Vec<f64> = got.iter().map(|v| v.to_f64()).collect();
            assert_eq!(got.len(), want.v.len(), "{what}: gradient {i}");
            same(
                &format!("{what}: gradient {i}"),
                want,
                &want.dims,
                &got,
                tol,
            );
        }
    }
    if size_of::<T>() != 4 || inputs.is_empty() {
        return Ok(false);
    }
    // The inputs that are numbers of things are in the file.
    let x = inputs[0];
    let file = Recorded::new().input("x", x).output("y", y).to_mim(&t);
    let file = match file {
        Ok(f) => f,
        Err(StatError::Unsupported(_)) => return Ok(false),
        Err(e) => return Err(e),
    };
    let model = Model::from_map(Map::from_bytes(&file)?)?;
    let mut s = model.session()?;
    let v: Vec<f32> = c.inputs[0].v.iter().map(|&v| v as f32).collect();
    s.run(&[("x", Feed::Floats(&v, &c.inputs[0].dims))])?;
    let got: Vec<f64> = s.floats("y")?.iter().map(|&v| f64::from(v)).collect();
    let want = &c.parts["out"];
    let tol = Tol(tol.0.max(2e-5), tol.1.max(2e-4));
    same(&format!("{what} from a file"), want, &want.dims, &got, tol);
    Ok(true)
}

fn gelu<T: Float>(t: &mut Tape<T>, x: Var) -> Result<Var> {
    Activation::GeluTanh.forward(t, x)
}

fn last<T: Float>(t: &Tape<T>, x: Var) -> Result<usize> {
    Ok(t.value(x)?.dims().len() - 1)
}

fn ops<T: Float>(name: &str, t: &mut Tape<T>, v: &[Var], _: &Case) -> Result<Option<Var>> {
    let c = |x: f64| T::from_f64(x);
    Ok(Some(match name {
        "neg" => t.neg(v[0])?,
        "exp" => t.exp(v[0])?,
        "exp2" => t.exp2(v[0])?,
        "log" => t.ln(v[0])?,
        "log2" => t.log2(v[0])?,
        "sin" => t.sin(v[0])?,
        "cos" => t.cos(v[0])?,
        "sqrt" => t.sqrt(v[0])?,
        "recip" => t.recip(v[0])?,
        "abs" => t.abs(v[0])?,
        "relu" => t.relu(v[0])?,
        "sigmoid" => t.sigmoid(v[0])?,
        "tanh" => t.tanh(v[0])?,
        "gelu" => gelu(t, v[0])?,
        "silu" => t.silu(v[0])?,
        "add" | "add_int" => t.add(v[0], v[1])?,
        "sub" => t.sub(v[0], v[1])?,
        "mul" | "mul_int" => t.mul(v[0], v[1])?,
        "div" => t.div(v[0], v[1])?,
        "maximum" => t.maximum(v[0], v[1])?,
        "minimum" => t.minimum(v[0], v[1])?,
        "less" => t.less(v[0], v[1])?,
        "greater" => t.greater(v[0], v[1])?,
        "equal" => t.equal(v[0], v[1])?,
        "fmod" | "fmod_int" => t.fmod(v[0], v[1])?,
        "where" => t.where_(v[0], v[1], v[2])?,
        // A tape has one type of numbers: whole ones are those without a
        // part after the point.
        "cast_f2i" => {
            let one = t.input_fn(&[1], |_| T::ONE)?;
            let part = t.fmod(v[0], one)?;
            t.sub(v[0], part)?
        }
        "cast_i2f" => t.scale(v[0], T::ONE)?,
        "sum_all" => t.sum_all(v[0])?,
        "sum_axis1" | "sum_int" => t.sum(v[0], 1, false)?,
        "sum_axes02" => {
            let s = t.sum(v[0], 2, false)?;
            t.sum(s, 0, false)?
        }
        "max_axis2" => t.max(v[0], 2, false)?,
        "min_axis0" => t.min(v[0], 0, false)?,
        "mean_last" => t.mean(v[0], 2, false)?,
        "var_axis1" => t.var(v[0], 1, false)?,
        "softmax_axis1" => t.softmax(v[0], 1)?,
        "log_softmax_large" | "log_softmax" => t.log_softmax(v[0], 2)?,
        "matmul_2d" | "matmul_batched" => t.matmul(v[0], v[1])?,
        "matmul_vec_mat" => {
            let x = t.unsqueeze(v[0], 0)?;
            t.matmul(x, v[1])?
        }
        "matmul_mat_vec" => {
            let y = t.unsqueeze(v[1], 1)?;
            t.matmul(v[0], y)?
        }
        "matmul_transposed" => {
            let x = t.transpose(v[0], 0, 1)?;
            t.matmul(x, v[1])?
        }
        "permute_reshape" => {
            let x = t.permute(v[0], &[2, 0, 1])?;
            t.reshape(x, &[4, 6])?
        }
        "expand" => t.expand(v[0], &[2, 3, 4])?,
        "pad" => t.pad(v[0], &[(1, 0), (2, 1)], c(-1.0))?,
        "shrink" => t.slice(v[0], &[(1, 4), (2, 6)])?,
        "flip" => t.flip(v[0], &[0, 1])?,
        "shrink_flip_add" => {
            let a = t.slice(v[0], &[(1, 4), (2, 6)])?;
            let a = t.flip(a, &[0])?;
            let b = t.slice(v[0], &[(0, 3), (0, 4)])?;
            t.add(a, b)?
        }
        "gather" => t.gather(v[0], 1, v[1])?,
        "scatter_add" => t.scatter_add(v[0], 0, v[1], v[2])?,
        "layer_norm" => {
            let x = t.layer_norm(v[0], c(1e-5))?;
            let x = t.mul(x, v[1])?;
            t.add(x, v[2])?
        }
        "attention" => DotProduct::new().attend(t, v[0], v[1], v[2])?,
        "mlp" => {
            let x = t.matmul(v[0], v[1])?;
            let x = t.add(x, v[2])?;
            let x = gelu(t, x)?;
            let x = t.matmul(x, v[3])?;
            let x = t.add(x, v[4])?;
            t.log_softmax(x, 1)?
        }
        "unfold_overlap" => t.unfold(v[0], 1, 4, 2)?,
        "unfold_gapped" => t.unfold(v[0], 1, 2, 3)?,
        "cat" => t.cat(&[v[0], v[1]], 1)?,
        "conv2d" => {
            let y = t.conv2d(v[0], v[1], Conv2d::new(1, 1))?;
            let b = t.reshape(v[2], &[1, 4, 1, 1])?;
            t.add(y, b)?
        }
        "conv2d_grouped" => {
            let mut p = Conv2d::new(2, 1).groups(2);
            p.dilation = (2, 2);
            t.conv2d(v[0], v[1], p)?
        }
        "max_pool2d" => t.max_pool2d(v[0], Pool2d::new(2))?,
        "max_pool2d_padded" => {
            let mut p = Pool2d::new(3);
            (p.stride, p.padding) = ((2, 2), (1, 1));
            t.max_pool2d(v[0], p)?
        }
        "avg_pool2d" => {
            let mut p = Pool2d::new(3);
            (p.stride, p.padding) = ((1, 1), (1, 1));
            t.avg_pool2d(v[0], p)?
        }
        _ => return Ok(None),
    }))
}

const USUAL: Tol = Tol(1e-5, 1e-4);

#[test]
fn operations() {
    // Go mimir draws random numbers with another generator.
    let drawn = ["rand_"];
    check::<f64>("ops", &drawn, ops, Tol(2e-6, 2e-6));
    let n = check::<f32>("ops", &drawn, ops, Tol(1e-5, 1e-5));
    assert!(n >= 55, "{n} files");
    check::<f64>("grads", &[], ops, USUAL);
    let n = check::<f32>("grads", &[], ops, USUAL);
    assert!(n >= 43, "{n} files");
}

/// `x` plus `by` times the identity.
fn shifted<T: Float>(t: &mut Tape<T>, x: Var, by: f64) -> Result<Var> {
    let n = t.value(x)?.dims()[last(t, x)?];
    let eye = t.input_fn(&[n, n], |i| {
        T::from_f64(if i % (n + 1) == 0 { by } else { 0.0 })
    })?;
    t.add(x, eye)
}

/// All values in one row.
fn flat<T: Float>(t: &mut Tape<T>, parts: &[Var]) -> Result<Var> {
    let mut rows = Vec::new();
    for &p in parts {
        let n = t.value(p)?.data().len();
        rows.push(t.reshape(p, &[n])?);
    }
    t.cat(&rows, 0)
}

fn linalg<T: Float>(name: &str, t: &mut Tape<T>, v: &[Var], _: &Case) -> Result<Option<Var>> {
    Ok(Some(match name {
        "sort_values" => t.sort(v[0], 1, false)?.0,
        "sort_descending_indices" => t.sort(v[0], 1, true)?.1,
        "argsort_axis0" => t.argsort(v[0], 0, false)?,
        "topk_values" => t.topk(v[0], 3, 1, true)?.0,
        "topk_smallest_indices" => t.topk(v[0], 2, 0, false)?.1,
        "fft" => t.fft(v[0], 1)?,
        "fft_bluestein" => t.fft(v[0], 0)?,
        "ifft" => t.ifft(v[0], 1)?,
        "rfft" => t.rfft(v[0], 1)?,
        "irfft" => t.irfft(v[0], 1, Some(8))?,
        "irfft_odd_padded" => t.irfft(v[0], 0, Some(9))?,
        "cholesky" => {
            let x = t.transpose(v[0], 1, 2)?;
            let x = t.matmul(v[0], x)?;
            let x = shifted(t, x, 2.0)?;
            t.cholesky(x)?
        }
        "solve" => {
            let a = shifted(t, v[0], 3.0)?;
            t.solve(a, v[1])?
        }
        "solve_vector" => {
            let a = shifted(t, v[0], 3.0)?;
            let b = t.unsqueeze(v[1], 1)?;
            t.solve(a, b)?
        }
        "triangular_solve_lower" | "triangular_solve_upper" => {
            let a = shifted(t, v[0], 3.0)?;
            t.triangular_solve(a, v[1], name.ends_with("upper"))?
        }
        "inv" => {
            let a = shifted(t, v[0], 3.0)?;
            t.inv(a)?
        }
        "det" => {
            let a = shifted(t, v[0], 1.0)?;
            t.det(a)?
        }
        "slogdet_sign" => t.slogdet(v[0])?.0,
        "slogdet_logabsdet" => t.slogdet(v[0])?.1,
        "qr_tall" | "qr_wide" => {
            let (q, r) = t.qr(v[0])?;
            flat(t, &[q, r])?
        }
        "svd_tall" | "svd_wide" => {
            let (u, s, vh) = t.svd(v[0])?;
            let (u, vh) = (t.square(u)?, t.square(vh)?);
            flat(t, &[s, u, vh])?
        }
        "eigh" => {
            let x = t.transpose(v[0], 0, 1)?;
            let x = t.add(v[0], x)?;
            let (w, q) = t.eigh(x)?;
            let q = t.square(q)?;
            flat(t, &[w, q])?
        }
        _ => return Ok(None),
    }))
}

#[test]
fn linear_algebra() {
    check::<f64>("linalg", &[], linalg, Tol(2e-5, 2e-4));
    check::<f32>("linalg", &[], linalg, Tol(2e-5, 2e-4));
}

fn scans<T: Float>(name: &str, t: &mut Tape<T>, v: &[Var], _: &Case) -> Result<Option<Var>> {
    Ok(Some(match name {
        "cumsum_axis1" | "cumsum_last" | "cumsum_int" => t.cumsum(v[0], 1)?,
        "cummax_axis1" => t.cummax(v[0], 1)?.0,
        "cummax_axis0" => t.cummax(v[0], 0)?.0,
        "cummax_indices" => t.cummax(v[0], 1)?.1,
        "logcumsumexp_last" => t.logcumsumexp(v[0], 1)?,
        "logcumsumexp_large" => t.logcumsumexp(v[0], 0)?,
        _ => return Ok(None),
    }))
}

#[test]
fn running_sums() {
    check::<f64>("scan", &[], scans, USUAL);
    check::<f32>("scan", &[], scans, USUAL);
}

fn distributions<T: Float>(
    name: &str,
    t: &mut Tape<T>,
    v: &[Var],
    _: &Case,
) -> Result<Option<Var>> {
    use dist::{
        kl, Bernoulli, Beta, Categorical, Dirichlet, Exponential, Gamma, Laplace,
        MultivariateNormal, Normal, Poisson, Uniform,
    };
    Ok(Some(match name {
        "normal_log_prob" => Normal::new(v[0], v[1]).log_prob(t, v[2])?,
        "normal_entropy" => Normal::new(v[0], v[1]).entropy(t)?,
        "normal_cdf" => Normal::new(v[0], v[1]).cdf(t, v[2])?,
        "normal_icdf" => Normal::new(v[0], v[1]).icdf(t, v[2])?,
        "normal_kl" => kl(t, &Normal::new(v[0], v[1]), &Normal::new(v[2], v[3]))?,
        "mvn_log_prob" => MultivariateNormal::new(v[0], v[1]).log_prob(t, v[2])?,
        "mvn_entropy" => MultivariateNormal::new(v[0], v[1]).entropy(t)?,
        "mvn_variance" => MultivariateNormal::new(v[0], v[1]).variance(t)?,
        "mvn_kl" => {
            let (p, q) = (
                MultivariateNormal::new(v[0], v[1]),
                MultivariateNormal::new(v[2], v[3]),
            );
            kl(t, &p, &q)?
        }
        "bernoulli_log_prob" => Bernoulli::from_logits(v[0]).log_prob(t, v[1])?,
        "bernoulli_probs_log_prob" => Bernoulli::new(t, v[0])?.log_prob(t, v[1])?,
        "bernoulli_entropy" => Bernoulli::from_logits(v[0]).entropy(t)?,
        "bernoulli_kl" => {
            let (p, q) = (Bernoulli::new(t, v[0])?, Bernoulli::new(t, v[1])?);
            kl(t, &p, &q)?
        }
        "categorical_log_prob" => Categorical::from_logits(v[0]).log_prob(t, v[1])?,
        "categorical_probs_log_prob" => Categorical::new(t, v[0])?.log_prob(t, v[1])?,
        "categorical_entropy" => Categorical::from_logits(v[0]).entropy(t)?,
        "categorical_kl" => {
            let (p, q) = (
                Categorical::from_logits(v[0]),
                Categorical::from_logits(v[1]),
            );
            kl(t, &p, &q)?
        }
        "uniform_log_prob" => Uniform::new(v[0], v[1]).log_prob(t, v[2])?,
        "uniform_entropy" => Uniform::new(v[0], v[1]).entropy(t)?,
        "uniform_kl" => kl(t, &Uniform::new(v[0], v[1]), &Uniform::new(v[2], v[3]))?,
        "exponential_log_prob" => Exponential::new(v[0]).log_prob(t, v[1])?,
        "exponential_entropy" => Exponential::new(v[0]).entropy(t)?,
        "exponential_kl" => kl(t, &Exponential::new(v[0]), &Exponential::new(v[1]))?,
        "laplace_log_prob" => Laplace::new(v[0], v[1]).log_prob(t, v[2])?,
        "laplace_entropy" => Laplace::new(v[0], v[1]).entropy(t)?,
        "laplace_kl" => kl(t, &Laplace::new(v[0], v[1]), &Laplace::new(v[2], v[3]))?,
        "gamma_log_prob" => Gamma::new(v[0], v[1]).log_prob(t, v[2])?,
        "gamma_entropy" => Gamma::new(v[0], v[1]).entropy(t)?,
        "gamma_kl" => kl(t, &Gamma::new(v[0], v[1]), &Gamma::new(v[2], v[3]))?,
        "beta_log_prob" => Beta::new(v[0], v[1]).log_prob(t, v[2])?,
        "beta_entropy" => Beta::new(v[0], v[1]).entropy(t)?,
        "beta_kl" => kl(t, &Beta::new(v[0], v[1]), &Beta::new(v[2], v[3]))?,
        "dirichlet_log_prob" => Dirichlet::new(v[0]).log_prob(t, v[1])?,
        "dirichlet_entropy" => Dirichlet::new(v[0]).entropy(t)?,
        "dirichlet_variance" => Dirichlet::new(v[0]).variance(t)?,
        "dirichlet_kl" => kl(t, &Dirichlet::new(v[0]), &Dirichlet::new(v[1]))?,
        "poisson_log_prob" => Poisson::new(v[0]).log_prob(t, v[1])?,
        "poisson_entropy" => Poisson::new(v[0]).entropy(t)?,
        "poisson_kl" => kl(t, &Poisson::new(v[0]), &Poisson::new(v[1]))?,
        "special_log1p" => t.ln1p(v[0])?,
        "special_expm1" => t.expm1(v[0])?,
        "special_erf" => t.erf(v[0])?,
        "special_erfinv" => t.erfinv(v[0])?,
        "special_lgamma" | "special_lgamma_negative" => t.lgamma(v[0])?,
        "special_digamma" => t.digamma(v[0])?,
        _ => return Ok(None),
    }))
}

#[test]
fn distributions_and_special_functions() {
    check::<f64>("distributions", &[], distributions, Tol(3e-5, 2e-4));
    check::<f32>("distributions", &[], distributions, Tol(3e-5, 2e-4));
}

/// `l` with the weights `[out, in]` of PyTorch, and its bias if any.
fn turned<T: Float>(t: &mut Tape<T>, l: &mut Linear, w: Var, b: Option<Var>) -> Result<()> {
    l.weight = t.transpose(w, 0, 1)?;
    l.bias = b;
    Ok(())
}

fn normed(l: &mut LayerNorm, w: Var, b: Var) {
    (l.gamma, l.beta) = (w, b);
}

/// Three layers of weights of rows `sizes` in one matrix, with the biases
/// in one vector.
fn joined<T: Float>(
    t: &mut Tape<T>,
    layers: [&mut Linear; 3],
    sizes: [usize; 3],
    w: Var,
    b: Option<Var>,
) -> Result<()> {
    let mut at = 0;
    for (l, n) in layers.into_iter().zip(sizes) {
        let part = t.narrow(w, 0, at, n)?;
        let b = b.map(|b| t.narrow(b, 0, at, n)).transpose()?;
        turned(t, l, part, b)?;
        at += n;
    }
    Ok(())
}

fn many<T: Float>(
    t: &mut Tape<T>,
    heads: usize,
    v: &[Var],
    rng: &mut Rng,
) -> Result<MultiheadAttention> {
    let mut m = MultiheadAttention::new(t, 8, heads, rng)?;
    joined(t, [&mut m.q, &mut m.k, &mut m.v], [8; 3], v[0], Some(v[1]))?;
    turned(t, &mut m.out, v[2], Some(v[3]))?;
    Ok(m)
}

fn attention<T: Float>(name: &str, t: &mut Tape<T>, v: &[Var], _: &Case) -> Result<Option<Var>> {
    let how = DotProduct::new();
    let rng = &mut Rng::seed_from_u64(1);
    let [a, b] = [v[0], *v.get(1).unwrap_or(&v[0])];
    Ok(Some(match name {
        "sdpa" => how.attend(t, a, b, v[2])?,
        "sdpa_causal" => how.causal(0).attend(t, a, b, v[2])?,
        "sdpa_mask" => how.add_mask(v[3]).attend(t, a, b, v[2])?,
        "sdpa_bool_mask" => how.keep_mask(v[3]).attend(t, a, b, v[2])?,
        "sdpa_gqa" => how.causal(2).attend(t, a, b, v[2])?,
        "sdpa_scale" => how.scale(0.3).attend(t, a, b, v[2])?,
        "sdpa_causal_offset" => how.causal(4).attend(t, a, b, v[2])?,
        "multihead_attention" => many(t, 2, &v[1..], rng)?.forward(t, a)?,
        "multihead_attention_causal" => {
            let mut m = many(t, 4, &v[3..], rng)?;
            m.attend_with(t, [a, b, v[2]], &how.causal(0))?
        }
        "rms_norm" | "rms_norm_default_eps" => {
            let default = name.ends_with("eps");
            let eps = if default {
                f64::from(f32::EPSILON)
            } else {
                1e-6
            };
            let mut n = RmsNorm::new(t, if default { 6 } else { 8 })?.eps(eps);
            n.gamma = b;
            n.forward(t, a)?
        }
        "rope_neox" => decoder::RotaryEmbedding::new(8, 10000.0)?.rotate(t, a, 3)?,
        "rope_interleaved" => {
            let r = decoder::RotaryEmbedding::new(8, 10000.0)?.interleaved(true);
            r.rotate(t, a, 3)?
        }
        "rope_partial_scaled" => {
            let r = decoder::RotaryEmbedding::new(8, 10000.0)?;
            let r = r.scaling(decoder::RopeScaling::Llama3 {
                factor: 8.0,
                low: 1.0,
                high: 4.0,
                original: 64,
            })?;
            r.rotate(t, a, 2)?
        }
        "decoder_block_gpt2" => {
            let mut d = decoder::DecoderBlock::gpt2(t, 8, 2, rng)?;
            let (decoder::Norm::Layer(n1), decoder::Norm::Layer(n2)) = (&mut d.norm1, &mut d.norm2)
            else {
                panic!("GPT-2 has layer norms");
            };
            normed(n1, v[1], v[2]);
            normed(n2, v[7], v[8]);
            let s = &mut d.attn;
            joined(t, [&mut s.q, &mut s.k, &mut s.v], [8; 3], v[3], Some(v[4]))?;
            turned(t, &mut s.out, v[5], Some(v[6]))?;
            let decoder::FeedForward::Plain(m) = &mut d.ff else {
                panic!("GPT-2 has two layers");
            };
            turned(t, &mut m.up, v[9], Some(v[10]))?;
            turned(t, &mut m.down, v[11], Some(v[12]))?;
            d.forward(t, a)?
        }
        "decoder_block_llama" => {
            let rope = decoder::RotaryEmbedding::new(4, 10000.0)?;
            let mut d = decoder::DecoderBlock::llama(t, 16, 4, 2, 24, rope, 1e-5, rng)?;
            let (decoder::Norm::Rms(n1), decoder::Norm::Rms(n2)) = (&mut d.norm1, &mut d.norm2)
            else {
                panic!("Llama has RMS norms");
            };
            (n1.gamma, n2.gamma) = (v[1], v[4]);
            let s = &mut d.attn;
            joined(t, [&mut s.q, &mut s.k, &mut s.v], [16, 8, 8], v[2], None)?;
            turned(t, &mut s.out, v[3], None)?;
            let decoder::FeedForward::Gated(m) = &mut d.ff else {
                panic!("Llama has a gate");
            };
            turned(t, &mut m.gate, v[5], None)?;
            turned(t, &mut m.up, v[6], None)?;
            turned(t, &mut m.down, v[7], None)?;
            d.forward(t, a)?
        }
        "transformer_encoder_layer" => {
            let mut b = TransformerBlock::new(t, 8, 2, 16, rng)?;
            b.attn = many(t, 2, &v[1..], rng)?;
            turned(t, &mut b.ff1, v[5], Some(v[6]))?;
            turned(t, &mut b.ff2, v[7], Some(v[8]))?;
            normed(&mut b.norm1, v[9], v[10]);
            normed(&mut b.norm2, v[11], v[12]);
            b.forward(t, a)?
        }
        _ => return Ok(None),
    }))
}

#[test]
fn attention_and_transformers() {
    check::<f64>("attention", &[], attention, USUAL);
    let n = check::<f32>("attention", &[], attention, USUAL);
    assert_eq!(n, 17);
}

fn graphs<T: Float>(name: &str, t: &mut Tape<T>, v: &[Var], c: &Case) -> Result<Option<Var>> {
    let edges = c.inputs[1].places();
    let (src, dst) = edges.split_at(edges.len() / 2);
    let g = Graph::new(7, src, dst)?;
    let rng = &mut Rng::seed_from_u64(1);
    Ok(Some(match name {
        "aggregate_sum" => g.sum(t, v[0])?,
        "aggregate_mean" => g.mean(t, v[0])?,
        "aggregate_max" => g.max(t, v[0])?,
        "edge_softmax" => g.softmax(t, v[0])?,
        "gcn" => {
            let mut l = GcnConv::new(t, 5, 4, rng)?;
            l.weight = t.transpose(v[2], 0, 1)?;
            l.bias = Some(v[3]);
            l.convolve(t, &g, v[0])?
        }
        "sage" => {
            let mut l = SageConv::new(t, 5, 4, rng)?;
            turned(t, &mut l.neighbors, v[2], Some(v[3]))?;
            turned(t, &mut l.root, v[4], None)?;
            l.convolve(t, &g, v[0])?
        }
        "gat_concat" | "gat_mean" => {
            let mut l = GatConv::new(t, 5, 3, 2, name.ends_with("concat"), rng)?;
            l.weight = t.transpose(v[2], 0, 1)?;
            l.att_src = t.unsqueeze(v[3], 0)?;
            l.att_dst = t.unsqueeze(v[4], 0)?;
            l.bias = Some(v[5]);
            l.convolve(t, &g, v[0])?
        }
        _ => return Ok(None),
    }))
}

#[test]
fn graph_layers() {
    check::<f64>("gnn", &[], graphs, USUAL);
    let n = check::<f32>("gnn", &[], graphs, USUAL);
    assert_eq!(n, 8);
}

/// Checks the running averages that `b` has now.
fn averages(c: &Case, b: &BatchNorm) {
    let (mean, var) = b.running();
    for (part, got) in [("running_mean", mean), ("running_var", var)] {
        let want = &c.parts[part];
        same(part, want, &want.dims, got, USUAL);
    }
}

fn layers<T: Float>(name: &str, t: &mut Tape<T>, v: &[Var], c: &Case) -> Result<Option<Var>> {
    let rng = &mut Rng::seed_from_u64(1);
    let classes = || c.inputs[1].places();
    Ok(Some(match name {
        "linear" => {
            let mut l = Linear::new(t, 6, 3, rng)?;
            turned(t, &mut l, v[1], Some(v[2]))?;
            l.forward(t, v[0])?
        }
        "layer_norm" => {
            let mut l = LayerNorm::new(t, 8)?;
            normed(&mut l, v[1], v[2]);
            l.forward(t, v[0])?
        }
        "batch_norm1d" | "batch_norm2d" => {
            let n = c.inputs[1].v.len();
            let mut b = if name.ends_with("1d") {
                BatchNorm::new_1d(t, n)?
            } else {
                BatchNorm::new_2d(t, n)?
            };
            (b.gamma, b.beta) = (v[1], v[2]);
            let y = b.forward(t, v[0])?;
            averages(c, &b);
            y
        }
        "batch_norm_eval" => {
            let mut b = BatchNorm::new_2d(t, 3)?;
            let (mean, var) = b.running_mut();
            mean.copy_from_slice(&c.inputs[1].v);
            var.copy_from_slice(&c.inputs[2].v);
            (b.gamma, b.beta) = (v[3], v[4]);
            <BatchNorm as Module<T>>::set_training(&mut b, false);
            b.forward(t, v[0])?
        }
        "embedding" => {
            let mut e = nn::Embedding::new(t, 5, 4, rng)?;
            e.weight = v[1];
            let y = e.lookup(t, &c.inputs[0].places())?;
            t.reshape(y, &[2, 3, 4])?
        }
        "cross_entropy" => nn::loss::cross_entropy(t, v[0], &classes(), 0.0)?,
        "cross_entropy_kdim" => {
            let x = t.permute(v[0], &[0, 2, 1])?;
            let x = t.reshape(x, &[6, 4])?;
            nn::loss::cross_entropy(t, x, &classes(), 0.0)?
        }
        "nll" => nn::loss::nll(t, v[0], &classes())?,
        "bce_with_logits" => nn::loss::bce_with_logits(t, v[0], v[1])?,
        "mse" => nn::loss::mse(t, v[0], v[1])?,
        "l1" => nn::loss::l1(t, v[0], v[1])?,
        "huber" => nn::loss::huber(t, v[0], v[1], 1.0)?,
        _ => return Ok(None),
    }))
}

#[test]
fn layers_and_losses() {
    check::<f64>("nn", &[], layers, USUAL);
    let n = check::<f32>("nn", &["embedding"], layers, USUAL);
    assert!(n >= 10, "{n} files");
}

fn recurrent<T: Float>(name: &str, t: &mut Tape<T>, v: &[Var], c: &Case) -> Result<Option<Var>> {
    recurrent_every(name, t, v, c, 0)
}

/// As [`recurrent`], keeping the state at every second step alone.
fn recurrent_again<T: Float>(
    name: &str,
    t: &mut Tape<T>,
    v: &[Var],
    c: &Case,
) -> Result<Option<Var>> {
    recurrent_every(name, t, v, c, 2)
}

fn recurrent_every<T: Float>(
    name: &str,
    t: &mut Tape<T>,
    v: &[Var],
    c: &Case,
    every: usize,
) -> Result<Option<Var>> {
    let spec = RecurrentSpec {
        layers: if name.contains("2layer") { 2 } else { 1 },
        bidirectional: name.contains("bidir"),
        bias: !name.contains("unbiased"),
    };
    let cell = match name.split('_').next() {
        Some("lstm") => Cell::Lstm,
        Some("gru") => Cell::Gru,
        _ if name.contains("relu") => Cell::RnnRelu,
        _ => Cell::Rnn,
    };
    let (batch_first, lone) = (name.contains("batch_first"), name.contains("unbatched"));
    let states = if cell == Cell::Lstm { 2 } else { 1 };
    let rng = &mut Rng::seed_from_u64(1);
    let r = Recurrent::with_spec(t, cell, 3, 4, spec, rng)?;
    let mut r = r.with_step_checkpoint(every);
    // The weights come from values of the file, turned.
    for (i, &w) in v[1 + states..].iter().enumerate() {
        let w = if c.inputs[1 + states + i].dims.len() == 2 {
            t.transpose(w, 0, 1)?
        } else {
            w
        };
        r.set_param(i, w)?;
    }
    let batched = |t: &mut Tape<T>, x: Var| if lone { t.unsqueeze(x, 1) } else { Ok(x) };
    let mut x = batched(t, v[0])?;
    if !batch_first {
        x = t.transpose(x, 0, 1)?;
    }
    let h = batched(t, v[1])?;
    let cs = if states == 2 {
        Some(batched(t, v[2])?)
    } else {
        None
    };
    let (mut y, hn, cn) = r.forward_from(t, x, Some(h), cs)?;
    if !batch_first {
        y = t.transpose(y, 0, 1)?;
    }
    is("output", &c.parts["output"], t, y, USUAL)?;
    is("h_n", &c.parts["h_n"], t, hn, USUAL)?;
    let mut all = vec![y, hn];
    if let Some(cn) = cn {
        is("c_n", &c.parts["c_n"], t, cn, USUAL)?;
        all.push(cn);
    }
    flat(t, &all).map(Some)
}

#[test]
fn recurrent_layers() {
    check::<f64>("rnn", &[], recurrent, USUAL);
    let n = check::<f32>("rnn", &[], recurrent, USUAL);
    assert_eq!(n, 8);
    check::<f64>("rnn", &[], recurrent_again, USUAL);
    let n = check::<f32>("rnn", &[], recurrent_again, USUAL);
    assert_eq!(n, 8);
}

fn quantized(name: &str, t: &mut Tape<f32>, v: &[Var], c: &Case) -> Result<Option<Var>> {
    let qt = match name {
        _ if name.starts_with("q8_0") => QType::Q8_0,
        _ if name.starts_with("q4_K") => QType::Q4K,
        _ if name.starts_with("q6_K") => QType::Q6K,
        _ => return Ok(None),
    };
    let (w, whole) = match &c.inputs[..] {
        [w] => (w, true),
        [_, w] => (w, false),
        _ => return Ok(None),
    };
    let (block, bytes) = match qt {
        QType::Q8_0 => (32, 34),
        QType::Q4K => (256, 144),
        QType::Q6K => (256, 210),
    };
    let (rows, cols) = (w.dims[0], w.dims[1] / bytes * block);
    let m = QMatrix::from_bytes(qt, rows, cols, w.raw.clone())?;
    if whole {
        let mut y = vec![0.0; rows * cols];
        m.dequantize_into(&mut y)?;
        return t.input_slice(&[rows, cols], &y).map(Some);
    }
    t.matmul_quantized(v[0], &Arc::new(m)).map(Some)
}

#[test]
fn quantized_weights() {
    for (name, c) in &load("quant") {
        let run = || -> Result<()> {
            let mut t = Tape::new();
            let mut v = Vec::new();
            if c.inputs.len() == 2 {
                v.push(t.param(c.inputs[0].tensor()?)?);
            }
            let y = quantized(name, &mut t, &v, c)?;
            let y = y.unwrap_or_else(|| panic!("{name} is not checked"));
            let tol = if v.is_empty() {
                Tol(0.0, 0.0)
            } else {
                Tol(1e-5, 1e-5)
            };
            is(name, &c.parts["out"], &t, y, tol)?;
            if let Some(&x) = v.first() {
                let seed: Vec<f32> = c.parts["gout"].v.iter().map(|&v| v as f32).collect();
                t.backward_with(y, &seed)?;
                let g: Vec<f64> = t
                    .grad(x)
                    .into_iter()
                    .flatten()
                    .map(|&v| f64::from(v))
                    .collect();
                let want = &c.parts["grad0"];
                same(name, want, &want.dims, &g, tol);
            }
            Ok(())
        };
        run().unwrap_or_else(|e| panic!("{name}: {e}"));
    }
}

fn optimizer<T: Float>(name: &str) -> Option<Optimizer<T>> {
    Some(match name {
        "sgd" => Optimizer::sgd(0.05),
        "sgd_momentum" => Optimizer::sgd(0.05).momentum(0.9).weight_decay(0.01),
        "sgd_nesterov" => Optimizer::sgd(0.05).momentum(0.9).nesterov(true),
        "adam" => Optimizer::adam(0.1),
        "adam_l2" => Optimizer::adam(0.1).weight_decay(0.1),
        "adamw" => Optimizer::adamw(0.1).weight_decay(0.1),
        "rmsprop" => Optimizer::rmsprop(0.01).betas(0.9, 0.9),
        "adagrad" => Optimizer::adagrad(0.1)
            .lr_decay(0.05)
            .initial_accumulator(0.1),
        "adadelta" => Optimizer::adadelta(1.0).betas(0.9, 0.9),
        "adamax" => Optimizer::adamax(0.1),
        "nadam" => Optimizer::nadam(0.1),
        "lion" => Optimizer::lion(0.05).weight_decay(0.1),
        _ => return None,
    })
}

/// Five steps of each optimizer on `Σ scale · (p − target)²`.
fn steps<T: Float>(name: &str, c: &Case) -> Result<()> {
    let mut opt = optimizer::<T>(name).unwrap_or_else(|| panic!("{name} is not checked"));
    let mut t = Tape::<T>::new();
    let p = t.param(c.inputs[0].tensor()?)?;
    for _ in 0..5 {
        t.reset();
        let (target, scale) = (c.inputs[1].tensor()?, c.inputs[2].tensor()?);
        let (target, scale) = (t.input(&target)?, t.input(&scale)?);
        let d = t.sub(p, target)?;
        let d = t.square(d)?;
        let d = t.mul(d, scale)?;
        let loss = t.sum_all(d)?;
        t.backward(loss)?;
        opt.step(&mut t)?;
        t.zero_grad();
    }
    is(name, &c.parts["out"], &t, p, USUAL)
}

#[test]
fn optimizers_and_schedules() {
    for (name, c) in &load("optim") {
        let rate = |e: usize| {
            Some(match name.as_str() {
                "step" => schedule::step_decay(0.1, 2, 0.5, e),
                "cosine" => schedule::cosine(0.1, 0.01, 5, e),
                "warmup" => schedule::warmup(0.1, 0.25, 4, e),
                "exponential" => schedule::exponential(0.1, 0.8, e),
                "polynomial" => schedule::polynomial(0.1, 5, 2.0, e),
                "onecycle" => schedule::one_cycle(0.1, 10, 0.3, e),
                _ => return None,
            })
        };
        if rate(0).is_some() {
            let want = &c.parts["out"];
            let got: Vec<f64> = (0..want.v.len()).filter_map(rate).collect();
            same(name, want, &want.dims, &got, Tol(1e-7, 1e-6));
            continue;
        }
        steps::<f32>(name, c).unwrap_or_else(|e| panic!("{name}: {e}"));
        steps::<f64>(name, c).unwrap_or_else(|e| panic!("{name}: {e}"));
    }
}

/// The function of a case of `transforms`, of the values `v` of its inputs,
/// and the inputs it is differentiated by.
fn of<T: Float>(name: &str, t: &mut Tape<T>, v: &[Var], c: &Case) -> Result<Option<Var>> {
    let by = |t: &mut Tape<T>, y: Var, w: Var| {
        let y = t.mul(y, w)?;
        t.sum_all(y)
    };
    Ok(Some(match name {
        "hvp_mlp" => {
            let x = t.matmul(v[0], v[1])?;
            let x = t.add(x, v[2])?;
            let x = t.tanh(x)?;
            let x = t.matmul(x, v[3])?;
            let x = t.square(x)?;
            let x = t.sum_all(x)?;
            t.scale(x, T::from_f64(0.25))?
        }
        "hvp_cross_entropy" => {
            let x = t.matmul(v[0], v[1])?;
            t.cross_entropy(x, &c.inputs[2].places())?
        }
        "hvp_attention_causal" => {
            let y = DotProduct::new().causal(2).attend(t, v[0], v[1], v[2])?;
            by(t, y, v[3])?
        }
        "hvp_conv_pool" => {
            let y = t.conv2d(v[0], v[1], Conv2d::new(1, 1))?;
            let b = t.reshape(v[2], &[1, 3, 1, 1])?;
            let y = t.add(y, b)?;
            let y = t.max_pool2d(y, Pool2d::new(2))?;
            let y = t.square(y)?;
            by(t, y, v[3])?
        }
        "hvp_logcumsumexp" => {
            let y = t.logcumsumexp(v[0], 1)?;
            by(t, y, v[1])?
        }
        "jvp_mlp" => {
            let x = t.matmul(v[0], v[1])?;
            let x = t.add(x, v[2])?;
            t.tanh(x)?
        }
        "jvp_attention_gqa" => DotProduct::new().attend(t, v[0], v[1], v[2])?,
        "jvp_softmax_cumsum" => {
            let x = t.softmax(v[0], 1)?;
            t.cumsum(x, 0)?
        }
        "jvp_conv_avg_pool" => {
            let y = t.conv2d(v[0], v[1], Conv2d::new(1, 1))?;
            t.avg_pool2d(y, Pool2d::new(2))?
        }
        "jacobian_softmax" => {
            let x = t.matmul(v[0], v[1])?;
            t.softmax(x, 1)?
        }
        "jacobian_rows" => {
            let x = t.matmul(v[0], v[1])?;
            let x = t.tanh(x)?;
            t.sum(x, 0, false)?
        }
        "hessian_logsumexp" => {
            let x = t.sin(v[0])?;
            let x = t.matmul(x, v[1])?;
            let x = t.exp(x)?;
            let x = t.sum_all(x)?;
            t.ln(x)?
        }
        _ => return Ok(None),
    }))
}

fn derivatives<F: Float>(name: &str, c: &Case) -> Result<()> {
    let n = match name {
        "hvp_mlp" => 4,
        "hvp_attention_causal" | "hvp_conv_pool" | "jvp_mlp" | "jvp_attention_gqa" => 3,
        "hvp_cross_entropy" | "jvp_conv_avg_pool" => 2,
        _ => 1,
    };
    let inputs = c.inputs.iter().map(Array::tensor::<F>);
    let inputs = inputs.collect::<Result<Vec<_>>>()?;
    let (x, fixed) = inputs.split_at(n);
    // `of` of some of the inputs, the others as they are.
    fn partly<F: Float, T: Float>(
        name: &str,
        t: &mut Tape<T>,
        x: &[Var],
        fixed: &[Tensor<F>],
        c: &Case,
    ) -> Result<Var> {
        let mut v = x.to_vec();
        for f in fixed {
            let data: Vec<T> = f.data().iter().map(|v| T::from_f64(v.to_f64())).collect();
            v.push(t.input_slice(f.dims(), &data)?);
        }
        Ok(of(name, t, &v, c)?.unwrap_or_else(|| panic!("{name} is not checked")))
    }
    let right = |part: &str, got: &Tensor<F>| {
        let v: Vec<f64> = got.data().iter().map(|v| v.to_f64()).collect();
        same(
            &format!("{name}/{part}"),
            &c.parts[part],
            got.dims(),
            &v,
            USUAL,
        );
    };
    let along = |kind: &str| -> Result<Vec<Tensor<F>>> {
        (0..n)
            .map(|i| c.parts[&format!("{kind}{i}")].tensor())
            .collect()
    };
    let mut plain = Tape::<F>::new();
    let v = x
        .iter()
        .map(|x| plain.input(x))
        .collect::<Result<Vec<_>>>()?;
    let y = partly(name, &mut plain, &v, fixed, c)?;
    is(name, &c.parts["out"], &plain, y, USUAL)?;
    match name.split('_').next() {
        Some("hvp") => {
            // All inputs in one row, which is what `hvp` differentiates by.
            let whole = |t: &[Tensor<F>]| {
                let v: Vec<F> = t.iter().flat_map(|t| t.data().to_vec()).collect();
                Tensor::from_vec(&[v.len()], v)
            };
            let parts = |t: &mut Tape<Dual<F>>, row: Var| -> Result<Vec<Var>> {
                let mut at = 0;
                x.iter()
                    .map(|x| {
                        let n = x.data().len();
                        let part = t.narrow(row, 0, at, n)?;
                        at += n;
                        t.reshape(part, x.dims())
                    })
                    .collect()
            };
            let f = |t: &mut Tape<Dual<F>>, row: Var| {
                let v = parts(t, row)?;
                partly(name, t, &v, fixed, c)
            };
            let h = tensor::hvp(f, &whole(x)?, &whole(&along("vec")?)?)?;
            let mut at = 0;
            for (i, x) in x.iter().enumerate() {
                let n = x.data().len();
                let h = Tensor::from_vec(x.dims(), h.data()[at..at + n].to_vec())?;
                right(&format!("hvp{i}"), &h);
                at += n;
            }
        }
        Some("jvp") => {
            let f = |t: &mut Tape<Dual<F>>, v: &[Var]| partly(name, t, v, fixed, c);
            let (y, d) = tensor::jvp(f, x, &along("tan")?)?;
            right("out", &y);
            right("jvp", &d);
        }
        Some("jacobian") => {
            let j = tensor::jacobian(|t, x| partly(name, t, &[x], fixed, c), &x[0])?;
            right("jac", &j);
            let j = tensor::jacobian_fwd(|t, x| partly(name, t, &[x], fixed, c), &x[0])?;
            right("jac", &j);
        }
        _ => {
            let h = tensor::hessian(|t, x| partly(name, t, &[x], fixed, c), &x[0])?;
            right("hess", &h);
        }
    }
    Ok(())
}

/// The loss of each example and its gradients, all from one tape: the loss
/// of every example is mapped over the batch, with weights of its own.
fn per_example<T: Float>(c: &Case) -> Result<()> {
    let mut t = Tape::<T>::new();
    let n = c.inputs[0].dims[0];
    let mut weights = Vec::new();
    for w in &c.inputs[2..] {
        let w = t.param(w.tensor()?)?;
        weights.push(w);
    }
    let x = t.input(&c.inputs[0].tensor()?)?;
    let mut each = Vec::new();
    for &w in &weights {
        let mut dims = vec![n];
        dims.extend_from_slice(t.value(w)?.dims());
        each.push(t.expand(w, &dims)?);
    }
    let classes = c.inputs[1].places();
    let mut at = 0;
    let loss = t.vmap_axes(
        &[x, each[0], each[1], each[2]],
        &[0; 4],
        &[0],
        |t, v: &[Var]| {
            let x = t.unsqueeze(v[0], 0)?;
            let h = t.matmul(x, v[1])?;
            let h = t.add(h, v[2])?;
            let h = t.relu(h)?;
            let y = t.matmul(h, v[3])?;
            let y = t.cross_entropy(y, &classes[at..=at])?;
            at += 1;
            Ok(vec![y])
        },
    )?;
    is("per_example", &c.parts["out"], &t, loss[0], USUAL)?;
    for (k, want) in (2..5).map(|i| (i - 2, &c.parts[&format!("pergrad{i}")])) {
        // Every example by itself.
        let size: usize = want.dims[1..].iter().product();
        for e in 0..n {
            t.zero_grad();
            let one = t.narrow(loss[0], 0, e, 1)?;
            t.backward(one)?;
            let g = t.grad(weights[k]).map_or_else(Vec::new, <[T]>::to_vec);
            let g: Vec<f64> = g.iter().map(|v| v.to_f64()).collect();
            let want = Array {
                dims: want.dims[1..].to_vec(),
                v: want.v[e * size..(e + 1) * size].to_vec(),
                raw: Vec::new(),
            };
            same("per_example", &want, &want.dims, &g, USUAL);
        }
    }
    Ok(())
}

#[test]
fn second_and_forward_derivatives() {
    for (name, c) in &load("transforms") {
        let r = if name == "per_example_mlp" {
            per_example::<f32>(c).and_then(|()| per_example::<f64>(c))
        } else {
            derivatives::<f32>(name, c).and_then(|()| derivatives::<f64>(name, c))
        };
        r.unwrap_or_else(|e| panic!("{name}: {e}"));
    }
}
