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

//! Running a model of a file with a LoRA adapter on it.

use super::load::{stored, Kind, Program, Stored};
use super::run::NO_GRAPH;
use super::{bad, file_error, Inner, Model};
use crate::error::{Result, StatError};
use mim::{SectionKind, ValueRef};
use std::sync::Arc;

/// What is added to the products with one weight.
#[derive(Clone, Debug)]
pub(super) struct Pair {
    /// The weight among the graph's values.
    pub(super) value: u32,
    /// `[r, in]`.
    pub(super) a: Stored,
    /// `[out, r]`.
    pub(super) b: Stored,
    /// `α / r`.
    pub(super) scale: f32,
}

/// A LoRA adapter of a file: for weights `W` of a base model, `[out, in]`,
/// pairs of matrices, `A` of `[r, in]` and `B` of `[out, r]`, that change
/// them to `W + α/r·B·A`.
#[derive(Clone, Debug)]
pub struct Adapter {
    alpha: f64,
    base: Option<String>,
    /// The name of each weight, its `A` and its `B`.
    pairs: Vec<(String, Stored, Stored)>,
}

/// A weight that an [`Adapter`] changes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Adapted<'a> {
    /// Its name in the base model.
    pub name: &'a str,
    /// The rank `r` of the pair.
    pub rank: usize,
    /// The values that it takes.
    pub inputs: usize,
    /// The values that it gives.
    pub outputs: usize,
}

fn is_hash(s: &str) -> bool {
    let hex = |b: u8| b.is_ascii_digit() || (b'a'..=b'f').contains(&b);
    s.len() == 64 && s.bytes().all(hex)
}

impl Adapter {
    /// The `α` by which, over its rank, each pair is scaled.
    #[must_use]
    pub fn alpha(&self) -> f64 {
        self.alpha
    }

    /// The lowercase hexadecimal SHA-256 of the file of the model that it
    /// was trained on, if it says.
    #[must_use]
    pub fn base(&self) -> Option<&str> {
        self.base.as_deref()
    }

    /// The weights it changes, in the order of their names.
    pub fn weights(&self) -> impl Iterator<Item = Adapted<'_>> {
        self.pairs.iter().map(|(name, a, b)| Adapted {
            name,
            rank: a.shape[0],
            inputs: a.shape[1],
            outputs: b.shape[0],
        })
    }

    #[allow(clippy::cast_precision_loss)]
    fn read(m: &Model) -> Result<Self> {
        let f = m.file()?;
        let md = f.metadata().map_err(file_error)?;
        if md.get_str("general.type") != Some("adapter")
            || md.get_str("adapter.type") != Some("lora")
            || f.section(SectionKind::GRAPH).is_some()
        {
            return bad("the file is not a LoRA adapter");
        }
        let alpha = match md.get("adapter.lora.alpha") {
            Some(ValueRef::Float(x)) => x,
            Some(ValueRef::Int(n)) => n as f64,
            Some(ValueRef::Uint(n)) => n as f64,
            _ => 0.0,
        };
        if !(alpha > 0.0 && alpha.is_finite()) {
            return bad("the adapter has no scale");
        }
        let base = match md.get("adapter.base.sha256") {
            None => None,
            Some(ValueRef::String(s)) if is_hash(s) => Some(s.to_owned()),
            Some(_) => return bad("the adapter names its base by no SHA-256"),
        };
        const HALF: StatError = StatError::BadModel("half of a LoRA pair is missing");
        let mut pairs = Vec::new();
        for i in 0..f.num_tensors() {
            let Some(t) = f.tensor_at(i) else { continue };
            if let Some(w) = t.name.strip_suffix(".lora_b") {
                f.tensor(&format!("{w}.lora_a")).ok_or(HALF)?;
                continue;
            }
            let Some(w) = t.name.strip_suffix(".lora_a").filter(|w| !w.is_empty()) else {
                return bad("the adapter has a tensor that is not one of a pair");
            };
            let u = f.tensor(&format!("{w}.lora_b")).ok_or(HALF)?;
            let (a, b) = (stored(&m.0.map, &f, &t)?, stored(&m.0.map, &f, &u)?);
            let matrix = |s: &Stored| s.dtype.is_float() && s.shape.len() == 2 && s.numel() > 0;
            if !(matrix(&a) && matrix(&b)) {
                return bad("a LoRA pair is of two matrices of floats");
            }
            if a.shape[0] != b.shape[1] {
                return bad("the ranks of a LoRA pair differ");
            }
            pairs.push((w.to_owned(), a, b));
        }
        if pairs.is_empty() {
            return bad("the adapter has no pairs");
        }
        Ok(Self { alpha, base, pairs })
    }
}

impl Model {
    /// What the file says if it is a LoRA adapter, which holds no model of
    /// its own.
    ///
    /// # Errors
    ///
    /// [`StatError::BadModel`] if it is not one.
    pub fn adapter(&self) -> Result<Adapter> {
        Adapter::read(self)
    }

    /// This model with the LoRA adapter of the file `adapter`: it computes
    /// as if each weight `W` that the adapter names were `W + α/r·B·A`,
    /// while `W` stays as the file holds it, quantized or not. The two
    /// models share the weights, so many adapters of one base take little
    /// more memory than the base.
    ///
    /// `sha256` is the lowercase hexadecimal SHA-256 of this model's file,
    /// checked against the base that the adapter names, or `""` to skip the
    /// check.
    ///
    /// ```no_run
    /// use mimir::model::Model;
    ///
    /// # fn main() -> mimir::Result<()> {
    /// let base = Model::open("base.mim")?;
    /// let polite = base.with_adapter(&Model::open("polite.mim")?, "")?;
    /// let mut run = polite.session()?;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// [`StatError::BadModel`] if the file is not an adapter of this model,
    /// [`StatError::Unsupported`] for a weight that the graph does not read
    /// as the matrix of a linear layer, and
    /// [`StatError::InvalidParameter`] if the model has an adapter.
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn with_adapter(&self, adapter: &Model, sha256: &str) -> Result<Model> {
        let program = self.0.program.as_ref().ok_or(NO_GRAPH)?;
        if !self.0.pairs.is_empty() {
            return Err(StatError::InvalidParameter("the model has an adapter"));
        }
        let lora = Adapter::read(adapter)?;
        if !sha256.is_empty() && lora.base.as_ref().is_some_and(|b| b != sha256) {
            return bad("the adapter was made for another model");
        }
        let f = self.file()?;
        let g = f.graph().map_err(file_error)?;
        let mut pairs = Vec::new();
        for (name, a, b) in lora.pairs {
            let t = f.tensor(&name);
            let t = t.ok_or(StatError::BadModel(
                "the model lacks a weight of the adapter",
            ))?;
            if t.shape.dims() != [b.shape[0] as u64, a.shape[1] as u64] {
                return bad("a LoRA pair does not fit the weight that it adapts");
            }
            let found = pairs.len();
            for (i, v) in g.values().enumerate() {
                let same = || {
                    f.tensor_at(v.tensor as usize)
                        .is_some_and(|t| t.name == name)
                };
                if v.kind == mim::ValueKind::Weight && !v.zero_init && same() {
                    pairs.push(Pair {
                        value: i as u32,
                        a: a.clone(),
                        b: b.clone(),
                        scale: (lora.alpha / a.shape[0] as f64) as f32,
                    });
                }
            }
            if pairs.len() == found {
                return Err(StatError::Unsupported(
                    "an adapter of a weight no graph reads",
                ));
            }
        }
        adaptable(program, &pairs)?;
        Ok(Self(Arc::new(Inner {
            map: self.0.map.clone(),
            program: Some(program.clone()),
            pairs,
        })))
    }
}

/// Checks that the graph reads the weights of `pairs` in no other way than
/// as the matrix of a linear layer.
fn adaptable(p: &Program, pairs: &[Pair]) -> Result<()> {
    for op in &p.ops {
        let linear = matches!(op.kind, Kind::Linear | Kind::DequantMatMul(_));
        for (i, v) in p.values_of(&op.ins).iter().enumerate() {
            if !(linear && i == 1) && pairs.iter().any(|x| x.value == *v) {
                return Err(StatError::Unsupported(
                    "an adapter of a weight that is not a linear layer's",
                ));
            }
        }
    }
    Ok(())
}
