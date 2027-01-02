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

//! Examples in a `.mim` file, which may be larger than memory.

use super::source::{Rows, Source, NO_SHARD, ROOM};
use super::{Labels, Tensors};
use crate::engine::DType;
use crate::error::{Result, StatError};
use crate::map::Map;
use crate::model::{file_error, stored, Stored};
use crate::tensor::Tensor;
use std::sync::Arc;

/// The values of a shard, about: 4 MiB.
const SHARD: usize = 1 << 20;

/// Examples that two tensors of a `.mim` file hold along their first
/// dimension, one their values and one their targets. Of a file mapped by
/// [`Map::open`] only the parts that are read come into memory, so the data
/// may be larger than it. Values and targets are `f32`s or `i32`s, and there
/// is one target to an example; for more, see [`tensors`].
///
/// [`tensors`]: MappedTensors::tensors
///
/// ```no_run
/// use mimir::data::{Dataset, MappedTensors, Stream};
/// use mimir::map::Map;
///
/// // SAFETY: nothing writes to the file while it is read.
/// let file = unsafe { Map::open("pictures.mim")? };
/// let source = MappedTensors::new(&file, "x", "y")?;
/// let mut data = Stream::new(source).batch(256).shuffle(1);
/// data.start(0)?;
/// while let Some(batch) = data.next()? {
///     println!("{} examples", batch.len());
/// }
/// # Ok::<(), mimir::StatError>(())
/// ```
#[derive(Debug, Clone)]
pub struct MappedTensors(Arc<Both>);

#[derive(Debug)]
struct Both {
    x: Stored,
    y: Stored,
    /// The examples, and the values of each.
    rows: usize,
    features: usize,
}

/// The tensor `name` of the file of `map`.
fn find(map: &Map, name: &str) -> Result<Stored> {
    let f = mim::File::parse(map.bytes()).map_err(file_error)?;
    let t = f.tensor(name);
    let t = t.ok_or(StatError::BadModel("the file has no tensor of that name"))?;
    if !matches!(t.dtype, mim::DType::F32 | mim::DType::I32) {
        return Err(StatError::Unsupported("examples other than f32 and i32"));
    }
    let s = stored(map, &f, &t)?;
    if s.shape.is_empty() {
        return Err(StatError::BadModel("examples need a first dimension"));
    }
    Ok(s)
}

/// Copies the elements of `t` from `at` on to `to`, which they fill.
#[allow(clippy::cast_precision_loss)]
fn copy(t: &Stored, at: usize, to: &mut [f32]) -> Result<()> {
    let b = t.bytes()?.as_chunks::<4>().0;
    let b = b.get(at..at + to.len()).ok_or(ROOM)?;
    if t.dtype == DType::I32 {
        let each = b.iter().map(|&b| i32::from_le_bytes(b) as f32);
        to.iter_mut().zip(each).for_each(|(to, v)| *to = v);
    } else {
        let each = b.iter().map(|&b| f32::from_le_bytes(b));
        to.iter_mut().zip(each).for_each(|(to, v)| *to = v);
    }
    Ok(())
}

impl MappedTensors {
    /// The examples of the tensors `x` and `y` of the file of `map`.
    ///
    /// # Errors
    ///
    /// [`StatError::BadModel`] if the file is damaged or has no such
    /// tensors, [`StatError::Unsupported`] for other types, and
    /// [`StatError::DimensionMismatch`] unless there is a target to each
    /// example.
    pub fn new(map: &Map, x: &str, y: &str) -> Result<Self> {
        let (x, y) = (find(map, x)?, find(map, y)?);
        let rows = x.shape[0];
        if y.numel() != rows {
            return Err(StatError::DimensionMismatch {
                expected: rows,
                found: y.numel(),
            });
        }
        let features = x.shape[1..].iter().product();
        if features == 0 {
            return Err(StatError::EmptyInput);
        }
        Ok(Self(Arc::new(Both {
            x,
            y,
            rows,
            features,
        })))
    }

    /// The number of examples.
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.rows
    }

    /// Whether there are no examples.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.rows == 0
    }

    /// The shape of an example's values.
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.0.x.shape[1..]
    }

    /// The same in memory, where targets may be of any shape: those of
    /// whole numbers in one dimension are classes, others values.
    ///
    /// # Errors
    ///
    /// As [`new`](MappedTensors::new), and [`StatError::InvalidParameter`]
    /// for a class below 0.
    pub fn tensors(map: &Map, x: &str, y: &str) -> Result<Tensors> {
        let all = |t: &Stored| -> Result<Vec<f32>> {
            let mut v = Vec::new();
            v.try_reserve_exact(t.numel())
                .map_err(|_| StatError::MemoryBudget)?;
            v.resize(t.numel(), 0.0);
            copy(t, 0, &mut v)?;
            Ok(v)
        };
        let (x, y) = (find(map, x)?, find(map, y)?);
        let values = Tensor::from_vec(&x.shape, all(&x)?)?;
        let labels: Labels = if y.dtype == DType::I32 && y.shape.len() == 1 {
            let b = y.bytes()?.as_chunks::<4>().0.iter();
            let class = |&b: &[u8; 4]| {
                usize::try_from(i32::from_le_bytes(b))
                    .map_err(|_| StatError::InvalidParameter("a class is below 0"))
            };
            b.map(class).collect::<Result<Vec<_>>>()?.into()
        } else {
            Tensor::from_vec(&y.shape, all(&y)?)?.into()
        };
        Tensors::new(values, labels)
    }

    /// The examples of a shard.
    fn per_shard(&self) -> usize {
        (SHARD / self.0.features).max(1)
    }
}

/// Reads a shard of [`MappedTensors`].
#[derive(Debug, Default)]
pub struct MappedRows {
    of: Option<Arc<Both>>,
    at: usize,
    end: usize,
}

impl Source for MappedTensors {
    type Rows = MappedRows;

    fn shards(&self) -> usize {
        self.0.rows.div_ceil(self.per_shard())
    }

    fn features(&self) -> usize {
        self.0.features
    }

    fn open(&self, shard: usize, rows: &mut MappedRows) -> Result<()> {
        if shard >= self.shards() {
            return Err(NO_SHARD);
        }
        rows.of = Some(self.0.clone());
        rows.at = shard * self.per_shard();
        rows.end = (rows.at + self.per_shard()).min(self.0.rows);
        Ok(())
    }
}

impl Rows for MappedRows {
    fn read(&mut self, x: &mut [f32], y: &mut [f32]) -> Result<usize> {
        let Some(t) = &self.of else { return Ok(0) };
        let n = y.len().min(self.end - self.at);
        let f = t.features;
        let to = x.get_mut(..n * f).ok_or(ROOM)?;
        copy(&t.x, self.at * f, to)?;
        copy(&t.y, self.at, &mut y[..n])?;
        self.at += n;
        Ok(n)
    }
}
