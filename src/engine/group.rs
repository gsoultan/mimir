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

//! Devices that put what each has together, as the processes of MPI or NCCL
//! do.

use super::backend::{Back, Buf};
use super::gpu::Device;
use super::graph::{DType, Engine, Lazy, NONE};
use super::layout::{Cut, Layout, Lists};
use super::reshard::{Grid, Move, MAX_AXES};
use super::view::Dims;
use crate::error::{Result, StatError};

/// How a [`Group`] puts the numbers of its devices together.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Reduction {
    /// Their sum, always in the order of the devices.
    Sum,
    /// Their sum over how many there are; of floats only.
    Mean,
    /// The largest.
    Max,
    /// The smallest.
    Min,
}

/// Engines on some devices that put what each computed together (Go mimir's
/// `tensor.Group`): the sum of all on every one, one's on all, and so on.
/// Several may be on the processor, which they share. Between CUDA devices,
/// and between ROCm devices, all goes from GPU to GPU, and who calls does not
/// wait for it.
///
/// Each takes a tensor of every device, all of one shape and of 32-bit floats
/// or integers, and gives new ones, which are computed. To split a whole model
/// over devices, a [`Mesh`](super::Mesh) does all this by itself.
///
/// ```
/// use mimir::engine::{Device, Group, Reduction};
///
/// # fn main() -> mimir::Result<()> {
/// let mut all = Group::new(&[Device::Cpu, Device::Cpu])?;
/// let a = all.rank(0)?.data(&[1.0, 2.0], &[2])?;
/// let b = all.rank(1)?.data(&[3.0, 5.0], &[2])?;
/// let sum = all.all_reduce(Reduction::Sum, &[a, b])?;
/// let mut v = [0.0; 2];
/// all.rank(1)?.read_floats(sum[1], &mut v)?;
/// assert_eq!(v, [4.0, 7.0]);
/// # Ok(())
/// # }
/// ```
pub struct Group {
    ranks: Vec<Engine>,
    lists: Lists,
    lent: Vec<Buf>,
    outs: Vec<u32>,
}

impl std::fmt::Debug for Group {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Group")
            .field("devices", &self.devices())
            .finish_non_exhaustive()
    }
}

const SHAPES: StatError =
    StatError::InvalidParameter("a group takes a tensor of every device, all of one shape");

impl Group {
    /// A group of an engine on each of `devices`, in this order.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] for none or more than 1024, and
    /// [`StatError::Unsupported`] if a device is missing.
    pub fn new(devices: &[Device]) -> Result<Self> {
        if devices.is_empty() || devices.len() > 1024 {
            return Err(StatError::InvalidParameter("a group has 1 to 1024 devices"));
        }
        let on = |&d: &Device| Engine::on(d);
        Ok(Self {
            ranks: devices.iter().map(on).collect::<Result<_>>()?,
            lists: Lists::default(),
            lent: devices.iter().map(|_| Buf::default()).collect(),
            outs: vec![NONE; devices.len()],
        })
    }

    /// Where each engine computes.
    #[must_use]
    pub fn devices(&self) -> Vec<Device> {
        let on = |e: &Engine| Back::device(&e.backend);
        self.ranks.iter().map(on).collect()
    }

    /// The number of devices.
    #[must_use]
    pub fn size(&self) -> usize {
        self.ranks.len()
    }

    /// The engine of device `i`.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] if there are not so many.
    pub fn rank(&mut self, i: usize) -> Result<&mut Engine> {
        let none = StatError::InvalidParameter("the group has no such device");
        self.ranks.get_mut(i).ok_or(none)
    }

    /// The sum, mean, largest or smallest of the devices' tensors, element by
    /// element, on every one of them.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`] unless there is a tensor of each
    /// device, all of one type and shape, and what realizing them may return.
    pub fn all_reduce(&mut self, by: Reduction, of: &[Lazy]) -> Result<Vec<Lazy>> {
        let (shape, t) = self.check(of)?;
        self.reduced(by, of, shape, t, Layout::COPY)
    }

    /// As [`all_reduce`](Group::all_reduce), on the device `root` alone.
    ///
    /// # Errors
    ///
    /// As [`all_reduce`](Group::all_reduce), and if there is no such device.
    pub fn reduce(&mut self, by: Reduction, root: usize, of: &[Lazy]) -> Result<Lazy> {
        self.rank(root)?;
        let all = self.all_reduce(by, of)?;
        all.get(root).copied().ok_or(SHAPES)
    }

    /// The tensor `of` of the device `root` on every one of them.
    ///
    /// # Errors
    ///
    /// As [`all_reduce`](Group::all_reduce), and if there is no such device.
    pub fn broadcast(&mut self, root: usize, of: Lazy) -> Result<Vec<Lazy>> {
        let e = self.rank(root)?;
        e.realize(&[of])?;
        let n = *e.at(of)?;
        let at: Vec<u32> = (0..self.size())
            .map(|r| if r == root { of.i } else { NONE })
            .collect();
        let way = Move::from_one(self.size(), root, n.shape.numel());
        self.go(&way, &at, n.shape, n.dtype)
    }

    /// The tensors of all devices one after another along their first
    /// dimension, on every one of them.
    ///
    /// # Errors
    ///
    /// As [`all_reduce`](Group::all_reduce), and for numbers without
    /// dimensions.
    pub fn all_gather(&mut self, of: &[Lazy]) -> Result<Vec<Lazy>> {
        let (mut shape, t) = self.check(of)?;
        if shape.rank() == 0 {
            return Err(SHAPES);
        }
        shape.set(0, shape[0] * self.size());
        let shape = Dims::new(shape.as_slice())?;
        self.shift(of, shape, t, self.parts(), Layout::COPY)
    }

    /// As [`all_reduce`](Group::all_reduce), but each device gets one of as
    /// many equal parts along the first dimension as there are devices.
    ///
    /// # Errors
    ///
    /// As [`all_reduce`](Group::all_reduce), and unless the first dimension
    /// has such parts.
    pub fn reduce_scatter(&mut self, by: Reduction, of: &[Lazy]) -> Result<Vec<Lazy>> {
        let (shape, t) = self.check(of)?;
        if shape.rank() == 0 || !shape[0].is_multiple_of(self.size()) {
            return Err(StatError::InvalidParameter(
                "the first dimension has no equal part for each device",
            ));
        }
        self.reduced(by, of, shape, t, self.parts())
    }

    /// The first dimension cut over the devices.
    fn parts(&self) -> Layout {
        let mut l = Layout::COPY;
        if self.size() > 1 {
            l.cut[0] = Cut::over(0);
        }
        l
    }

    fn check(&mut self, of: &[Lazy]) -> Result<(Dims, DType)> {
        if of.len() != self.size() {
            return Err(SHAPES);
        }
        let first = *self.ranks[0].at(of[0])?;
        for (e, &t) in self.ranks.iter().zip(of) {
            let n = e.at(t)?;
            if n.shape != first.shape || n.dtype != first.dtype {
                return Err(SHAPES);
            }
        }
        if !matches!(first.dtype, DType::F32 | DType::I32) {
            return Err(StatError::Unsupported(
                "a group of other than 32-bit numbers",
            ));
        }
        Ok((first.shape, first.dtype))
    }

    /// Calls `f` with the engine and the tensor of each device.
    fn map(
        &mut self,
        of: &[Lazy],
        mut f: impl FnMut(&mut Engine, Lazy) -> Result<Lazy>,
    ) -> Result<Vec<Lazy>> {
        let each = self.ranks.iter_mut().zip(of);
        each.map(|(e, &t)| f(e, t)).collect()
    }

    #[allow(clippy::cast_precision_loss)]
    fn reduced(
        &mut self,
        by: Reduction,
        of: &[Lazy],
        shape: Dims,
        t: DType,
        to: Layout,
    ) -> Result<Vec<Lazy>> {
        let whole = t == DType::I32;
        if whole && by == Reduction::Mean {
            return Err(StatError::Unsupported("the mean of integers"));
        }
        // The smallest is the largest of all turned around. Integers turn by
        // their bits, as the least has no opposite.
        let turn = |e: &mut Engine, x: Lazy| {
            let y = e.neg(x)?;
            if whole {
                let one = e.full_i32(1, &[])?;
                e.sub(y, one)
            } else {
                Ok(y)
            }
        };
        let turned = by == Reduction::Min;
        let from = Layout {
            partial: u8::from(self.size() > 1),
            max: matches!(by, Reduction::Max | Reduction::Min),
            ..Layout::COPY
        };
        let of = if turned {
            self.map(of, turn)?
        } else {
            of.to_vec()
        };
        let mut all = self.shift(&of, shape, t, from, to)?;
        if turned {
            all = self.map(&all, turn)?;
        } else if by == Reduction::Mean {
            let n = self.size() as f32;
            all = self.map(&all, |e, x| {
                let n = e.scalar(n)?;
                e.div(x, n)
            })?;
        }
        for (e, &t) in self.ranks.iter_mut().zip(&all) {
            e.realize(&[t])?;
        }
        Ok(all)
    }

    /// Computes `of`, which lie as `from`, and lays them as `to`.
    fn shift(
        &mut self,
        of: &[Lazy],
        shape: Dims,
        t: DType,
        from: Layout,
        to: Layout,
    ) -> Result<Vec<Lazy>> {
        for (e, &t) in self.ranks.iter_mut().zip(of) {
            e.realize(&[t])?;
        }
        let n = self.size();
        let mut grid = Grid {
            size: [1; MAX_AXES],
            stride: [1; MAX_AXES],
            axes: 1,
            devices: n,
        };
        grid.size[0] = n;
        let way = Move::new(&self.lists, &grid, &shape, t, from, to);
        let at: Vec<u32> = of.iter().map(|t| t.i).collect();
        self.go(&way, &at, grid.local(&shape, &to), t)
    }

    /// New tensors of `shape` that `way` fills.
    fn go(&mut self, way: &Move, at: &[u32], shape: Dims, t: DType) -> Result<Vec<Lazy>> {
        let at: Vec<u32> = (self.ranks.iter().zip(at))
            .map(|(e, &i)| if i == NONE { i } else { e.g.real(i) })
            .collect();
        let mut out = Vec::with_capacity(self.size());
        for (e, o) in self.ranks.iter_mut().zip(&mut self.outs) {
            let l = e.leaf(t, shape.numel(), shape.as_slice())?;
            *o = e.g.nodes[l.i as usize].buf;
            out.push(l);
        }
        way.run(&mut self.ranks, &at, &self.outs, &mut self.lent)?;
        Ok(out)
    }
}
