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

//! Memory of a device, with a copy on the CPU while it is looked at.
//!
//! `unsafe` is used to call the driver with addresses, which come from it
//! and are checked against the sizes it was asked for.
#![allow(unsafe_code)]

use super::dialect::GROUP;
use super::Driver;
use crate::error::{Result, StatError};
use crate::map::bytes_of;
use crate::ml::try_vec;
use looma::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

const SHORT: StatError = StatError::InvalidParameter("kernel input missing");
const FULL: StatError = StatError::InvalidParameter("out of memory");

/// Words of a device's memory.
pub(in crate::engine) struct Mem {
    dev: Arc<dyn Driver>,
    ptr: u64,
    words: usize,
    /// What the memory holds, while no kernel has written to it since.
    host: OnceLock<Vec<f32>>,
    /// The memory of the last such copy, for the next.
    spare: Mutex<Vec<f32>>,
    /// The first words of `host` that the device has yet to get.
    dirty: AtomicUsize,
}

impl Mem {
    pub(super) fn new(dev: &Arc<dyn Driver>, words: usize) -> Result<Self> {
        let bytes = words.max(1).checked_mul(4).ok_or(FULL)?;
        Ok(Self {
            ptr: dev.alloc(bytes)?,
            dev: Arc::clone(dev),
            words,
            host: OnceLock::new(),
            spare: Mutex::default(),
            dirty: AtomicUsize::new(0),
        })
    }

    pub(in crate::engine) fn words(&self) -> usize {
        self.words
    }

    /// Memory for a copy; all of it will be written, or is not looked at.
    fn room(&self) -> Result<Vec<f32>> {
        let mut v = std::mem::take(&mut *self.spare.lock().unwrap_or_else(PoisonError::into_inner));
        v.try_reserve_exact(self.words - v.len().min(self.words))
            .map_err(|_| FULL)?;
        v.resize(self.words, 0.0);
        Ok(v)
    }

    /// The elements, once the kernels queued so far have run.
    pub(in crate::engine) fn host(&self) -> Result<&[f32]> {
        if let Some(v) = self.host.get() {
            return Ok(v);
        }
        let mut v = self.room()?;
        if self.words > 0 {
            // SAFETY: `ptr` has room for `words` words, as `v` does.
            unsafe { self.dev.download(&mut v, self.ptr)? };
        }
        Ok(self.host.get_or_init(|| v))
    }

    /// The first `n` elements, to write.
    pub(in crate::engine) fn host_mut(&mut self, n: usize) -> Result<&mut [f32]> {
        if n > self.words {
            return Err(SHORT);
        }
        if self.host.get().is_none() {
            let v = self.room()?;
            self.host.get_or_init(|| v);
        }
        let dirty = self.dirty.get_mut();
        *dirty = n.max(*dirty);
        self.host
            .get_mut()
            .and_then(|v| v.get_mut(..n))
            .ok_or(SHORT)
    }

    /// The address, for a kernel that reads.
    pub(super) fn device(&self) -> Result<u64> {
        let n = self.dirty.swap(0, Ordering::AcqRel);
        if n > 0 {
            let v = self.host.get().and_then(|v| v.get(..n)).ok_or(SHORT)?;
            // SAFETY: `ptr` has room for the `words ≥ n` words of `host`.
            unsafe { self.dev.upload(self.ptr, 0, bytes_of(v))? };
        }
        Ok(self.ptr)
    }

    /// The address, for a kernel that writes.
    pub(super) fn written(&mut self) -> u64 {
        *self.dirty.get_mut() = 0;
        if let Some(v) = self.host.take() {
            *self.spare.get_mut().unwrap_or_else(PoisonError::into_inner) = v;
        }
        self.ptr
    }

    /// The address, for a kernel that reads and writes.
    pub(super) fn written_from(&mut self) -> Result<u64> {
        self.device()?;
        Ok(self.written())
    }

    /// Reads the first elements into `to`, once the kernels queued so far have
    /// run, and keeps no copy.
    pub(super) fn peek(&self, to: &mut [f32]) -> Result<()> {
        if to.len() > self.words {
            return Err(SHORT);
        }
        let ptr = self.device()?;
        if to.is_empty() {
            return Ok(());
        }
        // SAFETY: `ptr` has room for `words` words, no fewer than `to`.
        unsafe { self.dev.download(to, ptr) }
    }

    /// Copies `n` words of `other`'s memory, from word `from[1]` of address
    /// `from[0]` on, to word `at` of this, which stays on the device. Who calls
    /// this checked that the other has as many, and orders the two devices.
    pub(super) fn pull(
        &mut self,
        at: usize,
        other: super::Beside,
        from: (u64, usize),
        n: usize,
    ) -> Result<()> {
        if at.checked_add(n).is_none_or(|e| e > self.words) {
            return Err(SHORT);
        }
        let to = self.written() + 4 * at as u64;
        let from = from.0 + 4 * from.1 as u64;
        if n == 0 {
            return Ok(());
        }
        // SAFETY: `n` words from `at` on lie in this memory, and as many in the
        // other's, as the caller checked.
        unsafe { self.dev.pull(to, other, from, 4 * n) }
    }

    /// The first word, which kernels may have written, and clears it.
    pub(super) fn look(&self) -> Result<u32> {
        let mut w = [0.0f32];
        // SAFETY: one word is the least that is allocated.
        unsafe {
            self.dev.download(&mut w, self.ptr)?;
            if w[0].to_bits() != 0 {
                self.dev.upload(self.ptr, 0, &[0; 4])?;
            }
        }
        Ok(w[0].to_bits())
    }

    /// Writes `v` to the first bytes, without a copy.
    pub(in crate::engine) fn write(&mut self, v: &[u8]) -> Result<()> {
        self.write_at(0, v)
    }

    /// Writes `v` from word `at` on, without a copy.
    pub(super) fn write_at(&mut self, at: usize, v: &[u8]) -> Result<()> {
        if at > self.words || v.len() > (self.words - at) * 4 {
            return Err(SHORT);
        }
        self.written();
        if v.is_empty() {
            return Ok(());
        }
        // SAFETY: `v` fits, as was checked.
        unsafe { self.dev.upload(self.ptr, at * 4, v) }
    }
}

impl Drop for Mem {
    fn drop(&mut self) {
        // SAFETY: `ptr` came from `alloc`, and no one has it after this.
        unsafe { self.dev.free(self.ptr) };
    }
}

/// What a launch runs, and where: a kernel that `Driver::compile` made for
/// the buffers, each with the words it may touch.
pub(super) fn launch(
    dev: &dyn Driver,
    kernel: u64,
    groups: u32,
    bufs: &[u64],
    params: &[i32],
    errors: &Mem,
) -> Result<()> {
    launch_of(dev, kernel, groups, GROUP, bufs, params, errors)
}

/// The same, which may wait for the end of the step.
pub(super) fn launch_later(
    dev: &dyn Driver,
    kernel: u64,
    groups: u32,
    bufs: &[u64],
    params: &[i32],
    errors: &Mem,
) -> Result<()> {
    // SAFETY: as for `launch_of`. Memory is given back only after `go`.
    unsafe { dev.later(kernel, groups, GROUP, bufs, params, errors.ptr) }
}

/// The same for groups of `threads` threads.
pub(super) fn launch_of(
    dev: &dyn Driver,
    kernel: u64,
    groups: u32,
    threads: usize,
    bufs: &[u64],
    params: &[i32],
    errors: &Mem,
) -> Result<()> {
    // SAFETY: the kernels of `gen` stay within the elements of their
    // views, which the caller has compared with the sizes of the buffers.
    unsafe { dev.launch(kernel, groups, threads, bufs, params, errors.ptr) }
}

/// The most rows that [`bring`] brings at a time.
pub(super) const MANY: usize = 1 << 16;

/// Has `fill` write `rows` rows of `wide` numbers each, and `take` take them, some
/// at a time, so that a large table need not lie in this machine's memory once
/// more. Both are given the first of some rows; many threads fill at once.
pub(super) fn bring(
    [rows, wide]: [usize; 2],
    fill: impl Fn(usize, &mut [f32]) + Sync,
    mut take: impl FnMut(usize, &[f32]) -> Result<()>,
) -> Result<()> {
    /// The rows of one thread.
    const SOME: usize = 1 << 10;
    let mut room = try_vec(MANY.min(rows) * wide, 0.0)?;
    for from in (0..rows).step_by(MANY) {
        let room = &mut room[..MANY.min(rows - from) * wide];
        (room.par_chunks_mut(SOME * wide).enumerate())
            .for_each(|(i, to)| fill(from + i * SOME, to));
        take(from, room)?;
    }
    Ok(())
}

/// The same for a library's product, of an output and two inputs.
pub(super) fn product(dev: &dyn Driver, g: &super::gemm::Gemm, bufs: [u64; 3]) -> Result<()> {
    // SAFETY: as for `launch`.
    unsafe { dev.product(g, bufs) }
}
