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

//! Copies from GPU to GPU.
//!
//! Devices of one driver copy from each other over the fastest way between
//! them, without this machine's memory or a thread that waits. Each runs its
//! own queue: a mark in one's, which another waits for, puts them in order.
#![allow(unsafe_code)]

use super::dialect::{Dialect, Ty, GROUP};
use super::mem::{launch, Mem};
use super::text::{int, source, Text};
use super::{Beside, Gpu};
use crate::engine::backend::{Back, Buf};
use crate::engine::graph::{Engine, NONE};
use crate::engine::reshard::node;
use crate::error::{Result, StatError};
use std::sync::PoisonError;

const LOST: StatError = StatError::InvalidParameter("a device lost its part of a tensor");

#[cfg(test)]
thread_local! {
    /// The moves that went from GPU to GPU.
    pub(super) static DIRECT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// What a device needs to add up what it got from others.
#[derive(Default)]
pub(super) struct Folds {
    /// The kernels: of floats and of integers, for sums and for the largest.
    kernels: [Option<u64>; 4],
    /// Where the next part lies.
    room: Option<Mem>,
}

/// `o0 = o0 + i0`, or the larger of both.
fn fold(d: Dialect, max: bool, whole: bool) -> String {
    let t = if whole { Ty::I } else { Ty::F };
    let join = if max { "mx(a, b)" } else { "a + b" };
    let kind = if whole { "int" } else { "float" };
    let body = format!(
        "
	int i = int(bid) * GROUP + int(tid);
	if (i >= @n) return;
	{kind} a = o0[i], b = i0[i];
	o0[i] = {join};
"
    );
    let text = Text {
        outs: &[t],
        ins: &[t],
        params: &["n"],
        body: &body,
    };
    source(d, &[], &text)
}

/// Devices that can copy from each other, and the part of a tensor that each
/// has: the memory of its node among `at`.
pub(in crate::engine) struct Peers<'a> {
    all: &'a [Engine],
    at: &'a [u32],
    /// The only device that has a part, if not all do.
    only: Option<usize>,
    /// The words of each part.
    words: usize,
}

impl<'a> Peers<'a> {
    /// The devices and their parts, of `words` words each, or nothing if not
    /// all are GPUs of one kind, or if one of `outs` has less than `n` words on
    /// its device.
    pub(in crate::engine) fn new(
        all: &'a [Engine],
        at: &'a [u32],
        only: Option<usize>,
        words: usize,
        outs: &[Buf],
        n: usize,
    ) -> Option<Self> {
        let me = Self {
            all,
            at,
            only,
            words,
        };
        let kind = me.get(0).ok()?.1.hip;
        let same = (0..all.len()).all(|i| {
            let part = only.is_some_and(|o| o != i) || me.part(i).is_ok();
            part && me.get(i).is_ok_and(|a| a.1.hip == kind)
        });
        let ready = |b: &Buf| matches!(b, Buf::Gpu(m) if m.words() >= n);
        (same && all.len() > 1 && all.len() == outs.len() && outs.iter().all(ready)).then_some(me)
    }

    /// Counts a move, for the tests.
    pub(in crate::engine) fn moved(&self) {
        #[cfg(test)]
        DIRECT.set(DIRECT.get() + 1);
    }

    fn get(&self, rank: usize) -> Result<(&'a Gpu, Beside)> {
        match &self.all.get(rank).ok_or(LOST)?.backend {
            Back::Gpu(g) => Ok((g, g.dev.beside().ok_or(LOST)?)),
            Back::Cpu(_) => Err(LOST),
        }
    }

    /// The part of a device.
    fn part(&self, rank: usize) -> Result<&'a Mem> {
        let e = self.all.get(rank).ok_or(LOST)?;
        let buf = e.g.nodes.get(node(self.at, rank) as usize).ok_or(LOST)?.buf;
        if buf == NONE {
            return Err(LOST);
        }
        match e.pool.get(buf) {
            Buf::Gpu(m) if m.words() >= self.words => Ok(m),
            _ => Err(LOST),
        }
    }

    /// What each device is asked from now on waits for all that the others were
    /// asked until now.
    pub(in crate::engine) fn meet(&self) -> Result<()> {
        for i in 0..self.all.len() {
            if self.only.is_none_or(|o| o == i) {
                // What this machine changed goes there first.
                self.part(i)?.device()?;
            }
            self.get(i)?.0.dev.mark()?;
        }
        for i in 0..self.all.len() {
            let (g, me) = self.get(i)?;
            for k in 0..self.all.len() {
                let other = self.get(k)?.1;
                if me.owner != other.owner {
                    // SAFETY: the other device is open as long as its engine.
                    unsafe { g.dev.follow(other)? };
                }
            }
        }
        Ok(())
    }

    /// Makes room on a device for another part of `n` words.
    pub(in crate::engine) fn room(&self, rank: usize, n: usize) -> Result<()> {
        let g = self.get(rank)?.0;
        let mut f = g.folds.lock().unwrap_or_else(PoisonError::into_inner);
        if f.room.as_ref().is_none_or(|m| m.words() < n) {
            f.room = None;
            f.room = Some(Mem::new(&g.dev, n)?);
        }
        Ok(())
    }

    /// Copies `n` words of the part of `from`, from `src` on, to `dst` of `to`,
    /// or of the room of `rank`, whose both are.
    pub(in crate::engine) fn pull(
        &self,
        rank: usize,
        to: &mut Buf,
        aside: bool,
        from: usize,
        [src, dst, n]: [usize; 3],
    ) -> Result<()> {
        let (other, m) = (self.get(from)?.1, self.part(from)?);
        if src.checked_add(n).is_none_or(|e| e > self.words) {
            return Err(LOST);
        }
        let from = (m.device()?, src);
        if aside {
            let g = self.get(rank)?.0;
            let mut f = g.folds.lock().unwrap_or_else(PoisonError::into_inner);
            return f.room.as_mut().ok_or(LOST)?.pull(dst, other, from, n);
        }
        let Buf::Gpu(to) = to else { return Err(LOST) };
        to.pull(dst, other, from, n)
    }

    /// Copies the `n` words of a result that `lead` has in `from`.
    pub(in crate::engine) fn take(
        &self,
        to: &mut Buf,
        lead: usize,
        from: &Buf,
        n: usize,
    ) -> Result<()> {
        let (Buf::Gpu(to), Buf::Gpu(from)) = (to, from) else {
            return Err(LOST);
        };
        if from.words() < n {
            return Err(LOST);
        }
        to.pull(0, self.get(lead)?.1, (from.device()?, 0), n)
    }

    /// Puts what lies in the room of `rank` on `to`: the sum or the larger of
    /// each two of `n` numbers.
    pub(in crate::engine) fn fold(
        &self,
        rank: usize,
        to: &mut Buf,
        n: usize,
        max: bool,
        whole: bool,
    ) -> Result<()> {
        let Buf::Gpu(to) = to else { return Err(LOST) };
        let g = self.get(rank)?.0;
        let mut f = g.folds.lock().unwrap_or_else(PoisonError::into_inner);
        let kind = usize::from(max) + 2 * usize::from(whole);
        let kernel = match f.kernels[kind] {
            Some(k) => k,
            None => {
                let k = g.dev.compile(&fold(g.dev.dialect(), max, whole))?;
                *f.kernels[kind].insert(k)
            }
        };
        let from = f.room.as_ref().filter(|m| m.words() >= n).ok_or(LOST)?;
        if to.words() < n || i32::try_from(n).is_err() {
            return Err(LOST);
        }
        let bufs = [to.written_from()?, from.device()?];
        let groups = u32::try_from(n.div_ceil(GROUP)).map_err(|_| LOST)?;
        launch(&*g.dev, kernel, groups, &bufs, &[int(n)], g.errors()?)
    }
}
