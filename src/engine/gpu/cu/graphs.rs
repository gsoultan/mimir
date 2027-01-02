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

//! Steps that the device launches as a whole.
//!
//! A training step asks for the same kernels again and again. The drivers can
//! record such a run as a graph, which one call launches, after the kernels whose
//! numbers or memory changed are updated in it. A library's product cannot be
//! updated, so a run whose products use other memory has a graph of its own: the
//! weights of a model often take turns in two places. As recording costs much more
//! than launching one by one, a run has to come twice before it is recorded.
//!
//! What can be part of a graph is held back until the step is over, or until
//! something else is asked of the device. Graphs are off unless the variable
//! `MIMIR_CUDA_GRAPHS`, or `MIMIR_ROCM_GRAPHS`, is 1.
//!
//! `unsafe` is used to call the driver.
#![allow(unsafe_code)]

use super::{check, numbers, Cu, Handle, Library, FAILED};
use crate::engine::gpu::gemm::Gemm;
use crate::error::Result;
use std::ffi::{c_int, c_uint, c_ulonglong, c_void};
use std::ops::Range;
use std::ptr::{null, null_mut};
use std::sync::{MutexGuard, PoisonError};

table! {
    /// Graphs.
    Api:
    begin, c"cuStreamBeginCapture_v2", c"hipStreamBeginCapture", (Handle, c_int);
    end, c"cuStreamEndCapture", c"hipStreamEndCapture", (Handle, *mut Handle);
    info, c"cuStreamGetCaptureInfo_v2", c"hipStreamGetCaptureInfo_v2",
        (Handle, *mut c_int, *mut u64, *mut Handle, *mut *const Handle, *mut usize);
    make, c"cuGraphInstantiateWithFlags", c"hipGraphInstantiateWithFlags",
        (*mut Handle, Handle, c_ulonglong);
    update, c"cuGraphExecKernelNodeSetParams_v2", c"hipGraphExecKernelNodeSetParams",
        (Handle, Handle, *const c_void);
    launch, c"cuGraphLaunch", c"hipGraphLaunch", (Handle, Handle);
    drop_exec, c"cuGraphExecDestroy", c"hipGraphExecDestroy", (Handle);
    drop, c"cuGraphDestroy", c"hipGraphDestroy", (Handle);
}

/// `CUDA_KERNEL_NODE_PARAMS` of version 2.
#[repr(C)]
struct CudaNode {
    kernel: Handle,
    groups: [c_uint; 3],
    threads: [c_uint; 3],
    shared: c_uint,
    args: *const *const c_void,
    extra: Handle,
    other: [Handle; 2],
}

/// `hipKernelNodeParams`.
#[repr(C)]
struct HipNode {
    threads: [c_uint; 3],
    extra: Handle,
    kernel: Handle,
    groups: [c_uint; 3],
    args: *const *const c_void,
    shared: c_uint,
}

/// What is launched.
#[derive(Clone, Copy, PartialEq)]
enum What {
    Kernel {
        kernel: u64,
        groups: u32,
        threads: usize,
        errors: u64,
    },
    Product(Gemm),
}

/// A launch, and where its addresses and numbers are.
#[derive(Clone, PartialEq)]
struct Call {
    what: What,
    ptrs: Range<usize>,
    ints: Range<usize>,
}

impl Call {
    /// Whether the two differ in nothing but what a graph can be told.
    fn is_like(&self, o: &Self) -> bool {
        let same = match (&self.what, &o.what) {
            (What::Kernel { kernel: a, .. }, What::Kernel { kernel: b, .. }) => a == b,
            (a, b) => a == b,
        };
        same && self.ptrs == o.ptrs && self.ints == o.ints
    }
}

/// Launches one after another.
#[derive(Clone, Default)]
struct Run {
    calls: Vec<Call>,
    ptrs: Vec<u64>,
    ints: Vec<i32>,
}

/// A run that was seen, with its graph.
struct Seen {
    run: Run,
    /// The place of each kernel in the graph, and whether the graph has to be told
    /// of what changed in it.
    nodes: Vec<(Handle, bool)>,
    graph: Handle,
    /// The graph as the device launches it, or null.
    exec: Handle,
    /// Whether the driver refused it.
    off: bool,
    used: u64,
}

/// What is held back, and the runs seen so far.
pub(super) struct Deck {
    api: Api,
    hip: bool,
    now: Run,
    seen: Vec<Seen>,
    clock: u64,
    /// The graphs made, launched and told of changes.
    #[cfg(test)]
    pub(super) count: [usize; 3],
}

// SAFETY: the handles are of the driver, whose functions may be called from any
// thread.
unsafe impl Send for Deck {}

/// The launches that a graph is worth.
const LEAST: usize = 4;
/// The launches held back at most, so that the device starts soon.
const MOST: usize = 256;
/// The runs remembered.
const RUNS: usize = 64;

impl Deck {
    /// Nothing, unless the environment asks for graphs and the driver has them.
    pub(super) fn new(lib: Library, hip: bool) -> Option<Self> {
        let var = if hip {
            "MIMIR_ROCM_GRAPHS"
        } else {
            "MIMIR_CUDA_GRAPHS"
        };
        let asked = std::env::var_os(var).is_some_and(|v| v == "1");
        (asked.then(|| Api::load(lib, hip)).flatten()).map(|api| Self {
            api,
            hip,
            now: Run::default(),
            seen: Vec::new(),
            clock: 0,
            #[cfg(test)]
            count: [0; 3],
        })
    }
}

impl Cu {
    /// The graphs made, launched and told of changes.
    #[cfg(test)]
    pub(in crate::engine::gpu) fn graphs(&self) -> [usize; 3] {
        self.deck().map_or([0; 3], |d| d.count)
    }

    fn deck(&self) -> Option<MutexGuard<'_, Deck>> {
        let d = self.deck.as_ref()?;
        Some(d.lock().unwrap_or_else(PoisonError::into_inner))
    }

    /// Launches what was held back. Nothing else gets into the queue as long as the
    /// result lives, which whoever uses the queue keeps until it is done.
    pub(super) fn flush(&self) -> Result<Option<MutexGuard<'_, Deck>>> {
        let Some(mut d) = self.deck() else {
            return Ok(None);
        };
        if !d.now.calls.is_empty() {
            self.enter.now()?;
            let done = self.play(&mut d);
            d.now.calls.clear();
            d.now.ptrs.clear();
            d.now.ints.clear();
            done?;
        }
        Ok(Some(d))
    }

    /// Holds a launch back, or returns false if there are no graphs.
    fn hold(&self, what: What, ptrs: &[u64], ints: &[i32]) -> Result<bool> {
        let Some(mut d) = self.deck() else {
            return Ok(false);
        };
        let now = &mut d.now;
        let (p, i) = (now.ptrs.len(), now.ints.len());
        now.calls.push(Call {
            what,
            ptrs: p..p + ptrs.len(),
            ints: i..i + ints.len(),
        });
        now.ptrs.extend_from_slice(ptrs);
        now.ints.extend_from_slice(ints);
        let full = now.calls.len() >= MOST;
        drop(d);
        if full {
            self.flush()?;
        }
        Ok(true)
    }

    pub(super) fn hold_kernel(
        &self,
        kernel: u64,
        groups: u32,
        threads: usize,
        bufs: &[u64],
        params: &[i32],
        errors: u64,
    ) -> Result<bool> {
        let what = What::Kernel {
            kernel,
            groups,
            threads,
            errors,
        };
        self.hold(what, bufs, params)
    }

    pub(super) fn hold_product(&self, g: &Gemm, bufs: [u64; 3]) -> Result<bool> {
        self.hold(What::Product(*g), &bufs, &[])
    }

    /// Launches one after another.
    fn each(&self, run: &Run) -> Result<()> {
        for c in &run.calls {
            self.one(run, c)?;
        }
        Ok(())
    }

    fn one(&self, run: &Run, c: &Call) -> Result<()> {
        let ptrs = run.ptrs.get(c.ptrs.clone()).ok_or(FAILED)?;
        let ints = run.ints.get(c.ints.clone()).ok_or(FAILED)?;
        // SAFETY: whoever asked for it promised what these need, and frees no memory
        // before what was held back is launched.
        unsafe {
            match &c.what {
                &What::Kernel {
                    kernel,
                    groups,
                    threads,
                    errors,
                } => self.start(kernel, groups, threads, ptrs, ints, errors),
                What::Product(g) => match *ptrs {
                    [a, b, c] => self.multiply(g, [a, b, c]),
                    _ => Err(FAILED),
                },
            }
        }
    }

    fn play(&self, d: &mut Deck) -> Result<()> {
        if d.now.calls.len() < LEAST {
            return self.each(&d.now);
        }
        d.clock += 1;
        let (api, hip) = (d.api, d.hip);
        let like = |s: &Seen| {
            let (a, b) = (&s.run.calls, &d.now.calls);
            let like = |(a, b): (&Call, &Call)| {
                let p = a.ptrs.clone();
                let still = matches!(a.what, What::Kernel { .. })
                    || s.run.ptrs.get(p.clone()) == d.now.ptrs.get(p);
                a.is_like(b) && still
            };
            a.len() == b.len() && a.iter().zip(b).all(like)
        };
        let Some(at) = d.seen.iter().position(like) else {
            if d.seen.len() >= RUNS {
                let old = (0..d.seen.len()).min_by_key(|&i| d.seen[i].used);
                let mut old = d.seen.swap_remove(old.unwrap_or(0));
                self.undo(api, &mut old);
            }
            d.seen.push(Seen {
                run: d.now.clone(),
                nodes: vec![(null_mut(), false); d.now.calls.len()],
                graph: null_mut(),
                exec: null_mut(),
                off: false,
                used: d.clock,
            });
            return self.each(&d.now);
        };
        let s = &mut d.seen[at];
        s.used = d.clock;
        let old = s.run.calls.iter_mut().zip(&mut s.nodes);
        for ((old, node), new) in old.zip(&d.now.calls) {
            let (p, i) = (new.ptrs.clone(), new.ints.clone());
            let same = *old == *new
                && s.run.ptrs[p.clone()] == d.now.ptrs[p]
                && s.run.ints[i.clone()] == d.now.ints[i];
            if !same {
                node.1 = true;
                old.what = new.what;
            }
        }
        s.run.ptrs.copy_from_slice(&d.now.ptrs);
        s.run.ints.copy_from_slice(&d.now.ints);
        if s.off {
            return self.each(&d.now);
        }
        #[cfg(test)]
        let news = s.nodes.iter().filter(|n| n.1).count();
        let told = !s.exec.is_null() && Self::tell(api, hip, s);
        #[cfg(test)]
        {
            d.count[1] += 1;
            if told {
                d.count[2] += news;
            } else {
                d.count[0] += 1;
            }
        }
        if !told && self.record(api, s).is_err() {
            s.off = true;
            return self.each(&d.now);
        }
        if let Some(p) = &self.pace {
            check(p.step(self.stream))?;
        }
        // SAFETY: the graph is of this device, and the memory it uses is there, as
        // for single launches.
        check(unsafe { (api.launch)(s.exec, self.stream) })
    }

    /// Updates the kernels that changed in a graph, if the driver takes that.
    fn tell(api: Api, hip: bool, s: &mut Seen) -> bool {
        for (c, (node, news)) in s.run.calls.iter().zip(&mut s.nodes) {
            let &What::Kernel {
                kernel,
                groups,
                threads,
                ref errors,
            } = &c.what
            else {
                continue;
            };
            if !*news {
                continue;
            }
            let (ptrs, ints) = (&s.run.ptrs[c.ptrs.clone()], &s.run.ints[c.ints.clone()]);
            let (Ok(args), Ok(threads)) = (numbers(ptrs, ints, errors), c_uint::try_from(threads))
            else {
                return false;
            };
            let (kernel, groups, threads) = (kernel as Handle, [groups, 1, 1], [threads, 1, 1]);
            let args = args.as_ptr();
            let cuda = CudaNode {
                kernel,
                groups,
                threads,
                shared: 0,
                args,
                extra: null_mut(),
                other: [null_mut(); 2],
            };
            let amd = HipNode {
                threads,
                extra: null_mut(),
                kernel,
                groups,
                args,
                shared: 0,
            };
            let to: *const c_void = if hip {
                (&raw const amd).cast()
            } else {
                (&raw const cuda).cast()
            };
            // SAFETY: the types are those of the headers, and the arguments are
            // copied before the call returns.
            if unsafe { (api.update)(s.exec, *node, to) } != 0 {
                return false;
            }
            *news = false;
        }
        true
    }

    /// Records the launches of a run as a graph.
    fn record(&self, api: Api, s: &mut Seen) -> Result<()> {
        /// Only what this thread asks for is recorded.
        const MINE: c_int = 1;
        const ACTIVE: c_int = 1;
        self.undo(api, s);
        // SAFETY: the stream is the device's, no one else uses it while the deck is
        // locked, and what is written to lives through the calls.
        unsafe {
            check((api.begin)(self.stream, MINE))?;
            let mut done = Ok(());
            for (c, node) in s.run.calls.iter().zip(&mut s.nodes) {
                *node = (null_mut(), false);
                done = self.one_raw(&s.run, c);
                if done.is_err() {
                    break;
                }
                if matches!(c.what, What::Product(_)) {
                    continue;
                }
                // The launch is what the next one would wait for.
                let (mut status, mut id, mut n) = (0, 0, 0);
                let (mut graph, mut last) = (null_mut(), null());
                let r = (api.info)(
                    self.stream,
                    &raw mut status,
                    &raw mut id,
                    &raw mut graph,
                    &raw mut last,
                    &raw mut n,
                );
                if r != 0 || status != ACTIVE || n != 1 || last.is_null() {
                    done = Err(FAILED);
                    break;
                }
                node.0 = *last;
            }
            let r = (api.end)(self.stream, &raw mut s.graph);
            let made = done.and_then(|()| {
                check(r)?;
                check((api.make)(&raw mut s.exec, s.graph, 0))
            });
            if made.is_err() {
                self.undo(api, s);
            }
            made
        }
    }

    /// Destroys a graph, once the device is done with it.
    fn undo(&self, api: Api, s: &mut Seen) {
        if !s.exec.is_null() {
            let _ = self.wait();
        }
        // SAFETY: the graph is not used any more.
        unsafe {
            if !s.exec.is_null() {
                (api.drop_exec)(s.exec);
            }
            if !s.graph.is_null() {
                (api.drop)(s.graph);
            }
        }
        (s.exec, s.graph) = (null_mut(), null_mut());
    }

    /// Launches without a mark in between, which would be part of a graph.
    fn one_raw(&self, run: &Run, c: &Call) -> Result<()> {
        self.bare.store(true, std::sync::atomic::Ordering::Relaxed);
        let r = self.one(run, c);
        self.bare.store(false, std::sync::atomic::Ordering::Relaxed);
        r
    }
}
