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

//! A lazy tensor engine: the port of Go mimir's.
//!
//! Operations on an [`Engine`] record a graph instead of computing.
//! [`Engine::realize`] then compiles what was asked for: runs of
//! elementwise operations fuse into one loop, reshapes, transposes and
//! slices become views that copy nothing, and memory is reused as soon as
//! its last reader is done. [`Engine::grad`] adds derivatives to the same
//! graph, so they are fused and planned with the rest.
//!
//! The plan is kept. The next step of a training loop builds the same
//! graph with other numbers, finds its plan, and runs without planning or
//! allocating.
//!
//! Elementwise operations have the bits Go mimir's portable CPU kernels give
//! them. Matrix products and convolutions use the CPU's vector units and
//! may differ in the last bits.
//!
//! An engine computes on the CPU, or on a GPU by CUDA, ROCm or Metal: see
//! [`Device`], [`Engine::on`] and [`set_default_device`].

mod attn;
mod backend;
mod eval;
mod extra;
pub(crate) mod gomath;
mod gpu;
mod graph;
mod group;
mod half;
mod layout;
mod mesh;
mod partition;
mod plan;
mod reshard;
mod slices;
mod view;
mod whole;
mod window;

pub(crate) use backend::rand_from;
pub(crate) use eval::{simd, wide, EOp, Job};
pub use extra::{Attention, Pattern};
pub use gpu::{default_device, device_clock, devices, gpus, set_default_device, Device};
#[cfg(test)]
pub(crate) use gpu::{pupils, school, school_names, seers, tensor_cores, twins};
pub(crate) use gpu::{
    takes_pictures, Forge, Grad, Grown, LeafSums, NetEnter, NetGoal, NetMarks, NetPlan, NetRates,
    NetWays, Nets, PictureLayer, PicturePlan, PictureRates, PictureWeights, Pixels, Pupil, Seer,
    Take, TreePlan, Values, BATCH, KNOTS, MAX_DEPTH, PAIRED, PICTURE_SHARD,
};
pub use graph::{DType, Engine, Lazy, Mark};
pub use group::{Group, Reduction};
pub use mesh::{Mesh, MeshStep, Spec, Traffic};
pub(crate) use slices::Tape;
pub use view::{Dims, MAX_RANK};
pub use window::Window;
