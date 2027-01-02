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

use std::path::{Path, PathBuf};

/// Compiles the library that stands in for a GPU's into `dir`, and makes
/// the drivers load it. Without a C++ compiler there is none.
pub fn build(dir: &Path) -> Option<PathBuf> {
    std::fs::create_dir_all(dir).unwrap();
    let lib = dir.join(format!("device.{}.so", std::process::id()));
    let source = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fake_gpu/device.cpp");
    let status = std::process::Command::new("c++")
        .args(["-O3", "-march=native", "-ffp-contract=off"])
        .args(["-shared", "-fPIC", "-U_FORTIFY_SOURCE"])
        // Its functions call each other even where the driver that they stand
        // in for is loaded too.
        .args(["-Wl,-Bsymbolic", "-o"])
        .args([&lib, Path::new(source)])
        .status()
        .ok()?;
    assert!(status.success(), "the stand-in for a GPU does not compile");
    std::env::set_var("FAKE_GPU_DIR", dir);
    for l in ["CUDA", "NVRTC", "HIP", "HIPRTC", "CUBLAS", "HIPBLAS"] {
        std::env::set_var(format!("MIMIR_{l}"), &lib);
    }
    Some(lib)
}
