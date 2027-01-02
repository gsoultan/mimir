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

//! The README example. Run with `cargo run --example quickstart`.

use mimir::prelude::*;

fn main() -> Result<()> {
    let latency = [12.1, 15.3, 11.8, 40.2, 13.0];

    let summary = describe(&latency)?; // count, mean, std, quartiles, shape
    println!("{summary:.2}\n");
    let p90 = quantile(&latency, 0.9)?; // R type 7 / NumPy default
    let q = quantile_with(&latency, 0.9, QuantileMethod::MedianUnbiased)?;
    println!("p90 = {p90:.3} (type 7), {q:.3} (type 8)");

    // Streaming statistics in constant memory, mergeable across threads.
    let mut online = OnlineStats::new();
    for x in latency {
        online.push(x)?;
    }
    println!("online mean = {:.3}", online.mean());

    // Linear algebra and special functions are public too.
    let a = Matrix::from_rows(&[vec![4.0, 1.0], vec![1.0, 3.0]])?;
    let x = a.solve(&[1.0, 2.0])?;
    let p = mimir::special::gamma_p(2.5, 1.0)?; // regularized incomplete gamma
    println!("x = {x:?}, P(2.5, 1) = {p:.6}");
    Ok(())
}
