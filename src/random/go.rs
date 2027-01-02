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

//! The random numbers of Go, and with them those of Go mimir.
//!
//! [`Pcg`] is the `rand.New(rand.NewPCG(seed1, seed2))` of Go's
//! `math/rand/v2`, method for method: a program that moved from Go draws the
//! numbers it drew before.

use crate::engine::gomath::ln;
use crate::error::{invalid, Result};
use std::sync::OnceLock;

/// The tables of Marsaglia and Tsang's ziggurat of `N` strips (2000), as Go
/// has them: where a strip's inside ends, the width of a step, and the
/// density.
struct Ziggurat<const N: usize> {
    k: [u32; N],
    w: [f32; N],
    f: [f32; N],
}

impl<const N: usize> Ziggurat<N> {
    /// Of the density `p` with inverse `inv`, whose base strip ends at `d`,
    /// for strips of area `v` and draws below `m`.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn new(m: f64, mut d: f64, v: f64, p: fn(f64) -> f64, inv: fn(f64) -> f64) -> Self {
        let mut t = Self {
            k: [0; N],
            w: [0.0; N],
            f: [1.0; N],
        };
        let q = v / p(d);
        t.k[0] = (d / q * m) as u32;
        t.w[0] = (q / m) as f32;
        t.w[N - 1] = (d / m) as f32;
        t.f[N - 1] = p(d) as f32;
        for i in (1..N - 1).rev() {
            let next = inv(v / d + p(d));
            t.k[i + 1] = (next / d * m) as u32;
            d = next;
            t.f[i] = p(d) as f32;
            t.w[i] = (d / m) as f32;
        }
        t
    }
}

const NORMAL_END: f64 = 3.442_619_855_899;
const EXPONENTIAL_END: f64 = 7.697_117_470_131_05;

fn normal() -> &'static Ziggurat<128> {
    static T: OnceLock<Ziggurat<128>> = OnceLock::new();
    T.get_or_init(|| {
        let p = |x: f64| (-0.5 * x * x).exp();
        let inv = |y: f64| (-2.0 * y.ln()).sqrt();
        Ziggurat::new(2f64.powi(31), NORMAL_END, 9.912_563_035_262_17e-3, p, inv)
    })
}

fn exponential() -> &'static Ziggurat<256> {
    static T: OnceLock<Ziggurat<256>> = OnceLock::new();
    T.get_or_init(|| {
        let (p, inv) = (|x: f64| (-x).exp(), |y: f64| -y.ln());
        let area = 3.949_659_822_581_572e-3;
        Ziggurat::new(2f64.powi(32), EXPONENTIAL_END, area, p, inv)
    })
}

/// Go's `*rand.Rand` of `math/rand/v2` over its `PCG` source (PCG-DXSM):
/// the same numbers for the same two seeds.
///
/// ```
/// use mimir::random::Pcg;
///
/// // As `rand.New(rand.NewPCG(1, 2))` in Go.
/// let mut r = Pcg::new(1, 2);
/// assert_eq!(r.next_u64(), 0xc4f5_a586_56ee_f510);
/// assert_eq!(Pcg::new(7, 0).permutation(5).len(), 5);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pcg(u128);

impl Pcg {
    /// Go's `rand.NewPCG(seed1, seed2)`.
    #[must_use]
    pub fn new(seed1: u64, seed2: u64) -> Self {
        Self(u128::from(seed1) << 64 | u128::from(seed2))
    }

    /// The two seeds from which a generator would go on as this one.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn state(&self) -> [u64; 2] {
        [(self.0 >> 64) as u64, self.0 as u64]
    }

    /// Go's `Uint64`.
    #[allow(clippy::cast_possible_truncation)]
    pub fn next_u64(&mut self) -> u64 {
        const MUL: u128 = 2_549_297_995_355_413_924 << 64 | 4_865_540_595_714_422_341;
        const INC: u128 = 6_364_136_223_846_793_005 << 64 | 1_442_695_040_888_963_407;
        self.0 = self.0.wrapping_mul(MUL).wrapping_add(INC);
        let (mut hi, lo) = ((self.0 >> 64) as u64, self.0 as u64);
        hi ^= hi >> 32;
        hi = hi.wrapping_mul(0xDA94_2042_E4DD_58B5);
        hi ^= hi >> 48;
        hi.wrapping_mul(lo | 1)
    }

    /// Go's `Uint32`. Its `Int32` is this without the lowest bit, `>> 1`, and
    /// its `Int64` and `Int` are [`next_u64`](Self::next_u64) without the
    /// highest.
    #[allow(clippy::cast_possible_truncation)]
    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    /// Go's `IntN`, `Int64N`, `Uint64N` and their like: a number from `0..n`.
    ///
    /// # Errors
    ///
    /// [`StatError::InvalidParameter`](crate::StatError::InvalidParameter) if
    /// `n` is 0.
    pub fn below(&mut self, n: u64) -> Result<u64> {
        if n == 0 {
            return Err(invalid("below(n) needs n > 0"));
        }
        Ok(self.under(n))
    }

    #[allow(clippy::cast_possible_truncation)]
    fn under(&mut self, n: u64) -> u64 {
        if n.is_power_of_two() {
            return self.next_u64() & (n - 1);
        }
        let mut wide = u128::from(self.next_u64()) * u128::from(n);
        if (wide as u64) < n {
            let least = n.wrapping_neg() % n;
            while (wide as u64) < least {
                wide = u128::from(self.next_u64()) * u128::from(n);
            }
        }
        (wide >> 64) as u64
    }

    /// Go's `Float64`, in `[0, 1)`.
    #[allow(clippy::cast_precision_loss)]
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() & ((1 << 53) - 1)) as f64 / (1u64 << 53) as f64
    }

    /// Go's `Float32`, in `[0, 1)`.
    #[allow(clippy::cast_precision_loss)]
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u32() & ((1 << 24) - 1)) as f32 / (1u32 << 24) as f32
    }

    /// Go's `NormFloat64`, a draw of the standard normal distribution.
    #[allow(clippy::cast_possible_truncation)]
    pub fn standard_normal(&mut self) -> f64 {
        let t = normal();
        loop {
            let u = self.next_u64();
            let (j, i) = ((u as u32).cast_signed(), (u >> 32 & 0x7F) as usize);
            let x = f64::from(j) * f64::from(t.w[i]);
            if j.unsigned_abs() < t.k[i] {
                return x;
            }
            if i == 0 {
                // Beyond the base strip.
                let x = loop {
                    let x = -ln(self.next_f64()) * (1.0 / NORMAL_END);
                    let y = -ln(self.next_f64());
                    if y + y >= x * x {
                        break x;
                    }
                };
                return if j > 0 {
                    NORMAL_END + x
                } else {
                    -NORMAL_END - x
                };
            }
            if self.above(&t.f, i) < (-0.5 * x * x).exp() as f32 {
                return x;
            }
        }
    }

    /// Go's `ExpFloat64`, a draw of the exponential distribution of rate 1.
    #[allow(clippy::cast_possible_truncation)]
    pub fn standard_exponential(&mut self) -> f64 {
        let t = exponential();
        loop {
            let u = self.next_u64();
            let (j, i) = (u as u32, usize::from((u >> 32) as u8));
            let x = f64::from(j) * f64::from(t.w[i]);
            if j < t.k[i] {
                return x;
            }
            if i == 0 {
                return EXPONENTIAL_END - ln(self.next_f64());
            }
            if self.above(&t.f, i) < (-x).exp() as f32 {
                return x;
            }
        }
    }

    /// A height between those of strip `i` and the one above it.
    #[allow(clippy::cast_possible_truncation)]
    fn above(&mut self, f: &[f32], i: usize) -> f32 {
        f[i] + self.next_f64() as f32 * (f[i - 1] - f[i])
    }

    /// Go's `Shuffle` of a slice.
    #[allow(clippy::cast_possible_truncation)]
    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            items.swap(i, self.under(i as u64 + 1) as usize);
        }
    }

    /// Go's `Perm(n)`: the numbers below `n` in random order.
    #[must_use]
    pub fn permutation(&mut self, n: usize) -> Vec<usize> {
        let mut p: Vec<usize> = (0..n).collect();
        self.shuffle(&mut p);
        p
    }
}

/// Go mimir's `splitmix`, by which seeds near each other give streams that
/// have nothing in common.
pub(crate) fn scrambled(seed: u64) -> u64 {
    super::SplitMix64::new(seed).next_u64()
}

/// Seeds for the weights of layers, in the order Go mimir hands them out.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Seeds {
    /// After `nn.ManualSeed(base)`, with those taken so far.
    Manual { base: u64, taken: u64 },
    /// Of a layer with the option `nn.Seed`.
    Own(u64),
}

/// What tells seeds in the state of a generator from its numbers.
const MARK: u64 = 0x6D69_6D69_7220_676F;

impl Seeds {
    pub(super) fn next(&mut self) -> u64 {
        match self {
            Self::Manual { base, taken } => {
                *taken = taken.wrapping_add(1);
                scrambled(*base ^ scrambled(*taken))
            }
            Self::Own(seed) => {
                *seed = scrambled(*seed);
                *seed
            }
        }
    }

    /// The seed of the next mask of a dropout that was given `base`.
    pub(super) fn mask(&mut self) -> u64 {
        match self {
            Self::Manual { base, taken } => {
                *taken = taken.wrapping_add(1);
                scrambled(*base ^ *taken)
            }
            Self::Own(_) => self.next(),
        }
    }

    pub(super) fn state(self) -> [u64; 4] {
        match self {
            Self::Manual { base, taken } => [base, taken, 0, MARK],
            Self::Own(seed) => [seed, 0, 1, MARK],
        }
    }

    pub(super) fn of_state(s: [u64; 4]) -> Option<Self> {
        match s {
            [base, taken, 0, MARK] => Some(Self::Manual { base, taken }),
            [seed, 0, 1, MARK] => Some(Self::Own(seed)),
            _ => None,
        }
    }
}
