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

//! What the examples share: options of the form `key=value`.
#![allow(dead_code)]

use std::str::FromStr;

/// The words of the command line, and its `key=value` options.
pub struct Options {
    pub words: Vec<String>,
    pairs: Vec<(String, String)>,
}

impl Options {
    pub fn read() -> Self {
        let (mut words, mut pairs) = (Vec::new(), Vec::new());
        for arg in std::env::args().skip(1) {
            match arg.split_once('=') {
                Some((key, value)) => pairs.push((key.to_owned(), value.to_owned())),
                None => words.push(arg),
            }
        }
        Self { words, pairs }
    }

    /// The word at `i`, or an empty one.
    pub fn word(&self, i: usize) -> &str {
        self.words.get(i).map_or("", String::as_str)
    }

    /// The value of `key`, or `or` if it is not there. Ends the program if it
    /// is not such a value.
    pub fn get<T: FromStr>(&self, key: &str, or: T) -> T {
        match self.pairs.iter().rev().find(|(k, _)| k == key) {
            Some((_, v)) => v.parse().unwrap_or_else(|_| {
                eprintln!("{key}={v} is not a value that it takes");
                std::process::exit(2)
            }),
            None => or,
        }
    }
}
