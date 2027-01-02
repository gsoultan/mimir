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

//! Goes on with a text, with a language model of a `.mim` file, such as Llama
//! 3.2, `SmolLM2` or Qwen converted from GGUF by `mimir-model`'s `mim-import`.
//! The weights stay in the types of the file, quantized ones too.
//!
//! ```text
//! cargo run --release --example llama -- MODEL.mim "The capital of France is"
//!     [tokens=128] [context=4096] [temperature=0] [top_k=40] [top_p=0.95] [seed=1]
//! ```
//!
//! A prompt of an instruction model has the marks of its turns in it, such as
//! `<|eot_id|>`, and the answer ends where its turn does.

mod common;

use common::Options;
use mimir::llm::{Pretrained, Sampler, Tokenizer};
use std::io::Write;
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let o = Options::read();
    let [path, prompt] = &o.words[..] else {
        println!("llama MODEL.mim PROMPT [key=value]...");
        return Ok(());
    };
    let mut model = Pretrained::open(path)?;
    let words = Tokenizer::from_metadata(model.file()?.metadata()?)?;
    let prompt = words.encode(prompt, true);
    let most: usize = o.get("tokens", 128);
    model.start((prompt.len() + most).min(o.get("context", 4096)))?;
    let mut pick = Sampler::new(
        o.get("temperature", 0.0),
        o.get("top_k", 40),
        o.get("top_p", 0.95),
        o.get("seed", 1),
    )?;
    let mut out = std::io::stdout().lock();
    out.write_all(words.decode(&prompt).as_bytes())?;
    let (clock, mut first, mut count) = (Instant::now(), None, 0);
    let mut bytes = Vec::new();
    model.stream(&prompt, most, &mut pick, |token| {
        first.get_or_insert_with(|| clock.elapsed());
        count += 1;
        bytes.clear();
        words.piece_into(token, &mut bytes);
        let shown = out.write_all(&bytes).and_then(|()| out.flush());
        shown.is_ok() && !words.ends(token)
    })?;
    let read = first.unwrap_or_default();
    let wrote = (clock.elapsed() - read).as_secs_f64();
    let rate = |n: usize, s: f64| if s > 0.0 { n as f64 / s } else { 0.0 };
    eprintln!(
        "\nread {} tokens at {:.1} a second, wrote {count} at {:.1} a second",
        prompt.len(),
        rate(prompt.len(), read.as_secs_f64()),
        rate(count.max(1) - 1, wrote)
    );
    Ok(())
}
