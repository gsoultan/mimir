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

//! Language models against llama.cpp's tokens and a NumPy implementation's
//! logits, on the two small models of Go mimir's `examples/llama`.
#![allow(clippy::cast_possible_truncation)]

use mim::{Metadata, Value};
use mimir::llm::{Pretrained, Sampler, Tokenizer};
use mimir::StatError;
use std::error::Error;

type Done = Result<(), Box<dyn Error>>;

fn open(name: &str) -> Result<(Pretrained, Tokenizer), Box<dyn Error>> {
    let model = Pretrained::open(format!("testdata/llama/{name}.mim"))?;
    let words = Tokenizer::from_metadata(model.file()?.metadata()?)?;
    Ok((model, words))
}

/// Texts, and the tokens that llama.cpp makes of them with the vocabularies
/// of `spm.mim` and `bpe.mim`.
#[rustfmt::skip]
const ENCODINGS: [(&str, &[u32], &[u32]); 22] = [
    ( "Hello world", &[1, 305, 307], &[285, 270, 266], ),
    ( " Hello world!", &[1, 259, 305, 307, 287], &[285, 272, 266, 33], ),
    ( "Hello, world! What is this?", &[1, 305, 285, 307, 287, 324, 267, 313, 310, 312, 66], &[285, 270, 44, 266, 33, 32, 87, 104, 283, 275, 277, 63], ),
    ( "the theater in the hall is what it is", &[1, 294, 294, 313, 296, 315, 294, 259, 267, 262, 301, 310, 322, 318, 310], &[285, 116, 257, 258, 283, 261, 32, 260, 258, 32, 104, 97, 268, 275, 262, 104, 283, 32, 105, 116, 275], ),
    ( "  leading and trailing spaces  ", &[1, 259, 259, 259, 269, 260, 262, 270, 320, 297, 265, 270, 292, 268, 262, 264, 269, 320, 259, 266, 278, 262, 274, 319, 259, 259], &[285, 32, 32, 108, 101, 97, 100, 260, 103, 259, 110, 100, 256, 114, 97, 105, 108, 260, 103, 32, 115, 112, 97, 99, 101, 115, 281], ),
    ( "line one\nline two\n\nthree", &[1, 259, 269, 295, 260, 259, 298, 260, 13, 269, 295, 260, 292, 272, 263, 13, 13, 261, 267, 268, 260, 260], &[285, 108, 260, 101, 32, 284, 101, 10, 108, 260, 101, 256, 119, 111, 280, 116, 104, 114, 101, 101], ),
    ( "tabs\tand\nnewlines \n ", &[1, 292, 262, 279, 266, 12, 316, 270, 13, 265, 260, 272, 269, 295, 319, 259, 13, 259], &[285, 116, 97, 98, 115, 9, 97, 110, 100, 10, 110, 101, 119, 108, 260, 101, 115, 32, 10, 32], ),
    ( "numbers 1 12 123 1234 12345", &[1, 259, 265, 271, 273, 279, 296, 266, 259, 289, 259, 289, 290, 259, 289, 290, 291, 259, 289, 290, 291, 55, 259, 289, 290, 291, 55, 56], &[285, 110, 117, 109, 98, 261, 115, 32, 49, 32, 278, 32, 279, 32, 279, 52, 32, 279, 52, 53], ),
    ( "it's what they're doing, I'll see; we'd've", &[1, 318, 288, 266, 322, 294, 276, 288, 268, 260, 259, 270, 263, 320, 285, 259, 76, 288, 301, 259, 266, 260, 260, 62, 299, 260, 288, 270, 288, 281, 260], &[285, 105, 116, 282, 262, 104, 283, 258, 121, 39, 114, 101, 32, 100, 111, 260, 103, 44, 32, 73, 39, 268, 32, 115, 101, 101, 59, 262, 101, 39, 100, 39, 118, 101], ),
    ( "CAPS'LL AND 'S 'Re", &[1, 259, 70, 68, 83, 86, 288, 79, 79, 259, 68, 81, 71, 259, 288, 86, 259, 288, 85, 260], &[285, 67, 65, 80, 83, 39, 76, 76, 32, 65, 78, 68, 32, 39, 83, 32, 39, 82, 101], ),
    ( "Äpfel und Bäume — naïve café", &[1, 259, 198, 135, 278, 277, 260, 269, 259, 271, 265, 270, 259, 69, 198, 167, 271, 273, 260, 259, 229, 131, 151, 259, 265, 262, 198, 178, 281, 260, 259, 274, 262, 277, 198, 172], &[285, 195, 132, 112, 102, 101, 108, 32, 117, 110, 100, 32, 66, 195, 164, 117, 109, 101, 32, 226, 128, 148, 32, 110, 97, 195, 175, 118, 101, 32, 99, 97, 102, 195, 169], ),
    ( "你好，世界", &[1, 259, 231, 192, 163, 232, 168, 192, 242, 191, 143, 231, 187, 153, 234, 152, 143], &[285, 228, 189, 160, 229, 165, 189, 239, 188, 140, 228, 184, 150, 231, 149, 140], ),
    ( "emoji 🦙 llama", &[1, 259, 260, 273, 263, 109, 264, 259, 243, 162, 169, 156, 259, 301, 262, 273, 262], &[285, 101, 109, 111, 106, 105, 32, 240, 159, 166, 153, 32, 268, 97, 109, 97], ),
    ( "<|user|>Hello<|end|> world", &[1, 327, 305, 328, 259, 307], &[285, 60, 124, 117, 115, 261, 124, 62, 270, 60, 124, 101, 110, 100, 124, 62, 266], ),
    ( "<|eot_id|><|begin_of_text|>Hello", &[1, 259, 63, 127, 260, 263, 261, 98, 264, 270, 127, 65, 63, 127, 279, 260, 275, 295, 98, 263, 277, 98, 261, 260, 123, 261, 127, 65, 282, 260, 301, 263], &[285, 287, 285, 270], ),
    ( "<s>the</s>", &[1, 1, 294, 2], &[285, 60, 115, 62, 116, 257, 60, 47, 115, 62], ),
    ( "<unk>x", &[1, 0, 259, 123], &[285, 60, 117, 110, 107, 62, 120], ),
    ( "x<|end|>", &[1, 259, 123, 328], &[285, 120, 60, 124, 101, 110, 100, 124, 62], ),
    ( "   ", &[1, 259, 259, 259, 259], &[285, 281, 32], ),
    ( "!!!...???", &[1, 259, 287, 287, 287, 286, 286, 286, 66, 66, 66], &[285, 33, 33, 33, 46, 46, 46, 63, 63, 63], ),
    ( "a  b   c\r\n\r\nd", &[1, 297, 259, 259, 279, 259, 259, 259, 274, 16, 13, 16, 13, 270], &[285, 97, 32, 32, 98, 281, 32, 99, 13, 10, 13, 10, 100], ),
    ( "", &[1], &[285], ),
];

#[test]
fn tokens_match_llama_cpp() -> Done {
    let (_, spm) = open("spm")?;
    let (_, bpe) = open("bpe")?;
    for (text, a, b) in ENCODINGS {
        assert_eq!(spm.encode(text, true), a, "{text:?}");
        assert_eq!(bpe.encode(text, true), b, "{text:?}");
        // Control tokens stand for no text, and SentencePiece puts a space
        // before one.
        if !text.contains("<|eot_id|>") {
            assert_eq!(bpe.decode(&b[1..]), text);
        }
        if !text.contains('<') && !text.is_empty() {
            assert_eq!(spm.decode(&a[1..]), format!(" {text}"));
        }
    }
    assert!(bpe.ends(287) && bpe.ends(286) && !bpe.ends(285) && spm.ends(2) && spm.ends(328));
    assert_eq!(
        (bpe.first(), spm.first(), spm.last()),
        (Some(285), Some(1), Some(2))
    );
    Ok(())
}

/// A vocabulary's metadata with one of its entries another.
fn with(key: &str, value: Value) -> Result<Result<Tokenizer, StatError>, Box<dyn Error>> {
    let (model, _) = open("bpe")?;
    let mut md: Metadata = model.file()?.metadata()?.to_owned();
    md.insert(key, value);
    let bytes = md.encode()?;
    Ok(Tokenizer::from_metadata(mim::MetadataView::parse(&bytes)?))
}

#[test]
fn damaged_and_unknown_vocabularies_are_errors() -> Done {
    let of = |key: &str| format!("tokenizer.ggml.{key}");
    let word = Value::String("wordpiece".into());
    for key in ["model", "pre"] {
        let got = with(&of(key), word.clone())?;
        assert!(matches!(got, Err(StatError::Unsupported(_))), "{key}");
    }
    for (key, value) in [
        ("tokens", Value::Strings(Vec::new())),
        ("tokens", Value::Strings(vec!["a".repeat(2000)])),
        ("token_type", Value::Ints(vec![1; 3])),
        ("bos_token_id", Value::Uint(1 << 40)),
        ("eos_token_id", Value::Int(-1)),
        ("model", Value::String("llama".into())),
    ] {
        let got = with(&of(key), value)?;
        assert!(matches!(got, Err(StatError::BadModel(_))), "{key}");
    }
    Ok(())
}

/// The reference logits of a model's prompt, by position.
fn reference(name: &str) -> Result<(Vec<u32>, Vec<f32>), Box<dyn Error>> {
    let bytes = std::fs::read(format!("testdata/llama/{name}.logits.mim"))?;
    let file = mim::File::parse(&bytes)?;
    let (mut tokens, mut logits) = (Vec::new(), Vec::new());
    for t in file.tensors() {
        let words = file.tensor_data(&t).as_chunks::<4>().0.iter();
        if t.name == "tokens" {
            tokens = words.map(|b| u32::from_le_bytes(*b)).collect();
        } else {
            logits = words.map(|b| f32::from_le_bytes(*b)).collect();
        }
    }
    Ok((tokens, logits))
}

fn best(v: &[f32]) -> usize {
    (0..v.len()).fold(0, |b, i| if v[i] > v[b] { i } else { b })
}

/// `spm.mim` has grouped-query attention, a scaled rotary embedding, an
/// output matrix of its own, and weights of `Q8_0`, F16, BF16 and F32;
/// `bpe.mim` has four query heads to one key head, Llama 3.1's frequency
/// factors, tied embeddings, and weights of `Q4_K` and `Q6_K`. Products with
/// quantized weights round activations too, as llama.cpp's do, which moves
/// its own logits by up to 0.5% and 2.5% of the largest.
#[test]
fn logits_match_numpy() -> Done {
    for (name, tol) in [("spm", 0.02), ("bpe", 0.04)] {
        let (mut model, _) = open(name)?;
        let (tokens, want) = reference(name)?;
        let n = model.config().vocab;
        assert_eq!(want.len(), tokens.len() * n);
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        let mut all = Vec::new();
        model.start(tokens.len())?;
        model.feed_all(&tokens, &mut all)?;
        let mut one = Vec::new();
        model.rewind(0)?;
        for &t in &tokens {
            one.extend_from_slice(model.feed(&[t])?);
        }
        let off = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max)
                / scale
        };
        assert!(off(&all, &want) < tol, "{name}: {}", off(&all, &want));
        assert!(off(&one, &all) < 1e-4, "{name}: {}", off(&one, &all));
        for (a, b) in all.chunks(n).zip(want.chunks(n)) {
            let (i, j) = (best(a), best(b));
            assert!(i == j || (b[i] - b[j]).abs() <= tol * scale, "{name}");
        }
    }
    Ok(())
}

#[test]
fn text_goes_in_and_out() -> Done {
    let (mut model, words) = open("bpe")?;
    let prompt = words.encode("Hello world", true);
    model.start(prompt.len() + 8)?;
    let mut greedy = Sampler::greedy();
    let mut out = Vec::new();
    model.stream(&prompt, 8, &mut greedy, |t| {
        out.push(t);
        true
    })?;
    assert_eq!(out.len(), 8);
    // It ends after the token that it is told to.
    let (stop, mut short) = (out[3], Vec::new());
    model.rewind(0)?;
    model.generate(&prompt, 8, &mut greedy, Some(stop), &mut short)?;
    let end = out.iter().position(|&t| t == stop).map_or(0, |i| i + 1);
    assert_eq!(short, out[..end]);
    let mut all = Vec::new();
    model.rewind(0)?;
    model.feed_all(&[&prompt[..], &out[..]].concat(), &mut all)?;
    let n = words.len();
    for (i, &t) in out.iter().enumerate() {
        let at = prompt.len() - 1 + i;
        assert_eq!(best(&all[at * n..(at + 1) * n]), t as usize);
    }
    assert!(!words.decode(&out).is_empty());
    Ok(())
}
