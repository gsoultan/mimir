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

//! Models of `.mim` files: the format's own conformance corpus, its
//! composites against references in `f64`, and exported networks against
//! what PyTorch, ONNX Runtime and the format's reference executor gave.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use mim::DType as Type;
use mimir::map::Map;
use mimir::model::{Feed, Model, Session};
use mimir::StatError;

fn path(name: &str) -> String {
    format!("{}/tests/fixtures/mim/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn is_float(t: Type) -> bool {
    matches!(
        t,
        Type::F32 | Type::F16 | Type::BF16 | Type::F64 | Type::F8_E4M3 | Type::F8_E5M2
    )
}

/// The values of a tensor as `f64`, which holds all of these types.
fn values(f: &mim::File<'_>, name: &str) -> Vec<f64> {
    let t = f.tensor(name).unwrap_or_else(|| panic!("no tensor {name}"));
    let b = f.tensor_data(&t);
    let n = b.len() / (t.shape.elems() as usize).max(1);
    b.chunks(n.max(1))
        .map(|c| {
            let mut w = [0; 8];
            w[..c.len()].copy_from_slice(c);
            let u = u64::from_le_bytes(w);
            match t.dtype {
                Type::F64 => f64::from_bits(u),
                Type::F32 => f64::from(f32::from_bits(u as u32)),
                Type::F16 => f64::from(mim::f16_to_f32(u as u16)),
                Type::BF16 => f64::from(mim::bf16_to_f32(u as u16)),
                Type::F8_E4M3 => f64::from(mim::f8_e4m3_to_f32(u as u8)),
                Type::F8_E5M2 => f64::from(mim::f8_e5m2_to_f32(u as u8)),
                Type::I8 => f64::from((u as u8).cast_signed()),
                Type::I16 => f64::from((u as u16).cast_signed()),
                Type::I32 => f64::from((u as u32).cast_signed()),
                Type::I64 => u.cast_signed() as f64,
                _ => u as f64,
            }
        })
        .collect()
}

fn output(s: &Session, name: &str, of: Type) -> Vec<f64> {
    if is_float(of) {
        let v = s.floats(name).unwrap();
        return v.iter().map(|&v| f64::from(v)).collect();
    }
    let mut v = vec![0; s.shape(name).unwrap().numel()];
    s.ints(name, &mut v).unwrap();
    v.into_iter()
        .map(|v| {
            if of == Type::U32 {
                f64::from(v.cast_unsigned())
            } else {
                f64::from(v)
            }
        })
        .collect()
}

/// The distance between the numbers of type `of` at the size of `x`.
fn ulp(of: Type, x: f64) -> f64 {
    let (p, least) = match of {
        Type::F16 => (11, -14),
        Type::BF16 => (8, -126),
        Type::F8_E4M3 => (4, -6),
        Type::F8_E5M2 => (3, -14),
        _ => (24, -126),
    };
    let e = if x == 0.0 {
        least
    } else {
        (((x.abs().to_bits() >> 52) as i32) - 1023).max(least)
    };
    2f64.powi(e - p + 1)
}

fn same(a: f64, b: f64) -> bool {
    a.is_nan() && b.is_nan() || a.to_bits() == b.to_bits()
}

/// Runs a file whose outputs are named after the way to check them.
fn corpus(name: &str) -> usize {
    let bytes = std::fs::read(path(name)).unwrap();
    let f = mim::File::parse(&bytes).unwrap();
    let model = Model::open(path(name)).unwrap();
    let mut s = model.session().unwrap();
    s.run(&[]).unwrap();
    // And once more, from the recording.
    s.run(&[]).unwrap();
    let mut wrong = Vec::new();
    for o in model.outputs() {
        let part: Vec<&str> = o.name.split('|').collect();
        let (id, kind, n, most) = (part[0], part[1], part[2], part[3]);
        let n: f64 = n.parse().unwrap_or(0.0);
        let most: f64 = most.parse().unwrap();
        let want = values(&f, &format!("{id}/want"));
        let got = output(&s, &o.name, o.dtype);
        let extra = |what: &str| {
            let name = format!("{id}/{what}");
            f.tensor(&name).map(|_| values(&f, &name))
        };
        let skip = extra("skip").unwrap_or_default();
        let (at, bound) = (extra("ref"), extra("bound"));
        let largest = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let shape = s.shape(&o.name).unwrap();
        assert_eq!(shape.numel(), want.len(), "{}", o.name);
        let mut worst = None;
        for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
            if skip.contains(&(i as f64)) {
                continue;
            }
            let special = !w.is_finite();
            let ok = match kind {
                "bits" | "exact" => same(g, w),
                "ulp" | "rel" if special => same(g, w),
                "ulp" => (g - w).abs() <= n * ulp(o.dtype, w),
                "rel" => (g - w).abs() <= n * largest + 0.51 * ulp(o.dtype, w),
                "tol" => {
                    let (r, b) = (at.as_ref().unwrap()[i], bound.as_ref().unwrap()[i]);
                    (if r.is_finite() {
                        (g - r).abs() <= b
                    } else {
                        same(g, r)
                    }) && !(most > 0.0 && g.abs() > most)
                }
                k => panic!("check {k}"),
            };
            if !ok && worst.is_none() {
                worst = Some((i, g, w, (g - w).abs() / largest));
            }
        }
        if let Some(w) = worst {
            wrong.push(format!("{} at {w:?}", o.name));
        }
    }
    let n = model.outputs().len();
    assert!(
        wrong.is_empty(),
        "{} of {n}:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
    n
}

#[test]
fn primitives_conform() {
    assert_eq!(corpus("primitives.mim"), 1028);
}

#[test]
fn composites_conform() {
    assert!(corpus("composites.mim") > 200);
}

/// The exported networks, run after run in one session, so that variables
/// carry over.
#[test]
fn exported_models() {
    let bytes = std::fs::read(path("runs.mim")).unwrap();
    let f = mim::File::parse(&bytes).unwrap();
    let names: Vec<&str> = f.tensors().map(|t| t.name).collect();
    let mut at = 0;
    let mut open: Option<(String, Session)> = None;
    while at < names.len() {
        let key: Vec<&str> = names[at].splitn(3, '|').collect();
        let of = format!("{}|{}|", key[0], key[1]);
        let end = at
            + names[at..]
                .iter()
                .take_while(|n| n.starts_with(&of))
                .count();
        if open.as_ref().is_none_or(|o| o.0 != key[0]) {
            let m = Model::from_map(Map::read(path(key[0])).unwrap()).unwrap();
            open = Some((key[0].to_owned(), m.session().unwrap()));
        }
        let s = &mut open.as_mut().unwrap().1;
        let mut ins = Vec::new();
        for n in names[at..end].iter().filter(|n| n.contains("|in|")) {
            let t = f.tensor(n).unwrap();
            let shape: Vec<usize> = t.shape.dims().iter().map(|&d| d as usize).collect();
            let v = values(&f, n);
            let name = n.rsplit('|').next().unwrap();
            let fl: Vec<f32> = v.iter().map(|&v| v as f32).collect();
            let i: Vec<i32> = v.iter().map(|&v| v as i32).collect();
            ins.push((name, is_float(t.dtype), fl, i, shape));
        }
        let feeds: Vec<(&str, Feed<'_>)> = ins
            .iter()
            .map(|(n, float, f, i, s)| {
                (
                    *n,
                    if *float {
                        Feed::Floats(f, s)
                    } else {
                        Feed::Ints(i, s)
                    },
                )
            })
            .collect();
        s.run(&feeds).unwrap();
        for n in names[at..end].iter().filter(|n| n.contains("|out|")) {
            let t = f.tensor(n).unwrap();
            let want = values(&f, n);
            let mut part = n.rsplit('|');
            let name = part.next().unwrap();
            let tol: f64 = part.next().unwrap().parse().unwrap();
            let got = output(s, name, t.dtype);
            assert_eq!(got.len(), want.len(), "{n}");
            let largest = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let off = got.iter().zip(&want).map(|(g, w)| (g - w).abs());
            let off = off.fold(0.0, f64::max) / largest.max(1e-30);
            println!("{n}: {off:e}");
            assert!(
                off <= tol.max(if tol == 0.0 { 1e-7 } else { 0.0 }),
                "{n}: {off}"
            );
        }
        at = end;
    }
}

#[test]
fn wrong_inputs_are_errors() {
    let m = Model::open(path("torch-tiny-gpt.mim")).unwrap();
    let mut s = m.session().unwrap();
    let name = m.inputs()[0].name.clone();
    assert!(matches!(
        s.run(&[]),
        Err(StatError::DimensionMismatch { .. })
    ));
    let bad = [("nothing", Feed::Ints(&[1], &[1, 1]))];
    assert!(matches!(s.run(&bad), Err(StatError::InvalidParameter(_))));
    let bad = [(name.as_str(), Feed::Floats(&[1.0], &[1, 1]))];
    assert!(matches!(s.run(&bad), Err(StatError::InvalidParameter(_))));
    let bad = [(name.as_str(), Feed::Ints(&[1, 2], &[1, 3]))];
    assert!(matches!(
        s.run(&bad),
        Err(StatError::DimensionMismatch { .. })
    ));
    let good = [(name.as_str(), Feed::Ints(&[1, 2, 3], &[1, 3]))];
    s.run(&good).unwrap();
    assert!(s.floats("nothing").is_err());
}

/// The float32s of base64 text.
fn decode(text: &str) -> Vec<f32> {
    let (mut bytes, mut word, mut bits) = (Vec::new(), 0u32, 0);
    for c in text.bytes() {
        let six = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => continue,
        };
        word = word << 6 | u32::from(six);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            bytes.push((word >> bits) as u8);
        }
    }
    let words = bytes.as_chunks::<4>().0.iter();
    words.map(|b| f32::from_le_bytes(*b)).collect()
}

/// A small Llama of `Q4_K` and `Q6_K` weights that keeps its keys and values
/// in the file's variables: against an oracle in `f64`, with the cache in half
/// precision, and with activations rounded to eight bits as llama.cpp does,
/// which moves the logits about as far as llama.cpp's own.
#[test]
fn a_quantized_llama_answers_as_its_oracle() {
    let dir = format!("{}/testdata/llama", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(format!("{dir}/expected.json")).unwrap();
    let field = |name: &str| {
        let (_, rest) = text.split_once(&format!("\"{name}\":")).unwrap();
        rest.trim_start()
    };
    let list = |name: &str| field(name)[1..].split_once(']').unwrap().0;
    let ids = |name: &str| -> Vec<i32> {
        let words = list(name).split(',');
        words.map(|w| w.trim().parse().unwrap()).collect()
    };
    let (prompt, greedy) = (ids("prompt_ids"), ids("greedy"));
    let first = decode(field("prompt_logits")[1..].split_once('"').unwrap().0);
    let steps: Vec<Vec<f32>> = list("greedy_logits").split(',').map(decode).collect();
    let far = field("llama_cpp_max_diff");
    let far: f32 = far[..far.find([',', '\n', '}']).unwrap()]
        .trim()
        .parse()
        .unwrap();
    let vocab = first.len() / prompt.len();
    assert_eq!((greedy.len(), steps.len(), vocab), (8, 8, 441));
    let best = |v: &[f32]| (0..v.len()).fold(0, |b, i| if v[i] > v[b] { i } else { b });
    for (name, rounded) in [("f16-cache", false), ("a8", true)] {
        let model = Model::open(format!("{dir}/tiny-q4km-{name}.mim")).unwrap();
        let mut s = model.session().unwrap();
        let mut step = |tokens: &[i32], at: usize| -> Vec<f32> {
            let n = tokens.len();
            let places: Vec<i32> = (at..at + n).map(|i| i32::try_from(i).unwrap()).collect();
            let shape = [1, n];
            s.run(&[
                ("tokens", Feed::Ints(tokens, &shape)),
                ("positions", Feed::Ints(&places, &shape)),
            ])
            .unwrap();
            s.floats("logits").unwrap().to_vec()
        };
        let near = |got: &[f32], want: &[f32]| {
            assert_eq!(got.len(), want.len());
            let most = want.iter().fold(0f32, |m, v| m.max(v.abs()));
            let limit = if rounded { 1.5 * far } else { 1e-3 * most };
            let off = got.iter().zip(want).map(|(a, b)| (a - b).abs());
            let off = off.fold(0f32, f32::max);
            assert!(off <= limit, "{name}: {off}, at most {limit}");
        };
        let mut logits = step(&prompt, 0);
        near(&logits, &first);
        for (i, (&token, want)) in greedy.iter().zip(&steps).enumerate() {
            let last = &logits[logits.len() - vocab..];
            near(last, want);
            assert!(rounded || best(last) == token as usize, "{name}, step {i}");
            logits = step(&[token], prompt.len() + i);
        }
    }
}
