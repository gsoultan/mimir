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

//! Small functions of Go mimir: examples in a file, graphs as matrices,
//! products in 16 bits, rules for gradients and filters for speech.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use mimir::audio::whisper_mel_filters;
use mimir::data::{Dataset, MappedTensors, Stream, Targets};
use mimir::engine::Engine;
use mimir::map::Map;
use mimir::model::{Model, Recorded, Weights};
use mimir::nn::Graph;
use mimir::preprocessing::cross_validate;
use mimir::random::Rng;
use mimir::tensor::{matmul_bf16, set_matmul_bf16, Tape, Tensor, Var};
use mimir::text::learn_clip_vocab;
use mimir::Result;

#[test]
fn examples_are_read_from_a_file() {
    let path = std::env::temp_dir().join("mimir-examples.mim");
    let x: Vec<f32> = (0..3000).map(|v| v as f32 / 8.0).collect();
    let y: Vec<f32> = (0..1000).map(|v| (v % 3) as f32).collect();
    let file = Weights::new()
        .floats("x", &[1000, 3], &x)
        .and_then(|w| w.floats("y", &[1000], &y))
        .and_then(|w| w.floats("two", &[1000, 2], &x[..2000]))
        .and_then(|w| w.floats("wide", &[1000, 1, 3], &x))
        .unwrap();
    file.save(&path).unwrap();
    let map = Map::read(&path).unwrap();
    let data = MappedTensors::new(&map, "x", "y").unwrap();
    assert_eq!((data.len(), data.shape()), (1000, &[3][..]));
    assert!(!data.is_empty());
    for seed in [None, Some(4)] {
        let mut s = Stream::new(data.clone()).batch(64);
        if let Some(seed) = seed {
            s = s.shuffle(seed);
        }
        for epoch in 0..2 {
            s.start(epoch).unwrap();
            let (mut seen, mut in_order) = (vec![false; 1000], true);
            let mut at = 0;
            while let Some(b) = s.next().unwrap() {
                let Targets::Values(_, t) = b.y else { panic!() };
                for (r, t) in b.x.chunks(3).zip(t) {
                    let i = (r[0] * 8.0) as usize / 3;
                    assert_eq!(r, &x[3 * i..3 * i + 3]);
                    assert_eq!(*t, y[i]);
                    in_order &= i == at;
                    (seen[i], at) = (true, at + 1);
                }
            }
            assert!(seen.iter().all(|&s| s));
            assert_eq!(in_order, seed.is_none());
        }
    }
    let all = MappedTensors::tensors(&map, "wide", "y").unwrap();
    assert_eq!((all.len(), all.x().dims()), (1000, &[1000, 1, 3][..]));
    assert!(MappedTensors::new(&map, "x", "two").is_err());
    assert!(MappedTensors::new(&map, "x", "none").is_err());
    assert!(MappedTensors::new(&Map::from_bytes(&[1; 64]).unwrap(), "x", "y").is_err());
    drop((map, data, file));
    let _ = std::fs::remove_file(&path);
}

#[test]
fn a_graph_is_a_matrix() {
    let (from, to) = ([0, 1, 3, 2, 0], [1, 1, 1, 3, 2]);
    let graph = Graph::new(4, &from, &to).unwrap();
    assert_eq!((graph.sources(), graph.targets()), (&from[..], &to[..]));
    let mut g = Engine::new();
    let p = graph.adjacency(&mut g).unwrap();
    let x = g.data(&[1.0, 2.0, 4.0, 8.0], &[4, 1]).unwrap();
    let s = g.pattern_sum(&p, x).unwrap();
    let mut out = [0.0; 4];
    g.realize(&[s]).unwrap();
    g.read_floats(s, &mut out).unwrap();
    assert_eq!(out, [0.0, 11.0, 1.0, 4.0]);
    g.read_floats(p.degrees(), &mut out).unwrap();
    assert_eq!(out, [0.0, 3.0, 1.0, 1.0]);

    let back = g.transposed_pattern(&p).unwrap();
    assert_eq!((back.shape(), back.entries()), ((4, 4), 5));
    let s = g.pattern_sum(&back, x).unwrap();
    g.realize(&[s]).unwrap();
    g.read_floats(s, &mut out).unwrap();
    assert_eq!(out, [6.0, 2.0, 8.0, 2.0]);
}

#[test]
fn products_may_round_to_16_bits() {
    let mut rng = Rng::seed_from_u64(1);
    let mut some =
        |n: usize| -> Vec<f32> { (0..n).map(|_| rng.standard_normal() as f32).collect() };
    let (m, k, n) = (100, 90, 70);
    let (a, b) = (some(m * k), some(k * n));
    let run = || -> Vec<f32> {
        let mut t = Tape::<f32>::new();
        let a = t
            .input(&Tensor::from_vec(&[m, k], a.clone()).unwrap())
            .unwrap();
        let b = t
            .input(&Tensor::from_vec(&[k, n], b.clone()).unwrap())
            .unwrap();
        let c = t.matmul(a, b).unwrap();
        t.value(c).unwrap().data().to_vec()
    };
    let whole = run();
    let units = set_matmul_bf16(true);
    assert_eq!(matmul_bf16(), units);
    let halves = run();
    set_matmul_bf16(false);
    assert_eq!(run(), whole);
    assert_eq!(whole != halves, units);
    for (a, b) in whole.iter().zip(&halves) {
        assert!((a - b).abs() < 0.3, "{a} {b}");
    }
}

fn cube(t: &mut Tape<f32>, x: &[Var]) -> Result<Var> {
    let s = t.mul(x[0], x[0])?;
    let c = t.mul(s, x[0])?;
    t.add(c, x[1])
}

/// Ten times the gradient, and none for the second.
fn ten(t: &mut Tape<f32>, g: Var, x: &[Var], y: Var, d: &mut [Option<Var>]) -> Result<()> {
    assert_eq!(t.value(y)?.dims(), t.value(x[0])?.dims());
    let s = t.mul(x[0], x[0])?;
    let s = t.scale(s, 30.0)?;
    d[0] = Some(t.mul(g, s)?);
    Ok(())
}

#[test]
fn a_gradient_follows_its_rule() {
    let mut t = Tape::<f32>::new();
    let x = t
        .param(Tensor::from_vec(&[2], vec![1.0, -2.0]).unwrap())
        .unwrap();
    let w = t
        .param(Tensor::from_vec(&[2], vec![0.5, 0.5]).unwrap())
        .unwrap();
    for _ in 0..3 {
        t.reset();
        t.zero_grad();
        let h = t.scale(x, 2.0).unwrap();
        let y = t.with_gradient(cube, ten, &[h, w]).unwrap();
        assert_eq!(t.value(y).unwrap().data(), [8.5, -63.5]);
        let l = t.sum_all(y).unwrap();
        t.backward(l).unwrap();
        // 2 · 30 · (2x)².
        assert_eq!(t.grad(x).unwrap(), [240.0, 960.0]);
        assert!(t.grad(w).is_none_or(|g| g == [0.0, 0.0]));
    }
    // A file of it has the operations of the way there.
    let x = t
        .input(&Tensor::from_vec(&[2], vec![3.0, 1.0]).unwrap())
        .unwrap();
    let y = t.with_gradient(cube, ten, &[x, w]).unwrap();
    let f = Recorded::new().input("x", x).output("y", y).to_mim(&t);
    if let Ok(f) = f {
        let m = Model::from_map(Map::from_bytes(&f).unwrap()).unwrap();
        let mut s = m.session().unwrap();
        s.run(&[("x", mimir::model::Feed::Floats(&[3.0, 1.0], &[2]))])
            .unwrap();
        assert_eq!(s.floats("y").unwrap(), [27.5, 1.5]);
    }
}

#[test]
fn speech_filters_have_an_area_of_one() {
    let f = whisper_mel_filters(16_000, 400, 80).unwrap();
    assert_eq!(f.len(), 80 * 201);
    // librosa.filters.mel(sr=16000, n_fft=400, n_mels=80)[0, 1] and [79, 197].
    assert!((f[1] - 0.024_862_6).abs() < 1e-6, "{}", f[1]);
    for row in f.chunks(201).skip(40) {
        let area: f32 = row.iter().sum::<f32>() * 40.0;
        assert!((area - 1.0).abs() < 0.1, "{area}");
    }
    assert!(whisper_mel_filters(0, 400, 80).is_err());
    assert!(whisper_mel_filters(16_000, 1, 80).is_err());
}

#[test]
fn words_make_a_vocabulary() {
    let (tokens, merges) = learn_clip_vocab(&["low lower lowest", "low"], 518);
    assert_eq!((tokens.len(), merges.len()), (518, 4));
    assert_eq!(merges[0], "l o");
    assert_eq!(tokens[516..], ["<|startoftext|>", "<|endoftext|>"]);
}

#[test]
fn folds_hold_out_every_row_once() {
    let mut seen = [0; 23];
    let sizes = cross_validate(23, 4, 9, |learn, held| {
        assert_eq!(learn.len() + held.len(), 23);
        held.iter().for_each(|&i| seen[i] += 1);
        Ok(held.len())
    });
    assert_eq!(sizes.unwrap().iter().sum::<usize>(), 23);
    assert_eq!(seen, [1; 23]);
    assert!(cross_validate(23, 1, 9, |_, _| Ok(())).is_err());
    let none = cross_validate(23, 2, 9, |_, _| -> Result<()> {
        Err(mimir::StatError::NaNInput)
    });
    assert!(none.is_err());
}
