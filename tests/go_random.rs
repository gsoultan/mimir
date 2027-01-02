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

//! The numbers of Go's `math/rand/v2` and of Go mimir's layers, from
//! `tests/fixtures/go_random.txt`, which Go wrote: a name and the bits of
//! each number.
#![allow(clippy::unwrap_used, clippy::panic)]

use mimir::nn::{
    Conv1dLayer, Conv2dLayer, Conv3dLayer, ConvTranspose1dLayer, ConvTranspose2dLayer,
    DecoderBlock, Dropout, Embedding, FeedForward, GatConv, GcnConv, Linear, Lora, Module,
    MultiheadAttention, Recurrent, RecurrentSpec, RotaryEmbedding, SageConv, TransformerBlock,
};
use mimir::random::{Pcg, Rng};
use mimir::tensor::{Conv1d, Conv2d, Conv3d, Tape, Tensor, Var};
use std::collections::HashMap;

fn from_go() -> HashMap<&'static str, Vec<u64>> {
    let lines = include_str!("fixtures/go_random.txt").lines();
    lines
        .map(|l| {
            let mut words = l.split(' ');
            let name = words.next().unwrap();
            let bits = words.map(|w| u64::from_str_radix(w, 16).unwrap());
            (name, bits.collect())
        })
        .collect()
}

#[test]
fn a_pcg_draws_what_it_drew_in_go() {
    for (name, want) in from_go().iter().filter(|(n, _)| n.starts_with("pcg")) {
        let seed: u64 = name[4..].parse().unwrap();
        let second = [(1, 2), (0, 0)].iter().find(|s| s.0 == seed);
        let mut r = Pcg::new(seed, second.map_or(0x6b6d_6561_6e73, |s| s.1));
        let mut got: Vec<u64> = (0..4).map(|_| r.next_u64()).collect();
        got.push(u64::from(r.next_u32()));
        for n in [1, 7, 8, 1 << 40, (1 << 63) + 5, 10, 3_000_000_000] {
            got.push(r.below(n).unwrap());
        }
        for _ in 0..3 {
            got.push(r.next_f64().to_bits());
            got.push(u64::from(r.next_f32().to_bits()));
        }
        let [mut n, mut e] = [0u64; 2];
        for _ in 0..20_000 {
            n = n
                .wrapping_mul(31)
                .wrapping_add(r.standard_normal().to_bits());
            e = e
                .wrapping_mul(31)
                .wrapping_add(r.standard_exponential().to_bits());
        }
        got.extend([n, e]);
        got.extend(r.permutation(12).iter().map(|&i| i as u64));
        let [a, b] = r.state();
        assert_eq!(Pcg::new(a, b).next_u64(), *want.last().unwrap());
        got.push(r.next_u64());
        assert_eq!(&got, want, "{name}");
        assert!(r.below(0).is_err());
    }
}

/// The values of a parameter, or of the weights of a product as Go has them.
fn bits(tape: &Tape<f32>, v: Var, turned: bool) -> Vec<u64> {
    let t = tape.value(v).unwrap();
    let (d, n) = (t.data(), t.dims()[0]);
    let at = |i: usize| match turned {
        true => d[i % n * (d.len() / n) + i / n],
        false => d[i],
    };
    (0..d.len()).map(|i| u64::from(at(i).to_bits())).collect()
}

/// The three projections one after another.
fn joined(tape: &Tape<f32>, all: [&Linear; 3]) -> [Vec<u64>; 2] {
    let w = all.iter().flat_map(|l| bits(tape, l.weight, true));
    let b = all.iter().filter_map(|l| l.bias);
    [w.collect(), b.flat_map(|b| bits(tape, b, false)).collect()]
}

#[test]
fn layers_start_with_the_weights_they_had_in_go() {
    let want = from_go();
    let same = |name: &str, got: &[u64]| assert_eq!(&want[name], got, "{name}");
    let (rand, randn) = (Tensor::<f32>::rand_seeded, Tensor::<f32>::randn_seeded);
    for (name, t) in [("rand", rand(5, &[3, 7])), ("randn", randn(5, &[3, 7]))] {
        let t = t.unwrap();
        let got: Vec<u64> = t.data().iter().map(|v| u64::from(v.to_bits())).collect();
        same(name, &got);
    }

    let (mut tape, mut rng) = (Tape::<f32>::new(), Rng::manual_seed(7));
    let (tape, rng) = (&mut tape, &mut rng);
    let linear = |tape: &Tape<f32>, name: &str, l: &Linear| {
        same(&format!("{name}.0"), &bits(tape, l.weight, true));
        if let Some(b) = l.bias {
            same(&format!("{name}.1"), &bits(tape, b, false));
        }
    };
    let l = Linear::new(tape, 3, 4, rng).unwrap();
    linear(tape, "linear", &l);
    let own = &mut Rng::layer_seed(99);
    let l = Linear::with_bias(tape, 2, 3, false, own).unwrap();
    linear(tape, "own", &l);
    let own = &mut Rng::layer_seed(99);
    let l = Linear::new(tape, 2, 2, own).unwrap();
    linear(tape, "own2", &l);

    let pair = |tape: &Tape<f32>, name: &str, w: Var, b: Option<Var>| {
        same(&format!("{name}.0"), &bits(tape, w, false));
        same(&format!("{name}.1"), &bits(tape, b.unwrap(), false));
    };
    let c = Conv1dLayer::with_spec(tape, 2, 3, 2, Conv1d::new(1, 0), true, rng).unwrap();
    pair(tape, "conv1d", c.weight, c.bias);
    let spec = Conv2d {
        groups: 2,
        ..Conv2d::new(1, 0)
    };
    let c = Conv2dLayer::with_spec(tape, 4, 2, (3, 3), spec, true, rng).unwrap();
    pair(tape, "conv2d", c.weight, c.bias);
    let c = Conv3dLayer::with_spec(tape, 1, 2, (2, 2, 2), Conv3d::new(1, 0), true, rng).unwrap();
    pair(tape, "conv3d", c.weight, c.bias);
    let c = ConvTranspose2dLayer::new(tape, 2, 3, 2, 1, rng).unwrap();
    pair(tape, "turned2d", c.weight, c.bias);
    let c = ConvTranspose1dLayer::new(tape, 2, 3, 2, 1, rng).unwrap();
    pair(tape, "turned1d", c.weight, c.bias);
    let e = Embedding::new(tape, 3, 5, rng).unwrap();
    same("embedding.0", &bits(tape, e.weight, false));

    let spec = RecurrentSpec {
        layers: 2,
        bidirectional: true,
        ..RecurrentSpec::default()
    };
    for (name, cell) in [
        ("rnn", mimir::nn::Cell::Rnn),
        ("lstm", mimir::nn::Cell::Lstm),
        ("gru", mimir::nn::Cell::Gru),
    ] {
        let r = Recurrent::with_spec(tape, cell, 2, 3, spec, rng).unwrap();
        for (i, v) in Module::<f32>::params(&r).into_iter().enumerate() {
            let turned = i % 4 < 2;
            same(
                &format!("{name}.{}.{}", i / 4, i % 4),
                &bits(tape, v, turned),
            );
        }
    }

    let g = GcnConv::new(tape, 3, 2, rng).unwrap();
    same("gcn.0", &bits(tape, g.weight, true));
    let s = SageConv::new(tape, 3, 2, rng).unwrap();
    linear(tape, "sage", &s.neighbors);
    same("sage.2", &bits(tape, s.root.weight, true));
    let a = GatConv::new(tape, 3, 2, 2, true, rng).unwrap();
    same("gat.0", &bits(tape, a.weight, true));
    same("gat.1", &bits(tape, a.att_src, false));
    same("gat.2", &bits(tape, a.att_dst, false));
    let base = Linear::new(tape, 3, 2, rng).unwrap();
    same("lora.0", &bits(tape, base.weight, true));
    let l = Lora::new(tape, base, 2, 4.0, rng).unwrap();
    same("lora.1", &bits(tape, l.a, true));

    let m = MultiheadAttention::new(tape, 4, 2, rng).unwrap();
    let [w, b] = joined(tape, [&m.q, &m.k, &m.v]);
    same("attention.0", &w);
    same("attention.1", &b);
    same("attention.2", &bits(tape, m.out.weight, true));
    same("attention.3", &bits(tape, m.out.bias.unwrap(), false));

    let b = DecoderBlock::gpt2(tape, 4, 2, rng).unwrap();
    let [w, bias] = joined(tape, [&b.attn.q, &b.attn.k, &b.attn.v]);
    same("gpt2.0", &w);
    same("gpt2.1", &bias);
    let FeedForward::Plain(m) = &b.ff else {
        panic!("GPT-2 has a plain feed-forward layer");
    };
    for (i, l) in [&b.attn.out, &m.up, &m.down].into_iter().enumerate() {
        same(&format!("gpt2.{}", 2 * i + 2), &bits(tape, l.weight, true));
        same(
            &format!("gpt2.{}", 2 * i + 3),
            &bits(tape, l.bias.unwrap(), false),
        );
    }
    let rope = RotaryEmbedding::new(2, 10_000.0).unwrap();
    let b = DecoderBlock::llama(tape, 8, 4, 2, 6, rope, 1e-5, rng).unwrap();
    same(
        "llama.0",
        &joined(tape, [&b.attn.q, &b.attn.k, &b.attn.v])[0],
    );
    let FeedForward::Gated(m) = &b.ff else {
        panic!("Llama has a gated feed-forward layer");
    };
    let rest = [&b.attn.out, &m.gate, &m.up, &m.down];
    for (i, l) in rest.into_iter().enumerate() {
        same(&format!("llama.{}", i + 1), &bits(tape, l.weight, true));
    }

    let e = TransformerBlock::new(tape, 4, 2, 3, rng).unwrap();
    same(
        "encoder.0",
        &joined(tape, [&e.attn.q, &e.attn.k, &e.attn.v])[0],
    );
    same("encoder.1", &bits(tape, e.attn.out.weight, true));
    for (i, l) in [&e.ff1, &e.ff2].into_iter().enumerate() {
        same(
            &format!("encoder.{}", 2 * i + 2),
            &bits(tape, l.weight, true),
        );
        same(
            &format!("encoder.{}", 2 * i + 3),
            &bits(tape, l.bias.unwrap(), false),
        );
    }

    let mut d = Dropout::seeded(0.3, rng).unwrap();
    let l = Linear::new(tape, 1, 1, rng).unwrap();
    same("last.0", &bits(tape, l.weight, true));
    for i in 0..2 {
        let x = tape.input_slice(&[5, 14], &[1.0; 70]).unwrap();
        let y = d.forward(tape, x).unwrap();
        same(&format!("dropout.{i}"), &bits(tape, y, false));
    }
}
