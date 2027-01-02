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

//! Byte-pair encoding as GPT-2, CLIP and Whisper have it.

use super::tokenizer::in_ranges;
use super::unicode::{LETTERS, NUMBERS};
use crate::error::{Result, StatError};
use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

const NONE: u32 = u32::MAX;
/// Ends the last symbol of a word of CLIP's.
const END: &str = "</w>";

/// Whether `c` is a letter: `\p{L}`.
pub(super) fn letter(c: char) -> bool {
    if c.is_ascii() {
        c.is_ascii_alphabetic()
    } else {
        in_ranges(&LETTERS, c)
    }
}

/// Whether `c` is a number: `\p{N}`.
pub(super) fn number(c: char) -> bool {
    if c.is_ascii() {
        c.is_ascii_digit()
    } else {
        in_ranges(&NUMBERS, c)
    }
}

/// GPT-2's printable character for a byte.
pub(super) fn printable(b: u8) -> char {
    let plain = |b: u8| matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..);
    if plain(b) {
        return char::from(b);
    }
    // The others follow each other from U+0100 on.
    let before = match b {
        0..=0x20 => u32::from(b),
        0x7F..=0xA0 => u32::from(b) - 0x7F + 0x21,
        _ => 0x21 + 0x22,
    };
    char::from_u32(0x100 + before).unwrap_or(' ')
}

/// The byte that a character of a GPT-2 vocabulary stands for.
pub(crate) fn byte_of(c: char) -> Option<u8> {
    match u32::from(c) {
        n @ (0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF) => u8::try_from(n).ok(),
        n @ 0x100..=0x120 => u8::try_from(n - 0x100).ok(),
        n @ 0x121..=0x142 => u8::try_from(n - 0x121 + 0x7F).ok(),
        0x143 => Some(0xAD),
        _ => None,
    }
}

/// The merges of pairs of symbols, in a table of open addresses.
#[derive(Clone, Debug)]
struct Merges {
    /// The two symbols, the rank of their merge and what it makes.
    slots: Vec<[u32; 4]>,
    mask: usize,
}

impl Merges {
    fn new(n: usize) -> Self {
        let size = (2 * n).next_power_of_two().max(4);
        let slots = vec![[NONE; 4]; size];
        Self {
            slots,
            mask: size - 1,
        }
    }

    /// The slot of a pair, or the free one where it goes.
    #[allow(clippy::cast_possible_truncation)]
    fn slot(&self, a: u32, b: u32) -> usize {
        let key = u64::from(a) << 32 | u64::from(b);
        let mut i = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & self.mask;
        // At most half of the slots are taken.
        while self.slots[i][3] != NONE && self.slots[i][..2] != [a, b] {
            i = (i + 1) & self.mask;
        }
        i
    }

    fn add(&mut self, a: u32, b: u32, rank: u32, to: u32) {
        let i = self.slot(a, b);
        if self.slots[i][3] == NONE {
            self.slots[i] = [a, b, rank, to];
        }
    }

    /// The rank of the merge of a pair, and what it makes.
    fn get(&self, a: u32, b: u32) -> Option<(u32, u32)> {
        let [_, _, rank, to] = self.slots[self.slot(a, b)];
        (to != NONE).then_some((rank, to))
    }
}

/// A symbol of a word being merged, and its neighbors.
#[derive(Clone, Copy)]
struct Node {
    sym: u32,
    prev: u32,
    next: u32,
}

#[derive(Default)]
struct Scratch {
    text: String,
    nodes: Vec<Node>,
    heap: BinaryHeap<Reverse<(u32, u32)>>,
    now: Vec<u32>,
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
}

/// CLIP's tokenizer: text is lowercased and cut into words, letters, digits
/// and other symbols; the bytes of each are merged pair by pair, those of
/// the lowest rank first.
#[derive(Clone, Debug)]
pub(crate) struct Bpe {
    merges: Merges,
    /// The symbol of each byte, and of each byte that ends a word.
    bytes: [[u32; 256]; 2],
    /// Symbols from here on are not in the vocabulary, and are written as
    /// the ids of their characters, which lie at these places in `spelled`.
    size: u32,
    spans: Vec<[u32; 2]>,
    spelled: Vec<u32>,
}

impl Bpe {
    /// The tokenizer of a vocabulary and its merges, two symbols with a
    /// space between them, in the order of their ranks.
    #[allow(clippy::cast_possible_truncation)]
    pub(crate) fn new(tokens: &[&str], merges: &[&str]) -> Result<Self> {
        let bad = StatError::BadModel("the merges of the tokenizer are damaged");
        if u32::try_from(tokens.len().saturating_add(3 * merges.len() + 512)).is_err() {
            return Err(bad);
        }
        let mut ids: HashMap<&str, u32> = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            ids.entry(t).or_insert(i as u32);
        }
        let size = tokens.len() as u32;
        let (mut spans, mut spelled) = (Vec::new(), Vec::new());
        let mut others: HashMap<String, u32> = HashMap::new();
        let mut symbol = |s: String| -> u32 {
            if let Some(&i) = ids.get(s.as_str()).or_else(|| others.get(&s)) {
                return i;
            }
            let from = spelled.len() as u32;
            let mut b = [0u8; 4];
            spelled.extend(
                s.chars()
                    .filter_map(|c| ids.get(&*c.encode_utf8(&mut b)).copied()),
            );
            spans.push([from, spelled.len() as u32]);
            let i = size + others.len() as u32;
            others.insert(s, i);
            i
        };
        let mut bytes = [[0; 256]; 2];
        for b in 0..=255u8 {
            let c = printable(b);
            bytes[0][usize::from(b)] = symbol(c.to_string());
            bytes[1][usize::from(b)] = symbol(format!("{c}{END}"));
        }
        let mut table = Merges::new(merges.len());
        for (rank, m) in merges.iter().enumerate() {
            let (a, b) = m.split_once(' ').ok_or(bad)?;
            let to = symbol(format!("{a}{b}"));
            table.add(symbol(a.into()), symbol(b.into()), rank as u32, to);
        }
        Ok(Self {
            merges: table,
            bytes,
            size,
            spans,
            spelled,
        })
    }

    /// Appends the first `most` ids of the tokens of `s` to `out`.
    pub(crate) fn encode_into(&self, s: &str, most: usize, out: &mut Vec<u32>) {
        let end = out.len().saturating_add(most);
        SCRATCH.with(|sc| {
            let sc = &mut *sc.borrow_mut();
            let mut text = std::mem::take(&mut sc.text);
            text.clear();
            text.extend(s.chars().flat_map(char::to_lowercase));
            let mut rest = text.trim_start();
            while !rest.is_empty() && out.len() < end {
                let (word, more) = rest.split_at(first_word(rest));
                self.word(word.as_bytes(), sc, out);
                rest = more.trim_start();
            }
            sc.text = text;
        });
        out.truncate(end);
    }

    #[allow(clippy::cast_possible_truncation)]
    fn word(&self, w: &[u8], sc: &mut Scratch, out: &mut Vec<u32>) {
        let (nodes, heap, now) = (&mut sc.nodes, &mut sc.heap, &mut sc.now);
        let Ok(n) = u32::try_from(w.len()) else {
            return;
        };
        nodes.clear();
        nodes.extend(w.iter().zip(0..n).map(|(&b, i)| Node {
            sym: self.bytes[usize::from(i + 1 == n)][usize::from(b)],
            prev: i.wrapping_sub(1),
            next: if i + 1 == n { NONE } else { i + 1 },
        }));
        let merge = |nodes: &[Node], i: u32| -> Option<(u32, u32)> {
            let a = nodes.get(i as usize)?;
            let b = nodes.get(a.next as usize)?;
            self.merges.get(a.sym, b.sym)
        };
        heap.clear();
        heap.extend((0..n).filter_map(|i| Some(Reverse((merge(nodes, i)?.0, i)))));
        while let Some(&Reverse((rank, _))) = heap.peek() {
            // Every pair of that rank, from the left, before any that they
            // make: those may rank lower in a file of another tool.
            now.clear();
            while let Some(&Reverse((r, i))) = heap.peek() {
                if r != rank {
                    break;
                }
                heap.pop();
                now.push(i);
            }
            let mut last = NONE;
            for &i in now.iter() {
                // The pair may be gone, merged into its neighbors.
                let Some((_, to)) = merge(nodes, i).filter(|m| m.0 == rank && last != i) else {
                    continue;
                };
                last = i;
                let gone = nodes[i as usize].next;
                let next = nodes[gone as usize].next;
                nodes[gone as usize] = Node {
                    sym: NONE,
                    prev: NONE,
                    next: NONE,
                };
                nodes[i as usize].sym = to;
                nodes[i as usize].next = next;
                if let Some(x) = nodes.get_mut(next as usize) {
                    x.prev = i;
                }
            }
            for &i in now.iter() {
                let Some(prev) = nodes.get(i as usize).map(|x| x.prev) else {
                    continue;
                };
                for i in [prev, i] {
                    if let Some((r, _)) = merge(nodes, i) {
                        heap.push(Reverse((r, i)));
                    }
                }
            }
        }
        let mut i = 0;
        while let Some(x) = nodes.get(i as usize) {
            match x.sym.checked_sub(self.size) {
                None => out.push(x.sym),
                Some(k) => {
                    let [a, b] = self.spans[k as usize];
                    out.extend_from_slice(&self.spelled[a as usize..b as usize]);
                }
            }
            i = x.next;
        }
    }
}

/// Learns a vocabulary of at most `size` tokens, and its merges, for
/// CLIP's tokenizer from `texts`, as CLIP's was learned (Go mimir's
/// `clip.LearnVocab`): the 256 bytes as GPT-2 writes them, alone and
/// ending a word (`</w>`), then the pairs that most often stand side by
/// side in the texts' words ([`learn_merges`](super::learn_merges)), then
/// `<|startoftext|>` and `<|endoftext|>`. Words are cut as the tokenizer
/// cuts them, from the lowercased text.
pub(crate) fn learn_clip_vocab<S: AsRef<str>>(
    texts: &[S],
    size: usize,
) -> (Vec<String>, Vec<String>) {
    let mut tokens: Vec<String> = (0..=255u8).map(|b| printable(b).to_string()).collect();
    tokens.extend((0..=255u8).map(|b| format!("{}{END}", printable(b))));
    let mut counts: HashMap<String, usize> = HashMap::new();
    for t in texts {
        let text: String = t.as_ref().chars().flat_map(char::to_lowercase).collect();
        let mut rest = text.trim_start();
        while !rest.is_empty() {
            let (word, more) = rest.split_at(first_word(rest).max(1).min(rest.len()));
            *counts.entry(word.to_owned()).or_insert(0) += 1;
            rest = more.trim_start();
        }
    }
    let mut words: Vec<(String, usize)> = counts.into_iter().collect();
    words.sort_unstable();
    let mut syms: Vec<Vec<String>> = Vec::with_capacity(words.len());
    let mut weights = Vec::with_capacity(words.len());
    for (w, n) in &words {
        let mut s: Vec<String> = w.bytes().map(|b| printable(b).to_string()).collect();
        if let Some(last) = s.last_mut() {
            last.push_str(END);
        }
        syms.push(s);
        weights.push(*n);
    }
    let mut seen: HashMap<String, ()> = tokens.iter().map(|t| (t.clone(), ())).collect();
    let n = size.saturating_sub(tokens.len() + 2);
    let mut merges = Vec::new();
    for (a, b) in super::learn_merges(&mut syms, &weights, n) {
        merges.push(format!("{a} {b}"));
        let t = a + &b;
        if !seen.contains_key(&t) {
            seen.insert(t.clone(), ());
            tokens.push(t);
        }
    }
    tokens.push("<|startoftext|>".to_owned());
    tokens.push("<|endoftext|>".to_owned());
    (tokens, merges)
}

/// The length of the first word of `s` as Whisper's teacher cuts words: a
/// space and a run of letters, numbers or other symbols, or a run of
/// spaces (Go mimir's `` ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+``).
fn first_piece(s: &str) -> usize {
    let lead = usize::from(s.starts_with(' '));
    let rest = &s[lead..];
    let run = |t: &str, f: &dyn Fn(char) -> bool| t.find(|c| !f(c)).unwrap_or(t.len());
    let other = |c: char| !letter(c) && !number(c) && !c.is_whitespace();
    let word = match rest.chars().next() {
        Some(c) if letter(c) => run(rest, &letter),
        Some(c) if number(c) => run(rest, &number),
        Some(c) if other(c) => run(rest, &other),
        _ => 0,
    };
    if word > 0 {
        lead + word
    } else {
        run(s, &char::is_whitespace).max(1).min(s.len())
    }
}

/// Learns a byte-level vocabulary of at most `size` tokens and its merges
/// for Whisper's teacher (Go mimir's `learnBytePieces`): the 256 bytes as
/// GPT-2 writes them, then the pairs that most often stand side by side in
/// the words of the texts, each after a space.
pub(crate) fn learn_byte_pieces<S: AsRef<str>>(
    texts: &[S],
    size: usize,
) -> (Vec<String>, Vec<(String, String)>) {
    let mut tokens: Vec<String> = (0..=255u8).map(|b| printable(b).to_string()).collect();
    let mut counts: HashMap<String, usize> = HashMap::new();
    for t in texts {
        let text = format!(" {}", t.as_ref().trim());
        let mut rest = text.as_str();
        while !rest.is_empty() {
            let (w, more) = rest.split_at(first_piece(rest));
            *counts.entry(w.to_owned()).or_insert(0) += 1;
            rest = more;
        }
    }
    let mut words: Vec<(String, usize)> = counts.into_iter().collect();
    words.sort_unstable();
    let mut syms: Vec<Vec<String>> = words
        .iter()
        .map(|(w, _)| w.bytes().map(|b| printable(b).to_string()).collect())
        .collect();
    let weights: Vec<usize> = words.iter().map(|w| w.1).collect();
    let mut seen: HashMap<String, ()> = tokens.iter().map(|t| (t.clone(), ())).collect();
    let merges = super::learn_merges(&mut syms, &weights, size.saturating_sub(tokens.len()));
    for (a, b) in &merges {
        let t = format!("{a}{b}");
        if !seen.contains_key(&t) {
            seen.insert(t.clone(), ());
            tokens.push(t);
        }
    }
    (tokens, merges)
}

/// Encodes text by the vocabulary and merges [`learn_byte_pieces`] learned:
/// each word's bytes merged pair by pair, the lowest rank first.
pub(crate) struct BytePieces {
    ids: HashMap<String, u32>,
    ranks: HashMap<(String, String), usize>,
}

impl BytePieces {
    pub(crate) fn new(tokens: &[String], merges: &[(String, String)]) -> Self {
        let mut ids = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            ids.entry(t.clone())
                .or_insert(u32::try_from(i).unwrap_or(u32::MAX));
        }
        let mut ranks = HashMap::with_capacity(merges.len());
        for (i, m) in merges.iter().enumerate() {
            ranks.entry(m.clone()).or_insert(i);
        }
        Self { ids, ranks }
    }

    pub(crate) fn encode(&self, s: &str, out: &mut Vec<u32>) {
        let mut rest = s;
        while !rest.is_empty() {
            let (w, more) = rest.split_at(first_piece(rest));
            rest = more;
            let mut syms: Vec<String> = w.bytes().map(|b| printable(b).to_string()).collect();
            while syms.len() > 1 {
                let mut best: Option<(usize, usize)> = None;
                for i in 0..syms.len() - 1 {
                    let key = (syms[i].clone(), syms[i + 1].clone());
                    if let Some(&r) = self.ranks.get(&key) {
                        if best.is_none_or(|(b, _)| r < b) {
                            best = Some((r, i));
                        }
                    }
                }
                let Some((_, at)) = best else { break };
                let right = syms.remove(at + 1);
                syms[at].push_str(&right);
            }
            out.extend(syms.iter().filter_map(|s| self.ids.get(s).copied()));
        }
    }
}

/// The length of the first word of `s`, which starts with no space: the end
/// of a contraction, letters, a digit, or other symbols.
fn first_word(s: &str) -> usize {
    if s.starts_with('\'') {
        for t in ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"] {
            if s.starts_with(t) {
                return t.len();
            }
        }
    }
    let run = |f: &dyn Fn(char) -> bool| s.find(|c| !f(c)).unwrap_or(s.len());
    match s.chars().next() {
        None => 0,
        Some(c) if letter(c) => run(&letter),
        Some(c) if number(c) => c.len_utf8(),
        Some(_) => run(&|c| !letter(c) && !number(c) && !c.is_whitespace()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_have_one_character_each() {
        for b in 0..=255 {
            assert_eq!(byte_of(printable(b)), Some(b));
        }
        assert_eq!(printable(b' '), 'Ġ');
        assert_eq!(byte_of('\u{144}'), None);
    }

    /// OpenAI's loop: every pair of the lowest rank, again and again.
    fn slow(m: &[&str], w: &str) -> Vec<String> {
        let mut s: Vec<String> = w.bytes().map(|b| printable(b).to_string()).collect();
        s.last_mut().unwrap().push_str(END);
        loop {
            let rank = |p: &[String]| m.iter().position(|m| *m == format!("{} {}", p[0], p[1]));
            let Some(r) = s.windows(2).filter_map(rank).min() else {
                return s;
            };
            let mut out: Vec<String> = Vec::new();
            let mut i = 0;
            while i < s.len() {
                if i + 1 < s.len() && rank(&s[i..i + 2]) == Some(r) {
                    out.push(format!("{}{}", s[i], s[i + 1]));
                    i += 2;
                } else {
                    out.push(s[i].clone());
                    i += 1;
                }
            }
            s = out;
        }
    }

    #[test]
    fn merges_are_those_of_the_loop() {
        // Ranks out of the order in which training finds them, too.
        let merges = [
            "ab a", "a a", "a b", "aa aa", "b a</w>", "aa b", "b b", "ab ab", "bb a", "aa a</w>",
        ];
        let mut tokens: Vec<String> = Vec::new();
        for m in ["a", "b", "a</w>", "b</w>"].iter().chain(&merges) {
            tokens.push(m.replace(' ', ""));
        }
        let names: Vec<&str> = tokens.iter().map(String::as_str).collect();
        let bpe = Bpe::new(&names, &merges).unwrap();
        for n in 1..=10 {
            for bits in 0..1u32 << n {
                let w: String = (0..n)
                    .map(|i| if bits >> i & 1 == 0 { 'a' } else { 'b' })
                    .collect();
                let mut got = Vec::new();
                bpe.encode_into(&w, usize::MAX, &mut got);
                let got: Vec<&str> = got.iter().map(|&i| names[i as usize]).collect();
                assert_eq!(got, slow(&merges, &w), "{w}");
            }
        }
        // Long words end in little time.
        let mut got = Vec::new();
        bpe.encode_into(&"ab".repeat(200_000), 7, &mut got);
        assert_eq!(got.len(), 7);
    }

    #[test]
    fn words_are_cut_as_the_pattern_says() {
        let cut = |mut s: &str| {
            let mut out = Vec::new();
            while !s.is_empty() {
                let (a, b) = s.split_at(first_word(s));
                out.push(a.to_owned());
                s = b.trim_start();
            }
            out
        };
        let got = cut("it's 12 o'clock!!'s été½ …'ll\u{a0}x");
        let want = [
            "it", "'s", "1", "2", "o", "'", "clock", "!!'", "s", "été", "½", "…'", "ll", "x",
        ];
        assert_eq!(got, want);
    }
}
