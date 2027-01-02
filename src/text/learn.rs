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

//! Vocabularies learned from texts (Go mimir's `text.LearnMerges` and
//! `text.LearnPieces`): byte-pair merges, and SentencePiece vocabularies of
//! the BPE kind as a Llama model's GGUF file holds them.

use mim::{Metadata, Value};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

/// A SentencePiece vocabulary of the BPE kind, as a Llama model's GGUF file
/// holds it: tokens, their scores and their types, in
/// `tokenizer.ggml.tokens`, `.scores` and `.token_type`, with `llama` in
/// `tokenizer.ggml.model`. Token 0 is `<unk>`, 1 `<s>` and 2 `</s>`; 3 to
/// 258 are the bytes `<0x00>` to `<0xFF>`, which any character no piece
/// spells falls back to.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Pieces {
    /// The tokens, `▁` standing for the space before a word.
    pub tokens: Vec<String>,
    /// Each token's score: an encoder merges the best-scored pair first.
    pub scores: Vec<f64>,
    /// Each token's SentencePiece type: 1 normal, 2 unknown, 3 control,
    /// 6 byte.
    pub types: Vec<i64>,
}

/// The id of `<unk>` in [`Pieces`].
pub const PIECE_UNK: u32 = 0;
/// The id of `<s>`, which starts a text, in [`Pieces`].
pub const PIECE_BOS: u32 = 1;
/// The id of `</s>`, which ends a text, in [`Pieces`].
pub const PIECE_EOS: u32 = 2;

const NORMAL: i64 = 1;
const UNKNOWN: i64 = 2;
const CONTROL: i64 = 3;
const BYTE: i64 = 6;

/// SentencePiece's `▁`, which stands for the space before a word.
const SPACE: char = '\u{2581}';

impl Pieces {
    /// Writes the vocabulary into `md` under the keys a GGUF file of a
    /// Llama model uses, so that `mim::tokenizer::Tokenizer` and llama.cpp
    /// read it: the tokens, scores and types, the ids of `<unk>`, `<s>` and
    /// `</s>`, and that a text starts with `<s>` and a space.
    pub fn write_metadata(&self, md: &mut Metadata) {
        let id = |v: u32| Value::Int(i64::from(v));
        md.insert("tokenizer.ggml.model", Value::String("llama".to_owned()));
        md.insert("tokenizer.ggml.tokens", Value::Strings(self.tokens.clone()));
        md.insert("tokenizer.ggml.scores", Value::Floats(self.scores.clone()));
        md.insert("tokenizer.ggml.token_type", Value::Ints(self.types.clone()));
        md.insert("tokenizer.ggml.unknown_token_id", id(PIECE_UNK));
        md.insert("tokenizer.ggml.bos_token_id", id(PIECE_BOS));
        md.insert("tokenizer.ggml.eos_token_id", id(PIECE_EOS));
        md.insert("tokenizer.ggml.add_bos_token", Value::Bool(true));
        md.insert("tokenizer.ggml.add_space_prefix", Value::Bool(true));
    }
}

/// Learns a SentencePiece BPE vocabulary of at most `size` tokens from
/// `texts`: the special and byte tokens, the characters the texts use
/// (commonest first), then the pairs of pieces that most often stand side
/// by side in their words, merged one at a time, each scored below the one
/// merged before, so an encoder that merges the best-scored pair first (as
/// llama.cpp's does) splits a word as it was learned. A word is a run of
/// characters that are not spaces, after `▁` for the space before it.
///
/// ```
/// use mimir::text::learn_pieces;
///
/// let p = learn_pieces(&["low lower lowest", "low slow"], 300);
/// assert_eq!(&p.tokens[..3], ["<unk>", "<s>", "</s>"]);
/// assert!(p.tokens.iter().any(|t| t == "▁low"));
/// ```
#[must_use]
pub fn learn_pieces<S: AsRef<str>>(texts: &[S], size: usize) -> Pieces {
    let mut p = Pieces {
        tokens: vec!["<unk>".into(), "<s>".into(), "</s>".into()],
        scores: vec![0.0; 3],
        types: vec![UNKNOWN, CONTROL, CONTROL],
    };
    for b in 0..=255u8 {
        p.tokens.push(format!("<0x{b:02X}>"));
        p.scores.push(0.0);
        p.types.push(BYTE);
    }
    let mut seen: HashMap<String, ()> = p.tokens.iter().map(|t| (t.clone(), ())).collect();
    let mut add = |p: &mut Pieces, t: String, score: f64| {
        if !seen.contains_key(&t) {
            seen.insert(t.clone(), ());
            p.tokens.push(t);
            p.scores.push(score);
            p.types.push(NORMAL);
        }
    };
    // Words and how often each comes.
    let mut counts: HashMap<String, usize> = HashMap::new();
    for s in texts {
        for w in s.as_ref().split(' ').filter(|w| !w.is_empty()) {
            let mut word = String::with_capacity(w.len() + SPACE.len_utf8());
            word.push(SPACE);
            word.push_str(w);
            *counts.entry(word).or_insert(0) += 1;
        }
    }
    let mut words: Vec<(String, usize)> = counts.into_iter().collect();
    words.sort_unstable();
    let mut chars: HashMap<String, usize> = HashMap::new();
    let mut syms = Vec::with_capacity(words.len());
    let mut weights = Vec::with_capacity(words.len());
    for (w, n) in &words {
        let mut s = Vec::new();
        for c in w.chars() {
            // A control character is left to the byte tokens.
            if !c.is_control() || c == '\n' || c == '\t' {
                *chars.entry(c.to_string()).or_insert(0) += n;
            }
            s.push(c.to_string());
        }
        syms.push(s);
        weights.push(*n);
    }
    // The characters, commonest first, scored below every merge.
    let mut by_count: Vec<(String, usize)> = chars.into_iter().collect();
    by_count.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    #[allow(clippy::cast_precision_loss)]
    let low = -(size as f64) - 1.0;
    for (c, _) in by_count {
        if p.tokens.len() >= size {
            break;
        }
        add(&mut p, c, low);
    }
    let n = size.saturating_sub(p.tokens.len());
    for (rank, (a, b)) in learn_merges(&mut syms, &weights, n).into_iter().enumerate() {
        #[allow(clippy::cast_precision_loss)]
        add(&mut p, a + &b, -(rank as f64));
    }
    p
}

/// A pair that may be merged next: the commonest first, then the one whose
/// merge sorts first, then the one with the shorter left side.
#[derive(PartialEq, Eq)]
struct Candidate {
    count: i64,
    merged: String,
    left: usize,
    pair: (u32, u32),
}

impl Ord for Candidate {
    fn cmp(&self, o: &Self) -> Ordering {
        self.count
            .cmp(&o.count)
            .then_with(|| o.merged.cmp(&self.merged))
            .then_with(|| o.left.cmp(&self.left))
            .then_with(|| o.pair.cmp(&self.pair))
    }
}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

/// Learns byte-pair merges from `words`, each a run of symbols that comes
/// `counts[i]` times: at most `n` times, the pair of symbols that stands
/// side by side most often in the words is merged into one symbol wherever
/// it stands, the commonest first and, of pairs as common, the one whose
/// merge sorts first. A pair seen once is never merged. It returns the
/// merges in the order they were made, the order of their ranks; `words`
/// is changed to the merged symbols. A word without a count counts once.
///
/// ```
/// use mimir::text::learn_merges;
///
/// let mut words: Vec<Vec<String>> = ["l o w", "l o w e r", "n e w"]
///     .iter()
///     .map(|w| w.split(' ').map(String::from).collect())
///     .collect();
/// let merges = learn_merges(&mut words, &[5, 2, 6], 2);
/// assert_eq!(merges[0], ("l".to_string(), "o".to_string()));
/// assert_eq!(merges[1], ("lo".to_string(), "w".to_string()));
/// assert_eq!(words[1], ["low", "e", "r"]);
/// ```
pub fn learn_merges(
    words: &mut [Vec<String>],
    counts: &[usize],
    n: usize,
) -> Vec<(String, String)> {
    // Symbols by number, words as numbers.
    let mut names: Vec<String> = Vec::new();
    let mut ids: HashMap<String, u32> = HashMap::new();
    let mut intern = |s: &str, names: &mut Vec<String>| -> u32 {
        if let Some(&i) = ids.get(s) {
            return i;
        }
        let i = u32::try_from(names.len()).unwrap_or(u32::MAX);
        ids.insert(s.to_owned(), i);
        names.push(s.to_owned());
        i
    };
    let mut ws: Vec<Vec<u32>> = words
        .iter()
        .map(|w| w.iter().map(|s| intern(s, &mut names)).collect())
        .collect();
    let weight = |i: usize| i64::try_from(counts.get(i).copied().unwrap_or(1)).unwrap_or(i64::MAX);
    let mut pairs: HashMap<(u32, u32), i64> = HashMap::new();
    let mut at: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    for (i, w) in ws.iter().enumerate() {
        for k in w.windows(2) {
            let k = (k[0], k[1]);
            *pairs.entry(k).or_insert(0) += weight(i);
            at.entry(k).or_default().push(i);
        }
    }
    let candidate = |k: (u32, u32), count: i64, names: &[String]| {
        let (a, b) = (&names[k.0 as usize], &names[k.1 as usize]);
        Candidate {
            count,
            merged: format!("{a}{b}"),
            left: a.len(),
            pair: k,
        }
    };
    let mut heap: BinaryHeap<Candidate> = pairs
        .iter()
        .filter(|&(_, &c)| c > 1)
        .map(|(&k, &c)| candidate(k, c, &names))
        .collect();
    let mut stamp = vec![usize::MAX; ws.len()];
    let mut touched: Vec<(u32, u32)> = Vec::new();
    let mut next: Vec<u32> = Vec::new();
    let mut out = Vec::new();
    while out.len() < n {
        let Some(best) = heap.pop() else { break };
        if pairs.get(&best.pair) != Some(&best.count) {
            continue; // a count since changed
        }
        let (a, b) = best.pair;
        let merged = intern(&best.merged, &mut names);
        touched.clear();
        for i in at.remove(&best.pair).unwrap_or_default() {
            if stamp[i] == out.len() {
                continue;
            }
            stamp[i] = out.len();
            let w = &mut ws[i];
            for k in w.windows(2) {
                let k = (k[0], k[1]);
                if let Some(c) = pairs.get_mut(&k) {
                    *c -= weight(i);
                    touched.push(k);
                }
            }
            next.clear();
            let mut j = 0;
            while j < w.len() {
                if j + 1 < w.len() && w[j] == a && w[j + 1] == b {
                    next.push(merged);
                    j += 2;
                } else {
                    next.push(w[j]);
                    j += 1;
                }
            }
            w.clone_from(&next);
            for k in w.windows(2) {
                let k = (k[0], k[1]);
                *pairs.entry(k).or_insert(0) += weight(i);
                at.entry(k).or_default().push(i);
                touched.push(k);
            }
        }
        touched.sort_unstable();
        touched.dedup();
        for &k in &touched {
            match pairs.get(&k).copied() {
                Some(c) if c <= 0 => {
                    pairs.remove(&k);
                    at.remove(&k);
                }
                Some(c) if c > 1 => heap.push(candidate(k, c, &names)),
                _ => {}
            }
        }
        out.push((names[a as usize].clone(), names[b as usize].clone()));
    }
    for (w, s) in words.iter_mut().zip(&ws) {
        w.clear();
        w.extend(s.iter().map(|&i| names[i as usize].clone()));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(ws: &[&str]) -> Vec<Vec<String>> {
        ws.iter()
            .map(|w| w.split(' ').map(String::from).collect())
            .collect()
    }

    #[test]
    fn merges_the_commonest_pair_first() {
        let mut w = split(&["l o w", "l o w e r", "n e w e s t", "w i d e s t"]);
        let m = learn_merges(&mut w, &[5, 2, 6, 3], 3);
        // (e, s) and (s, t) both come 9 times; "es" sorts before "st".
        assert_eq!(m[0], ("e".into(), "s".into()));
        assert_eq!(m[1], ("es".into(), "t".into()));
        assert_eq!(m[2], ("l".into(), "o".into()));
        assert_eq!(w[2], ["n", "e", "w", "est"]);
    }

    #[test]
    fn never_merges_a_pair_seen_once() {
        let mut w = split(&["a b", "c d"]);
        assert!(learn_merges(&mut w, &[1, 1], 5).is_empty());
        let mut w = split(&["a b", "a b"]);
        assert_eq!(learn_merges(&mut w, &[1, 1], 5).len(), 1);
    }

    #[test]
    fn merges_runs_of_one_symbol_from_the_left() {
        let mut w = split(&["a a a"]);
        let m = learn_merges(&mut w, &[3], 1);
        assert_eq!(m, [("a".to_string(), "a".to_string())]);
        assert_eq!(w[0], ["aa", "a"]);
    }

    #[test]
    fn learns_the_pieces_of_words() {
        let texts = ["the cat sat on the mat", "the cat ate the rat"];
        let p = learn_pieces(&texts, 320);
        assert_eq!(p.tokens.len(), p.scores.len());
        assert_eq!(p.tokens.len(), p.types.len());
        assert!(p.tokens.len() <= 320);
        assert_eq!(p.tokens[3], "<0x00>");
        assert_eq!(p.tokens[258], "<0xFF>");
        assert!(p.tokens.iter().any(|t| t == "▁the"));
        // Characters are scored below every merge, merges in rank order.
        let first = p.types.iter().position(|&t| t == NORMAL).unwrap_or(0);
        assert!(p.scores[first] < -320.0);
        let merges: Vec<f64> = (first..p.tokens.len())
            .map(|i| p.scores[i])
            .filter(|&s| s > -320.0)
            .collect();
        assert!(!merges.is_empty());
        assert!(merges.windows(2).all(|w| w[0] > w[1]));
    }

    #[test]
    fn a_small_size_keeps_the_specials_and_bytes() {
        let p = learn_pieces(&["hello"], 10);
        assert_eq!(p.tokens.len(), 259);
    }

    #[test]
    fn the_tokenizer_reads_what_it_learned() {
        let texts = ["the cat sat on the mat", "the cat ate the rat", "a cat"];
        let p = learn_pieces(&texts, 300);
        let mut md = Metadata::new();
        p.write_metadata(&mut md);
        let bytes = md.encode().unwrap_or_default();
        let view = mim::MetadataView::parse(&bytes);
        let tok = view.and_then(|v| mim::tokenizer::Tokenizer::new(&v));
        let tok = tok.ok();
        assert!(tok.is_some());
        let Some(tok) = tok else { return };
        let mut enc = mim::tokenizer::Encoder::new();
        let mut ids = Vec::new();
        assert!(tok.encode("the cat sat", true, &mut enc, &mut ids).is_ok());
        assert_eq!(ids[0], PIECE_BOS);
        let the = p.tokens.iter().position(|t| t == "▁the");
        assert_eq!(the.map(|i| i as u32), ids.get(1).copied());
        let mut back = Vec::new();
        tok.decode(&ids, &mut back);
        assert_eq!(back, b"the cat sat");
        // A character it never saw falls back to its bytes.
        ids.clear();
        assert!(tok.encode("é", false, &mut enc, &mut ids).is_ok());
        back.clear();
        tok.decode(&ids, &mut back);
        assert_eq!(back, "é".as_bytes());
    }
}
