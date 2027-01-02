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

//! The tokenizers of language models, as llama.cpp reads them from the
//! metadata of a model (Go mimir's `examples/llama`).

use super::bpe::{byte_of, letter, number, printable};
use super::tokenizer::in_ranges;
use super::unicode::{CONTROLS, PUNCTUATION};
use crate::error::{Result, StatError};
use crate::model::parts::whole;
use mim::{MetadataView, ValueRef};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::ops::Range;

const NONE: u32 = u32::MAX;
/// SentencePiece's space.
const SPACE: char = '▁';
/// The longest text of a token, in bytes.
const LONGEST: usize = 1 << 10;

/// Texts of tokens that end a turn or a text in common vocabularies.
const ENDS: [&str; 9] = [
    "<|eot_id|>",
    "<|eom_id|>",
    "<|im_end|>",
    "<|end|>",
    "<|endoftext|>",
    "<|end_of_text|>",
    "<end_of_turn>",
    "<|end_of_turn|>",
    "<EOT>",
];

/// What a token is, as `tokenizer.ggml.token_type` numbers it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Normal,
    Unknown,
    Control,
    Given,
    Unused,
    Byte,
}

/// How text is cut before its bytes merge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cut {
    /// SentencePiece's: not at all.
    Whole,
    Gpt2,
    Llama3,
    /// Every digit by itself, then as GPT-2.
    Digits,
    /// Runs of punctuation by themselves, as GPT-2, then digits by threes.
    Plain,
}

impl Cut {
    /// What `tokenizer.ggml.pre` names, as llama.cpp maps the names.
    fn named(name: &str) -> Option<Self> {
        Some(match name {
            "llama3" | "llama-v3" | "llama-bpe" | "falcon3" | "falcon-h1" | "pixtral"
            | "midm-2.0" | "lfm2" => Self::Llama3,
            "gpt-2" | "phi-2" | "jina-es" | "jina-de" | "gigachat" | "jina-v2-es"
            | "jina-v2-de" | "mpt" | "olmo" | "jais" | "trillion" => Self::Gpt2,
            "smollm" | "starcoder" | "refact" | "command-r" | "codeshell" | "exaone"
            | "minerva" => Self::Digits,
            "" | "default" => Self::Plain,
            _ => return None,
        })
    }
}

/// Turns text into the tokens of a language model and back, with the
/// vocabulary that its file holds: SentencePiece's merges with a token for
/// each byte, as Llama 2 has them, or GPT-2's merges of bytes, as Llama 3 and
/// SmolLM do.
///
/// ```no_run
/// use mimir::llm::{Pretrained, Sampler, Tokenizer};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let mut model = Pretrained::open("model.mim")?;
/// let words = Tokenizer::from_metadata(model.file()?.metadata()?)?;
/// let prompt = words.encode("The capital of France is", true);
/// model.start(prompt.len() + 64)?;
/// let mut out = Vec::new();
/// model.stream(&prompt, 64, &mut Sampler::greedy(), |token| {
///     out.push(token);
///     !words.ends(token)
/// })?;
/// println!("{}", words.decode(&out));
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug)]
pub struct Tokenizer {
    tokens: Vec<String>,
    kinds: Vec<Kind>,
    ids: HashMap<String, u32>,
    /// The order of SentencePiece's pieces, the best score first, or that of
    /// GPT-2's merges, whose two sides have a space between them.
    order: Vec<u32>,
    merges: HashMap<String, u32>,
    cut: Cut,
    /// The token of each byte.
    bytes: [u32; 256],
    /// The tokens that text may name, the longest first.
    named: Vec<u32>,
    unknown: Option<u32>,
    first: Option<u32>,
    last: Option<u32>,
    ends: Vec<u32>,
    adds: [bool; 2],
    /// Whether SentencePiece puts a space before a text.
    lead: bool,
}

/// A symbol of a text being merged: its bytes, and its neighbors.
#[derive(Clone, Copy)]
struct Symbol {
    from: u32,
    to: u32,
    prev: u32,
    next: u32,
}

/// A merge to come: its rank, the left symbol and where it ends, and the
/// right one and where it ends.
type Merge = Reverse<(u32, u32, u32, u32, u32)>;

#[derive(Default)]
struct Scratch {
    text: String,
    key: String,
    symbols: Vec<Symbol>,
    heap: BinaryHeap<Merge>,
}

fn bad<T>(what: &'static str) -> Result<T> {
    Err(StatError::BadModel(what))
}

impl Tokenizer {
    /// The tokenizer that a model's metadata describe under the keys of
    /// GGUF's `tokenizer.ggml.` namespace.
    ///
    /// # Errors
    ///
    /// [`StatError::BadModel`] if they are damaged, and
    /// [`StatError::Unsupported`] for a tokenizer of another kind.
    #[allow(clippy::cast_possible_truncation)]
    pub fn from_metadata(md: MetadataView<'_>) -> Result<Self> {
        let get = |key: &str| md.get(&format!("tokenizer.ggml.{key}"));
        let list = |key: &str| -> Vec<String> {
            match get(key) {
                Some(ValueRef::Strings(all)) => all.iter().map(str::to_owned).collect(),
                _ => Vec::new(),
            }
        };
        let tokens = list("tokens");
        let n = tokens.len();
        if n == 0 || u32::try_from(n).is_err() || tokens.iter().any(|t| t.len() > LONGEST) {
            return bad("the file has no tokens, or damaged ones");
        }
        let mut ids = HashMap::with_capacity(n);
        for (i, t) in tokens.iter().enumerate() {
            ids.entry(t.clone()).or_insert(i as u32);
        }
        let kinds: Vec<Kind> = match get("token_type") {
            Some(ValueRef::Ints(all)) => (all.ints())
                .map(|k| match k {
                    2 => Kind::Unknown,
                    3 => Kind::Control,
                    4 => Kind::Given,
                    5 => Kind::Unused,
                    6 => Kind::Byte,
                    _ => Kind::Normal,
                })
                .collect(),
            _ => vec![Kind::Normal; n],
        };
        if kinds.len() != n {
            return bad("the types of the tokens do not fit them");
        }
        let id = |key: &str| -> Result<Option<u32>> {
            let Some(v) = get(key) else { return Ok(None) };
            let v = whole(v).and_then(|v| u32::try_from(v).ok());
            match v.filter(|&v| (v as usize) < n) {
                Some(v) => Ok(Some(v)),
                None => bad("a special token is no token"),
            }
        };
        let flag = |key: &str, or: bool| match get(key) {
            Some(ValueRef::Bool(b)) => b,
            _ => or,
        };
        let model = md.get_str("tokenizer.ggml.model").unwrap_or("");
        let sentence = model == "llama";
        let (mut order, mut merges) = (Vec::new(), HashMap::new());
        let cut = match model {
            "llama" => {
                let scores: Vec<f64> = match get("scores") {
                    Some(ValueRef::Floats(s)) => s.floats().collect(),
                    _ => Vec::new(),
                };
                if scores.len() != n || scores.iter().any(|s| s.is_nan()) {
                    return bad("the scores do not fit the tokens");
                }
                let mut by: Vec<u32> = (0..n as u32).collect();
                let score = |i: u32| scores[i as usize] as f32;
                by.sort_by(|&a, &b| score(b).total_cmp(&score(a)));
                order = vec![0; n];
                let mut rank = 0;
                for w in by.windows(2) {
                    // Pieces of one score merge from the left.
                    rank += u32::from(score(w[0]) > score(w[1]));
                    order[w[1] as usize] = rank;
                }
                Cut::Whole
            }
            "gpt2" => {
                for (i, m) in list("merges").into_iter().enumerate() {
                    merges.entry(m).or_insert(i as u32);
                }
                let name = md.get_str("tokenizer.ggml.pre").unwrap_or("");
                Cut::named(name).ok_or(StatError::Unsupported("text cut in another way"))?
            }
            _ => return Err(StatError::Unsupported("another tokenizer")),
        };
        let mut bytes = [NONE; 256];
        for (b, to) in (0..=255u8).zip(&mut bytes) {
            let name = if sentence {
                format!("<0x{b:02X}>")
            } else {
                printable(b).to_string()
            };
            *to = ids.get(&name).copied().unwrap_or(NONE);
        }
        let (first, last) = (id("bos_token_id")?, id("eos_token_id")?);
        let adds = [
            // Llama 3 begins a text with its token unless the file says not.
            flag("add_bos_token", sentence || cut == Cut::Llama3),
            flag("add_eos_token", false),
        ];
        if adds[0] && first.is_none() || adds[1] && last.is_none() {
            return bad("the file adds a token that it does not name");
        }
        let mut ends: Vec<u32> = [last, id("eot_token_id")?, id("eom_token_id")?]
            .into_iter()
            .flatten()
            .collect();
        ends.extend(ENDS.iter().filter_map(|t| ids.get(*t)));
        let can = |&i: &u32| {
            let kind = kinds[i as usize];
            matches!(kind, Kind::Control | Kind::Given | Kind::Unknown)
                && !tokens[i as usize].is_empty()
        };
        let mut named: Vec<u32> = (0..n as u32).filter(can).collect();
        named.sort_by_key(|&i| Reverse(tokens[i as usize].len()));
        Ok(Self {
            unknown: id("unknown_token_id")?.or(sentence.then_some(0)),
            lead: sentence && flag("add_space_prefix", true),
            tokens,
            kinds,
            ids,
            order,
            merges,
            cut,
            bytes,
            named,
            first,
            last,
            ends,
            adds,
        })
    }

    /// How many tokens there are.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Whether there are none.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// The token that begins a text.
    #[must_use]
    pub fn first(&self) -> Option<u32> {
        self.first
    }

    /// The token that ends a text.
    #[must_use]
    pub fn last(&self) -> Option<u32> {
        self.last
    }

    /// Whether `id` ends a text, or a turn of a conversation.
    #[must_use]
    pub fn ends(&self, id: u32) -> bool {
        self.ends.contains(&id)
    }

    /// The tokens of `text`, with those that the model puts around one if
    /// `whole`. Where `text` names a control token, such as `<|eot_id|>`, it
    /// becomes that token.
    #[must_use]
    pub fn encode(&self, text: &str, whole: bool) -> Vec<u32> {
        let mut out = Vec::new();
        out.extend(self.first.filter(|_| whole && self.adds[0]));
        let mut sc = Scratch::default();
        // The first text has a space before it, and text after a named token.
        let mut lead = self.lead;
        for (part, token) in self.parts(text) {
            if let Some(t) = token {
                out.push(t);
                lead = self.lead;
                continue;
            }
            let part = &text[part];
            if self.cut == Cut::Whole {
                sc.text.clear();
                sc.text.extend(lead.then_some(SPACE));
                let spaced = |c| if c == ' ' { SPACE } else { c };
                sc.text.extend(part.chars().map(spaced));
                self.merge(&mut sc, &mut out);
            } else {
                for piece in self.cut.pieces(part) {
                    sc.text.clear();
                    sc.text.extend(part[piece].bytes().map(printable));
                    let whole = self.ids.get(&sc.text).filter(|_| self.cut == Cut::Llama3);
                    match whole {
                        Some(&t) => out.push(t),
                        None => self.merge(&mut sc, &mut out),
                    }
                }
            }
            lead = false;
        }
        out.extend(self.last.filter(|_| whole && self.adds[1]));
        out
    }

    /// The parts of `text`, and the tokens that some of them name.
    fn parts(&self, text: &str) -> Vec<(Range<usize>, Option<u32>)> {
        let mut parts = vec![(0..text.len(), None)];
        for &id in &self.named {
            let name = &self.tokens[id as usize];
            if !text.contains(name.as_str()) {
                continue;
            }
            let mut next = Vec::with_capacity(parts.len() + 2);
            for (part, token) in parts {
                if token.is_some() {
                    next.push((part, token));
                    continue;
                }
                let mut from = part.start;
                for (at, _) in text[part.clone()].match_indices(name.as_str()) {
                    let at = part.start + at;
                    next.push((from..at, None));
                    from = at + name.len();
                    next.push((at..from, Some(id)));
                }
                next.push((from..part.end, None));
            }
            next.retain(|(part, _)| !part.is_empty());
            parts = next;
        }
        parts.retain(|(part, _)| !part.is_empty());
        parts
    }

    /// Merges the characters of `sc.text` pair by pair, the pair of the
    /// lowest rank first and of those the leftmost, and appends the tokens of
    /// what is left to `out`.
    #[allow(clippy::cast_possible_truncation)]
    fn merge(&self, sc: &mut Scratch, out: &mut Vec<u32>) {
        let Scratch {
            text,
            key,
            symbols,
            heap,
        } = sc;
        if u32::try_from(text.len()).is_err() {
            return;
        }
        symbols.clear();
        for (i, (at, c)) in text.char_indices().enumerate() {
            symbols.push(Symbol {
                from: at as u32,
                to: (at + c.len_utf8()) as u32,
                prev: (i as u32).wrapping_sub(1),
                next: i as u32 + 1,
            });
        }
        if let Some(s) = symbols.last_mut() {
            s.next = NONE;
        }
        let of = |a: u32, b: u32| &text[a as usize..b as usize];
        let mut offer = |symbols: &[Symbol], heap: &mut BinaryHeap<Merge>, left: u32| {
            let Some(l) = symbols.get(left as usize) else {
                return;
            };
            let Some(r) = symbols.get(l.next as usize) else {
                return;
            };
            let rank = if self.cut == Cut::Whole {
                self.ids
                    .get(of(l.from, r.to))
                    .map(|&i| self.order[i as usize])
            } else {
                key.clear();
                key.push_str(of(l.from, l.to));
                key.push(' ');
                key.push_str(of(r.from, r.to));
                self.merges.get(key.as_str()).copied()
            };
            if let Some(rank) = rank {
                heap.push(Reverse((rank, left, l.to, l.next, r.to)));
            }
        };
        heap.clear();
        for i in 0..symbols.len() as u32 {
            offer(symbols, heap, i);
        }
        while let Some(Reverse((_, left, mid, right, end))) = heap.pop() {
            let (l, r) = (symbols[left as usize], symbols[right as usize]);
            // Either may have merged since, and then ends elsewhere.
            if l.to != mid || l.next != right || r.to != end {
                continue;
            }
            symbols[left as usize] = Symbol {
                to: end,
                next: r.next,
                ..l
            };
            symbols[right as usize].to = r.from;
            if let Some(after) = symbols.get_mut(r.next as usize) {
                after.prev = left;
            }
            offer(symbols, heap, l.prev);
            offer(symbols, heap, left);
        }
        let mut i = 0;
        while let Some(s) = symbols.get(i as usize) {
            self.spell(of(s.from, s.to), out);
            i = s.next;
        }
    }

    /// Appends the token of `s`, or those of its bytes.
    fn spell(&self, s: &str, out: &mut Vec<u32>) {
        if let Some(&id) = self.ids.get(s) {
            out.push(id);
        } else if self.cut == Cut::Whole {
            let of = |b: u8| Some(self.bytes[usize::from(b)]).filter(|&t| t != NONE);
            out.extend(s.bytes().filter_map(|b| of(b).or(self.unknown)));
        } else {
            let mut b = [0; 4];
            let known = |c: char| self.ids.get(&*c.encode_utf8(&mut b)).copied();
            out.extend(s.chars().filter_map(known));
        }
    }

    /// Appends the bytes that token `id` stands for in a text to `out`: none
    /// for a control token. They may be a part of a character.
    pub fn piece_into(&self, id: u32, out: &mut Vec<u8>) {
        let Some(s) = self.tokens.get(id as usize) else {
            return;
        };
        match self.kinds[id as usize] {
            Kind::Control | Kind::Unused => return,
            Kind::Given => return out.extend_from_slice(s.as_bytes()),
            Kind::Byte => {
                let hex = s.strip_prefix("<0x").and_then(|s| s.strip_suffix('>'));
                if let Some(Ok(b)) = hex.map(|h| u8::from_str_radix(h, 16)) {
                    return out.push(b);
                }
            }
            _ => {}
        }
        let mut b = [0; 4];
        for c in s.chars() {
            if self.cut == Cut::Whole {
                let c = if c == SPACE { ' ' } else { c };
                out.extend_from_slice(c.encode_utf8(&mut b).as_bytes());
            } else if let Some(byte) = byte_of(c) {
                out.push(byte);
            } else {
                out.extend_from_slice(c.encode_utf8(&mut b).as_bytes());
            }
        }
    }

    /// The text of `tokens`. Bytes that are no characters become `�`.
    #[must_use]
    pub fn decode(&self, tokens: &[u32]) -> String {
        let mut out = Vec::new();
        for &t in tokens {
            self.piece_into(t, &mut out);
        }
        String::from_utf8(out)
            .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned())
    }
}

/// Whether `c` is no character yet, which llama.cpp keeps by itself.
fn unassigned(c: char) -> bool {
    let format = matches!(u32::from(c),
        0xAD | 0x600..=0x605 | 0x61C | 0x6DD | 0x70F | 0x890 | 0x891 | 0x8E2 | 0x180E
        | 0x200B..=0x200F | 0x202A..=0x202E | 0x2060..=0x2064 | 0x2066..=0x206F | 0xFEFF
        | 0xFFF9..=0xFFFB | 0x110BD | 0x110CD | 0x13430..=0x1343F | 0x1BCA0..=0x1BCA3
        | 0x1D173..=0x1D17A | 0xE0001 | 0xE0020..=0xE007F);
    let private = matches!(u32::from(c), 0xE000..=0xF8FF | 0xF_0000..);
    !c.is_ascii() && !c.is_control() && !format && !private && in_ranges(&CONTROLS, c)
}

/// A text by characters, and where each starts.
struct Chars<'a>(&'a [(usize, char)]);

impl Chars<'_> {
    fn at(&self, i: usize) -> Option<char> {
        self.0.get(i).map(|c| c.1)
    }
    fn is(&self, i: usize, f: impl Fn(char) -> bool) -> bool {
        self.at(i).is_some_and(f)
    }
    /// The first character from `i` on that is not.
    fn past(&self, mut i: usize, f: impl Fn(char) -> bool) -> usize {
        while self.is(i, &f) {
            i += 1;
        }
        i
    }

    /// How many characters the English contraction at `i` has, or 0.
    fn contraction(&self, i: usize, any_case: bool) -> usize {
        let low = |i: usize| {
            let c = self.at(i);
            c.map(|c| if any_case { c.to_ascii_lowercase() } else { c })
        };
        match (self.at(i), low(i + 1), low(i + 2)) {
            (Some('\''), Some('s' | 't' | 'm' | 'd'), _) => 2,
            (Some('\''), Some('r' | 'v'), Some('e')) | (Some('\''), Some('l'), Some('l')) => 3,
            _ => 0,
        }
    }

    /// Where a run of spaces at `i` ends: before its last one, which goes to
    /// what follows, unless the text ends there.
    fn spaces(&self, i: usize) -> usize {
        let end = self.past(i, char::is_whitespace);
        match end - i {
            0 => i + 1,
            1 => end,
            _ if end == self.0.len() => end,
            _ => end - 1,
        }
    }

    /// Where GPT-2's piece at `i` ends:
    /// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`.
    fn gpt2(&self, i: usize) -> usize {
        let short = self.contraction(i, false);
        if short > 0 {
            return i + short;
        }
        let j = i + usize::from(self.at(i) == Some(' '));
        if self.is(j, letter) {
            self.past(j, letter)
        } else if self.is(j, number) {
            self.past(j, number)
        } else if self.is(j, other) {
            self.past(j, other)
        } else {
            self.spaces(i)
        }
    }

    /// Where Llama 3's piece at `i` ends:
    /// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|`
    /// ` ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`.
    fn llama3(&self, i: usize) -> usize {
        let short = self.contraction(i, true);
        if short > 0 {
            return i + short;
        }
        let breaks = |c| matches!(c, '\r' | '\n');
        if self.is(i, |c| !breaks(c) && !number(c))
            && (self.is(i, letter) || self.is(i + 1, letter))
        {
            return self.past(i + 1, letter);
        }
        if self.is(i, number) {
            return self.past(i, number).min(i + 3);
        }
        let j = i + usize::from(self.at(i) == Some(' '));
        if self.is(j, other) {
            return self.past(self.past(j, other), breaks);
        }
        let end = self.past(i, char::is_whitespace);
        let after = (i..end).rev().find(|&k| self.is(k, breaks));
        after.map_or_else(|| self.spaces(i), |k| k + 1)
    }
}

/// `[^\s\p{L}\p{N}]`.
fn other(c: char) -> bool {
    !c.is_whitespace() && !letter(c) && !number(c) && !unassigned(c)
}

/// Characters, each with where it begins.
type Run<'a> = &'a [(usize, char)];

impl Cut {
    /// The pieces of `s` whose bytes merge, by their bytes.
    fn pieces(self, s: &str) -> Vec<Range<usize>> {
        let whole = std::iter::once(0..s.len()).filter(|p| !p.is_empty());
        let mut parts: Vec<Range<usize>> = whole.collect();
        // Runs of characters by themselves, cut out of what there is.
        let alone = |parts: &mut Vec<Range<usize>>, run: &dyn Fn(Run<'_>) -> usize| {
            by_piece(s, parts, |c, i| {
                let n = run(&c.0[i..]);
                if n > 0 {
                    return i + n;
                }
                (i + 1..c.0.len())
                    .find(|&k| run(&c.0[k..]) > 0)
                    .unwrap_or(c.0.len())
            });
        };
        let first = |c: &[(usize, char)], f: &dyn Fn(char) -> bool| {
            c.iter().take_while(|(_, c)| f(*c)).count()
        };
        match self {
            Self::Whole => {}
            Self::Gpt2 => by_piece(s, &mut parts, |c, i| c.gpt2(i)),
            Self::Llama3 => by_piece(s, &mut parts, |c, i| c.llama3(i)),
            Self::Digits => {
                alone(&mut parts, &|c| first(c, &number).min(1));
                by_piece(s, &mut parts, |c, i| c.gpt2(i));
            }
            Self::Plain => {
                let marks = |c: char| {
                    matches!(c, '$' | '+' | '<' | '=' | '>' | '^' | '~' | '|')
                        || in_ranges(&PUNCTUATION, c)
                };
                alone(&mut parts, &|c| first(c, &marks));
                by_piece(s, &mut parts, |c, i| c.gpt2(i));
                alone(&mut parts, &|c| first(c, &number));
                let three = |c: &[(usize, char)]| {
                    let n = first(c, &|c| c.is_ascii_digit());
                    if n >= 3 {
                        3
                    } else {
                        0
                    }
                };
                alone(&mut parts, &three);
            }
        }
        parts
    }
}

/// Cuts each of `parts` of `s` where `end` says that the piece at a character
/// of it ends.
fn by_piece(s: &str, parts: &mut Vec<Range<usize>>, end: impl Fn(&Chars<'_>, usize) -> usize) {
    let mut out = Vec::with_capacity(parts.len());
    let mut chars: Vec<(usize, char)> = Vec::new();
    for part in parts.drain(..) {
        chars.clear();
        chars.extend(s[part.clone()].char_indices());
        let all = Chars(&chars);
        let mut i = 0;
        while let Some(&(from, _)) = chars.get(i) {
            i = end(&all, i).max(i + 1);
            let to = chars.get(i).map_or(part.end, |c| part.start + c.0);
            out.push(part.start + from..to);
        }
    }
    *parts = out;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_is_cut_as_the_patterns_say() {
        let cases: [(&str, &str, &[&str]); 6] = [
            (
                "llama-bpe",
                "Hello  world's 12345\n\n  x!!\n",
                &[
                    "Hello", " ", " world", "'s", " ", "123", "45", "\n\n", " ", " x", "!!\n",
                ],
            ),
            ("llama-bpe", "I'LL  ", &["I", "'LL", "  "]),
            (
                "gpt-2",
                "Hello  world's 12345\n\n  x!!",
                &["Hello", " ", " world", "'s", " 12345", "\n\n ", " x", "!!"],
            ),
            ("gpt-2", "I'LL", &["I", "'", "LL"]),
            ("smollm", "a 123b", &["a", " ", "1", "2", "3", "b"]),
            ("default", "a+=1234", &["a", "+=", "123", "4"]),
        ];
        for (name, text, want) in cases {
            let cut = Cut::named(name).unwrap();
            let got: Vec<&str> = cut.pieces(text).into_iter().map(|p| &text[p]).collect();
            assert_eq!(got, want, "{name}");
        }
        assert!(Cut::named("unknown").is_none());
        assert!(Cut::Plain.pieces("").is_empty());
        assert!(unassigned('\u{378}') && !unassigned('\u{200B}') && !unassigned('é'));
    }
}
