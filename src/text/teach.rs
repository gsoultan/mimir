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

//! Search models taught from scratch (Go mimir's `text/embed.Teach`): a BERT
//! encoder with a vocabulary of the examples' own words, taught to embed
//! questions near their passages or to score a question with a passage,
//! and written as a file that [`Encoder`](super::Encoder) opens as it opens
//! one converted from Hugging Face.

use super::embed::fit;
use super::{build_vocab, Bert, BertConfig, Tokenizer, CLS, SEP};
use crate::error::{Result, StatError};
use crate::model::weights::Weights;
use crate::nn::loss::bce_with_logits;
use crate::nn::optim::Optimizer;
use crate::nn::{LayerNorm, Linear, Module};
use crate::random::Rng;
use crate::tensor::{Tape, Var};
use mim::{Metadata, Value};
use std::path::Path;

/// What a search model learns from: a question and a passage that
/// answers it.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Example {
    /// The question.
    pub query: String,
    /// A passage that answers it.
    pub passage: String,
}

/// How [`teach_encoder`] builds and teaches a model. The default teaches an
/// embedding model of BERT-mini's shape.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EncoderTeaching {
    /// Teaches a re-ranker, which reads a question and a passage together
    /// and scores the pair, in place of an embedding model.
    pub reranker: bool,
    /// The encoder's shape (BERT-mini: 256 wide, 4 layers of 4 heads).
    /// Its `max_len` and `types` come from `context`, and it has no
    /// dropout.
    pub shape: BertConfig,
    /// The most tokens of the vocabulary built from the texts (8 000).
    pub vocab: usize,
    /// The most tokens a text, or a pair, is read to (128).
    pub context: usize,
    /// Passes over the examples (10).
    pub epochs: usize,
    /// Examples each step learns from (32). An embedding model learns that
    /// each question's passage is closer to it than the other passages of
    /// its batch, so a larger batch teaches more each step.
    pub batch: usize,
    /// `AdamW`'s learning rate (5e-4).
    pub lr: f64,
    /// Divides an embedding model's similarities before the softmax over a
    /// batch's passages (0.05).
    pub temperature: f64,
    /// Passages of other questions a re-ranker is shown with each
    /// question, as ones that do not answer it (3).
    pub negatives: usize,
    /// Makes the weights and the order of the examples the same each time.
    pub seed: u64,
}

impl Default for EncoderTeaching {
    fn default() -> Self {
        Self {
            reranker: false,
            shape: BertConfig::MINI,
            vocab: 8000,
            context: 128,
            epochs: 10,
            batch: 32,
            lr: 5e-4,
            temperature: 0.05,
            negatives: 3,
            seed: 0,
        }
    }
}

/// The fewest examples [`teach_encoder`] learns from.
pub const MIN_EXAMPLES: usize = 8;

/// Builds a BERT encoder from scratch, with a WordPiece vocabulary made
/// from the examples and `texts` ([`build_vocab`]), teaches it from the
/// examples and writes it to `path` as a `.mim` file that
/// [`Encoder::open`](super::Encoder::open) reads, as it reads one
/// converted from Hugging Face. An embedding model learns, by a
/// contrastive loss over each batch (InfoNCE, both ways), to put a
/// question near its passage and away from the others; it pools the mean
/// of its tokens. A re-ranker learns, by the cross-entropy of a softmax
/// over a question's own passage and `negatives` others plus the binary
/// cross-entropy of each pair, to score a question with its passage above
/// it with other questions' passages. `progress` is told the epoch, the
/// epochs and the mean loss of each as it ends; it returns whether to go
/// on.
///
/// # Errors
///
/// [`StatError::NotEnoughData`] for fewer than [`MIN_EXAMPLES`] examples
/// with a question and a passage; [`StatError::InvalidParameter`] for a
/// shape or setting that does not fit; [`StatError::NaNInput`] if the loss
/// stops being a number; [`StatError::Io`] if the file cannot be written.
pub fn teach_encoder<S: AsRef<str>>(
    path: impl AsRef<Path>,
    examples: &[Example],
    texts: &[S],
    how: &EncoderTeaching,
    mut progress: impl FnMut(usize, usize, f64) -> bool,
) -> Result<()> {
    let o = *how;
    if o.context < 4
        || o.epochs == 0
        || o.batch < 2
        || !(o.lr > 0.0 && o.lr.is_finite())
        || !(o.temperature > 0.0 && o.temperature.is_finite())
        || o.reranker && o.negatives == 0
    {
        return Err(StatError::InvalidParameter(
            "a search model takes a context of 4 or more, batches of 2 or more and steps",
        ));
    }
    let ex: Vec<&Example> = examples
        .iter()
        .filter(|e| !e.query.trim().is_empty() && !e.passage.trim().is_empty())
        .collect();
    if ex.len() < MIN_EXAMPLES {
        return Err(StatError::NotEnoughData {
            needed: MIN_EXAMPLES,
            got: ex.len(),
        });
    }
    let mut corpus: Vec<&str> = Vec::with_capacity(2 * ex.len() + texts.len());
    for e in &ex {
        corpus.push(&e.query);
        corpus.push(&e.passage);
    }
    corpus.extend(texts.iter().map(AsRef::as_ref));
    let tok = Tokenizer::new(&build_vocab(&corpus, o.vocab)?);
    let shape = BertConfig {
        max_len: o.context,
        types: 1,
        dropout: 0.0,
        ..o.shape
    };
    let mut tape = Tape::<f32>::new();
    let mut rng = Rng::seed_from_u64(o.seed);
    let mut bert = Bert::new(&mut tape, shape, tok.len(), 1, &mut rng)?;
    bert.pad_id = tok.pad_id();
    if !o.reranker {
        // An embedding model has no use for the pooler or the head.
        let pooler = <Linear as Module<f32>>::params(&bert.pooler);
        for p in pooler.into_iter().chain(bert.head_params::<f32>()) {
            tape.set_trainable(p, false)?;
        }
    }
    let mut opt = Optimizer::adamw(o.lr).clip_grad_norm(1.0);
    let mut t = Teacher {
        o,
        tok: &tok,
        ids: Vec::new(),
        rows: Vec::new(),
        flat: Vec::new(),
        share: Vec::new(),
        labels: Vec::new(),
        order: Vec::new(),
    };
    let mut order: Vec<usize> = (0..ex.len()).collect();
    for epoch in 0..o.epochs {
        rng.shuffle(&mut order);
        let (mut sum, mut steps) = (0.0, 0usize);
        for chunk in order.chunks(o.batch) {
            if chunk.len() < 2 {
                break; // a batch of one has nothing to tell apart
            }
            let loss = if o.reranker {
                t.rank_loss(&mut tape, &mut bert, chunk, &ex, &mut rng)?
            } else {
                t.embed_loss(&mut tape, &mut bert, chunk, &ex)?
            };
            let v = f64::from(tape.value(loss)?.item()?);
            if !v.is_finite() {
                return Err(StatError::NaNInput);
            }
            tape.backward(loss)?;
            opt.step(&mut tape)?;
            tape.clear_grads();
            tape.reset();
            sum += v;
            steps += 1;
        }
        #[allow(clippy::cast_precision_loss)]
        let mean = sum / steps.max(1) as f64;
        if steps > 0 && !progress(epoch + 1, o.epochs, mean) {
            break;
        }
    }
    save(path.as_ref(), &tape, &bert, &shape, &tok, o.reranker)
}

/// Frames and lays out texts, with buffers kept from step to step.
struct Teacher<'a> {
    o: EncoderTeaching,
    tok: &'a Tokenizer,
    ids: Vec<u32>,
    /// Each framed row's start and length in `ids`.
    rows: Vec<(usize, usize)>,
    flat: Vec<u32>,
    share: Vec<f32>,
    labels: Vec<f32>,
    order: Vec<usize>,
}

impl Teacher<'_> {
    /// Frames a text as the encoder does: `[CLS] text [SEP]`, cut to fit.
    fn single(&mut self, s: &str) {
        let from = self.ids.len();
        self.ids.push(self.tok.id(CLS));
        self.tok
            .each_id(s, self.o.context - 2, &mut |i| self.ids.push(i));
        self.ids.push(self.tok.id(SEP));
        self.rows.push((from, self.ids.len() - from));
    }

    /// Frames a question and a passage as the encoder does:
    /// `[CLS] q [SEP] p [SEP]`, the longer one cut first until they fit.
    fn pair(&mut self, q: &str, p: &str) {
        let (mut a, mut b) = (Vec::new(), Vec::new());
        self.tok.each_id(q, usize::MAX, &mut |i| a.push(i));
        self.tok.each_id(p, usize::MAX, &mut |i| b.push(i));
        let (na, nb) = fit(a.len(), b.len(), self.o.context - 3);
        let from = self.ids.len();
        self.ids.push(self.tok.id(CLS));
        self.ids.extend_from_slice(&a[..na]);
        self.ids.push(self.tok.id(SEP));
        self.ids.extend_from_slice(&b[..nb]);
        self.ids.push(self.tok.id(SEP));
        self.rows.push((from, self.ids.len() - from));
    }

    /// The framed rows, padded to the longest with `[PAD]`: their tokens
    /// in `flat`, and the length of each row.
    fn pad(&mut self) -> usize {
        let s = self.rows.iter().map(|r| r.1).max().unwrap_or(1);
        self.flat.clear();
        for &(from, len) in &self.rows {
            self.flat.extend_from_slice(&self.ids[from..from + len]);
            self.flat
                .resize(self.flat.len() + s - len, self.tok.pad_id());
        }
        s
    }

    /// The unit-length mean of each text's token vectors, as the encoder
    /// pools them, `[texts, dim]`.
    fn embed(&mut self, tape: &mut Tape<f32>, bert: &mut Bert, texts: &[&str]) -> Result<Var> {
        self.ids.clear();
        self.rows.clear();
        for s in texts {
            self.single(s);
        }
        let s = self.pad();
        let n = texts.len();
        self.share.clear();
        for &(_, len) in &self.rows {
            #[allow(clippy::cast_precision_loss)]
            let w = 1.0 / len as f32;
            self.share
                .extend((0..s).map(|j| if j < len { w } else { 0.0 }));
        }
        let z = bert.encode(tape, &self.flat, n, None)?;
        let w = tape.input_slice(&[n, s, 1], &self.share)?;
        let z = tape.mul(z, w)?;
        let z = tape.sum(z, 1, false)?;
        let sq = tape.mul(z, z)?;
        let norm = tape.sum(sq, 1, true)?;
        let norm = tape.shift(norm, 1e-12)?;
        let norm = tape.sqrt(norm)?;
        tape.div(z, norm)
    }

    /// InfoNCE over the batch, both ways: each question's own passage
    /// against the batch's others, and each passage's own question.
    fn embed_loss(
        &mut self,
        tape: &mut Tape<f32>,
        bert: &mut Bert,
        part: &[usize],
        ex: &[&Example],
    ) -> Result<Var> {
        let qs: Vec<&str> = part.iter().map(|&i| ex[i].query.as_str()).collect();
        let ps: Vec<&str> = part.iter().map(|&i| ex[i].passage.as_str()).collect();
        let q = self.embed(tape, bert, &qs)?;
        let p = self.embed(tape, bert, &ps)?;
        let pt = tape.transpose(p, 0, 1)?;
        let logits = tape.matmul(q, pt)?;
        #[allow(clippy::cast_possible_truncation)]
        let logits = tape.scale(logits, (1.0 / self.o.temperature) as f32)?;
        self.order.clear();
        self.order.extend(0..part.len());
        let a = tape.cross_entropy(logits, &self.order)?;
        let lt = tape.transpose(logits, 0, 1)?;
        let b = tape.cross_entropy(lt, &self.order)?;
        let l = tape.add(a, b)?;
        tape.scale(l, 0.5)
    }

    /// For each question with its passage and `negatives` passages of
    /// other questions, the cross-entropy of a softmax over them that
    /// should pick its own passage, which teaches the order quickly, plus
    /// the binary cross-entropy of each pair, which keeps a score's
    /// sigmoid a chance that the passage answers.
    fn rank_loss(
        &mut self,
        tape: &mut Tape<f32>,
        bert: &mut Bert,
        part: &[usize],
        ex: &[&Example],
        rng: &mut Rng,
    ) -> Result<Var> {
        let k = self.o.negatives + 1;
        self.ids.clear();
        self.rows.clear();
        self.labels.clear();
        for &i in part {
            let e = ex[i];
            self.pair(&e.query, &e.passage);
            self.labels.push(1.0);
            for _ in 0..self.o.negatives {
                // A passage of another question; one that happens to be the
                // same passage is not a wrong answer. With none found, the
                // slot is the question with an empty passage.
                let mut p = "";
                for _ in 0..8 {
                    #[allow(clippy::cast_possible_truncation)]
                    let other = ex[rng.below(ex.len() as u64)? as usize];
                    if other.passage != e.passage {
                        p = &other.passage;
                        break;
                    }
                }
                self.pair(&e.query, p);
                self.labels.push(0.0);
            }
        }
        let rows = self.rows.len();
        self.pad();
        let logits = bert.logits(tape, &self.flat, rows)?;
        let grid = tape.reshape(logits, &[part.len(), k])?;
        self.order.clear();
        self.order.resize(part.len(), 0);
        let list = tape.cross_entropy(grid, &self.order)?;
        let flat = tape.reshape(logits, &[rows])?;
        let y = tape.input_slice(&[rows], &self.labels)?;
        let pairs = bce_with_logits(tape, flat, y)?;
        tape.add(list, pairs)
    }
}

/// Writes the model with the names and metadata of a BERT converted from
/// Hugging Face, matrices as `[out, in]`.
fn save(
    path: &Path,
    tape: &Tape<f32>,
    b: &Bert,
    c: &BertConfig,
    tok: &Tokenizer,
    reranker: bool,
) -> Result<()> {
    let mut plain: Vec<(String, Var)> = vec![
        ("embeddings.word_embeddings.weight".into(), b.words.weight),
        (
            "embeddings.position_embeddings.weight".into(),
            b.positions.weight,
        ),
        (
            "embeddings.token_type_embeddings.weight".into(),
            b.types.weight,
        ),
    ];
    let mut turned: Vec<(String, Var)> = Vec::new();
    let norm = |plain: &mut Vec<(String, Var)>, name: &str, n: &LayerNorm| {
        plain.push((format!("{name}.weight"), n.gamma));
        plain.push((format!("{name}.bias"), n.beta));
    };
    let linear = |plain: &mut Vec<(String, Var)>,
                  turned: &mut Vec<(String, Var)>,
                  name: &str,
                  l: &Linear| {
        turned.push((format!("{name}.weight"), l.weight));
        if let Some(bias) = l.bias {
            plain.push((format!("{name}.bias"), bias));
        }
    };
    norm(&mut plain, "embeddings.LayerNorm", &b.norm);
    for (i, l) in b.layers.iter().enumerate() {
        let p = format!("encoder.layer.{i}.");
        let a = &l.attn;
        for (name, proj) in [("query", &a.q), ("key", &a.k), ("value", &a.v)] {
            linear(
                &mut plain,
                &mut turned,
                &format!("{p}attention.self.{name}"),
                proj,
            );
        }
        linear(
            &mut plain,
            &mut turned,
            &format!("{p}attention.output.dense"),
            &a.out,
        );
        norm(
            &mut plain,
            &format!("{p}attention.output.LayerNorm"),
            &l.norm1,
        );
        linear(
            &mut plain,
            &mut turned,
            &format!("{p}intermediate.dense"),
            &l.ff1,
        );
        linear(&mut plain, &mut turned, &format!("{p}output.dense"), &l.ff2);
        norm(&mut plain, &format!("{p}output.LayerNorm"), &l.norm2);
    }
    if reranker {
        linear(&mut plain, &mut turned, "pooler.dense", &b.pooler);
        linear(&mut plain, &mut turned, "classifier", &b.head);
    }
    let int = |v: usize| Value::Int(i64::try_from(v).unwrap_or(i64::MAX));
    let text = |s: &str| Value::String(s.to_owned());
    let mut md = Metadata::new();
    md.insert("general.architecture", text("bert"));
    md.insert("general.name", text("taught from scratch"));
    md.insert("bert.embedding_length", int(c.dim));
    md.insert("bert.block_count", int(c.depth));
    md.insert("bert.attention.head_count", int(c.heads));
    md.insert("bert.feed_forward_length", int(c.hidden));
    md.insert("bert.context_length", int(c.max_len));
    md.insert("bert.token_type_count", int(1));
    md.insert("bert.pooling_type", int(if reranker { 4 } else { 1 }));
    let eps = if c.eps > 0.0 { c.eps } else { 1e-12 };
    md.insert("bert.attention.layer_norm_epsilon", Value::Float(eps));
    md.insert("tokenizer.ggml.model", text("bert"));
    md.insert(
        "tokenizer.ggml.tokens",
        Value::Strings(tok.vocab().to_vec()),
    );
    // The vocabulary was built uncased.
    md.insert("tokenizer.ggml.lowercase", Value::Bool(true));
    Weights::new()
        .with_metadata(md)
        .params("", tape, &plain)?
        .turned("", tape, &turned)?
        .save(path)
}

/// Makes examples from passages alone, for a collection no questions were
/// written for: each passage of at least 8 words gives a question of a run
/// of its words, about a sixth of them (3 to 32), and itself without that
/// run as the answer (the inverse cloze task of Lee et al., 2019). Shorter
/// passages are left out.
///
/// ```
/// use mimir::text::self_examples;
///
/// let ex = self_examples(&["one two three four five six seven eight nine"], 1);
/// assert_eq!(ex.len(), 1);
/// assert_eq!(ex[0].query.split(' ').count(), 3);
/// assert_eq!(ex[0].passage.split(' ').count(), 6);
/// ```
#[must_use]
pub fn self_examples<S: AsRef<str>>(passages: &[S], seed: u64) -> Vec<Example> {
    let mut rng = Rng::seed_from_u64(seed);
    let mut out = Vec::new();
    for p in passages {
        let words: Vec<&str> = p.as_ref().split_whitespace().collect();
        if words.len() < 8 {
            continue;
        }
        let n = (words.len() / 6).clamp(3, 32);
        #[allow(clippy::cast_possible_truncation)]
        let at = rng.below((words.len() - n + 1) as u64).unwrap_or(0) as usize;
        let query = words[at..at + n].join(" ");
        let rest: Vec<&str> = words[..at]
            .iter()
            .chain(&words[at + n..])
            .copied()
            .collect();
        out.push(Example {
            query,
            passage: rest.join(" "),
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::Encoder;

    fn examples() -> Vec<Example> {
        let topics = [
            ("cats", "a cat purrs and chases mice around the old barn"),
            ("rain", "rain falls from grey clouds and fills the rivers"),
            ("bread", "bread is baked from flour water yeast and salt"),
            ("trains", "a train runs on steel rails between the stations"),
            ("chess", "chess is a board game of kings queens and pawns"),
            ("honey", "bees make honey from the nectar of many flowers"),
            ("snow", "snow is frozen water that covers the winter hills"),
            ("ships", "a ship sails across the sea with cargo and crew"),
            ("apples", "apples grow on trees in the orchard every autumn"),
            ("music", "music is played on pianos violins and guitars"),
        ];
        topics
            .iter()
            .map(|(q, p)| Example {
                query: format!("tell me about {q}"),
                passage: (*p).to_owned(),
            })
            .collect()
    }

    fn small(reranker: bool) -> EncoderTeaching {
        EncoderTeaching {
            reranker,
            shape: BertConfig {
                dim: 32,
                depth: 2,
                heads: 2,
                hidden: 64,
                ..BertConfig::TINY
            },
            vocab: 400,
            context: 32,
            epochs: 60,
            batch: 10,
            lr: 2e-3,
            ..EncoderTeaching::default()
        }
    }

    #[test]
    fn rejects_too_few_examples() {
        let path = std::env::temp_dir().join("mimir-teach-few.mim");
        let r = teach_encoder(
            &path,
            &examples()[..3],
            &[] as &[&str],
            &small(false),
            |_, _, _| true,
        );
        assert!(matches!(r, Err(StatError::NotEnoughData { .. })));
    }

    #[test]
    fn teaches_an_embedding_model_that_the_encoder_opens() {
        let path = std::env::temp_dir().join("mimir-teach-embed.mim");
        let ex = examples();
        let mut losses = Vec::new();
        let r = teach_encoder(&path, &ex, &[] as &[&str], &small(false), |_, _, l| {
            losses.push(l);
            true
        });
        assert!(r.is_ok(), "{r:?}");
        assert!(losses[losses.len() - 1] < losses[0] * 0.5, "{losses:?}");
        let mut enc = match Encoder::open(&path) {
            Ok(e) => e,
            Err(e) => panic!("open: {e}"),
        };
        assert!(!enc.reranks());
        let qs: Vec<&str> = ex.iter().map(|e| e.query.as_str()).collect();
        let ps: Vec<&str> = ex.iter().map(|e| e.passage.as_str()).collect();
        let (q, p) = match (enc.embed_queries(&qs), enc.embed_documents(&ps)) {
            (Ok(q), Ok(p)) => (q, p),
            _ => panic!("embed"),
        };
        let d = enc.width();
        // Each question is nearest its own passage.
        for i in 0..ex.len() {
            let dot = |j: usize| -> f32 {
                q[i * d..(i + 1) * d]
                    .iter()
                    .zip(&p[j * d..(j + 1) * d])
                    .map(|(a, b)| a * b)
                    .sum()
            };
            let best = (0..ex.len()).max_by(|&a, &b| dot(a).total_cmp(&dot(b)));
            assert_eq!(best, Some(i), "question {i}");
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn teaches_a_reranker_that_the_encoder_opens() {
        let path = std::env::temp_dir().join("mimir-teach-rank.mim");
        let ex = examples();
        let r = teach_encoder(&path, &ex, &[] as &[&str], &small(true), |_, _, _| true);
        assert!(r.is_ok(), "{r:?}");
        let mut enc = match Encoder::open(&path) {
            Ok(e) => e,
            Err(e) => panic!("open: {e}"),
        };
        assert!(enc.reranks());
        let ps: Vec<&str> = ex.iter().map(|e| e.passage.as_str()).collect();
        let mut right = 0;
        for (i, e) in ex.iter().enumerate() {
            let s = enc.rank(&e.query, &ps).unwrap_or_default();
            let best = (0..ps.len()).max_by(|&a, &b| s[a].total_cmp(&s[b]));
            right += usize::from(best == Some(i));
        }
        assert!(right >= 8, "{right} of 10");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn self_examples_leave_the_run_out() {
        let ex = self_examples(&["a b c d e f g h i j k l", "too short"], 3);
        assert_eq!(ex.len(), 1);
        let (q, p) = (&ex[0].query, &ex[0].passage);
        assert_eq!(q.split(' ').count() + p.split(' ').count(), 12);
        assert!(!p.contains(q.as_str()));
    }
}
