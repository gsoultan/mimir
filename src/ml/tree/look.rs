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

//! Fitted trees, to look at.

use super::grow::{Tree, LEAF, NO_SET};

/// A tree of a fitted model, to look at: to draw it, to explain an answer, or
/// to carry the model elsewhere. Node 0 is the root, and each node comes before
/// those that follow it.
///
/// ```
/// use mimir::linalg::Matrix;
/// use mimir::ml::{DecisionTreeRegressor, Question, TreeNode};
/// use mimir::random::Rng;
///
/// # fn main() -> mimir::Result<()> {
/// let x = Matrix::from_rows(&[vec![1.0], vec![2.0], vec![8.0], vec![9.0]])?;
/// let y = [0.0, 0.0, 5.0, 5.0];
/// let m = DecisionTreeRegressor::new().fit(&x, &y, &mut Rng::seed_from_u64(1))?;
/// let tree = m.trees().next().expect("one tree");
/// let Some(TreeNode::Split { question, right, .. }) = tree.node(0) else {
///     panic!("the root splits");
/// };
/// assert_eq!(question, Question::AtMost(5.0));
/// let Some(TreeNode::Leaf { values, .. }) = tree.node(right) else {
///     panic!("nothing more to ask");
/// };
/// assert_eq!(values, [5.0]);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Copy)]
pub struct FittedTree<'a>(&'a Tree);

/// What a [`TreeNode::Split`] asks of its feature. A yes goes left.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Question<'a> {
    /// Whether it is at most this.
    AtMost(f64),
    /// Whether it is one of these categories.
    OneOf(Categories<'a>),
}

/// The categories that a split sends left.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Categories<'a> {
    bits: &'a [u64],
    width: u32,
}

impl<'a> Categories<'a> {
    /// Whether category `c` is among them.
    pub fn has(self, c: usize) -> bool {
        let word = self.bits.get(c >> 6);
        word.is_some_and(|w| w >> (c & 63) & 1 == 1)
    }

    /// Each of them, in order.
    pub fn iter(self) -> impl Iterator<Item = usize> + 'a {
        (0..self.bits.len() * 64).filter(move |&c| self.has(c))
    }

    /// How many columns tell the category, one for each, from the split's
    /// feature on; 0 if that column holds its number.
    pub fn columns(self) -> usize {
        self.width as usize
    }
}

/// A node of a [`FittedTree`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TreeNode<'a> {
    /// A question, and where the rows go.
    Split {
        /// The column asked about.
        feature: usize,
        /// What is asked.
        question: Question<'a>,
        /// Whether a missing value, NaN, goes left.
        missing_left: bool,
        /// The node that follows for a yes.
        left: usize,
        /// The node that follows for a no.
        right: usize,
    },
    /// What the rows that end here get: a value, or one for each class.
    Leaf {
        /// The number of the leaf.
        leaf: usize,
        /// Its values. A model whose leaves hold lines
        /// ([`linear_leaves`](super::GradientBoostingRegressor::linear_leaves))
        /// adds [`FittedTree::line`] to them.
        values: &'a [f64],
    },
}

/// A feature's part in the line of a leaf: `slope` times what the value,
/// kept within `from..=to`, is above `middle`. A missing one counts as
/// `missing`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinePart {
    /// The column.
    pub feature: usize,
    /// What one more of it adds.
    pub slope: f64,
    /// What is taken off.
    pub middle: f64,
    /// The least it counts as.
    pub from: f64,
    /// The most it counts as.
    pub to: f64,
    /// What a missing value counts as.
    pub missing: f64,
}

impl<'a> FittedTree<'a> {
    pub(super) fn of(tree: &'a Tree) -> Self {
        Self(tree)
    }

    /// The number of nodes, leaves included.
    pub fn n_nodes(self) -> usize {
        self.0.nodes.len()
    }

    /// The number of questions to the farthest leaf.
    pub fn depth(self) -> usize {
        self.0.depth()
    }

    /// Node `i`, if there is one.
    pub fn node(self, i: usize) -> Option<TreeNode<'a>> {
        let (tree, n) = (self.0, self.0.nodes.get(i)?);
        if n.feature == LEAF {
            let leaf = n.left as usize;
            let from = leaf * tree.width;
            return Some(TreeNode::Leaf {
                leaf,
                values: tree.values.get(from..from + tree.width)?,
            });
        }
        let question = if n.set == NO_SET {
            Question::AtMost(n.threshold)
        } else {
            let set = tree.sets.get(n.set as usize)?;
            Question::OneOf(Categories {
                bits: &set.bits,
                width: set.width,
            })
        };
        Some(TreeNode::Split {
            feature: n.feature as usize,
            question,
            missing_left: n.miss_left,
            left: n.left as usize,
            right: n.right as usize,
        })
    }

    /// The parts of the line that leaf number `leaf` adds to its value; none if
    /// its value is all.
    pub fn line(self, leaf: usize) -> impl Iterator<Item = LinePart> + 'a {
        let terms = self.0.lines.as_ref().map_or(&[][..], |l| l.terms(leaf));
        terms.iter().map(|t| LinePart {
            feature: t.feature as usize,
            slope: t.slope,
            middle: t.mid,
            from: t.lo,
            to: t.hi,
            missing: t.none,
        })
    }
}
