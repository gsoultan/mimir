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

//! Message passing over a graph's edges, for graph layers: `aggregate`
//! (each edge `e = j → i` adds `w_e · x[j]` into row `i`) and
//! `segment_sum` (each edge's values summed into its target row). The
//! edge lists are copied into the tape's index store, so a step
//! allocates nothing after the first.

use super::{bad, Op, Tape, Var};
use crate::error::Result;
use crate::tensor::{Float, Shape};

impl<T: Float> Tape<T> {
    /// Checks and stores `src` and `dst` (node indices below `nodes`),
    /// returning where they start in `ids`.
    fn store_edges(&mut self, src: Option<&[usize]>, dst: &[usize], nodes: usize) -> Result<usize> {
        if src.is_some_and(|s| s.len() != dst.len()) {
            return Err(bad("as many edge sources as targets"));
        }
        let srcs = src.unwrap_or(&[]);
        if srcs.iter().chain(dst).any(|&v| v >= nodes) {
            return Err(bad("edge node out of range"));
        }
        let at = self.ids.len();
        self.ids.extend_from_slice(srcs);
        self.ids.extend_from_slice(dst);
        Ok(at)
    }

    /// Groups the `e` edges by their key (`ids[keys..keys + e]`, below
    /// `n`), a stable counting sort: appends `n + 1` row starts then the
    /// `e` edge numbers in row order to `ids`, returning where they
    /// start. The caller truncates `ids` back.
    fn group_edges(&mut self, keys: usize, e: usize, n: usize) -> usize {
        let at = self.ids.len();
        self.ids.resize(at + n + 1 + e, 0);
        let (head, tail) = self.ids.split_at_mut(at);
        let (offs, order) = tail.split_at_mut(n + 1);
        let k = &head[keys..keys + e];
        for &v in k {
            offs[v + 1] += 1;
        }
        for i in 0..n {
            offs[i + 1] += offs[i];
        }
        // Fill with a running cursor per row, kept in order[] positions.
        for (edge, &v) in k.iter().enumerate() {
            let slot = offs[v];
            order[slot] = edge;
            offs[v] += 1;
        }
        // offs now holds the row ends: shift back to starts.
        for i in (1..=n).rev() {
            offs[i] = offs[i - 1];
        }
        offs[0] = 0;
        at
    }

    /// `out[r] += Σ_{edges of row r} w(edge) ⊙ x[other(edge)]` in
    /// parallel over rows, rows from `group_edges` at `g`.
    #[allow(clippy::too_many_arguments)]
    fn gather_rows(
        &self,
        out: &mut [T],
        g: usize,
        n: usize,
        xd: &[T],
        other: &[usize],
        wd: Option<&[T]>,
        f: usize,
        heads: usize,
    ) {
        let (offs, order) = self.ids[g..].split_at(n + 1);
        let order = &order[..other.len()];
        let c = f / heads;
        let work = (other.len() / n.max(1) + 1) * f;
        crate::ml::par::rows(out, f, work, |first, block| {
            for (j, yr) in block.chunks_exact_mut(f).enumerate() {
                let r = first + j;
                for &k in &order[offs[r]..offs[r + 1]] {
                    let xr = &xd[other[k] * f..(other[k] + 1) * f];
                    for h in 0..heads {
                        let wv = wd.map_or(T::ONE, |w| w[k * heads + h]);
                        for (o, &v) in yr[h * c..(h + 1) * c]
                            .iter_mut()
                            .zip(&xr[h * c..(h + 1) * c])
                        {
                            *o += wv * v;
                        }
                    }
                }
            }
        });
    }

    /// `y[i] = Σ_{e = j → i} w_e ⊙ x[j]` over the edges `src[e] → dst[e]`,
    /// `x` `[nodes, heads·c]` and `y` `[nodes_out, heads·c]`. `w` is
    /// `[edges, heads]`, one weight per edge and head (each head's `c`
    /// features scaled by its own), or `None` for weight 1.
    pub fn aggregate(
        &mut self,
        x: Var,
        w: Option<Var>,
        src: &[usize],
        dst: &[usize],
        nodes_out: usize,
    ) -> Result<Var> {
        let sx = self.shape_of(x)?;
        let [n, f] = *sx.dims() else {
            return Err(bad("aggregate needs [nodes, features]"));
        };
        let e = dst.len();
        let heads = match w {
            Some(w) => {
                let sw = self.shape_of(w)?;
                match *sw.dims() {
                    [we, h] if we == e && h > 0 && f % h == 0 => h,
                    _ => {
                        return Err(bad(
                            "edge weights must be [edges, heads], heads dividing the features",
                        ))
                    }
                }
            }
            None => 1,
        };
        let at = self.store_edges(Some(src), dst, n.max(nodes_out))?;
        if dst.iter().any(|&d| d >= nodes_out) || src.iter().any(|&s| s >= n) {
            self.ids.truncate(at);
            return Err(bad("edge node out of range"));
        }
        let so = Shape::new(&[nodes_out, f])?;
        let mut out = self.take(so.numel())?;
        let g = self.group_edges(at + e, e, nodes_out);
        {
            let xd = self.data(x.0);
            let wd = w.map(|w| self.data(w.0));
            self.gather_rows(
                &mut out,
                g,
                nodes_out,
                xd,
                &self.ids[at..at + e],
                wd,
                f,
                heads,
            );
        }
        self.ids.truncate(g);
        let ng = self.ng(x.0) || w.is_some_and(|w| self.ng(w.0));
        Ok(self.push(
            so,
            out,
            Op::Aggregate {
                x: x.0,
                w: w.map_or(usize::MAX, |w| w.0),
                at,
                e,
                heads,
            },
            ng,
        ))
    }

    /// `y[i] = Σ_{e: dst[e] = i} v[e]` for `v` `[edges, k]`: `[nodes, k]`.
    pub fn segment_sum(&mut self, v: Var, dst: &[usize], nodes: usize) -> Result<Var> {
        let sv = self.shape_of(v)?;
        let [e, k] = *sv.dims() else {
            return Err(bad("segment_sum needs [edges, k]"));
        };
        if e != dst.len() {
            return Err(bad("one target per edge"));
        }
        let at = self.store_edges(None, dst, nodes)?;
        let so = Shape::new(&[nodes, k])?;
        let mut out = self.take(so.numel())?;
        {
            let vd = self.data(v.0);
            for (r, &d) in self.ids[at..at + e].iter().enumerate() {
                for (o, &x) in out[d * k..(d + 1) * k]
                    .iter_mut()
                    .zip(&vd[r * k..(r + 1) * k])
                {
                    *o += x;
                }
            }
        }
        let ng = self.ng(v.0);
        Ok(self.push(so, out, Op::SegmentSum { v: v.0, at, e }, ng))
    }

    /// `y[i] = max_{e: dst[e] = i} v[e]` in each column of `v` (`[edges,
    /// k]`): `[nodes, k]`, zero for a node that no edge goes to. Values that
    /// tie share the gradient equally.
    pub fn segment_max(&mut self, v: Var, dst: &[usize], nodes: usize) -> Result<Var> {
        let sv = self.shape_of(v)?;
        let [e, k] = *sv.dims() else {
            return Err(bad("segment_max needs [edges, k]"));
        };
        if e != dst.len() {
            return Err(bad("one target per edge"));
        }
        let at = self.store_edges(None, dst, nodes)?;
        let so = Shape::new(&[nodes, k])?;
        let mut out = self.take(so.numel())?;
        out.fill(T::NEG_INFINITY);
        let vd = self.data(v.0);
        for (r, &d) in self.ids[at..at + e].iter().enumerate() {
            let row = &mut out[d * k..(d + 1) * k];
            for (o, &x) in row.iter_mut().zip(&vd[r * k..(r + 1) * k]) {
                // A NaN stays.
                if x > *o || x.is_nan() {
                    *o = x;
                }
            }
        }
        // `seen` marks the nodes that an edge goes to.
        let seen = self.ids.len();
        self.ids.resize(seen + nodes, 0);
        for i in at..at + e {
            let d = self.ids[i];
            self.ids[seen + d] = 1;
        }
        for (row, &s) in out.chunks_exact_mut(k.max(1)).zip(&self.ids[seen..]) {
            if s == 0 {
                row.fill(T::ZERO);
            }
        }
        self.ids.truncate(seen);
        let ng = self.ng(v.0);
        Ok(self.push(so, out, Op::SegmentMax { v: v.0, at, e }, ng))
    }

    pub(super) fn back_segment_max(
        &mut self,
        [v, y]: [usize; 2],
        at: usize,
        e: usize,
        dy: &[T],
    ) -> Result<()> {
        let k = self.shape(v).dims()[1];
        // How many values share each maximum.
        let mut ties = self.take(dy.len())?;
        let mut g = self.take(e * k)?;
        let (vd, top) = (self.data(v), self.data(y));
        let dst = &self.ids[at..at + e];
        for (r, &d) in dst.iter().enumerate() {
            for j in d * k..(d + 1) * k {
                if vd[r * k + j - d * k] == top[j] {
                    ties[j] += T::ONE;
                }
            }
        }
        for (r, &d) in dst.iter().enumerate() {
            for j in d * k..(d + 1) * k {
                let i = r * k + j - d * k;
                if vd[i] == top[j] {
                    g[i] = dy[j] / ties[j];
                }
            }
        }
        self.give(ties);
        self.acc(v, g);
        Ok(())
    }

    pub(super) fn back_aggregate(
        &mut self,
        x: usize,
        w: usize,
        at: usize,
        e: usize,
        heads: usize,
        dy: &[T],
    ) -> Result<()> {
        let f = self.shape(x).dims()[1];
        let c = f / heads;
        let has_w = w != usize::MAX;
        if self.ng(x) {
            let n = self.shape(x).dims()[0];
            let mut g = self.take(self.shape(x).numel())?;
            let gr = self.group_edges(at, e, n);
            {
                let wd = has_w.then(|| self.data(w));
                self.gather_rows(
                    &mut g,
                    gr,
                    n,
                    dy,
                    &self.ids[at + e..at + 2 * e],
                    wd,
                    f,
                    heads,
                );
            }
            self.ids.truncate(gr);
            self.acc(x, g);
        }
        if has_w && self.ng(w) {
            let mut g = self.take_dirty(e * heads)?;
            {
                let xd = self.data(x);
                let (s, d) = (&self.ids[at..at + e], &self.ids[at + e..at + 2 * e]);
                crate::ml::par::rows(&mut g, heads, 2 * f, |first, block| {
                    for (j, gk) in block.chunks_exact_mut(heads).enumerate() {
                        let k = first + j;
                        let (xr, yr) =
                            (&xd[s[k] * f..(s[k] + 1) * f], &dy[d[k] * f..(d[k] + 1) * f]);
                        for (h, o) in gk.iter_mut().enumerate() {
                            *o = xr[h * c..(h + 1) * c]
                                .iter()
                                .zip(&yr[h * c..(h + 1) * c])
                                .map(|(&a, &b)| a * b)
                                .sum();
                        }
                    }
                });
            }
            self.acc(w, g);
        }
        Ok(())
    }

    pub(super) fn back_segment_sum(
        &mut self,
        v: usize,
        at: usize,
        e: usize,
        dy: &[T],
    ) -> Result<()> {
        let k = self.shape(v).dims()[1];
        let mut g = self.take_dirty(e * k)?;
        for (r, &d) in self.ids[at..at + e].iter().enumerate() {
            g[r * k..(r + 1) * k].copy_from_slice(&dy[d * k..(d + 1) * k]);
        }
        self.acc(v, g);
        Ok(())
    }
}
