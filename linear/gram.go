// Copyright (c) 2026 Gembit Soultan Shirazi
// SPDX-License-Identifier: Apache-2.0
//
// This file is part of mimir, a pure-Go machine learning framework,
// created and owned by Gembit Soultan Shirazi.
// It is licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License in the LICENSE file at the root
// of this repository or at http://www.apache.org/licenses/LICENSE-2.0.
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.

package linear

import (
	"sync"

	"github.com/gsoultan/mimir/tabular"
)

// gramMax is the most features whose products are kept: each worker
// holds one f×f table of them.
const gramMax = 1024

// useGram reports whether coordinate descent should work from the
// features' products rather than from the rows: it then reads every row
// once instead of once per pass, which is far faster when there are many
// more rows than features.
func useGram(n, f int) bool { return f > 0 && f <= gramMax && n >= 4*f }

// gram returns the products of d's standardized features, G[j*f+k] =
// x_j·x_k / n, and their products with the centred answers, c[j] =
// x_j·(y - ymean) / n. It reads d row by row, in blocks shared by cores
// workers, and never holds the standardized features themselves.
func gram(s *standard, d tabular.Data, ymean float64, cores int) (g, c []float64) {
	n, f := s.n, s.f
	const block = 1024
	workers := max(1, min(cores, (n+block-1)/block))
	type part struct{ g, c []float64 }
	parts := make([]part, workers)
	var wg sync.WaitGroup
	for w := range workers {
		wg.Go(func() {
			g, c := make([]float64, f*f), make([]float64, f)
			v := make([]float64, f)
			for a := w * block; a < n; a += workers * block {
				for i := a; i < min(a+block, n); i++ {
					for j, x := range d.X[i*f : (i+1)*f] {
						v[j] = float64(s.at(x, j))
					}
					yc := float64(d.Y[i]) - ymean
					for j, vj := range v {
						if vj == 0 {
							continue
						}
						c[j] += vj * yc
						row := g[j*f : j*f+j+1]
						for k, vk := range v[:j+1] {
							row[k] += vj * vk
						}
					}
				}
			}
			parts[w] = part{g, c}
		})
	}
	wg.Wait()
	g, c = parts[0].g, parts[0].c
	for _, p := range parts[1:] {
		for i, v := range p.g {
			g[i] += v
		}
		for i, v := range p.c {
			c[i] += v
		}
	}
	inv := 1 / float64(n)
	for j := range f {
		c[j] *= inv
		for k := range j + 1 {
			v := g[j*f+k] * inv
			g[j*f+k], g[k*f+j] = v, v
		}
	}
	return g, c
}
