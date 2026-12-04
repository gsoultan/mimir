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

package survival

import "math"

// cholesky factors the symmetric positive definite p×p matrix a, row by
// row, into a lower triangle, or reports false.
func cholesky(a []float64, p int) ([]float64, bool) {
	l := make([]float64, p*p)
	for i := range p {
		for j := 0; j <= i; j++ {
			s := a[i*p+j]
			for k := range j {
				s -= l[i*p+k] * l[j*p+k]
			}
			if i == j {
				if !(s > 1e-12*math.Max(1, math.Abs(a[i*p+i]))) {
					return nil, false
				}
				l[i*p+i] = math.Sqrt(s)
			} else {
				l[i*p+j] = s / l[j*p+j]
			}
		}
	}
	return l, true
}

// cholSolve solves l lᵀ x = b.
func cholSolve(l, b []float64, p int) []float64 {
	y := make([]float64, p)
	for i := range p {
		s := b[i]
		for k := range i {
			s -= l[i*p+k] * y[k]
		}
		y[i] = s / l[i*p+i]
	}
	for i := p - 1; i >= 0; i-- {
		s := y[i]
		for k := i + 1; k < p; k++ {
			s -= l[k*p+i] * y[k]
		}
		y[i] = s / l[i*p+i]
	}
	return y
}

// solveSPD solves a x = b for a symmetric positive definite a.
func solveSPD(a, b []float64, p int) ([]float64, bool) {
	l, ok := cholesky(a, p)
	if !ok {
		return nil, false
	}
	return cholSolve(l, b, p), true
}

// invertSPD returns the inverse of a symmetric positive definite a.
func invertSPD(a []float64, p int) ([]float64, bool) {
	l, ok := cholesky(a, p)
	if !ok {
		return nil, false
	}
	inv := make([]float64, p*p)
	e := make([]float64, p)
	for j := range p {
		clear(e)
		e[j] = 1
		col := cholSolve(l, e, p)
		for i := range p {
			inv[i*p+j] = col[i]
		}
	}
	return inv, true
}
