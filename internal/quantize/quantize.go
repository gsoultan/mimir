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


// Package quantize encodes float32 values in the block-quantized types
// mimir computes with, as ggml's reference quantizers do: Q8_0 as
// quantize_row_q8_0_ref, Q4_K as quantize_row_q4_K_ref, with its search
// for each sub-block's scale and minimum (make_qkx2_quants), and Q6_K as
// quantize_row_q6_K_ref (make_qx_quants).
package quantize

import (
	"encoding/binary"
	"fmt"
	"math"

	mimfile "github.com/gsoultan/mimir-model"

	"github.com/gsoultan/mimir/backend"
)

// Encode returns x quantized to dt, Q8_0, Q4_K or Q6_K, in its blocks. len(x)
// must be a whole number of blocks.
func Encode(dt backend.DType, x []float32) ([]byte, error) {
	size, ok := dt.Bytes(len(x))
	if !ok || !dt.IsQuantized() {
		return nil, fmt.Errorf("quantize: %d values as %s", len(x), dt)
	}
	out := make([]byte, size)
	switch dt {
	case backend.Q8_0:
		if err := mimfile.Quantize(mimfile.Q8_0, x, out); err != nil {
			return nil, err
		}
	case backend.Q4_K:
		for b := range len(x) / 256 {
			q4K(x[256*b:256*b+256], out[144*b:144*b+144])
		}
	case backend.Q6_K:
		for b := range len(x) / 256 {
			q6K(x[256*b:256*b+256], out[210*b:210*b+210])
		}
	default:
		return nil, fmt.Errorf("quantize: no encoder of %s", dt)
	}
	return out, nil
}

func nearest(x float32) int { return int(math.RoundToEven(float64(x))) }

func half(x float32) float32 { return mimfile.F16ToF32(mimfile.F32ToF16(x)) }

// q4K encodes 256 values as one Q4_K super-block: eight sub-blocks of 32,
// each with a 6-bit scale and minimum relative to the super-block's
// binary16 d and dmin, and 4-bit quants q, a value being d·sc·q - dmin·m.
func q4K(x []float32, dst []byte) {
	var (
		l, aux       [32]uint8
		ls           [256]uint8
		w            [32]float32
		scales, mins [8]float32
	)
	var maxScale, maxMin float32
	for j := range 8 {
		sub := x[32*j : 32*j+32]
		var sum2 float32
		for _, v := range sub {
			sum2 += v * v
		}
		av := float32(math.Sqrt(float64(sum2 / 32)))
		for i, v := range sub {
			w[i] = av + float32(math.Abs(float64(v)))
		}
		scales[j], mins[j] = qkx2(sub, w[:], l[:], aux[:])
		copy(ls[32*j:], l[:])
		maxScale = max(maxScale, scales[j])
		maxMin = max(maxMin, mins[j])
	}
	var invScale, invMin float32
	if maxScale > 0 {
		invScale = 63 / maxScale
	}
	if maxMin > 0 {
		invMin = 63 / maxMin
	}
	sc := dst[4:16]
	clear(sc)
	for j := range 8 {
		s := uint8(min(63, nearest(invScale*scales[j])))
		m := uint8(min(63, nearest(invMin*mins[j])))
		if j < 4 {
			sc[j], sc[j+4] = s, m
		} else {
			sc[j+4] = s&0xf | (m&0xf)<<4
			sc[j-4] |= (s >> 4) << 6
			sc[j] |= (m >> 4) << 6
		}
	}
	binary.LittleEndian.PutUint16(dst[0:], mimfile.F32ToF16(maxScale/63))
	binary.LittleEndian.PutUint16(dst[2:], mimfile.F32ToF16(maxMin/63))
	d, dmin := half(maxScale/63), half(maxMin/63)
	for j := range 8 {
		s, m := scaleMin(j, sc)
		dj := d * float32(s)
		if dj == 0 {
			continue
		}
		dm := dmin * float32(m)
		for i := range 32 {
			ls[32*j+i] = uint8(max(0, min(15, nearest((x[32*j+i]+dm)/dj))))
		}
	}
	qs := dst[16:144]
	for j := 0; j < 256; j += 64 {
		for i := range 32 {
			qs[j/2+i] = ls[j+i] | ls[j+i+32]<<4
		}
	}
}

// scaleMin unpacks the 6-bit scale and minimum of sub-block j from the
// twelve bytes q, as ggml's get_scale_min_k4.
func scaleMin(j int, q []byte) (sc, m uint8) {
	if j < 4 {
		return q[j] & 63, q[j+4] & 63
	}
	return q[j+4]&0xf | (q[j-4]>>6)<<4, q[j+4]>>4 | (q[j]>>6)<<4
}

// qkx2 fits x ≈ scale·l + min with l in [0, 15], min at most 0, minimizing
// the error weighted by w, as ggml's make_qkx2_quants with rmin -1,
// rdelta 0.1 and 20 steps does. It returns the scale and -min, and the
// quants in l; aux is scratch.
func qkx2(x, w []float32, l, aux []uint8) (scale, negMin float32) {
	const nmax = 15
	lo, hi := x[0], x[0]
	var sumW, sumX float32
	for i, v := range x {
		lo, hi = min(lo, v), max(hi, v)
		sumW += w[i]
		sumX += w[i] * v
	}
	lo = min(lo, 0)
	if hi == lo {
		clear(l)
		return 0, -lo
	}
	quant := func(iscale, lo float32, l []uint8) {
		for i, v := range x {
			l[i] = uint8(max(0, min(nmax, nearest(iscale*(v-lo)))))
		}
	}
	errOf := func(scale, lo float32, l []uint8) float32 {
		var e float32
		for i, v := range x {
			d := scale*float32(l[i]) + lo - v
			e += w[i] * d * d
		}
		return e
	}
	iscale := nmax / (hi - lo)
	scale = 1 / iscale
	quant(iscale, lo, l)
	best := errOf(scale, lo, l)
	for is := 0; is <= 20; is++ {
		iscale := (-1 + 0.1*float32(is) + nmax) / (hi - lo)
		quant(iscale, lo, aux)
		var sumL, sumL2, sumXL float32
		for i, v := range x {
			q := float32(aux[i])
			sumL += w[i] * q
			sumL2 += w[i] * q * q
			sumXL += w[i] * q * v
		}
		det := sumW*sumL2 - sumL*sumL
		if det <= 0 {
			continue
		}
		s := (sumW*sumXL - sumX*sumL) / det
		m := (sumL2*sumX - sumL*sumXL) / det
		if m > 0 {
			m, s = 0, sumXL/sumL2
		}
		if e := errOf(s, m, aux); e < best {
			copy(l, aux)
			best, scale, lo = e, s, m
		}
	}
	return scale, -lo
}

// q6K encodes 256 values as one Q6_K super-block: sixteen sub-blocks of
// 16, each with an int8 scale relative to the super-block's binary16 d,
// and 6-bit quants q stored as 4 low and 2 high bits, a value being
// d·sc·(q-32).
func q6K(x []float32, dst []byte) {
	var (
		l      [256]int
		scales [16]float32
	)
	var maxScale, maxAbs float32
	for ib := range 16 {
		s := qx(x[16*ib:16*ib+16], l[16*ib:16*ib+16])
		scales[ib] = s
		if a := float32(math.Abs(float64(s))); a > maxAbs {
			maxAbs, maxScale = a, s
		}
	}
	clear(dst)
	if maxAbs < 1e-15 {
		return
	}
	iscale := -128 / maxScale
	binary.LittleEndian.PutUint16(dst[208:], mimfile.F32ToF16(1/iscale))
	d := half(1 / iscale)
	sc := dst[192:208]
	for ib := range 16 {
		sc[ib] = byte(int8(min(127, nearest(iscale*scales[ib]))))
	}
	for j := range 16 {
		dj := d * float32(int8(sc[j]))
		if dj == 0 {
			continue
		}
		for i := range 16 {
			l[16*j+i] = max(-32, min(31, nearest(x[16*j+i]/dj))) + 32
		}
	}
	ql, qh := dst[0:128], dst[128:192]
	for j := 0; j < 256; j += 128 {
		for i := range 32 {
			q1, q2, q3, q4 := l[j+i], l[j+i+32], l[j+i+64], l[j+i+96]
			ql[i] = byte(q1&0xf | (q3&0xf)<<4)
			ql[i+32] = byte(q2&0xf | (q4&0xf)<<4)
			qh[i] = byte(q1>>4 | (q2>>4)<<2 | (q3>>4)<<4 | (q4>>4)<<6)
		}
		ql, qh = ql[64:], qh[32:]
	}
}

// qx fits x ≈ scale·l with l in [-32, 31], weighting each value by its
// square, as ggml's make_qx_quants with nmax 32 and rmse_type 1 does. It
// returns the scale, and l+32 in l.
func qx(x []float32, l []int) float32 {
	const nmax = 32
	var hi, amax float32
	for _, v := range x {
		if a := float32(math.Abs(float64(v))); a > amax {
			amax, hi = a, v
		}
	}
	if amax < 1e-15 {
		clear(l)
		return 0
	}
	sums := func(iscale float32) (sumLX, sumL2 float32) {
		for _, v := range x {
			q := float32(max(-nmax, min(nmax-1, nearest(iscale*v))))
			w := v * v
			sumLX += w * v * q
			sumL2 += w * q * q
		}
		return sumLX, sumL2
	}
	set := func(iscale float32) {
		for i, v := range x {
			l[i] = nmax + max(-nmax, min(nmax-1, nearest(iscale*v)))
		}
	}
	iscale := -nmax / hi
	set(iscale)
	sumLX, sumL2 := sums(iscale)
	var scale float32
	if sumL2 != 0 {
		scale = sumLX / sumL2
	}
	best := scale * sumLX
	for is := -9; is <= 9; is++ {
		if is == 0 {
			continue
		}
		iscale := -(nmax + 0.1*float32(is)) / hi
		sumLX, sumL2 := sums(iscale)
		if sumL2 > 0 && sumLX*sumLX > best*sumL2 {
			set(iscale)
			scale = sumLX / sumL2
			best = scale * sumLX
		}
	}
	return scale
}
