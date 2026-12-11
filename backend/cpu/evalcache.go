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

package cpu

import (
	"runtime"
	"slices"
	"sync"
	"weak"

	"github.com/gsoultan/mimir/backend"
)

// A program that a schedule replays runs the same kernels over and over,
// each time with new buffers and perhaps new constants. Preparing an
// evaluator, coalescing the index space and compiling the program, costs
// about as much as running a small kernel, so the evaluator of each
// kernel is kept, without its buffers, for as long as the kernel lives,
// and each run binds its buffers to a copy. A kept evaluator is reused
// only while what it was made from still holds: the program's
// instructions but for their constants, which each run takes anew, the
// shape and views, the input dtypes and which inputs are outputs too.

// evalKey names a kept evaluator: its kernel, and which of the kernel's
// evaluators it is, as a product's epilogue is one of its own.
type evalKey struct {
	k    weak.Pointer[backend.Kernel]
	kind uint8
}

const (
	evalProgram uint8 = iota
	evalEpilogue
)

// kept is an evaluator without its buffers and what it was made from.
type kept struct {
	e      *evaluator
	shape  []int
	views  []backend.View
	prog   []backend.Instr
	stores []int
	dtypes []backend.DType
	alias  []int
	outs   []backend.DType
	// free holds bound copies of e that their runs have released, so that
	// a replayed kernel binds its buffers without allocating.
	free sync.Pool
}

// bound is a copy of a kept evaluator bound to a run's buffers, with the
// storage of its slices, kept between runs.
type bound struct {
	from *kept
	e    evaluator
	p    program
	// steps holds the program's steps when this run's constants differ
	// from the kept program's.
	steps     []step
	inF, outF [][]float32
	inI, outI [][]int32
	inH, outH [][]uint16
	fn        func(lo, hi int) error
}

// release gives e back to the evaluator it was bound from, if it is such
// a copy, once its run is done with it: e must not be used after. It
// drops e's hold on the run's buffers. A nil e does nothing.
func (e *evaluator) release() {
	if e == nil || e.home == nil {
		return
	}
	b := e.home
	clear(b.inF)
	clear(b.inI)
	clear(b.inH)
	clear(b.outF)
	clear(b.outI)
	clear(b.outH)
	b.e, b.p = evaluator{}, program{}
	b.from.free.Put(b)
}

// clearGrow returns s with length n and every element zero, reusing its
// storage when large enough.
func clearGrow[E any](s []E, n int) []E {
	s = grow(s, n)
	clear(s)
	return s
}

var evals sync.Map // evalKey → *kept

// cachedEvaluator is newEvaluator for the kernel k, reusing the evaluator
// made the last time k ran when it still fits.
func cachedEvaluator(k *backend.Kernel, kind uint8, shape []int, views []backend.View, prog []backend.Instr, stores []int, outs, ins []backend.Buffer) (*evaluator, error) {
	key := evalKey{weak.Make(k), kind}
	if v, ok := evals.Load(key); ok {
		if c := v.(*kept); c.fits(shape, views, prog, stores, outs, ins, nil) {
			return c.bind(prog, outs, ins)
		}
	}
	alias := make([]int, len(ins))
	for i, in := range ins {
		alias[i] = slices.Index(outs, in)
	}
	e, err := newEvaluator(shape, views, prog, stores, outs, ins)
	if err != nil || e == nil {
		return e, err
	}
	c := &kept{e: e, shape: slices.Clone(shape), views: cloneViews(views), prog: cloneProg(prog), stores: slices.Clone(stores), alias: alias}
	for _, in := range ins {
		c.dtypes = append(c.dtypes, in.DType())
	}
	for _, out := range outs {
		c.outs = append(c.outs, out.DType())
	}
	if _, loaded := evals.Swap(key, c); !loaded {
		runtime.AddCleanup(k, func(key evalKey) { evals.Delete(key) }, key)
	}
	return e, nil
}

// fits reports whether c was made from what the arguments hold, but for
// buffers and constants. alias, if not nil, holds where each of ins is
// among outs, or -1; if nil, fits finds it.
func (c *kept) fits(shape []int, views []backend.View, prog []backend.Instr, stores []int, outs, ins []backend.Buffer, alias []int) bool {
	if !slices.Equal(c.shape, shape) || !slices.Equal(c.stores, stores) || len(c.alias) != len(ins) ||
		len(c.views) != len(views) || len(c.prog) != len(prog) || len(c.dtypes) != len(ins) || len(c.outs) != len(outs) {
		return false
	}
	for i, in := range ins {
		a := -1
		if alias != nil {
			a = alias[i]
		} else {
			a = slices.Index(outs, in)
		}
		if c.alias[i] != a {
			return false
		}
	}
	for i, v := range views {
		w := c.views[i]
		if w.Offset != v.Offset || !slices.Equal(w.Shape, v.Shape) || !slices.Equal(w.Strides, v.Strides) {
			return false
		}
	}
	for i, in := range prog {
		p := c.prog[i]
		if p.Op != in.Op || p.DType != in.DType || !slices.Equal(p.Args, in.Args) {
			return false
		}
	}
	for i, in := range ins {
		if c.dtypes[i] != in.DType() {
			return false
		}
	}
	for i, out := range outs {
		if c.outs[i] != out.DType() {
			return false
		}
	}
	return true
}

// bind returns a copy of c's evaluator that computes over outs from ins,
// with the constants of prog.
//
// The copy comes from c's pool of released copies when there is one, and
// is given back by the evaluator's release once its run is done.
func (c *kept) bind(prog []backend.Instr, outs, ins []backend.Buffer) (*evaluator, error) {
	b, _ := c.free.Get().(*bound)
	if b == nil {
		b = &bound{from: c}
		b.fn = func(lo, hi int) error { return b.e.apply(lo, hi) }
	}
	b.e = *c.e
	b.p = *c.e.p
	b.e.home = b
	p := &b.p
	for j, in := range prog {
		if in.Op == backend.OpConst && p.steps[j].Value != in.Value {
			if &p.steps[0] == &c.e.p.steps[0] {
				b.steps = append(b.steps[:0], p.steps...)
				p.steps = b.steps
			}
			p.steps[j].Value = in.Value
		}
	}
	b.inF, b.inI, b.inH = clearGrow(b.inF, len(ins)), clearGrow(b.inI, len(ins)), clearGrow(b.inH, len(ins))
	p.inF, p.inI, p.inH = b.inF, b.inI, b.inH
	if err := p.setInputs(ins); err != nil {
		b.e.release()
		return nil, err
	}
	b.e.p = p
	b.e.outF, b.e.outI, b.e.outH = b.outF[:0], b.outI[:0], b.outH[:0]
	if err := b.e.bindOutputs(outs); err != nil {
		b.e.release()
		return nil, err
	}
	b.outF, b.outI, b.outH = b.e.outF, b.e.outI, b.e.outH
	return &b.e, nil
}

func cloneViews(vs []backend.View) []backend.View {
	out := make([]backend.View, len(vs))
	for i, v := range vs {
		out[i] = backend.View{Shape: slices.Clone(v.Shape), Strides: slices.Clone(v.Strides), Offset: v.Offset}
	}
	return out
}

func cloneProg(prog []backend.Instr) []backend.Instr {
	out := slices.Clone(prog)
	for i := range out {
		out[i].Args = slices.Clone(out[i].Args)
	}
	return out
}
