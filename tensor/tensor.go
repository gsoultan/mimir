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

// Package tensor is mimir's n-dimensional array.
//
// Operations are lazy: each call checks shapes and dtypes and records a node
// in a graph, and nothing is computed until Realize, Data or Item is called.
// Errors are sticky instead of panicking. An invalid operation returns a
// tensor carrying the error, every later operation on it carries the same
// error, and Err, Realize, Data and Item report it:
//
//	y := x.MatMul(w).Add(b).ReLU()
//	if err := y.Err(); err != nil { ... } // shape errors, at build time
//	out, err := y.Data[float32](ctx)       // runtime errors, such as ErrIndex
//
// Set MIMIR_EAGER=1 to compute every operation as soon as it is created,
// which makes runtime errors appear at the call that caused them.
//
// Tensors are immutable and safe to share between goroutines.
//
// # Gradients
//
// Tensors from RequiresGrad and Param.Value require gradients, and so does
// every tensor computed from one. Backward on a one-element result, such as
// a loss, computes the gradient with respect to each of them and adds it
// to their Grad, like PyTorch's autograd:
//
//	w := tensor.Randn(1, 3, 2).RequiresGrad()
//	loss := x.MatMul(w).Sum()
//	if err := loss.Backward(ctx); err != nil { ... }
//	dw := w.Grad() // d loss / d w, shaped like w
//
// Every operation has a gradient. Each is derived from about twenty
// primitive rules, so composite operations such as Softmax need none of
// their own; Func adds hand-written rules.
//
// # Mixed precision
//
// Tensors hold Float32, Int32, BFloat16 or Float16 elements. The half
// types are storage types: every device loads them as float32, computes
// in float32 and rounds what it stores to the nearest element, ties to
// even, so results are the same on every device. A value of a half type
// is rounded after every primitive operation, fused or not; composite
// elementwise operations such as Exp, Sigmoid and Div compute in Float32
// and round their result once.
//
// Cast converts between all four types, rounding to nearest even and
// keeping NaN and infinities; between float types it is differentiable,
// with the gradient cast back to the input's type. Elementwise operations
// accept half tensors wherever they accept Float32 ones. Two float
// operands of different types are promoted: a half type with Float32, or
// BFloat16 with Float16, computes in Float32 and returns Float32; Int32
// combines with no float type. Reductions, and the operations built on
// them (Sum, Max, Min, Mean, Var, Softmax, LogSoftmax), accumulate half
// inputs in float32 and return Float32; scans (CumSum, CumMax,
// LogCumSumExp) combine them in float32 and return their type, rounded
// once. Matrix products (MatMul, Conv2d) of half operands run in Float32
// and return the operands' type, so every device multiplies in float32.
// Rand and Randn are Float32.
//
// FromSlice, Data and Item exchange float32 and int32 values: a half
// tensor is read by casting it to Float32 first. Gradients have the type
// the chain rule gives them, so a half leaf may accumulate a Float32
// gradient; an optimizer casts each update to its parameter's type, and
// optim.MasterWeights keeps Float32 copies of half parameters to update.
//
// # Quantized weights
//
// Q8_0, Q4_K and Q6_K hold weights quantized in blocks, as ggml lays them
// out and Mimir Model files store them (see backend.DType): FromBytes
// reads their blocks in place, as io/mim maps them. They are read-only and have no gradient.
// Cast dequantizes one to a float type, bit for bit as ggml does, Gather
// dequantizes the elements it reads, so a quantized table serves an
// embedding, and MatMulT multiplies by the transpose of a quantized
// matrix without dequantizing it, as a linear layer does. Every other
// operation on one fails with ErrDType.
package tensor

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"math"
	"os"
	"slices"
	"unsafe"

	"github.com/gsoultan/mimir/backend"
	"github.com/gsoultan/mimir/internal/graph"
	"github.com/gsoultan/mimir/internal/sched"
)

// DType is the element type of a tensor.
type DType = backend.DType

// Element types. BFloat16 and Float16 are storage types computed in
// float32, and Q8_0, Q4_K and Q6_K block-quantized weights; see the
// package documentation.
const (
	Float32  = backend.Float32
	Int32    = backend.Int32
	BFloat16 = backend.BFloat16
	Float16  = backend.Float16
	Q8_0     = backend.Q8_0
	Q4_K     = backend.Q4_K
	Q6_K     = backend.Q6_K
)

// Elem is the set of Go types that FromSlice, Data and Item exchange with
// tensors. A half tensor is read by casting it to Float32 first.
type Elem interface{ float32 | int32 }

// Errors carried by tensors. Test for them with errors.Is.
var (
	ErrShape        = backend.ErrShape
	ErrDType        = backend.ErrDType
	ErrIndex        = backend.ErrIndex
	ErrDivideByZero = backend.ErrDivideByZero
	ErrOutOfMemory  = backend.ErrOutOfMemory
	ErrInternal     = backend.ErrInternal
	// ErrMemoryBudget reports a computation refused before it started
	// because it would take its device past its memory budget (see
	// SetMemoryBudget).
	ErrMemoryBudget = backend.ErrMemoryBudget
	ErrNilTensor    = errors.New("nil tensor")
	// ErrOverwritten reports a tensor whose memory now holds other values,
	// such as a parameter's value from before an optimizer step (see
	// RealizeInto).
	ErrOverwritten = graph.ErrOverwritten
	// ErrDonated reports a tensor whose memory a computation took over
	// after the tensor was donated to it (see Donate). An error that
	// wraps it wraps ErrOverwritten too.
	ErrDonated = graph.ErrDonated
)

// eager computes each operation as soon as it is created.
var eager = os.Getenv("MIMIR_EAGER") == "1"

// Tensor is an immutable n-dimensional array, or the error that prevented
// building it.
type Tensor struct {
	node *graph.Node
	err  error
	tape *tape // nil unless the tensor requires gradients
}

func fail(err error) *Tensor { return &Tensor{err: err} }

// Failed returns a tensor carrying err, for code that builds tensors and
// reports errors the way tensor operations do: every operation on the
// result carries err, and Err, Realize, Data and Item return it.
func Failed(err error) *Tensor {
	if err == nil {
		err = fmt.Errorf("tensor: Failed(nil): %w", ErrInternal)
	}
	return fail(err)
}

// wrap turns a graph constructor's result into a tensor.
func wrap(n *graph.Node, err error) *Tensor {
	if err == nil {
		err = defaultErr
	}
	if err != nil {
		return fail(err)
	}
	// An operation reaches a tensor inside VMap only through its batching
	// rule, which builds the node from the batch: one without a rule
	// cannot run inside VMap.
	for _, in := range n.Inputs {
		if in.Placeholder {
			return fail(fmt.Errorf("tensor: %s inside VMap has no batching rule: %w", n.Op, ErrNotBatchable))
		}
	}
	if eager && tracing.Load() == 0 {
		if err := realizeOn(context.Background(), backendOf(n), []*graph.Node{n}, nil); err != nil {
			return fail(err)
		}
	}
	return &Tensor{node: n}
}

// firstErr returns the error of the first nil or failed tensor.
func firstErr(ts ...*Tensor) error {
	for _, t := range ts {
		if t == nil {
			return fmt.Errorf("tensor: %w", ErrNilTensor)
		}
		if t.err != nil {
			return t.err
		}
	}
	return nil
}

func dtypeOf[T Elem]() DType {
	var zero T
	if _, ok := any(zero).(float32); ok {
		return Float32
	}
	return Int32
}

func asBytes[T Elem](s []T) []byte {
	if len(s) == 0 {
		return nil
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(&s[0])), len(s)*int(unsafe.Sizeof(s[0])))
}

// alloc returns a zeroed slice of n elements, or ErrOutOfMemory when the
// runtime cannot address that many.
func alloc[T Elem](n int) (s []T, err error) {
	defer func() {
		if r := recover(); r != nil {
			s, err = nil, fmt.Errorf("tensor: allocate %d elements: %v: %w", n, r, ErrOutOfMemory)
		}
	}()
	return make([]T, n), nil
}

// FromSlice returns a tensor holding a copy of data. With no shape it is
// one-dimensional; otherwise the shape must hold exactly len(data) elements.
func FromSlice[T Elem](data []T, shape ...int) *Tensor {
	if len(shape) == 0 {
		shape = []int{len(data)}
	}
	if n, ok := backend.NumElements(shape); !ok || n != len(data) {
		return fail(fmt.Errorf("tensor: %d elements for shape %v: %w", len(data), shape, ErrShape))
	}
	return upload(defaultDevice().be, dtypeOf[T](), asBytes(data), shape)
}

// Full returns a tensor of shape whose elements all equal value. It uses one
// element of memory until it is combined with other tensors.
func Full(dt DType, value float64, shape ...int) *Tensor {
	return wrap(graph.Const(dt, shape, value))
}

// Zeros returns a tensor of zeros.
func Zeros(dt DType, shape ...int) *Tensor { return Full(dt, 0, shape...) }

// Ones returns a tensor of ones.
func Ones(dt DType, shape ...int) *Tensor { return Full(dt, 1, shape...) }

// Scalar returns a zero-dimensional tensor holding v.
func Scalar[T Elem](v T) *Tensor { return Full(dtypeOf[T](), float64(v), []int{}...) }

// Arange returns the values start, start+step, ... that are less than stop
// (greater than stop for a negative step), like torch.arange.
func Arange[T Elem](start, stop, step T) *Tensor {
	if step == 0 {
		return fail(fmt.Errorf("tensor: arange with step 0: %w", ErrShape))
	}
	span := (float64(stop) - float64(start)) / float64(step)
	if math.IsNaN(span) || span > 1<<62 {
		return fail(fmt.Errorf("tensor: arange(%v, %v, %v): %w", start, stop, step, ErrShape))
	}
	n := 0
	if span > 0 {
		n = int(math.Ceil(span))
	}
	data, err := alloc[T](n)
	if err != nil {
		return fail(err)
	}
	for i := range data {
		data[i] = T(float64(start) + float64(i)*float64(step))
	}
	return FromSlice(data)
}

// Rand returns uniform random values in [0, 1). The values depend only on
// seed and the element's position, on every device.
func Rand(seed uint64, shape ...int) *Tensor { return wrap(graph.Rand(shape, seed, false)) }

// Randn returns standard normal random values determined by seed.
func Randn(seed uint64, shape ...int) *Tensor { return wrap(graph.Rand(shape, seed, true)) }

// Err returns the error that prevented building t, if any.
func (t *Tensor) Err() error { return firstErr(t) }

// Shape returns a copy of t's dimensions, or nil if t failed.
func (t *Tensor) Shape() []int {
	if firstErr(t) != nil {
		return nil
	}
	return slices.Clone(t.node.Shape)
}

// AppendShape appends t's dimensions to dst and returns the result, or
// dst if t failed. It is Shape without an allocation of its own when dst
// has room, for code that reads shapes on a hot path.
func (t *Tensor) AppendShape(dst []int) []int {
	if firstErr(t) != nil {
		return dst
	}
	return append(dst, t.node.Shape...)
}

// Rank returns the number of dimensions, or 0 if t failed.
func (t *Tensor) Rank() int {
	if firstErr(t) != nil {
		return 0
	}
	return len(t.node.Shape)
}

// Size returns the number of elements, or 0 if t failed.
func (t *Tensor) Size() int {
	if firstErr(t) != nil {
		return 0
	}
	return t.node.Size()
}

// DType returns t's element type, or backend.Invalid if t failed.
func (t *Tensor) DType() DType {
	if firstErr(t) != nil {
		return backend.Invalid
	}
	return t.node.DType
}

func (t *Tensor) String() string {
	if err := firstErr(t); err != nil {
		return fmt.Sprintf("Tensor(error: %v)", err)
	}
	return fmt.Sprintf("Tensor(%s%v)", t.node.DType, t.node.Shape)
}

// Realize computes t now. Later reads reuse the result.
func (t *Tensor) Realize(ctx context.Context) error { return Realize(ctx, t) }

// Realize computes all of ts in one schedule, so work they share runs once.
func Realize(ctx context.Context, ts ...*Tensor) error {
	if err := firstErr(ts...); err != nil {
		return err
	}
	if err := computable(ts...); err != nil {
		return err
	}
	nodes := make([]*graph.Node, len(ts))
	for i, t := range ts {
		nodes[i] = t.node
	}
	for be, idx := range byDevice(nodes) {
		group := make([]*graph.Node, len(idx))
		for j, i := range idx {
			group[j] = nodes[i]
		}
		if err := realizeOn(ctx, be, group, nil); err != nil {
			return err
		}
	}
	return nil
}

// RealizeInto computes every tensor of srcs in one schedule, like Realize,
// and writes srcs[i] over the memory of dsts[i] where it can instead of
// into new memory, as an optimizer writes a parameter's new value over the
// old one. dsts[i] must have the shape and dtype of srcs[i], or be nil.
//
// The caller must be done with every dsts[i]: afterwards it is stale, and
// so is every tensor that shares its memory, such as a view of it realized
// earlier, unless srcs[i] does too. Reading a stale tensor, or computing a
// tensor built from one, returns ErrOverwritten. Whether the memory is
// reused depends on how srcs[i] is computed, but dsts[i] is stale either
// way. Memory is reused when dsts[i] was computed into memory of its own
// and nothing in the schedule reads its values after srcs[i] is written;
// srcs[i] may itself be computed from them elementwise.
//
// Cancelling ctx stops the schedule only before it starts writing over
// any dsts[i]. On error no srcs[i] is computed, and a dsts[i] whose memory
// was being written over is stale.
//
// A parameter's value that is not computed yet, such as running
// statistics a forward pass updated, is computed first if it reads the
// memory of a dsts[i], so the parameter keeps it. If computing it fails,
// it is stale afterwards instead, and the error is left for its reader.
func RealizeInto(ctx context.Context, dsts, srcs []*Tensor) error {
	if len(dsts) != len(srcs) {
		return fmt.Errorf("tensor: RealizeInto: %d destinations for %d tensors: %w", len(dsts), len(srcs), ErrShape)
	}
	if err := firstErr(srcs...); err != nil {
		return err
	}
	if err := computable(srcs...); err != nil {
		return err
	}
	targets := make([]*graph.Node, len(srcs))
	into := make([]*graph.Node, len(srcs))
	// where is the node whose device computes each target: its own, or
	// for one computed from constants alone, its sharded destination's.
	where := make([]*graph.Node, len(srcs))
	for i, src := range srcs {
		targets[i], where[i] = src.node, src.node
		d := dsts[i]
		if d == nil {
			continue
		}
		if err := firstErr(d); err != nil {
			return err
		}
		if err := computable(d); err != nil {
			return err
		}
		if !slices.Equal(d.node.Shape, src.node.Shape) || d.node.DType != src.node.DType {
			return fmt.Errorf("tensor: RealizeInto: %s%v into %s%v: %w", src.node.DType, src.node.Shape, d.node.DType, d.node.Shape, ErrShape)
		}
		into[i] = d.node
		if sched.Device(src.node) == nil && meshOf(d.node) != nil {
			where[i] = d.node
		}
	}
	for be, idx := range byDevice(where) {
		ts, ds := make([]*graph.Node, len(idx)), make([]*graph.Node, len(idx))
		for j, i := range idx {
			ts[j], ds[j] = targets[i], into[i]
		}
		if err := realizeOn(ctx, be, ts, ds); err != nil {
			return err
		}
	}
	return nil
}

// Donate hands t's memory over to the next computation that reads t, as
// jax.jit donates its arguments, and returns t. The caller must be done
// with t, as a training loop is with a batch once the step that reads it
// has run: that step may then compute its own results and temporaries
// into t's memory instead of new memory, and the next FromSlice of the
// same size may reuse it too, so that a loop that uploads and donates a
// batch every step allocates nothing for it.
//
// The computation that next reads t, once t is computed, takes its
// memory if t is the only tensor in it, as a tensor of FromSlice or To,
// or one computed into memory of its own is. From then on t, and every
// tensor that shares t's memory, such as one of the same values without
// gradients, is stale: reading it, or computing a tensor built from it,
// returns ErrDonated (and ErrOverwritten). Read everything you need of t
// in that computation, such as a loss and its gradients in one Backward,
// or donate a Clone. The memory is taken even if the computation fails
// once it has started; one refused before it starts, as one past the
// memory budget is, leaves t alone.
//
// Donating a tensor that is not computed yet does nothing: the
// computation that reads it frees the memory it uses anyway. Memory that t does not own alone is never taken: a
// mapped file's (see FromBytes), or memory that another tensor views
// too, or that a parameter's value not computed yet reads, such as a
// batch that batch normalization's running statistics are computed
// from; nor is the memory of a tensor that the computation writes over
// (see RealizeInto) or returns. Never donate a parameter's value. With
// MIMIR_EAGER=1, which computes each operation as it is created, Donate
// does nothing.
func (t *Tensor) Donate() *Tensor {
	if firstErr(t) != nil || eager {
		return t
	}
	donate(t.node)
	return t
}

// byDevice groups the indexes of nodes by the device that computes them,
// in order of their first node, so that each device runs one schedule.
func byDevice(nodes []*graph.Node) iter.Seq2[backend.Backend, []int] {
	return func(yield func(backend.Backend, []int) bool) {
		var order []backend.Backend
		groups := map[backend.Backend][]int{}
		for i, n := range nodes {
			be := backendOf(n)
			if groups[be] == nil {
				order = append(order, be)
			}
			groups[be] = append(groups[be], i)
		}
		for _, be := range order {
			if !yield(be, groups[be]) {
				return
			}
		}
	}
}

// Data computes t and returns its elements in row-major order. T must match
// t's dtype; a half tensor is read through Cast(Float32).
func (t *Tensor) Data[T Elem](ctx context.Context) ([]T, error) {
	if err := firstErr(t); err != nil {
		return nil, err
	}
	if err := computable(t); err != nil {
		return nil, err
	}
	if want := dtypeOf[T](); t.node.DType != want {
		if t.node.DType.Size() == 2 || t.node.DType.IsQuantized() {
			return nil, fmt.Errorf("tensor: Data[%s] of %s tensor: cast it to float32 first: %w", want, t.node.DType, ErrDType)
		}
		return nil, fmt.Errorf("tensor: Data[%s] of %s tensor: %w", want, t.node.DType, ErrDType)
	}
	out, err := alloc[T](t.node.Size())
	if err != nil {
		return nil, err
	}
	if err := download(ctx, t.node, asBytes(out)); err != nil {
		return nil, err
	}
	return out, nil
}

// Item computes a tensor of one element and returns that element.
func (t *Tensor) Item[T Elem](ctx context.Context) (T, error) {
	if err := firstErr(t); err != nil {
		return 0, err
	}
	if n := t.node.Size(); n != 1 {
		return 0, fmt.Errorf("tensor: Item of %d elements: %w", n, ErrShape)
	}
	v, err := t.Data[T](ctx)
	if err != nil {
		return 0, err
	}
	return v[0], nil
}
