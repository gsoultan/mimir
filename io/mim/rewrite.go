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


package mim

import (
	"context"
	"fmt"
	"io"
	"maps"
	"slices"

	mimfile "github.com/gsoultan/mimir-model"

	"github.com/gsoultan/mimir/tensor"
)

// WriteWith writes m's file to w with the tensors of ts in place of the
// file's tensors of the same names, each of the shape of the one it
// replaces: a model whose weights changed, as a language model's do when
// a LoRA adapter is merged into them, saved with the metadata and the
// rest of what its file holds. The graph is kept when every tensor keeps
// its dtype, as the graph names the dtype of each weight it reads, and is
// left out otherwise; a training section is left out. A name of ts that
// the file lacks, or a tensor of another shape, fails with
// tensor.ErrShape and writes nothing.
func (m *Model) WriteWith(ctx context.Context, w io.Writer, ts map[string]*tensor.Tensor) error {
	m.mu.Lock()
	closed := m.closed
	m.mu.Unlock()
	if closed {
		return fmt.Errorf("mim: write a closed model: %w", ErrFormat)
	}
	names := slices.Sorted(maps.Keys(ts))
	all := make([]*tensor.Tensor, len(names))
	for i, name := range names {
		all[i] = ts[name]
	}
	if err := tensor.Realize(ctx, all...); err != nil {
		return fmt.Errorf("mim: write: %w", err)
	}
	f := m.f
	fw := mimfile.NewWriter()
	keepGraph := true
	used := 0
	for i := range f.NumTensors() {
		info := f.TensorAt(i)
		t, ok := ts[info.Name]
		if !ok {
			if err := fw.AddTensor(info.Name, info.DType, info.Shape, f.TensorData(info)); err != nil {
				return fmt.Errorf("mim: write %s: %w", info.Name, err)
			}
			continue
		}
		used++
		shape := make([]uint64, t.Rank())
		for j, d := range t.Shape() {
			shape[j] = uint64(d)
		}
		if !slices.Equal(shape, info.Shape) {
			return fmt.Errorf("mim: write %s of shape %v in place of %v: %w", info.Name, t.Shape(), info.Shape, tensor.ErrShape)
		}
		dt, err := mimDType(t.DType())
		if err != nil {
			return fmt.Errorf("mim: write %s: %w", info.Name, err)
		}
		keepGraph = keepGraph && dt == info.DType
		b, err := t.Bytes(ctx)
		if err != nil {
			return fmt.Errorf("mim: write %s: %w", info.Name, err)
		}
		if err := fw.AddTensor(info.Name, dt, shape, b); err != nil {
			return fmt.Errorf("mim: write %s: %w", info.Name, err)
		}
	}
	if used != len(ts) {
		for _, name := range names {
			if _, ok := f.Tensor(name); !ok {
				return fmt.Errorf("mim: write %s, which the file lacks: %w", name, tensor.ErrShape)
			}
		}
	}
	for _, s := range f.Sections() {
		switch {
		case s.Kind == mimfile.SectionWeights, s.Kind == mimfile.SectionTraining:
			continue
		case s.Kind == mimfile.SectionGraph && !keepGraph:
			continue
		}
		if err := fw.AddSection(s.Kind, s.Flags&mimfile.FlagRequired != 0, f.SectionBytes(s)); err != nil {
			return fmt.Errorf("mim: write: %w", err)
		}
	}
	if _, err := fw.WriteTo(w); err != nil {
		return fmt.Errorf("mim: write: %w", err)
	}
	return nil
}
