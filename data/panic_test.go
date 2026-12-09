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

package data_test

import (
	"context"
	"errors"
	"io"
	"testing"

	"github.com/gsoultan/mimir/data"
	"github.com/gsoultan/mimir/internal/par"
)

// panicky is a source whose shard 1 panics as it is read.
type panicky struct{}

func (panicky) Shards() int   { return 3 }
func (panicky) Features() int { return 2 }
func (panicky) Open(_ context.Context, shard int) (data.Rows, error) {
	return &panickyRows{shard: shard}, nil
}

type panickyRows struct {
	shard, read int
}

func (r *panickyRows) Read(x, y []float32) (int, error) {
	if r.shard == 1 {
		panic("a broken source")
	}
	if r.read > 0 {
		return 0, io.EOF
	}
	r.read++
	clear(x[:2])
	y[0] = 1
	return 1, nil
}

func (*panickyRows) Close() error { return nil }

func TestAPanickingSourceEndsTheEpochWithAnError(t *testing.T) {
	s, err := data.NewStream(panicky{}, data.BatchSize(1))
	if err != nil {
		t.Fatal(err)
	}
	var got error
	for _, err := range s.All(t.Context()) {
		if err != nil {
			got = err
		}
	}
	var p *par.Panic
	if !errors.As(got, &p) {
		t.Fatalf("epoch ended with %v, want a *par.Panic", got)
	}
	if _, err := data.Statistics(t.Context(), panicky{}); !errors.As(err, &p) {
		t.Fatalf("Statistics = %v, want a *par.Panic", err)
	}
}
