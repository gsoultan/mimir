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

package par

import (
	"errors"
	"io"
	"sync/atomic"
	"testing"
)

func TestGroupRaisesAWorkersPanicInWait(t *testing.T) {
	var g Group
	var ran atomic.Int32
	for i := range 8 {
		g.Go(func() {
			ran.Add(1)
			if i == 3 {
				panic(io.ErrUnexpectedEOF)
			}
		})
	}
	defer func() {
		p, ok := recover().(*Panic)
		if !ok {
			t.Fatalf("Wait raised %v, want a *Panic", p)
		}
		if !errors.Is(p, io.ErrUnexpectedEOF) || len(p.Stack) == 0 {
			t.Fatalf("Wait raised %v", p)
		}
		if ran.Load() != 8 {
			t.Fatalf("%d goroutines ran before Wait returned, want 8", ran.Load())
		}
		select {
		case <-g.Failed():
		default:
			t.Fatal("Failed is open after a panic")
		}
	}()
	g.Wait()
	t.Fatal("Wait returned after a panic")
}

func TestGroupWithoutPanics(t *testing.T) {
	var g Group
	var n atomic.Int32
	for range 4 {
		g.Go(func() { n.Add(1) })
	}
	g.Wait()
	if n.Load() != 4 {
		t.Fatalf("ran %d, want 4", n.Load())
	}
	select {
	case <-g.Failed():
		t.Fatal("Failed is closed without a panic")
	default:
	}
}

func TestTry(t *testing.T) {
	if err := Try(func() error { return io.EOF }); err != io.EOF {
		t.Fatalf("Try = %v, want io.EOF", err)
	}
	var p *Panic
	if err := Try(func() error { panic("boom") }); !errors.As(err, &p) || p.Value != "boom" {
		t.Fatalf("Try = %v, want a *Panic of boom", err)
	}
}
