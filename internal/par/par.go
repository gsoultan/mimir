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

// Package par runs work on goroutines without letting a panic in one of
// them end the program.
//
// A panic on a goroutine of its own cannot be recovered by the code that
// started it, so it crashes the whole process: a server that trains a
// model on a request goes down with it. Group carries such a panic back to
// the goroutine that waits for the work, where the caller's own recover,
// such as a server's, can catch it.
package par

import (
	"fmt"
	"runtime/debug"
	"sync"
)

// Panic is a panic raised on a worker goroutine, raised again by Wait.
type Panic struct {
	Value any    // the value the worker panicked with
	Stack []byte // the worker's stack when it panicked
}

// Error describes the panic without its stack, which is in Stack.
func (p *Panic) Error() string { return fmt.Sprintf("panic: %v", p.Value) }

// Unwrap returns the value the worker panicked with, if it is an error.
func (p *Panic) Unwrap() error {
	err, _ := p.Value.(error)
	return err
}

// Group is a sync.WaitGroup whose goroutines may panic: Wait raises the
// first such panic again, as a *Panic, once every goroutine has finished.
// The zero Group is ready to use.
type Group struct {
	wg     sync.WaitGroup
	mu     sync.Mutex
	p      *Panic
	failed chan struct{}
}

// Go runs f on a new goroutine.
func (g *Group) Go(f func()) {
	g.wg.Go(func() {
		defer func() {
			if r := recover(); r != nil {
				g.fail(&Panic{Value: r, Stack: debug.Stack()})
			}
		}()
		f()
	})
}

func (g *Group) fail(p *Panic) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.p != nil {
		return
	}
	g.p = p
	if g.failed == nil {
		g.failed = make(chan struct{})
	}
	close(g.failed)
}

// Failed returns a channel closed once a goroutine of g has panicked, for
// a loop that hands g's goroutines work to stop handing it out: those
// goroutines may no longer be there to take it.
func (g *Group) Failed() <-chan struct{} {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.failed == nil {
		g.failed = make(chan struct{})
	}
	return g.failed
}

// Wait waits for every goroutine of g to finish, then raises the first
// panic of one of them again, if any did.
func (g *Group) Wait() {
	g.wg.Wait()
	g.mu.Lock()
	p := g.p
	g.mu.Unlock()
	if p != nil {
		panic(p)
	}
}

// Try runs f and returns its error, or a *Panic if f panics.
func Try(f func() error) (err error) {
	defer func() {
		if r := recover(); r != nil {
			err = &Panic{Value: r, Stack: debug.Stack()}
		}
	}()
	return f()
}
