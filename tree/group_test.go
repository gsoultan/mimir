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

package tree

import (
	"context"
	"errors"
	"math"
	"slices"
	"sync"
	"testing"

	"github.com/gsoultan/mimir/tabular"
)

// hub adds up the sums of an in-process group, as a server carries a
// group's sums between machines.
type hub struct {
	size    int
	mu      sync.Mutex
	turn    *sync.Cond
	sum     []float64
	result  []float64
	arrived int
	round   int
}

func newHub(size int) *hub {
	h := &hub{size: size}
	h.turn = sync.NewCond(&h.mu)
	return h
}

type member struct {
	h    *hub
	rank int
}

func (m member) Rank() int { return m.rank }
func (m member) Size() int { return m.h.size }
func (m member) Sum(_ context.Context, v []float64) error {
	h := m.h
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.arrived == 0 {
		h.sum = make([]float64, len(v))
	}
	if len(v) != len(h.sum) {
		panic("members summed different lengths")
	}
	for i, x := range v {
		h.sum[i] += x
	}
	h.arrived++
	round := h.round
	if h.arrived == h.size {
		h.result, h.arrived = h.sum, 0
		h.round++
		h.turn.Broadcast()
	}
	for h.round == round {
		h.turn.Wait()
	}
	copy(v, h.result)
	return nil
}

// shares deals d's rows out to size members, every size-th row each.
func shares(d tabular.Data, size int) []tabular.Data {
	out := make([]tabular.Data, size)
	for r := range size {
		var rows []int
		for i := r; i < d.Rows(); i += size {
			rows = append(rows, i)
		}
		out[r] = d.Take(rows)
	}
	return out
}

// boostShared boosts d on size members of an in-process group, each from
// its share of d (and of val, when set), and returns every member's model.
func boostShared(t *testing.T, d tabular.Data, val *tabular.Data, task tabular.Task, size int, opts ...Option) []*Model {
	t.Helper()
	h := newHub(size)
	parts := shares(d, size)
	var vals []tabular.Data
	if val != nil {
		vals = shares(*val, size)
	}
	ms := make([]*Model, size)
	errs := make([]error, size)
	var wg sync.WaitGroup
	for r := range size {
		wg.Go(func() {
			o := append(slices.Clone(opts), Shared(member{h, r}))
			if val != nil {
				o = append(o, Validation(vals[r], 5))
			}
			ms[r], errs[r] = GradientBoosting(context.Background(), parts[r], task, o...)
		})
	}
	wg.Wait()
	for r, err := range errs {
		if err != nil {
			t.Fatalf("member %d: %v", r, err)
		}
	}
	return ms
}

// stepped rounds a table's features to sixteenths, so every member's
// share holds every value and bins alike with one process's.
func stepped(d tabular.Data, y func([]float32) float32) tabular.Data {
	for i, v := range d.X {
		d.X[i] = float32(math.Round(float64(v)*16)) / 16
	}
	for i := range d.Rows() {
		d.Y[i] = y(d.Row(i))
	}
	return d
}

// A group of members, each with a quarter of the rows, boosts the model
// one process boosts from all of them: the same trees, the same size, the
// same answers up to the rounding of sums added in another order.
func TestSharedBoostsTheWholeModel(t *testing.T) {
	ctx := context.Background()
	for _, c := range []struct {
		name string
		task tabular.Task
		y    func([]float32) float32
		opts []Option
		// drawn: the columns are drawn by another random stream than one
		// process's, so the trees differ; only how well they do matches.
		drawn bool
	}{
		{"numbers", tabular.Regression, wave, []Option{Trees(40)}, false},
		{"yes or no", tabular.Classification, xor, []Option{Trees(30)}, false},
		{"classes", tabular.Classification, quadrant, []Option{Trees(20), Classes(3)}, false},
		{"sampled columns", tabular.Regression, wave, []Option{Trees(30), ColSample(0.5)}, true},
		{"poisson", tabular.Regression, func(r []float32) float32 { return float32(math.Round(4 + 3*float64(r[0]))) }, []Option{Trees(20), Loss(Poisson())}, false},
	} {
		t.Run(c.name, func(t *testing.T) {
			d := stepped(table(4000, 3, 7, c.y), c.y)
			whole, err := GradientBoosting(ctx, d, c.task, c.opts...)
			if err != nil {
				t.Fatal(err)
			}
			ms := boostShared(t, d, nil, c.task, 4, c.opts...)
			for r, m := range ms {
				if len(m.Trees) != len(whole.Trees) {
					t.Fatalf("member %d has %d trees, one process %d", r, len(m.Trees), len(whole.Trees))
				}
				for i := range m.Trees {
					if !slices.Equal(m.Trees[i].Feature, ms[0].Trees[i].Feature) || !slices.Equal(m.Trees[i].Value, ms[0].Trees[i].Value) {
						t.Fatalf("member %d's tree %d isn't member 0's", r, i)
					}
				}
			}
			if c.drawn {
				if a, b := r2(ms[0], d), r2(whole, d); math.Abs(a-b) > 0.02 {
					t.Errorf("R² %.3f in a group, %.3f in one process", a, b)
				}
				return
			}
			if nodesOf(ms[0]) != nodesOf(whole) {
				t.Errorf("the group's trees have %d nodes, one process's %d", nodesOf(ms[0]), nodesOf(whole))
			}
			a, b := ms[0].Predict(d.X), whole.Predict(d.X)
			worst := 0.0
			for i := range a {
				worst = max(worst, math.Abs(float64(a[i]-b[i])))
			}
			if worst > 1e-3 {
				t.Errorf("the group's answers differ from one process's by up to %g", worst)
			}
		})
	}
}

// Early stopping stops every member at the same round, by the loss of all
// their held-out rows.
func TestSharedStopsTogether(t *testing.T) {
	d := stepped(table(3000, 3, 8, wave), wave)
	v := stepped(table(800, 3, 9, wave), wave)
	ms := boostShared(t, d, &v, tabular.Regression, 3, Trees(300), LearningRate(0.3))
	for r, m := range ms {
		if len(m.Trees) != len(ms[0].Trees) {
			t.Fatalf("member %d kept %d trees, member 0 %d", r, len(m.Trees), len(ms[0].Trees))
		}
	}
	if len(ms[0].Trees) >= 300 {
		t.Errorf("no early stop: %d trees", len(ms[0].Trees))
	}
}

// A member with uneven or no rows of a node still grows the group's tree.
func TestSharedUnevenShares(t *testing.T) {
	// Enough rows that a level's rows are partitioned in parallel.
	d := stepped(table(150000, 2, 10, wave), wave)
	// Member 1 holds only rows with x0 below zero: it has none of the
	// other side's nodes.
	var low, high []int
	for i := range d.Rows() {
		if d.Row(i)[0] < 0 {
			low = append(low, i)
		} else {
			high = append(high, i)
		}
	}
	h := newHub(2)
	parts := []tabular.Data{d.Take(high), d.Take(low)}
	ms := make([]*Model, 2)
	var wg sync.WaitGroup
	for r := range 2 {
		wg.Go(func() {
			var err error
			ms[r], err = GradientBoosting(context.Background(), parts[r], tabular.Regression, Trees(20), Shared(member{h, r}))
			if err != nil {
				t.Error(err)
			}
		})
	}
	wg.Wait()
	if ms[0] == nil || ms[1] == nil || nodesOf(ms[0]) != nodesOf(ms[1]) {
		t.Fatal("the members grew different trees")
	}
	if r := r2(ms[0], d); r < 0.9 {
		t.Errorf("R² %.3f on the whole table", r)
	}
}

func nodesOf(m *Model) (n int) {
	for _, tr := range m.Trees {
		n += len(tr.Feature)
	}
	return n
}

type failing struct{}

func (failing) Rank() int                            { return 0 }
func (failing) Size() int                            { return 2 }
func (failing) Sum(context.Context, []float64) error { return errors.New("link lost") }

// A group that can't share its sums ends the run with the failure, and a
// quantile loss is refused.
func TestSharedFailures(t *testing.T) {
	d := stepped(table(500, 2, 11, wave), wave)
	if _, err := GradientBoosting(context.Background(), d, tabular.Regression, Trees(5), Shared(failing{})); err == nil {
		t.Error("a failing group boosted a model")
	}
	if _, err := GradientBoosting(context.Background(), d, tabular.Regression, Trees(5), Loss(Objective{Name: "quantile", Alpha: 0.5}), Shared(member{newHub(1), 0})); !errors.Is(err, errShared) {
		t.Errorf("a shared quantile loss: %v", err)
	}
}

// rounding is a member whose group carries sums as float32 means, as a
// server between machines may: every member still grows the same trees.
type rounding struct{ member }

func (r rounding) Sum(ctx context.Context, v []float64) error {
	if err := r.member.Sum(ctx, v); err != nil {
		return err
	}
	size := float64(r.h.size)
	for i, x := range v {
		v[i] = float64(float32(x/size)) * size
	}
	return nil
}

func TestSharedThroughRoundedSums(t *testing.T) {
	d := table(3000, 3, 12, wave) // amounts, with many bin edges
	h := newHub(3)
	parts := shares(d, 3)
	ms := make([]*Model, 3)
	errs := make([]error, 3)
	var wg sync.WaitGroup
	for r := range 3 {
		wg.Go(func() {
			ms[r], errs[r] = GradientBoosting(context.Background(), parts[r], tabular.Regression, Trees(20), Shared(rounding{member{h, r}}))
		})
	}
	wg.Wait()
	for r, err := range errs {
		if err != nil {
			t.Fatalf("member %d: %v", r, err)
		}
	}
	if nodesOf(ms[1]) != nodesOf(ms[0]) || nodesOf(ms[2]) != nodesOf(ms[0]) {
		t.Fatal("the members grew different trees")
	}
	if r := r2(ms[0], d); r < 0.9 {
		t.Errorf("R² %.3f", r)
	}
}
