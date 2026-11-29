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

package rl_test

import (
	"bytes"
	"context"
	"errors"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/gsoultan/mimir/io/mim"
	"github.com/gsoultan/mimir/rl"
	"github.com/gsoultan/mimir/tensor"
)

// TestFittedQLooksAhead learns the chain from random walks: the near end
// pays 0.01 at once, the far end 1 several steps later. Looking one step
// ahead, as a bandit does, settles for the near end; fitted Q-iteration
// walks to the far one.
func TestFittedQLooksAhead(t *testing.T) {
	ctx := context.Background()
	env := &rl.Chain{N: 6}
	log, err := rl.Record(ctx, env, nil, 1, 600, 1)
	if err != nil {
		t.Fatal(err)
	}
	train, held := log.Split(0.25, 3)
	if len(held.Episodes) != 150 || len(train.Episodes) != 450 {
		t.Fatalf("split %d and %d", len(train.Episodes), len(held.Episodes))
	}
	start := env.Reset(0)
	greedy, err := rl.FittedQ(ctx, train, rl.OfflineConfig{Iterations: 1, Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	if a := greedy.Act(start); a != 0 {
		t.Errorf("one step ahead picks %d at the start, want 0, the near end", a)
	}
	var rounds int
	q, err := rl.FittedQ(ctx, train, rl.OfflineConfig{Gamma: 0.95, Seed: 1, Progress: func(done, _ int) { rounds = done }})
	if err != nil {
		t.Fatal(err)
	}
	if rounds == 0 {
		t.Error("no progress told")
	}
	score, err := rl.Evaluate(ctx, q, env, 3, 1)
	if err != nil {
		t.Fatal(err)
	}
	if score != 1 {
		t.Errorf("fitted Q scores %v on the chain, want 1 for the far end", score)
	}
	v, err := q.ValuesOf(ctx, start)
	if err != nil {
		t.Fatal(err)
	}
	if v[1] <= v[0] {
		t.Errorf("values at the start %v: right should beat left", v)
	}
	// The estimate, from walks it didn't learn from, beats walking at
	// random, and says what was done as it was.
	est, err := q.Estimate(ctx, train, held, 1)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%+v", est)
	var logged float64
	for _, e := range held.Episodes {
		for _, r := range e.Reward {
			logged += r
		}
	}
	if logged /= float64(len(held.Episodes)); math.Abs(est.Logged-logged) > 1e-9 {
		t.Errorf("logged %v, want %v", est.Logged, logged)
	}
	if est.Policy <= est.Logged || est.Low > est.Policy || est.High < est.Policy || est.Effective <= 1 || est.Episodes != 150 {
		t.Errorf("estimate %+v", est)
	}
	if est.Agrees <= 0 || est.Agrees >= 1 {
		t.Errorf("agrees %v", est.Agrees)
	}
}

// supportLog has two situations and three actions. Where x is 0, only
// actions 0 and 1 were tried, and 0 paid more; action 2 was tried only
// where x is 1, and paid a lot there.
func supportLog(seed uint64) rl.Log {
	r := rand.New(rand.NewPCG(seed, 9))
	l := rl.Log{Features: 1, Actions: 3}
	for range 800 {
		x := r.IntN(2)
		a := r.IntN(2)
		if x == 1 {
			a = r.IntN(3)
		}
		pay := map[[2]int]float64{{0, 0}: 1, {0, 1}: 0, {1, 0}: 0, {1, 1}: 0, {1, 2}: 10}[[2]int{x, a}]
		l.Episodes = append(l.Episodes, rl.Episode{Obs: []float32{float32(x)}, Action: []int{a}, Reward: []float64{pay + r.NormFloat64()*0.1}, Ended: true})
	}
	return l
}

// TestFittedQKeepsToWhatWasTried checks the support rule: an action
// never tried in a situation isn't picked there, however well it did
// elsewhere, and is never valued above the worst action tried there.
func TestFittedQKeepsToWhatWasTried(t *testing.T) {
	ctx := context.Background()
	l := supportLog(1)
	q, err := rl.FittedQ(ctx, l, rl.OfflineConfig{Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	v, err := q.ValuesOf(ctx, []float32{0})
	if err != nil {
		t.Fatal(err)
	}
	if a := q.Act([]float32{0}); a != 0 {
		t.Errorf("picks %d where x is 0, values %v; want 0", a, v)
	}
	if v[2] > min(v[0], v[1])+1e-6 {
		t.Errorf("an untried action is valued %v, above the worst tried, of %v", v[2], v)
	}
	if a := q.Act([]float32{1}); a != 2 {
		t.Errorf("picks %d where x is 1, want 2", a)
	}
	// With the rule off, nothing holds it to what was tried.
	loose, err := rl.FittedQ(ctx, l, rl.OfflineConfig{Seed: 1, Support: -1})
	if err != nil {
		t.Fatal(err)
	}
	if loose.Shape().Support != 0 {
		t.Errorf("support %v with the rule off", loose.Shape().Support)
	}
}

// TestQSavesAndLoads checks a Q answers the same after a save to a Mimir
// Model file and a load into NewQ.
func TestQSavesAndLoads(t *testing.T) {
	ctx := context.Background()
	q, err := rl.FittedQ(ctx, supportLog(2), rl.OfflineConfig{Iterations: 2, Seed: 2})
	if err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	if err := mim.Save(ctx, &buf, q, nil); err != nil {
		t.Fatal(err)
	}
	f, err := mim.Parse(buf.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	back := rl.NewQ(q.Shape())
	if err := f.Load(back); err != nil {
		t.Fatal(err)
	}
	x := tensor.FromSlice([]float32{0, 1, float32(math.NaN())}, 3, 1)
	want, _ := q.Forward(x).Data[float32](ctx)
	got, err := back.Forward(x).Data[float32](ctx)
	if err != nil {
		t.Fatal(err)
	}
	for i := range want {
		if math.Abs(float64(got[i]-want[i])) > 1e-4 {
			t.Fatalf("value %d is %v after loading, want %v", i, got[i], want[i])
		}
	}
	if err := q.Forward(tensor.FromSlice([]float32{1, 2}, 1, 2)).Err(); !errors.Is(err, tensor.ErrShape) {
		t.Errorf("situations of the wrong size: %v", err)
	}
}

// TestFittedQNoSituation learns from a log whose situations hold nothing,
// where only the actions tell decisions apart.
func TestFittedQNoSituation(t *testing.T) {
	ctx := context.Background()
	l := rl.Log{Features: 0, Actions: 2}
	for i := range 200 {
		a := i % 2
		l.Episodes = append(l.Episodes, rl.Episode{Action: []int{a}, Reward: []float64{float64(a)}, Ended: true})
	}
	q, err := rl.FittedQ(ctx, l, rl.OfflineConfig{Iterations: 3})
	if err != nil {
		t.Fatal(err)
	}
	if a := q.Act(nil); a != 1 {
		t.Errorf("picks %d, want 1", a)
	}
	if s := q.Shape(); s.Behavior != nil || len(s.Shares) != 2 || math.Abs(s.Shares[0]-0.5) > 1e-9 {
		t.Errorf("shape %+v", s)
	}
	if _, err := q.Estimate(ctx, l, l, 1); err != nil {
		t.Error(err)
	}
}

func TestFittedQRefusesBadLogs(t *testing.T) {
	ctx := context.Background()
	one := rl.Episode{Obs: []float32{1}, Action: []int{0}, Reward: []float64{1}}
	for name, l := range map[string]rl.Log{
		"one action":     {Features: 1, Actions: 1, Episodes: []rl.Episode{one}},
		"empty":          {Features: 1, Actions: 2},
		"short obs":      {Features: 2, Actions: 2, Episodes: []rl.Episode{one}},
		"missing reward": {Features: 1, Actions: 2, Episodes: []rl.Episode{{Obs: []float32{1}, Action: []int{0}}}},
		"action too big": {Features: 1, Actions: 2, Episodes: []rl.Episode{{Obs: []float32{1}, Action: []int{2}, Reward: []float64{1}}}},
		"NaN reward":     {Features: 1, Actions: 2, Episodes: []rl.Episode{{Obs: []float32{1}, Action: []int{1}, Reward: []float64{math.NaN()}}}},
	} {
		if _, err := rl.FittedQ(ctx, l, rl.OfflineConfig{}); !errors.Is(err, rl.ErrLog) {
			t.Errorf("%s: %v", name, err)
		}
	}
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := rl.FittedQ(cancelled, supportLog(3), rl.OfflineConfig{}); !errors.Is(err, context.Canceled) {
		t.Errorf("cancelled: %v", err)
	}
}

func TestRecordLogsEpisodes(t *testing.T) {
	ctx := context.Background()
	l, err := rl.Record(ctx, &rl.Chain{N: 5}, always(1), 0, 3, 1)
	if err != nil {
		t.Fatal(err)
	}
	if len(l.Episodes) != 3 || l.Features != 5 || l.Actions != 2 {
		t.Fatalf("%+v", l)
	}
	for _, e := range l.Episodes {
		// From cell 1, three steps right reach the far end, which ends it.
		if e.Steps() != 3 || !e.Ended || e.Reward[2] != 1 || len(e.Obs) != 15 {
			t.Errorf("%+v", e)
		}
	}
}
