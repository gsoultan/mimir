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
	"context"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/gsoultan/mimir/rl"
)

// customers is a year of months of a customer: a discount sells more now
// but makes them unhappier, a call costs now but makes them happier, and
// a happier customer spends more; one unhappier than unhappy leaves.
type customers struct {
	mood, month int
	r           *rand.Rand
}

func (c *customers) Observation() int { return 3 }
func (c *customers) Actions() int     { return 3 }

func (c *customers) obs() []float32 {
	o := make([]float32, 3)
	o[c.mood-1] = 1
	return o
}

func (c *customers) Reset(seed uint64) []float32 {
	c.r = rand.New(rand.NewPCG(seed, 5))
	c.mood, c.month = 1+c.r.IntN(3), 0
	return c.obs()
}

func (c *customers) Step(a int) rl.Step {
	rev := 10 * float64(c.mood)
	next := c.mood
	switch a {
	case 0:
		rev += 6
		if c.r.Float64() < 0.7 {
			next--
		}
	case 1:
		rev -= 3
		if c.r.Float64() < 0.7 {
			next++
		}
	default:
		if c.r.Float64() < 0.2 {
			next--
		}
	}
	c.mood = min(next, 3)
	c.month++
	if c.mood <= 0 {
		c.mood = 1
		return rl.Step{Obs: c.obs(), Reward: rev, Done: true}
	}
	return rl.Step{Obs: c.obs(), Reward: rev, Truncated: c.month >= 12}
}

func TestEstimateMatchesTheTruth(t *testing.T) {
	if testing.Short() {
		t.Skip("learns and checks against a simulation")
	}
	ctx := context.Background()
	env := &customers{}
	log, err := rl.Record(ctx, env, nil, 1, 500, 1)
	if err != nil {
		t.Fatal(err)
	}
	train, held := log.Split(0.2, 17)
	q, err := rl.FittedQ(ctx, train, rl.OfflineConfig{Seed: 1})
	if err != nil {
		t.Fatal(err)
	}
	truth, _ := rl.Evaluate(ctx, q, env, 1000, 99)
	random, _ := rl.Evaluate(ctx, randomPolicy{rand.New(rand.NewPCG(1, 1))}, env, 1000, 99)
	est, err := q.Estimate(ctx, train, held, 1)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("truth %.1f, random %.1f, estimate %+v", truth, random, est)
	// Learned offline, it keeps customers far better than the log did,
	// and the estimate, from customers it didn't learn from, says about
	// what it really brings, and that it beats what was done.
	if truth < 1.5*random {
		t.Errorf("following it brings %.1f a customer, against %.1f at random", truth, random)
	}
	if math.Abs(est.Policy-truth) > 0.1*truth || est.Low > truth*1.02 || est.High < truth*0.9 {
		t.Errorf("estimate %.1f (%.1f to %.1f), truth %.1f", est.Policy, est.Low, est.High, truth)
	}
	if est.Low <= est.Logged {
		t.Errorf("the estimate's range %.1f to %.1f doesn't clear what was done, %.1f", est.Low, est.High, est.Logged)
	}
}

type randomPolicy struct{ r *rand.Rand }

func (p randomPolicy) Act([]float32) int { return p.r.IntN(3) }
