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

package rl

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"

	"github.com/gsoultan/mimir/tabular"
	"github.com/gsoultan/mimir/tensor"
	"github.com/gsoultan/mimir/tree"
)

// Offline reinforcement learning learns to act from a log of what was
// done, with no environment to try things in: the decisions a business
// made for each customer, a clinic for each patient, a plant for each
// machine, and what each brought. FittedQ learns the total each action
// leads to from a situation, now and in the steps after it, so a cheap
// action that costs more later loses to one that pays off over time;
// Estimate says, from episodes it didn't learn from, how much following
// it would likely bring compared with what was done.

// Episode is one run of decisions, in order: one customer's journey, one
// machine's maintenance history.
type Episode struct {
	// Obs holds the situation before each decision, Features numbers
	// each, one after another.
	Obs    []float32
	Action []int     // the action taken at each decision, from 0
	Reward []float64 // what each decision brought before the next one
	// Ended means the last decision ended the episode for good, such as
	// a customer leaving: nothing follows it. Otherwise the log stops
	// while the episode goes on, and what came after isn't counted.
	Ended bool
}

// Steps returns how many decisions e holds.
func (e Episode) Steps() int { return len(e.Action) }

// Log is a record of episodes.
type Log struct {
	Features int // the numbers of a situation
	Actions  int // how many actions there are, numbered from 0
	Episodes []Episode
}

// Steps returns how many decisions l holds.
func (l Log) Steps() int {
	n := 0
	for _, e := range l.Episodes {
		n += e.Steps()
	}
	return n
}

// ErrLog reports a log that can't be learned from; its message says why.
var ErrLog = errors.New("rl: log")

func (l Log) check() error {
	if l.Features < 0 || l.Actions < 2 {
		return fmt.Errorf("%w: needs at least 2 actions, has %d", ErrLog, l.Actions)
	}
	for i, e := range l.Episodes {
		n := e.Steps()
		if len(e.Reward) != n || len(e.Obs) != n*l.Features {
			return fmt.Errorf("%w: episode %d has %d actions, %d rewards and %d numbers of situation for %d each", ErrLog, i, n, len(e.Reward), len(e.Obs), l.Features)
		}
		for t, a := range e.Action {
			if a < 0 || a >= l.Actions {
				return fmt.Errorf("%w: episode %d takes action %d at step %d, of %d", ErrLog, i, a, t, l.Actions)
			}
			if r := e.Reward[t]; math.IsNaN(r) || math.IsInf(r, 0) {
				return fmt.Errorf("%w: episode %d has reward %v at step %d", ErrLog, i, r, t)
			}
		}
	}
	if l.Steps() == 0 {
		return fmt.Errorf("%w: has no decisions", ErrLog)
	}
	return nil
}

// Split shuffles l's episodes, seeded, and keeps about frac of them, at
// least one, apart: held for Estimate, the rest to learn from. Whole
// episodes stay together, so a journey never sits on both sides.
func (l Log) Split(frac float64, seed uint64) (train, held Log) {
	idx := rand.New(rand.NewPCG(seed, 0x73706c6974)).Perm(len(l.Episodes))
	k := int(math.Round(frac * float64(len(idx))))
	if frac > 0 && len(idx) > 1 {
		k = min(max(k, 1), len(idx)-1)
	}
	train, held = Log{Features: l.Features, Actions: l.Actions}, Log{Features: l.Features, Actions: l.Actions}
	for n, i := range idx {
		if n < k {
			held.Episodes = append(held.Episodes, l.Episodes[i])
		} else {
			train.Episodes = append(train.Episodes, l.Episodes[i])
		}
	}
	return train, held
}

// Record runs policy in env for episodes episodes, seeded from seed, and
// logs them: with chance explore, or always when policy is nil, it takes
// an action at random instead. It turns a simulator into a log, to
// learn from offline or to test with.
func Record(ctx context.Context, env Env, policy Policy, explore float64, episodes int, seed uint64) (Log, error) {
	if err := checkEnv(env); err != nil {
		return Log{}, err
	}
	r := rand.New(rand.NewPCG(seed, 0x7265636f7264))
	l := Log{Features: env.Observation(), Actions: env.Actions()}
	for e := range episodes {
		if err := ctx.Err(); err != nil {
			return Log{}, err
		}
		var ep Episode
		obs := env.Reset(seed + uint64(e))
		for {
			a := r.IntN(l.Actions)
			if policy != nil && r.Float64() >= explore {
				a = policy.Act(obs)
			}
			ep.Obs = append(ep.Obs, obs...)
			ep.Action = append(ep.Action, a)
			s := env.Step(a)
			ep.Reward = append(ep.Reward, s.Reward)
			if s.Done || s.Truncated {
				ep.Ended = s.Done
				break
			}
			obs = s.Obs
		}
		l.Episodes = append(l.Episodes, ep)
	}
	return l, nil
}

// OfflineConfig configures FittedQ. Zero fields take the defaults.
type OfflineConfig struct {
	// Gamma is how much a result one step later counts against one now:
	// the default 0.9 looks about ten steps ahead.
	Gamma float64
	// Iterations is the most rounds of looking one step further ahead;
	// it stops sooner once the values settle. The default is 40.
	Iterations int
	// Trees, LearningRate, MaxDepth and MinLeaf shape the boosted trees
	// each round fits; the defaults are 100, 0.1, 6 and 5.
	Trees        int
	LearningRate float64
	MaxDepth     int
	MinLeaf      int
	// Support is how often, against the usual action there, an action
	// must have been taken in situations like one to be counted on in
	// it: the default 0.1 counts actions taken at least a tenth as often
	// as the usual one. Below it, an action is never valued above the
	// worst one that was taken often, since the log can't say how it
	// would go. A negative Support counts on every action.
	Support float64
	Seed    uint64
	// Progress, if set, is told the rounds done and the most there are.
	Progress func(done, total int)
}

func (c OfflineConfig) resolve() OfflineConfig {
	if c.Gamma <= 0 || c.Gamma >= 1 {
		c.Gamma = 0.9
	}
	if c.Iterations <= 0 {
		c.Iterations = 40
	}
	if c.Trees <= 0 {
		c.Trees = 100
	}
	if c.LearningRate <= 0 {
		c.LearningRate = 0.1
	}
	if c.MaxDepth <= 0 {
		c.MaxDepth = 6
	}
	if c.MinLeaf <= 0 {
		c.MinLeaf = 5
	}
	if c.Support == 0 {
		c.Support = 0.1
	}
	return c
}

// QShape sizes a Q.
type QShape struct {
	Values   tree.Shape  `json:"values"`
	Behavior *tree.Shape `json:"behavior,omitempty"`
	Features int         `json:"features"`
	Actions  int         `json:"actions"`
	Support  float64     `json:"support"` // as OfflineConfig's; 0 or less counts on every action
	Gamma    float64     `json:"gamma"`
	// Shares are each action's share of the log, for a Q with no
	// situation to tell apart and so no Behavior.
	Shares []float64 `json:"shares,omitempty"`
}

// Q is what FittedQ learned: the total each action is expected to lead
// to from a situation, now and later, discounted by Gamma. It is a
// Policy, taking the action of the most, and a Module whose Forward maps
// situations, [batch, Features], to [batch, Actions] values, so it
// saves, loads and runs on any device as a network does.
//
// Values holds the trees of every situation and action, reading the
// situation's numbers and then a one-hot of the action. Behavior, when
// set, holds the trees of how likely each action was to be taken in a
// situation; an action taken too seldom there next to the usual one is
// never valued above the worst one taken often.
type Q struct {
	Values   *tree.Module
	Behavior *tree.Module
	shape    QShape
}

// NewQ returns a Q of shape s whose tables are zero, for saved weights to
// load into.
func NewQ(s QShape) *Q {
	q := &Q{Values: tree.NewModule(s.Values), shape: s}
	if s.Behavior != nil {
		q.Behavior = tree.NewModule(*s.Behavior)
	}
	return q
}

// Shape returns q's shape, for NewQ.
func (q *Q) Shape() QShape { return q.shape }

// Forward returns the value of each action of each situation of x.
func (q *Q) Forward(x *tensor.Tensor) *tensor.Tensor {
	if err := x.Err(); err != nil {
		return x
	}
	s := q.shape
	if x.Rank() != 2 || x.Shape()[1] != s.Features {
		return tensor.Failed(fmt.Errorf("rl: values of %v for situations of %d numbers: %w", x.Shape(), s.Features, tensor.ErrShape))
	}
	b := x.Shape()[0]
	outs := make([]*tensor.Tensor, s.Actions)
	for a := range s.Actions {
		hot := make([]float32, s.Actions)
		hot[a] = 1
		in := tensor.FromSlice(hot, 1, s.Actions).Expand(b, s.Actions)
		if s.Features > 0 {
			in = tensor.Cat(1, x, in)
		}
		outs[a] = q.Values.Forward(in)
	}
	v := tensor.Cat(1, outs...)
	if q.Behavior == nil || s.Support <= 0 {
		return v
	}
	p := q.Behavior.Forward(x).Softmax(1)
	floor := p.Max(1).Unsqueeze(1).Mul(tensor.Scalar(float32(s.Support)))
	rare := p.Less(floor) // 1 for an action taken too seldom here
	worst := v.Add(rare.Mul(tensor.Scalar[float32](1e30))).Min(1).Unsqueeze(1)
	return tensor.Where(rare, v.Minimum(worst), v)
}

// Act returns the action of the most value for obs.
func (q *Q) Act(obs []float32) int {
	v, err := q.ValuesOf(context.Background(), obs)
	if err != nil {
		return 0
	}
	return argmax(v)
}

// ValuesOf returns the value of each action for obs.
func (q *Q) ValuesOf(ctx context.Context, obs []float32) ([]float32, error) {
	return rows(ctx, q, obs, 1, q.shape.Features)
}

// FittedQ learns, from l, the total each action leads to from each
// situation, by fitted Q-iteration (Ernst, Geurts and Wehenkel, 2005)
// with gradient-boosted trees: the first round fits what each decision
// brought at once, and each round after fits that plus Gamma times the
// most the next situation's best action was worth the round before, so
// every round looks one step further ahead. With Support, the next
// situation's best counts only actions taken there often enough, as
// batch-constrained Q-learning does (Fujimoto, Meger and Precup, 2019),
// so it never builds on what the log can't vouch for.
func FittedQ(ctx context.Context, l Log, c OfflineConfig) (*Q, error) {
	if err := l.check(); err != nil {
		return nil, err
	}
	c = c.resolve()
	f, k := l.Features, l.Actions
	// Every decision, its situation and action, and its next situation.
	n := l.Steps()
	sa := tabular.Data{Features: f + k, X: make([]float32, 0, n*(f+k)), Y: make([]float32, n)}
	obs := make([]float32, 0, n*f)
	acts := make([]float32, 0, n)
	reward := make([]float64, 0, n)
	next := make([]int, 0, n) // the row of the next decision, or -1 at the end
	for _, e := range l.Episodes {
		base := len(reward)
		for t := range e.Steps() {
			s := e.Obs[t*f : (t+1)*f]
			obs = append(obs, s...)
			sa.X = append(sa.X, s...)
			for a := range k {
				sa.X = append(sa.X, b2f(a == e.Action[t]))
			}
			acts = append(acts, float32(e.Action[t]))
			reward = append(reward, e.Reward[t])
			if t+1 < e.Steps() {
				next = append(next, base+t+1)
			} else {
				next = append(next, -1)
			}
		}
	}
	opts := func(seed uint64) []tree.Option {
		return []tree.Option{tree.Trees(c.Trees), tree.LearningRate(c.LearningRate), tree.MaxDepth(c.MaxDepth), tree.MinLeaf(c.MinLeaf), tree.Seed(seed)}
	}
	// How likely each action was in each situation.
	behavior, err := fitBehavior(ctx, obs, acts, f, k, c)
	if err != nil {
		return nil, err
	}
	allowed := make([]bool, n*k)
	if c.Support > 0 && behavior != nil {
		probs := behavior.Predict(obs)
		for i := range n {
			p := probs[i*k : (i+1)*k]
			top := slices.Max(p)
			for a := range k {
				allowed[i*k+a] = float64(p[a]) >= c.Support*float64(top)
			}
		}
	} else {
		for i := range allowed {
			allowed[i] = true
		}
	}
	// Every situation with every action, to read each round's values.
	every := make([]float32, 0, n*k*(f+k))
	for i := range n {
		s := obs[i*f : (i+1)*f]
		for a := range k {
			every = append(every, s...)
			for b := range k {
				every = append(every, b2f(a == b))
			}
		}
	}
	for i, r := range reward {
		sa.Y[i] = float32(r)
	}
	var m *tree.Model
	for round := range c.Iterations {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if m, err = tree.GradientBoosting(ctx, sa, tabular.Regression, opts(c.Seed+uint64(round))...); err != nil {
			return nil, err
		}
		if c.Progress != nil {
			c.Progress(round+1, c.Iterations)
		}
		if round == c.Iterations-1 {
			break
		}
		v := m.Predict(every)
		var moved, size float64
		for i := range n {
			y := reward[i]
			if j := next[i]; j >= 0 {
				best := math.Inf(-1)
				for a := range k {
					if allowed[j*k+a] {
						best = max(best, float64(v[j*k+a]))
					}
				}
				y += c.Gamma * best
			}
			moved += math.Abs(y - float64(sa.Y[i]))
			size += math.Abs(y)
			sa.Y[i] = float32(y)
		}
		// Settled: the targets moved by under a thousandth of their size.
		if round > 0 && moved <= 1e-3*max(size, 1e-9) {
			if m, err = tree.GradientBoosting(ctx, sa, tabular.Regression, opts(c.Seed+uint64(round+1))...); err != nil {
				return nil, err
			}
			if c.Progress != nil {
				c.Progress(c.Iterations, c.Iterations)
			}
			break
		}
	}
	shape := QShape{Values: m.Shape(), Features: f, Actions: k, Support: max(c.Support, 0), Gamma: c.Gamma}
	q := &Q{Values: m.Module()}
	if behavior != nil {
		bs := behavior.Shape()
		shape.Behavior, q.Behavior = &bs, behavior.Module()
	} else {
		shape.Shares = make([]float64, k)
		for _, a := range acts {
			shape.Shares[int(a)] += 1 / float64(len(acts))
		}
	}
	q.shape = shape
	return q, nil
}

func b2f(b bool) float32 {
	if b {
		return 1
	}
	return 0
}

// fitBehavior learns how likely each action was to be taken in a
// situation, or returns nil when there's nothing to tell situations
// apart by.
func fitBehavior(ctx context.Context, obs, acts []float32, f, k int, c OfflineConfig) (*tree.Model, error) {
	if f == 0 {
		return nil, nil
	}
	d := tabular.Data{Features: f, X: obs, Y: acts}
	return tree.GradientBoosting(ctx, d, tabular.Classification, tree.Classes(k), tree.Trees(c.Trees), tree.LearningRate(c.LearningRate),
		tree.MaxDepth(min(c.MaxDepth, 4)), tree.MinLeaf(max(c.MinLeaf, 10)), tree.Seed(c.Seed^0x62656861))
}

// Estimate is what following a policy would likely have brought on a
// log, against what was done, per episode.
type Estimate struct {
	Episodes int
	// Logged is the mean total an episode brought, as it was done.
	Logged float64
	// Policy is the mean total an episode would likely bring following
	// the policy, and Low and High the range it falls in 9 times in 10,
	// from resampling the episodes.
	Policy, Low, High float64
	// Effective is how many episodes the estimate rests on, after
	// weighing each by how much like the policy it was run: few means
	// the log rarely did what the policy does, and the estimate is weak.
	Effective float64
	// Agrees is the share of decisions where the policy picks the action
	// that was taken.
	Agrees float64
}

// Estimate estimates, from held, what following q would likely bring
// per episode, by consistent weighted per-decision importance sampling
// (Thomas, 2015): each episode's rewards count as much as its decisions
// so far were what q would pick, against how likely they were as the
// log was run. It counts totals, undiscounted. q picks its best action
// but, for the estimate, another action it counts on a tenth of the
// time, since a log seldom holds a long run of exactly its picks.
func (q *Q) Estimate(ctx context.Context, held Log, seed uint64) (Estimate, error) {
	if err := held.check(); err != nil {
		return Estimate{}, err
	}
	s := q.shape
	if held.Features != s.Features || held.Actions != s.Actions {
		return Estimate{}, fmt.Errorf("%w: %d numbers and %d actions, for a Q of %d and %d", ErrLog, held.Features, held.Actions, s.Features, s.Actions)
	}
	const explore = 0.1
	f, k := s.Features, s.Actions
	type episode struct{ w, r []float64 } // cumulative weight and reward by step
	eps := make([]episode, len(held.Episodes))
	var est Estimate
	agree, decisions := 0, 0
	for i, e := range held.Episodes {
		if err := ctx.Err(); err != nil {
			return Estimate{}, err
		}
		n := e.Steps()
		v, err := rows(ctx, q, e.Obs, n, f)
		if err != nil {
			return Estimate{}, err
		}
		pb, err := q.chances(ctx, e.Obs, n)
		if err != nil {
			return Estimate{}, err
		}
		w := 1.0
		for t := range n {
			vt := v[t*k : (t+1)*k]
			best := argmax(vt)
			// The actions q counts on here: those valued as they are.
			var counted []int
			if q.Behavior != nil && s.Support > 0 {
				p := pb[t*k : (t+1)*k]
				top := slices.Max(p)
				for a := range k {
					if float64(p[a]) >= s.Support*float64(top) {
						counted = append(counted, a)
					}
				}
			} else {
				for a := range k {
					counted = append(counted, a)
				}
			}
			a := e.Action[t]
			pe := 0.0
			if slices.Contains(counted, a) {
				pe = explore / float64(len(counted))
			}
			if a == best {
				pe += 1 - explore
				agree++
			}
			w *= pe / max(float64(pb[t*k+a]), 0.01)
			eps[i].w = append(eps[i].w, w)
			eps[i].r = append(eps[i].r, e.Reward[t])
			decisions++
			est.Logged += e.Reward[t]
		}
	}
	est.Episodes = len(eps)
	est.Logged /= float64(len(eps))
	est.Agrees = float64(agree) / float64(max(decisions, 1))
	value := func(pick []int) float64 {
		longest := 0
		for _, i := range pick {
			longest = max(longest, len(eps[i].w))
		}
		var total float64
		for t := range longest {
			var num, den float64
			for _, i := range pick {
				e := eps[i]
				if t < len(e.w) {
					num += e.w[t] * e.r[t]
					den += e.w[t]
				} else {
					den += e.w[len(e.w)-1]
				}
			}
			if den > 0 {
				total += num / den
			}
		}
		// Per-step averages over every episode sum to the mean total.
		return total
	}
	all := make([]int, len(eps))
	var sw, sw2 float64
	for i := range all {
		all[i] = i
		last := eps[i].w[len(eps[i].w)-1]
		sw += last
		sw2 += last * last
	}
	if sw2 > 0 {
		est.Effective = sw * sw / sw2
	}
	est.Policy = value(all)
	r := rand.New(rand.NewPCG(seed, 0x65737469))
	const draws = 200
	vals := make([]float64, draws)
	pick := make([]int, len(eps))
	for d := range draws {
		for j := range pick {
			pick[j] = r.IntN(len(eps))
		}
		vals[d] = value(pick)
	}
	slices.Sort(vals)
	est.Low, est.High = vals[draws/20], vals[draws-1-draws/20]
	return est, nil
}

// chances returns how likely each action was in each of n situations
// of obs, as the log was run.
func (q *Q) chances(ctx context.Context, obs []float32, n int) ([]float32, error) {
	s := q.shape
	if q.Behavior == nil {
		out := make([]float32, 0, n*s.Actions)
		for range n {
			for a := range s.Actions {
				out = append(out, float32(share(s.Shares, a, s.Actions)))
			}
		}
		return out, nil
	}
	return q.Behavior.Forward(tensor.FromSlice(obs, n, s.Features)).Softmax(1).Data[float32](ctx)
}

// share returns action a's share of the log, or an even share when
// shares weren't kept.
func share(shares []float64, a, k int) float64 {
	if a < len(shares) {
		return shares[a]
	}
	return 1 / float64(k)
}
