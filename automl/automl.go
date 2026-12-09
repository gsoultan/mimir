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

// Package automl picks the best model for a table and tunes it: it tries
// boosted trees, random forests, linear models, support vector machines,
// nearest neighbours and naive Bayes with a range of settings, scores
// each on rows it didn't learn from, and fits the best to the whole
// table, as AutoGluon and FLAML do for tables.
//
//	r, err := automl.Search(ctx, d, tabular.Classification, automl.Classes(3))
//	if err != nil { ... }
//	p := r.Best.Predict(rows) // the winner, fit to every row of d
//	for _, t := range r.Trials { fmt.Println(t.Name, t.Score) }
//
// Classification is scored by log loss and regression by RMSE, lower
// better, with k-fold cross-validation on small tables and one held-out
// fifth on large ones.
package automl

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"time"

	"github.com/gsoultan/mimir/bayes"
	"github.com/gsoultan/mimir/internal/par"
	"github.com/gsoultan/mimir/linear"
	"github.com/gsoultan/mimir/metrics"
	"github.com/gsoultan/mimir/neighbors"
	"github.com/gsoultan/mimir/svm"
	"github.com/gsoultan/mimir/tabular"
	"github.com/gsoultan/mimir/tensor"
	"github.com/gsoultan/mimir/tree"
)

// The families, by the names Candidate.Family holds.
const (
	Boost     = "boost"
	Forest    = "forest"
	Linear    = "linear"
	SVM       = "svm"   // tried on tables of up to SVMRows rows
	Neighbors = "knn"   // tried on tables of up to NeighborRows rows
	Bayes     = "bayes" // Gaussian naive Bayes, for classification
)

// SVMRows and NeighborRows bound the tables support vector machines and
// nearest neighbours are tried on: a kernel machine's fit and a
// neighbour's every answer grow with the rows.
const (
	SVMRows      = 10_000
	NeighborRows = 50_000
)

// Option configures Search.
type Option func(*config)

type config struct {
	trials   int
	folds    int
	classes  int
	seed     uint64
	budget   time.Duration
	families []string
	progress func(done, total int)
	workers  int
	stack    int
}

// Trials sets how many candidates Search scores, the defaults of each
// family first, then boosted trees with random settings. The default is
// 12.
func Trials(n int) Option { return func(c *config) { c.trials = n } }

// Folds sets the folds of cross-validation on tables of up to 20,000
// rows; larger ones hold out a fifth. The default is 3.
func Folds(k int) Option { return func(c *config) { c.folds = k } }

// Classes sets the number of classes of a classification, as
// tree.Classes does. The default counts them in d.Y.
func Classes(k int) Option { return func(c *config) { c.classes = k } }

// Seed seeds the folds and the random settings. The default is 1.
func Seed(s uint64) Option { return func(c *config) { c.seed = s } }

// Budget stops trying candidates once this much time has passed; the
// best so far wins. The default is no limit.
func Budget(d time.Duration) Option { return func(c *config) { c.budget = d } }

// Families limits the candidates to these families: Boost, Forest,
// Linear, SVM, Neighbors and Bayes. The default is all of them that fit
// the table and task.
func Families(names ...string) Option { return func(c *config) { c.families = names } }

// Progress is told how many candidates are scored, of how many, after
// each one.
func Progress(f func(done, total int)) Option { return func(c *config) { c.progress = f } }

// Workers sets the goroutines each fit runs on. The default is
// GOMAXPROCS.
func Workers(n int) Option { return func(c *config) { c.workers = n } }

// Candidate is a family and its settings.
type Candidate struct {
	Family string // Boost, Forest, Linear, SVM, Neighbors or Bayes
	// Settings, by the name of the option that takes them: LearningRate,
	// MaxDepth, MinLeaf, L2, Subsample and ColSample for boosted trees,
	// MinLeaf for forests, L2 for linear models, C and Gamma for support
	// vector machines (RBF kernel), K and Distance (0 or 1) for
	// neighbours.
	Settings map[string]float64
}

// String names the candidate and its settings.
func (c Candidate) String() string {
	keys := make([]string, 0, len(c.Settings))
	for k := range c.Settings {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	s := c.Family
	for _, k := range keys {
		s += fmt.Sprintf(" %s=%g", k, c.Settings[k])
	}
	return s
}

// Trial is a candidate and how it scored.
type Trial struct {
	Candidate
	Score float64 // log loss or RMSE on held-out rows; lower is better
	// Plain is the same rows scored in words people read: the share of
	// rows whose most likely class is right for Classification, R² for
	// Regression. Higher is better.
	Plain  float64
	Millis int64
	Err    error // why it couldn't be fit, if it couldn't

	oof []float32 // answers for the scored rows, when stacking
}

// Result is what Search found.
type Result struct {
	// Best is the best candidate fit to every row: a *tree.Model,
	// *linear.Model, *svm.Model, *neighbors.Model or *bayes.Model, or,
	// under Stack, a *Blend of several when that scores better.
	Best tabular.Model
	// Winner is Best's candidate and score.
	Winner Trial
	// Trials are every candidate scored, best first.
	Trials []Trial
	// Metric names the score: "log loss" or "rmse".
	Metric string
}

// Search finds the best model of the candidates for d answering task.
func Search(ctx context.Context, d tabular.Data, task tabular.Task, opts ...Option) (*Result, error) {
	c := &config{trials: 12, folds: 3, seed: 1}
	for _, o := range opts {
		o(c)
	}
	if err := d.Check(task); err != nil {
		return nil, err
	}
	if c.families == nil {
		c.families = []string{Boost, Forest, Linear}
		if d.Rows() <= SVMRows {
			c.families = append(c.families, SVM)
		}
		if d.Rows() <= NeighborRows {
			c.families = append(c.families, Neighbors)
		}
		if task == tabular.Classification {
			c.families = append(c.families, Bayes)
		}
	}
	if c.trials < 1 || c.folds < 2 {
		return nil, fmt.Errorf("automl: %d trials of %d folds: %w", c.trials, c.folds, tensor.ErrShape)
	}
	if task == tabular.Classification && c.classes == 0 {
		c.classes = d.Classes()
	}
	cands := candidates(c, task)
	if len(cands) == 0 {
		return nil, fmt.Errorf("automl: no candidates of families %v: %w", c.families, tensor.ErrShape)
	}
	score, metric := tabular.Score(metrics.LogLoss), "log loss"
	if task == tabular.Regression {
		score, metric = metrics.RMSE, "rmse"
	}
	start := time.Now()
	var trials []Trial
	for i, cand := range cands {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if c.budget > 0 && i > 0 && time.Since(start) > c.budget {
			break
		}
		t0 := time.Now()
		tr := Trial{Candidate: cand}
		var s, plain float64
		var p []float32
		// A candidate that panics on these data fails its trial, as one
		// that returns an error does, and the others still run.
		err := par.Try(func() (err error) {
			s, plain, p, err = evaluate(ctx, d, c, fitter(cand, task, c), score, plainScore(task))
			return err
		})
		if err != nil {
			if ctx.Err() != nil {
				return nil, ctx.Err()
			}
			tr.Err, tr.Score = err, math.Inf(1)
		} else {
			tr.Score, tr.Plain = s, plain
			if c.stack > 1 {
				tr.oof = p
			}
		}
		tr.Millis = time.Since(t0).Milliseconds()
		trials = append(trials, tr)
		if c.progress != nil {
			c.progress(i+1, len(cands))
		}
	}
	slices.SortStableFunc(trials, func(a, b Trial) int {
		switch {
		case a.Score < b.Score:
			return -1
		case a.Score > b.Score:
			return 1
		}
		return 0
	})
	if trials[0].Err != nil {
		return nil, fmt.Errorf("automl: no candidate could be fit: %w", trials[0].Err)
	}
	best, err := fitter(trials[0].Candidate, task, c)(ctx, d)
	if err != nil {
		return nil, err
	}
	r := &Result{Best: best, Winner: trials[0], Trials: trials, Metric: metric}
	if c.stack > 1 {
		if err := stack(ctx, d, task, c, r, score); err != nil {
			return nil, err
		}
	}
	for i := range r.Trials {
		r.Trials[i].oof = nil
	}
	return r, nil
}

// stack replaces r's Best with a Blend of its best candidates when the
// blend scores better by StackMargin.
func stack(ctx context.Context, d tabular.Data, task tabular.Task, c *config, r *Result, score tabular.Score) error {
	var ps [][]float32
	var members []int
	for i, t := range r.Trials {
		if len(members) == c.stack {
			break
		}
		if t.Err == nil && t.oof != nil {
			ps, members = append(ps, t.oof), append(members, i)
		}
	}
	if len(members) < 2 {
		return nil
	}
	y := d.Y
	if d.Rows() > holdoutRows {
		_, held := d.Split(0.2, c.seed)
		y = held.Y
	}
	weights, s := blend(ps, y, score)
	mixed := make([]float32, len(ps[0]))
	for k, p := range ps {
		for j, v := range p {
			mixed[j] += float32(weights[k]) * v
		}
	}
	if !(s < r.Winner.Score*(1-StackMargin)) {
		return nil
	}
	b := &Blend{}
	for k, i := range members {
		if weights[k] == 0 {
			continue
		}
		m := r.Best
		if i != 0 {
			var err error
			if m, err = fitter(r.Trials[i].Candidate, task, c)(ctx, d); err != nil {
				return err
			}
		}
		b.Models = append(b.Models, m)
		b.Members = append(b.Members, r.Trials[i].Candidate)
		b.Weights = append(b.Weights, weights[k])
	}
	if len(b.Models) < 2 {
		return nil
	}
	r.Best = b
	r.Winner = Trial{Candidate: Candidate{Family: Stacked, Settings: map[string]float64{}}, Score: s, Plain: plainScore(task)(mixed, y)}
	return nil
}

// holdoutRows is the most rows candidates are cross-validated on; on more,
// each is scored on a fifth held out.
const holdoutRows = 20_000

// plainScore is how Trial.Plain scores a task's answers.
func plainScore(task tabular.Task) tabular.Score {
	if task == tabular.Regression {
		return metrics.R2
	}
	return metrics.ClassAccuracy
}

// evaluate scores fit on d with score and plain: the mean over folds, or
// on a held-out fifth of a large table.
func evaluate(ctx context.Context, d tabular.Data, c *config, fit tabular.Fit, score, plain tabular.Score) (float64, float64, []float32, error) {
	if d.Rows() > holdoutRows {
		train, held := d.Split(0.2, c.seed)
		m, err := fit(ctx, train)
		if err != nil {
			return 0, 0, nil, err
		}
		p := m.Predict(held.X)
		return score(p, held.Y), plain(p, held.Y), p, nil
	}
	// Folds as tabular.CrossValidate makes them, keeping each row's
	// answer from the fold that held it out.
	n, k := d.Rows(), min(c.folds, d.Rows())
	if k < 2 {
		return 0, 0, nil, fmt.Errorf("automl: %d folds of %d rows: %w", k, n, tensor.ErrShape)
	}
	perm := rand.New(rand.NewPCG(c.seed, 0x6376)).Perm(n)
	var all []float32
	var s, pl float64
	for f := range k {
		lo, hi := f*n/k, (f+1)*n/k
		rest := append(append([]int(nil), perm[:lo]...), perm[hi:]...)
		m, err := fit(ctx, d.Take(rest))
		if err != nil {
			return 0, 0, nil, fmt.Errorf("automl: fold %d: %w", f, err)
		}
		held := d.Take(perm[lo:hi])
		p := m.Predict(held.X)
		v := score(p, held.Y)
		if math.IsNaN(v) {
			return 0, 0, nil, errors.New("automl: a fold scored NaN")
		}
		s += v
		if v := plain(p, held.Y); !math.IsNaN(v) {
			pl += v
		}
		if c.stack > 1 && hi > lo {
			out := len(p) / (hi - lo)
			if all == nil {
				all = make([]float32, n*out)
			}
			for r, row := range perm[lo:hi] {
				copy(all[row*out:(row+1)*out], p[r*out:(r+1)*out])
			}
		}
	}
	return s / float64(k), pl / float64(k), all, nil
}

// candidates returns the defaults of each family, then boosted trees
// with random settings, up to c.trials of them.
func candidates(c *config, task tabular.Task) []Candidate {
	has := func(f string) bool { return slices.Contains(c.families, f) }
	var out []Candidate
	if has(Boost) {
		out = append(out, Candidate{Family: Boost, Settings: map[string]float64{"LearningRate": 0.05, "MaxDepth": 6, "MinLeaf": 5, "L2": 1}})
	}
	if has(Forest) {
		out = append(out, Candidate{Family: Forest, Settings: map[string]float64{"MinLeaf": 2}})
	}
	if has(Linear) {
		out = append(out, Candidate{Family: Linear, Settings: map[string]float64{}})
	}
	if has(SVM) {
		out = append(out, Candidate{Family: SVM, Settings: map[string]float64{"C": 1, "Gamma": 0}})
	}
	if has(Neighbors) {
		out = append(out, Candidate{Family: Neighbors, Settings: map[string]float64{"K": 5, "Distance": 1}})
	}
	if has(Bayes) && task == tabular.Classification {
		out = append(out, Candidate{Family: Bayes, Settings: map[string]float64{}})
	}
	r := rand.New(rand.NewPCG(c.seed, 0x6175746f))
	pick := func(v ...float64) float64 { return v[r.IntN(len(v))] }
	for tries := 0; len(out) < c.trials && tries < 10*c.trials; tries++ {
		var cand Candidate
		switch {
		case has(SVM) && tries%4 == 3:
			cand = Candidate{Family: SVM, Settings: map[string]float64{"C": pick(0.3, 3, 10, 30, 100), "Gamma": pick(0, 0.03, 0.3, 1)}}
		case has(Neighbors) && tries%7 == 5:
			cand = Candidate{Family: Neighbors, Settings: map[string]float64{"K": pick(3, 10, 20, 40), "Distance": pick(0, 1)}}
		case has(Boost):
			cand = Candidate{Family: Boost, Settings: map[string]float64{
				"LearningRate": pick(0.02, 0.05, 0.1, 0.2),
				"MaxDepth":     pick(3, 4, 6, 8, 10),
				"MinLeaf":      pick(1, 5, 20, 50),
				"L2":           pick(0, 1, 5, 20),
				"Subsample":    pick(0.7, 0.85, 1),
				"ColSample":    pick(0.5, 0.8, 1),
			}}
		case has(Forest):
			cand = Candidate{Family: Forest, Settings: map[string]float64{"MinLeaf": pick(1, 2, 5, 10)}}
		case has(Linear):
			cand = Candidate{Family: Linear, Settings: map[string]float64{"L2": pick(1e-4, 1e-2, 1, 10)}}
		case has(SVM):
			cand = Candidate{Family: SVM, Settings: map[string]float64{"C": pick(0.3, 3, 10, 30, 100), "Gamma": pick(0, 0.03, 0.3, 1)}}
		case has(Neighbors):
			cand = Candidate{Family: Neighbors, Settings: map[string]float64{"K": pick(3, 10, 20, 40), "Distance": pick(0, 1)}}
		default:
			continue
		}
		if !slices.ContainsFunc(out, func(o Candidate) bool { return o.String() == cand.String() }) {
			out = append(out, cand)
		}
	}
	return out[:min(len(out), c.trials)]
}

// fitter returns a Fit for cand.
func fitter(cand Candidate, task tabular.Task, c *config) tabular.Fit {
	s := cand.Settings
	return func(ctx context.Context, d tabular.Data) (tabular.Model, error) {
		switch cand.Family {
		case SVM:
			opts := []svm.Option{svm.C(s["C"]), svm.Gamma(s["Gamma"])}
			if c.workers > 0 {
				opts = append(opts, svm.Workers(c.workers))
			}
			if task == tabular.Classification {
				opts = append(opts, svm.Classes(c.classes))
			}
			return svm.Fit(ctx, d, task, opts...)
		case Neighbors:
			opts := []neighbors.Option{neighbors.K(int(s["K"]))}
			if s["Distance"] == 1 {
				opts = append(opts, neighbors.ByDistance())
			}
			if task == tabular.Classification {
				opts = append(opts, neighbors.Classes(c.classes))
			}
			return neighbors.Fit(ctx, d, task, opts...)
		case Bayes:
			return bayes.Gaussian(ctx, d, bayes.Classes(c.classes))
		case Linear:
			var opts []linear.Option
			if v, ok := s["L2"]; ok {
				opts = append(opts, linear.L2(v))
			}
			if c.workers > 0 {
				opts = append(opts, linear.Workers(c.workers))
			}
			if task == tabular.Regression {
				if _, ok := s["L2"]; !ok {
					opts = append(opts, linear.L2(1e-4))
				}
				return linear.Regression(ctx, d, opts...)
			}
			return linear.Logistic(ctx, d, append(opts, linear.Classes(c.classes))...)
		case Forest:
			opts := []tree.Option{tree.Trees(200), tree.MinLeaf(int(s["MinLeaf"]))}
			return tree.RandomForest(ctx, d, task, append(opts, treeOpts(task, c)...)...)
		default:
			opts := []tree.Option{
				tree.Trees(1000), tree.LearningRate(s["LearningRate"]), tree.MaxDepth(int(s["MaxDepth"])),
				tree.MinLeaf(int(s["MinLeaf"])), tree.L2(s["L2"]),
			}
			if v, ok := s["Subsample"]; ok {
				opts = append(opts, tree.Subsample(v))
			}
			if v, ok := s["ColSample"]; ok {
				opts = append(opts, tree.ColSample(v))
			}
			train := d
			if d.Rows() >= 50 {
				// Stop adding trees once a tenth held back stops improving.
				var val tabular.Data
				train, val = d.Split(0.1, c.seed+7)
				opts = append(opts, tree.Validation(val, 50))
			}
			return tree.GradientBoosting(ctx, train, task, append(opts, treeOpts(task, c)...)...)
		}
	}
}

func treeOpts(task tabular.Task, c *config) []tree.Option {
	var opts []tree.Option
	if task == tabular.Classification {
		opts = append(opts, tree.Classes(c.classes))
	}
	if c.workers > 0 {
		opts = append(opts, tree.Workers(c.workers))
	}
	return opts
}
