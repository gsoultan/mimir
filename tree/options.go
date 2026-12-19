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
	"fmt"
	"math"

	"github.com/gsoultan/mimir/tabular"
	"github.com/gsoultan/mimir/tensor"
)

// Option configures GradientBoosting, RandomForest and DecisionTree.
type Option func(*config)

type config struct {
	trees     int
	rate      float64
	maxDepth  int
	minLeaf   int
	minWeight float64
	minGain   float64
	l2        float64
	l1        float64
	maxDelta  float64
	posWeight float64
	subsample float64
	colsample float64
	colLevel  float64
	colNode   float64
	perNode   int
	bins      int
	classes   int
	seed      uint64
	workers   int
	val       *tabular.Data
	patience  int
	bootstrap bool
	progress  func(done, total int)
	samples   int
	cats      []Category
	monotone  map[int]int
	loss      Objective
	group     Group
}

// Trees sets how many trees to grow: boosting rounds, or forest trees.
// The default is 100.
func Trees(n int) Option { return func(c *config) { c.trees = n } }

// LearningRate sets how much each boosted tree counts. The default is 0.1.
func LearningRate(r float64) Option { return func(c *config) { c.rate = r } }

// MaxDepth limits how many splits lie between a tree's root and its
// leaves. The default is 6 for boosting and no limit for forests and
// single trees.
func MaxDepth(d int) Option { return func(c *config) { c.maxDepth = d } }

// MinLeaf sets the fewest rows a leaf may hold. The default is 1.
func MinLeaf(n int) Option { return func(c *config) { c.minLeaf = n } }

// MinWeight sets the smallest sum of hessians a boosted leaf may hold, as
// XGBoost's min_child_weight. The default is 1.
func MinWeight(w float64) Option { return func(c *config) { c.minWeight = w } }

// MinGain sets the gain below which a node is not split. The default is 0.
func MinGain(g float64) Option { return func(c *config) { c.minGain = g } }

// L2 sets the penalty on boosted leaf values, as XGBoost's lambda. The
// default is 1.
func L2(l float64) Option { return func(c *config) { c.l2 = l } }

// L1 sets the L1 penalty on boosted leaf values, as XGBoost's alpha: it
// pulls each leaf's sum of gradients toward zero by l before the leaf's
// value and its split's gain are found, so leaves of little evidence fall
// to zero. The default is 0.
func L1(l float64) Option { return func(c *config) { c.l1 = l } }

// Gamma sets the least fall in loss a boosted split must bring, as
// XGBoost's gamma (min_split_loss), in XGBoost's units. It is MinGain
// scaled to match: MinGain counts gain twice as large. The default is 0.
func Gamma(g float64) Option { return func(c *config) { c.minGain = 2 * g } }

// MaxDeltaStep caps how far any boosted leaf may move a row's raw
// answer, before the learning rate, as XGBoost's max_delta_step. It
// steadies log loss on classes that are rare. The default is 0, no cap.
func MaxDeltaStep(d float64) Option { return func(c *config) { c.maxDelta = d } }

// PosWeight weighs each row of class 1 of a two-class boosted model by w
// and the others by 1, as XGBoost's scale_pos_weight: the number of
// class 0 rows over class 1 rows balances the two. The default is 1.
func PosWeight(w float64) Option { return func(c *config) { c.posWeight = w } }

// ColSampleLevel sets the fraction of a boosted tree's features that each
// level of it may split on, drawn afresh for each level, as XGBoost's
// colsample_bylevel. The default is 1.
func ColSampleLevel(f float64) Option { return func(c *config) { c.colLevel = f } }

// ColSampleNode sets the fraction of a level's features that each node of
// a boosted tree may split on, drawn afresh for each node, as XGBoost's
// colsample_bynode. The default is 1.
func ColSampleNode(f float64) Option { return func(c *config) { c.colNode = f } }

// Subsample sets the fraction of rows each boosted tree learns from,
// drawn afresh for each. The default is 1, every row.
func Subsample(f float64) Option { return func(c *config) { c.subsample = f } }

// ColSample sets the fraction of features each boosted tree may split on.
// The default is 1, every feature.
func ColSample(f float64) Option { return func(c *config) { c.colsample = f } }

// PerNode sets how many features a forest draws at each node to choose a
// split from. The default is the square root of the features for
// Classification and every feature for Regression, as in scikit-learn.
func PerNode(n int) Option { return func(c *config) { c.perNode = n } }

// Bins sets the most bins each feature is sorted into, from 2 to 255. The
// default is 255.
func Bins(n int) Option { return func(c *config) { c.bins = n } }

// Classes sets the number of classes, for when the last ones are missing
// from the training rows. By default it is one more than the largest
// class index in Y.
func Classes(n int) Option { return func(c *config) { c.classes = n } }

// Seed seeds the random draws of rows and features. The default is 1.
func Seed(s uint64) Option { return func(c *config) { c.seed = s } }

// Workers sets how many goroutines training uses. The default is
// GOMAXPROCS.
func Workers(n int) Option { return func(c *config) { c.workers = n } }

// Validation stops boosting once the loss on val has not improved for
// patience rounds, and keeps the trees up to its best round.
func Validation(val tabular.Data, patience int) Option {
	return func(c *config) { c.val, c.patience = &val, patience }
}

// Bootstrap sets whether each forest tree learns from rows drawn with
// replacement. The default is true for RandomForest.
func Bootstrap(b bool) Option { return func(c *config) { c.bootstrap = b } }

// Samples sets how many rows each isolation tree cuts. The default is
// 256.
func Samples(n int) Option { return func(c *config) { c.samples = n } }

// Progress calls f after each tree grows with the trees grown so far and
// the most there will be. Boosting may stop early on Validation; a forest
// calls f from one goroutine at a time.
func Progress(f func(done, total int)) Option { return func(c *config) { c.progress = f } }

func (c *config) check(d tabular.Data) error {
	bad := func(name string, v any) error { return fmt.Errorf("tree: %s %v: %w", name, v, tensor.ErrShape) }
	switch {
	case c.trees < 1:
		return bad("trees", c.trees)
	case !(c.rate > 0) || math.IsInf(c.rate, 0):
		return bad("learning rate", c.rate)
	case c.maxDepth < 1:
		return bad("max depth", c.maxDepth)
	case c.minLeaf < 1:
		return bad("min leaf", c.minLeaf)
	case c.minWeight < 0 || math.IsNaN(c.minWeight):
		return bad("min weight", c.minWeight)
	case c.l2 < 0 || math.IsNaN(c.l2):
		return bad("L2", c.l2)
	case !(c.subsample > 0 && c.subsample <= 1):
		return bad("subsample", c.subsample)
	case !(c.colsample > 0 && c.colsample <= 1):
		return bad("column sample", c.colsample)
	case !(c.colLevel > 0 && c.colLevel <= 1):
		return bad("column sample by level", c.colLevel)
	case !(c.colNode > 0 && c.colNode <= 1):
		return bad("column sample by node", c.colNode)
	case c.l1 < 0 || math.IsNaN(c.l1) || math.IsInf(c.l1, 0):
		return bad("L1", c.l1)
	case c.maxDelta < 0 || math.IsNaN(c.maxDelta):
		return bad("max delta step", c.maxDelta)
	case !(c.posWeight > 0) || math.IsInf(c.posWeight, 0):
		return bad("positive class weight", c.posWeight)
	case c.perNode < 0 || c.perNode > d.Features:
		return bad("features per node", c.perNode)
	case c.bins < 2 || c.bins > 255:
		return bad("bins", c.bins)
	case c.classes < 0 || c.classes > tabular.MaxClasses:
		return bad("classes", c.classes)
	case c.val != nil && c.val.Features != d.Features:
		return fmt.Errorf("tree: validation rows of %d features for %d: %w", c.val.Features, d.Features, tensor.ErrShape)
	case c.val != nil && c.patience < 1:
		return bad("patience", c.patience)
	}
	if err := checkCategories(c.cats, d.Features); err != nil {
		return err
	}
	for j, r := range c.monotone {
		if j < 0 || j >= d.Features || r < -1 || r > 1 {
			return fmt.Errorf("tree: monotone rule %d on feature %d of %d: %w", r, j, d.Features, tensor.ErrShape)
		}
		for _, ct := range c.cats {
			if r != 0 && j >= ct.Feature && j < ct.Feature+max(ct.Width, 1) {
				return fmt.Errorf("tree: monotone rule on category column %d: %w", j, tensor.ErrShape)
			}
		}
	}
	return c.loss.check()
}

// Monotone sets rules that keep the answer moving one way with a
// feature, whatever the other features: +1 if it may only rise as the
// feature grows, -1 if it may only fall, 0 for no rule. "A higher price
// never raises the chance of buying" is {price: -1}. A rule is for a
// Regression model or a two-class one, whose single output it bounds; it
// costs a little accuracy where the data say otherwise.
func Monotone(rules map[int]int) Option {
	return func(c *config) {
		if c.monotone == nil {
			c.monotone = map[int]int{}
		}
		for j, r := range rules {
			c.monotone[j] = r
		}
	}
}

// monoRules returns the rules as one per feature, or nil when there are
// none.
func (c *config) monoRules(f int) []int8 {
	var out []int8
	for j, r := range c.monotone {
		if r == 0 {
			continue
		}
		if out == nil {
			out = make([]int8, f)
		}
		out[j] = int8(r)
	}
	return out
}

// classes returns the number of classes of d.
func (c *config) numClasses(d tabular.Data) int {
	return max(c.classes, d.Classes())
}
