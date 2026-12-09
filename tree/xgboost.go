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
	"encoding/json"
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"

	"github.com/gsoultan/mimir/tabular"
	"github.com/gsoultan/mimir/tensor"
)

// XGBoost trains boosted trees the way XGBoost's hist method does, set by
// XGBoost's own parameter names and defaults, so a params dict from
// Python carries over as it is:
//
//	m, err := tree.XGBoost(ctx, d, map[string]any{
//		"objective": "binary:logistic", "eta": 0.1, "max_depth": 4,
//		"subsample": 0.8, "reg_alpha": 0.5, "n_estimators": 300,
//	})
//
// The objective sets the task: reg:squarederror (the default),
// reg:absoluteerror, reg:quantileerror with quantile_alpha,
// count:poisson, reg:tweedie with tweedie_variance_power,
// binary:logistic, and multi:softprob or multi:softmax with num_class.
// Every tree parameter of the hist method is read: eta, n_estimators,
// max_depth, min_child_weight, gamma, lambda, alpha, max_delta_step,
// subsample, colsample_bytree, colsample_bylevel, colsample_bynode,
// scale_pos_weight, max_bin, monotone_constraints, seed and nthread, and
// their scikit-learn aliases. A parameter that would make a different
// model than XGBoost's, such as booster=dart or grow_policy=lossguide, is
// an error rather than ignored; settings that only change what XGBoost
// prints are accepted and do nothing.
//
// Defaults are XGBoost's: eta 0.3, max_depth 6, min_child_weight 1,
// lambda 1, 256 bins (255 here, plus one for missing values) and 100
// rounds, as XGBoost's scikit-learn models. opts follow the params and
// win over them; Validation adds early stopping.
//
// The trees are XGBoost's in kind, not bit for bit: bin edges, the
// starting value and the order of row and feature draws differ, so
// numbers come close to XGBoost's on the same data but not to the last
// digit. A model trained in XGBoost itself loads with LoadXGBoost.
func XGBoost(ctx context.Context, d tabular.Data, params map[string]any, opts ...Option) (*Model, error) {
	task, po, err := XGBoostOptions(params)
	if err != nil {
		return nil, err
	}
	return GradientBoosting(ctx, d, task, append(po, opts...)...)
}

// XGBoostOptions turns XGBoost parameters into the task they train for
// and the options GradientBoosting takes, as XGBoost reads them.
func XGBoostOptions(params map[string]any) (tabular.Task, []Option, error) {
	opts := []Option{LearningRate(0.3), Bins(255)}
	task := tabular.Regression
	bad := func(name string, v any) error {
		return fmt.Errorf("tree: XGBoost parameter %s=%v: %w", name, v, tensor.ErrShape)
	}
	unsupported := func(name string, v any, why string) error {
		return fmt.Errorf("tree: XGBoost parameter %s=%v is not supported: %s: %w", name, v, why, tensor.ErrShape)
	}
	// Read in a fixed order, so errors and options do not depend on map
	// order.
	keys := make([]string, 0, len(params))
	for k := range params {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	objective, quantile, power := "reg:squarederror", 0.5, 1.5
	classes := 0
	for _, name := range keys {
		v := params[name]
		if v == nil {
			continue
		}
		num := func() (float64, error) {
			f, ok := number(v)
			if !ok || math.IsNaN(f) {
				return 0, bad(name, v)
			}
			return f, nil
		}
		whole := func() (int, error) {
			f, err := num()
			if err != nil || f != math.Trunc(f) || math.Abs(f) > math.MaxInt32 {
				return 0, bad(name, v)
			}
			return int(f), nil
		}
		text := fmt.Sprint(v)
		var o Option
		switch name {
		case "objective":
			objective = text
		case "num_class":
			n, err := whole()
			if err != nil {
				return 0, nil, err
			}
			classes = n
		case "quantile_alpha":
			f, err := num()
			if err != nil {
				return 0, nil, err
			}
			quantile = f
		case "tweedie_variance_power":
			f, err := num()
			if err != nil {
				return 0, nil, err
			}
			power = f
		case "eta", "learning_rate":
			f, err := num()
			if err != nil {
				return 0, nil, err
			}
			o = LearningRate(f)
		case "n_estimators", "num_boost_round", "num_round":
			n, err := whole()
			if err != nil {
				return 0, nil, err
			}
			o = Trees(n)
		case "max_depth":
			n, err := whole()
			if err != nil {
				return 0, nil, err
			}
			if n == 0 {
				return 0, nil, unsupported(name, v, "depthwise growth needs a depth limit")
			}
			o = MaxDepth(n)
		case "min_child_weight":
			f, err := num()
			if err != nil {
				return 0, nil, err
			}
			o = MinWeight(f)
		case "gamma", "min_split_loss":
			f, err := num()
			if err != nil {
				return 0, nil, err
			}
			if f < 0 {
				return 0, nil, bad(name, v)
			}
			o = Gamma(f)
		case "lambda", "reg_lambda":
			f, err := num()
			if err != nil {
				return 0, nil, err
			}
			o = L2(f)
		case "alpha", "reg_alpha":
			f, err := num()
			if err != nil {
				return 0, nil, err
			}
			o = L1(f)
		case "max_delta_step":
			f, err := num()
			if err != nil {
				return 0, nil, err
			}
			o = MaxDeltaStep(f)
		case "subsample":
			f, err := num()
			if err != nil {
				return 0, nil, err
			}
			o = Subsample(f)
		case "colsample_bytree":
			f, err := num()
			if err != nil {
				return 0, nil, err
			}
			o = ColSample(f)
		case "colsample_bylevel":
			f, err := num()
			if err != nil {
				return 0, nil, err
			}
			o = ColSampleLevel(f)
		case "colsample_bynode":
			f, err := num()
			if err != nil {
				return 0, nil, err
			}
			o = ColSampleNode(f)
		case "scale_pos_weight":
			f, err := num()
			if err != nil {
				return 0, nil, err
			}
			o = PosWeight(f)
		case "max_bin":
			n, err := whole()
			if err != nil || n < 2 {
				return 0, nil, bad(name, v)
			}
			o = Bins(min(n, 255))
		case "seed", "random_state":
			n, err := whole()
			if err != nil || n < 0 {
				return 0, nil, bad(name, v)
			}
			o = Seed(uint64(n))
		case "nthread", "n_jobs":
			n, err := whole()
			if err != nil {
				return 0, nil, err
			}
			if n > 0 {
				o = Workers(n)
			}
		case "monotone_constraints":
			rules, err := monotoneRules(v)
			if err != nil {
				return 0, nil, bad(name, v)
			}
			o = Monotone(rules)
		case "booster":
			if text != "gbtree" {
				return 0, nil, unsupported(name, v, "only gbtree")
			}
		case "tree_method":
			if text != "hist" && text != "auto" && text != "approx" {
				return 0, nil, unsupported(name, v, "only hist")
			}
		case "grow_policy":
			if text != "depthwise" {
				return 0, nil, unsupported(name, v, "only depthwise")
			}
		case "max_leaves":
			if n, err := whole(); err != nil || n != 0 {
				return 0, nil, unsupported(name, v, "only depthwise growth")
			}
		case "num_parallel_tree":
			if n, err := whole(); err != nil || n != 1 {
				return 0, nil, unsupported(name, v, "one tree a round")
			}
		case "sampling_method":
			if text != "uniform" {
				return 0, nil, unsupported(name, v, "only uniform")
			}
		case "device":
			if text != "cpu" {
				return 0, nil, unsupported(name, v, "mimir trains on the CPU")
			}
		case "base_score":
			return 0, nil, unsupported(name, v, "the starting value is the answers' mean, or its log-odds")
		case "early_stopping_rounds":
			return 0, nil, unsupported(name, v, "pass the Validation option")
		case "verbosity", "silent", "eval_metric", "validate_parameters",
			"disable_default_eval_metric", "missing", "enable_categorical", "importance_type":
			// They change what XGBoost reports, or are already so here:
			// NaN is missing.
		default:
			return 0, nil, fmt.Errorf("tree: unknown XGBoost parameter %q: %w", name, tensor.ErrShape)
		}
		if o != nil {
			opts = append(opts, o)
		}
	}
	switch objective {
	case "reg:squarederror", "reg:linear":
	case "reg:absoluteerror":
		opts = append(opts, Loss(Quantile(0.5)))
	case "reg:quantileerror":
		opts = append(opts, Loss(Quantile(quantile)))
	case "count:poisson":
		opts = append(opts, Loss(Poisson()))
	case "reg:tweedie":
		opts = append(opts, Loss(Tweedie(power)))
	case "binary:logistic":
		task = tabular.Classification
		opts = append(opts, Classes(2))
	case "multi:softprob", "multi:softmax":
		if classes < 2 {
			return 0, nil, fmt.Errorf("tree: XGBoost objective %s needs num_class of 2 or more: %w", objective, tensor.ErrShape)
		}
		task = tabular.Classification
		opts = append(opts, Classes(classes))
	default:
		return 0, nil, unsupported("objective", objective, "see XGBoost's documentation for those mimir reads")
	}
	return task, opts, nil
}

// number reads v as a number, as Go, JSON or a string gives it.
func number(v any) (float64, bool) {
	switch x := v.(type) {
	case float64:
		return x, true
	case float32:
		return float64(x), true
	case int:
		return float64(x), true
	case int32:
		return float64(x), true
	case int64:
		return float64(x), true
	case uint64:
		return float64(x), true
	case json.Number:
		f, err := x.Float64()
		return f, err == nil
	case string:
		f, err := strconv.ParseFloat(strings.TrimSpace(x), 64)
		return f, err == nil
	}
	return 0, false
}

// monotoneRules reads XGBoost's monotone_constraints: a string such as
// "(1,0,-1)", a list of rules a feature each, or a map from feature to
// rule.
func monotoneRules(v any) (map[int]int, error) {
	rules := map[int]int{}
	list := func(items []any) error {
		for j, it := range items {
			f, ok := number(it)
			if !ok || f != math.Trunc(f) {
				return tensor.ErrShape
			}
			if f != 0 {
				rules[j] = int(f)
			}
		}
		return nil
	}
	switch x := v.(type) {
	case string:
		s := strings.Trim(strings.TrimSpace(x), "()[]")
		if s == "" {
			return rules, nil
		}
		var items []any
		for p := range strings.SplitSeq(s, ",") {
			items = append(items, p)
		}
		return rules, list(items)
	case []int:
		for j, r := range x {
			if r != 0 {
				rules[j] = r
			}
		}
		return rules, nil
	case []any:
		return rules, list(x)
	case map[int]int:
		return x, nil
	}
	return nil, tensor.ErrShape
}
