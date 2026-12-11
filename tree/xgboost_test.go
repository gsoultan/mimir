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
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/gsoultan/mimir/tabular"
)

// TestLoadXGBoost checks that models XGBoost 3.4 saved, by
// testdata/xgboost/make.py, answer as XGBoost answered.
func TestLoadXGBoost(t *testing.T) {
	cases := []string{"binary.json", "binary.ubj", "multi.json", "multi.ubj", "regression.json",
		"poisson.json", "dart.json", "category.json"}
	for _, name := range cases {
		t.Run(name, func(t *testing.T) {
			dir := filepath.Join("testdata", "xgboost")
			f, err := os.Open(filepath.Join(dir, name))
			if err != nil {
				t.Fatal(err)
			}
			defer f.Close()
			m, err := LoadXGBoost(f)
			if err != nil {
				t.Fatal(err)
			}
			raw, err := os.ReadFile(filepath.Join(dir, strings.TrimSuffix(name, filepath.Ext(name))+".answers.json"))
			if err != nil {
				t.Fatal(err)
			}
			var want struct {
				Rows    [][]*float64
				Answers []float64
			}
			if err := json.Unmarshal(raw, &want); err != nil {
				t.Fatal(err)
			}
			var x []float32
			for _, r := range want.Rows {
				for _, v := range r {
					if v == nil {
						x = append(x, float32(math.NaN()))
					} else {
						x = append(x, float32(*v))
					}
				}
			}
			got := m.Predict(x)
			if len(got) != len(want.Answers) {
				t.Fatalf("%d answers, want %d", len(got), len(want.Answers))
			}
			for i, w := range want.Answers {
				if d := math.Abs(float64(got[i]) - w); d > 1e-5*math.Max(1, math.Abs(w)) {
					t.Fatalf("answer %d is %v, XGBoost's %v", i, got[i], w)
				}
			}
			var imp float64
			for _, v := range m.Importance {
				imp += v
			}
			if math.Abs(imp-1) > 1e-9 {
				t.Errorf("importance sums to %v", imp)
			}
		})
	}
}

func TestLoadXGBoostRefuses(t *testing.T) {
	for _, doc := range []string{
		``,
		`{}`,
		`{"learner": {"learner_model_param": {"num_feature": "2", "base_score": "0.5"}, "objective": {"name": "rank:ndcg"}}}`,
		`{"learner": {"learner_model_param": {"num_feature": "1", "base_score": "0.5"}, "objective": {"name": "reg:squarederror"},
		  "gradient_booster": {"name": "gbtree", "model": {"tree_info": [0], "trees": [{"left_children": [0, -1], "right_children": [0, -1],
		  "split_indices": [0, 0], "split_conditions": [1, 2], "default_left": [0, 0]}]}}}}`,
		`{"learner": {"learner_model_param": {"num_feature": "1", "base_score": "0.5"}, "objective": {"name": "reg:squarederror"},
		  "gradient_booster": {"name": "gblinear", "model": {}}}}`,
	} {
		if _, err := LoadXGBoost(strings.NewReader(doc)); !errors.Is(err, ErrXGBoost) {
			t.Errorf("%.60q: %v, want ErrXGBoost", doc, err)
		}
	}
}

// FuzzLoadXGBoost checks that no input makes LoadXGBoost or the model it
// returns panic or loop.
func FuzzLoadXGBoost(f *testing.F) {
	for _, name := range []string{"binary.ubj", "category.json"} {
		b, err := os.ReadFile(filepath.Join("testdata", "xgboost", name))
		if err != nil {
			f.Fatal(err)
		}
		f.Add(b)
	}
	f.Fuzz(func(t *testing.T, b []byte) {
		m, err := LoadXGBoost(bytes.NewReader(b))
		if err != nil || m.Features > 64 {
			return
		}
		m.Predict(make([]float32, m.Features))
	})
}

func TestXGBoostOptions(t *testing.T) {
	task, opts, err := XGBoostOptions(map[string]any{
		"objective": "multi:softprob", "num_class": 3, "eta": "0.05", "max_depth": 4.0,
		"reg_alpha": 1, "gamma": 0.5, "colsample_bylevel": 0.5, "monotone_constraints": "()",
		"eval_metric": "mlogloss", "tree_method": "hist",
	})
	if err != nil || task != tabular.Classification {
		t.Fatalf("task %v, err %v", task, err)
	}
	c := &config{}
	for _, o := range opts {
		o(c)
	}
	if c.rate != 0.05 || c.maxDepth != 4 || c.l1 != 1 || c.minGain != 1 || c.colLevel != 0.5 || c.classes != 3 || c.bins != 255 {
		t.Errorf("config %+v", *c)
	}
	for _, p := range []map[string]any{
		{"booster": "dart"},
		{"grow_policy": "lossguide"},
		{"objective": "multi:softprob"},
		{"objective": "rank:pairwise"},
		{"etaa": 0.1},
		{"max_depth": 2.5},
		{"monotone_constraints": "(1,x)"},
		{"base_score": 0.5},
	} {
		if _, _, err := XGBoostOptions(p); err == nil {
			t.Errorf("%v: no error", p)
		}
	}
}

// TestXGBoostRegularization checks XGBoost's alpha, max_delta_step and
// gamma: each shrinks the trees as it should, and zero changes nothing.
func TestXGBoostRegularization(t *testing.T) {
	d := table(600, 4, 1, xor)
	ctx := context.Background()
	train := func(p map[string]any) *Model {
		t.Helper()
		p["objective"], p["n_estimators"] = "binary:logistic", 20
		m, err := XGBoost(ctx, d, p, Workers(2))
		if err != nil {
			t.Fatal(err)
		}
		return m
	}
	plain := train(map[string]any{})
	same, err := GradientBoosting(ctx, d, tabular.Classification, LearningRate(0.3), Trees(20), Workers(2))
	if err != nil {
		t.Fatal(err)
	}
	if !equalTrees(plain, same) {
		t.Error("XGBoost with default params grew different trees from GradientBoosting")
	}
	if zero := train(map[string]any{"alpha": 0, "max_delta_step": 0, "gamma": 0}); !equalTrees(plain, zero) {
		t.Error("alpha, max_delta_step and gamma of 0 changed the trees")
	}
	most := func(m *Model) float64 {
		var hi float64
		for _, tr := range m.Trees {
			for _, v := range tr.Value {
				hi = max(hi, math.Abs(float64(v)))
			}
		}
		return hi
	}
	nodes := func(m *Model) int {
		var n int
		for _, tr := range m.Trees {
			n += tr.Nodes()
		}
		return n
	}
	if capped := train(map[string]any{"max_delta_step": 0.1}); most(capped) > 0.1+1e-6 {
		t.Errorf("max_delta_step 0.1 left a leaf of %v", most(capped))
	}
	if l1 := train(map[string]any{"alpha": 5}); most(l1) >= most(plain) {
		t.Errorf("alpha 5: largest leaf %v, %v without", most(l1), most(plain))
	}
	if g := train(map[string]any{"gamma": 5}); nodes(g) >= nodes(plain) {
		t.Errorf("gamma 5: %d nodes, %d without", nodes(g), nodes(plain))
	}
	for _, p := range []map[string]any{{"colsample_bylevel": 0.5}, {"colsample_bynode": 0.5}, {"scale_pos_weight": 3}} {
		m := train(p)
		if equalTrees(m, plain) {
			t.Errorf("%v changed nothing", p)
		}
		if acc := accuracy(m, d); acc < 0.85 {
			t.Errorf("%v: accuracy %v", p, acc)
		}
	}
	// Regularized multi-class and regression trees grow too.
	d3 := table(600, 4, 3, quadrant)
	if _, err := XGBoost(ctx, d3, map[string]any{"objective": "multi:softprob", "num_class": 3, "alpha": 1, "max_delta_step": 1}); err != nil {
		t.Fatal(err)
	}
}

func equalTrees(a, b *Model) bool {
	if len(a.Trees) != len(b.Trees) {
		return false
	}
	for i := range a.Trees {
		ta, tb := a.Trees[i], b.Trees[i]
		if !slicesEqual(ta.Feature, tb.Feature) || !slicesEqual(ta.Threshold, tb.Threshold) || !slicesEqual(ta.Value, tb.Value) {
			return false
		}
	}
	return true
}

func slicesEqual[T comparable](a, b []T) bool { return slices.Equal(a, b) }

// TestFlatPredict checks that the flat layout Predict uses for many rows
// answers exactly as the trees do one row at a time, NaNs included.
func TestFlatPredict(t *testing.T) {
	ctx := context.Background()
	d := table(500, 4, 9, quadrant)
	for i := 0; i < len(d.X); i += 7 {
		d.X[i] = float32(math.NaN())
	}
	m3, err := GradientBoosting(ctx, d, tabular.Classification, Trees(20))
	if err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(filepath.Join("testdata", "xgboost", "multi.ubj"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	imported, err := LoadXGBoost(f)
	if err != nil {
		t.Fatal(err)
	}
	for _, m := range []*Model{m3, imported} {
		x := table(300, m.Features, 3, quadrant).X
		for i := 0; i < len(x); i += 5 {
			x[i] = float32(math.NaN())
		}
		all := m.Predict(x)
		per := len(all) / 300
		for i := range 300 {
			one := m.Predict(x[i*m.Features : (i+1)*m.Features])
			if !slices.Equal(one, all[i*per:(i+1)*per]) {
				t.Fatalf("row %d: %v alone, %v in a batch", i, one, all[i*per:(i+1)*per])
			}
		}
	}
}

// A small file that claims many classes and many nodes is refused before
// its nodes' values are allocated: 5000 leaves of 65536 classes would be
// more than a gigabyte.
func TestLoadXGBoostRefusesHugeValues(t *testing.T) {
	const n = 5000
	list := func(v string) string { return "[" + strings.Repeat(v+",", n-1) + v + "]" }
	doc := `{"learner": {"learner_model_param": {"num_feature": "1", "num_class": "65536", "base_score": "0.5"},
	  "objective": {"name": "multi:softprob"},
	  "gradient_booster": {"name": "gbtree", "model": {"tree_info": [0], "trees": [{"left_children": ` + list("-1") +
		`, "right_children": ` + list("-1") + `, "split_indices": ` + list("0") + `, "split_conditions": ` + list("0") +
		`, "default_left": ` + list("0") + `}]}}}}`
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	_, err := LoadXGBoost(strings.NewReader(doc))
	runtime.ReadMemStats(&after)
	if !errors.Is(err, ErrXGBoost) {
		t.Fatalf("err %v, want ErrXGBoost", err)
	}
	if grew := after.TotalAlloc - before.TotalAlloc; grew > 64<<20 {
		t.Errorf("refusing the model allocated %d MiB", grew>>20)
	}
}
