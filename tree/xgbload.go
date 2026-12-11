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
	"bufio"
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"strconv"
	"strings"

	"github.com/gsoultan/mimir/tabular"
)

// ErrXGBoost is returned, wrapped, for an XGBoost model LoadXGBoost
// cannot read.
var ErrXGBoost = errors.New("tree: not an XGBoost model mimir can read")

// LoadXGBoost reads a model that XGBoost saved with save_model, as JSON
// (.json) or Universal Binary JSON (.ubj, XGBoost's default since 2.1),
// into a Model that predicts as XGBoost's predict does, in pure Go:
// train in Python, answer in Go or in a browser.
//
// It reads gbtree and dart boosters whose trees answer one value a leaf,
// and these objectives: reg:squarederror, reg:absoluteerror,
// reg:quantileerror with one quantile, reg:pseudohubererror,
// count:poisson, reg:tweedie, reg:gamma, binary:logistic, and
// multi:softprob and multi:softmax, whose Predict gives each class's
// probability. Splits on categories read, given each category as its
// code, the number XGBoost saw. Rows are numbers in XGBoost's feature
// order, NaN for missing.
//
// A model saved as .ubj loads in about a fifth of the time and memory of
// the same model as .json, whose text takes far more to read.
//
// Answers match XGBoost's to float32 rounding: XGBoost adds the trees in
// float32 too, but a sum taken in another order can differ in its last
// digits.
func LoadXGBoost(r io.Reader) (*Model, error) {
	br := bufio.NewReader(r)
	head, err := br.Peek(2)
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrXGBoost, err)
	}
	var doc any
	if head[0] == '{' && strings.IndexByte("iUIlL", head[1]) >= 0 {
		doc, err = (&ubjReader{r: br}).value()
	} else {
		err = json.NewDecoder(br).Decode(&doc)
	}
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrXGBoost, err)
	}
	return xgbModel(doc)
}

// xgbModel builds a Model from a decoded XGBoost model document.
func xgbModel(doc any) (*Model, error) {
	bad := func(format string, a ...any) error {
		return fmt.Errorf("%w: "+format, append([]any{ErrXGBoost}, a...)...)
	}
	learner := field(doc, "learner")
	if learner == nil {
		return nil, bad("no learner")
	}
	param := field(learner, "learner_model_param")
	features, ok := intOf(field(param, "num_feature"))
	if !ok || features < 1 || features > 1<<24 {
		return nil, bad("num_feature %v", field(param, "num_feature"))
	}
	if n, _ := intOf(field(param, "num_target")); n > 1 {
		return nil, bad("%d targets", n)
	}
	classes, _ := intOf(field(param, "num_class"))
	objective, _ := field(field(learner, "objective"), "name").(string)
	m := &Model{Features: features, Outputs: 1, Link: Identity, Scale: 1, Task: tabular.Regression}
	toMargin := func(v float64) float64 { return v }
	switch objective {
	case "reg:squarederror", "reg:linear", "reg:absoluteerror", "reg:pseudohubererror":
	case "reg:quantileerror":
		q := field(field(field(learner, "objective"), "quantile_loss_param"), "quantile_alpha")
		if s, ok := q.(string); ok && strings.Contains(s, ",") {
			return nil, bad("more than one quantile")
		}
	case "count:poisson", "reg:tweedie", "reg:gamma":
		m.Link = Exp
		toMargin = math.Log
	case "binary:logistic":
		m.Task, m.Classes, m.Link = tabular.Classification, 2, Sigmoid
		toMargin = func(p float64) float64 { return math.Log(p / (1 - p)) }
	case "multi:softprob", "multi:softmax":
		if classes < 2 || classes > tabular.MaxClasses {
			return nil, bad("%s with %d classes", objective, classes)
		}
		m.Task, m.Classes, m.Link, m.Outputs = tabular.Classification, classes, Softmax, classes
	default:
		return nil, bad("objective %q", objective)
	}
	k := m.Outputs
	base, err := floats(field(param, "base_score"))
	if err != nil || (len(base) != 1 && len(base) != k) {
		return nil, bad("base_score %v", field(param, "base_score"))
	}
	m.Base = make([]float32, k)
	for j := range m.Base {
		v := base[0]
		if len(base) == k {
			v = base[j]
		}
		if k == 1 {
			v = toMargin(v)
		}
		m.Base[j] = float32(v)
	}

	booster := field(learner, "gradient_booster")
	gbtree := field(booster, "model")
	var drop []float64
	switch name, _ := field(booster, "name").(string); name {
	case "gbtree":
	case "dart":
		gbtree = field(field(booster, "gbtree"), "model")
		if drop, err = floats(field(booster, "weight_drop")); err != nil {
			return nil, bad("weight_drop: %v", err)
		}
	default:
		return nil, bad("booster %q", name)
	}
	if w := field(gbtree, "weight_drop"); drop == nil && w != nil {
		// XGBoost 3.4 keeps dropout's weights in gbtree's model.
		if drop, err = floats(w); err != nil {
			return nil, bad("weight_drop: %v", err)
		}
	}
	if len(drop) == 0 {
		drop = nil
	}
	trees, _ := field(gbtree, "trees").([]any)
	info, err := floats(field(gbtree, "tree_info"))
	if err != nil || len(info) != len(trees) || (drop != nil && len(drop) != len(trees)) {
		return nil, bad("%d trees for %d tree_info", len(trees), len(info))
	}
	gain := make([]float64, features)
	m.Trees = make([]Tree, len(trees))
	budget := xgbMaxValues
	for i, tv := range trees {
		group := int(info[i])
		if group < 0 || group >= k {
			return nil, bad("tree %d of class %d", i, group)
		}
		w := float32(1)
		if drop != nil {
			w = float32(drop[i])
		}
		if err := xgbTree(&m.Trees[i], tv, features, k, group, w, gain, &budget); err != nil {
			return nil, bad("tree %d: %v", i, err)
		}
	}
	m.Importance = importance([][]float64{gain}, features)
	return m, nil
}

// xgbTree reads XGBoost tree tv into t, whose leaves hold k values: the
// tree's answer, times w, for output group and 0 for the others. It adds
// each split's loss change to gain, by feature.
func xgbTree(t *Tree, tv any, features, k, group int, w float32, gain []float64, budget *int) error {
	if n, _ := intOf(field(field(tv, "tree_param"), "size_leaf_vector")); n > 1 {
		return fmt.Errorf("leaves of %d values", n)
	}
	left, e1 := ints(field(tv, "left_children"))
	right, e2 := ints(field(tv, "right_children"))
	feat, e3 := ints(field(tv, "split_indices"))
	cond, e4 := floats(field(tv, "split_conditions"))
	defLeft, e5 := ints(field(tv, "default_left"))
	if err := errors.Join(e1, e2, e3, e4, e5); err != nil {
		return err
	}
	n := len(left)
	if n == 0 || len(right) != n || len(feat) != n || len(cond) != n || len(defLeft) != n {
		return fmt.Errorf("nodes of unequal lists")
	}
	// Each node holds k values, so a small file of many classes could
	// claim more memory than any machine has: the model's values are
	// held to xgbMaxValues in all.
	if n > *budget/k {
		return fmt.Errorf("%d nodes of %d values: the model holds more than %d values", n, k, xgbMaxValues)
	}
	*budget -= n * k
	types, _ := ints(field(tv, "split_type"))
	loss, _ := floats(field(tv, "loss_changes"))
	// The categories that a category split sends right, by node.
	catNodes, _ := ints(field(tv, "categories_nodes"))
	catSegs, _ := ints(field(tv, "categories_segments"))
	catSizes, _ := ints(field(tv, "categories_sizes"))
	cats, _ := ints(field(tv, "categories"))
	if len(catSegs) != len(catNodes) || len(catSizes) != len(catNodes) {
		return fmt.Errorf("category lists of unequal length")
	}
	t.Feature = make([]int32, n)
	t.Threshold = make([]float32, n)
	t.MissingLeft = make([]bool, n)
	t.Left = make([]int32, n)
	t.Right = make([]int32, n)
	t.Value = make([]float32, n*k)
	for i := range n {
		if left[i] == -1 {
			t.Feature[i], t.Left[i], t.Right[i] = -1, -1, -1
			t.Value[i*k+group] = w * float32(cond[i])
			continue
		}
		if left[i] <= i || right[i] <= i || left[i] >= n || right[i] >= n || feat[i] < 0 || feat[i] >= features {
			return fmt.Errorf("node %d splits %d to %d and %d", i, feat[i], left[i], right[i])
		}
		t.Feature[i] = int32(feat[i])
		// XGBoost sends a row left when its value is below the
		// condition; mimir when at most the threshold: the float32 just
		// below the condition.
		t.Threshold[i] = math.Nextafter32(float32(cond[i]), float32(math.Inf(-1)))
		t.MissingLeft[i] = defLeft[i] != 0
		t.Left[i], t.Right[i] = int32(left[i]), int32(right[i])
		if i < len(loss) {
			gain[feat[i]] += loss[i]
		}
	}
	for c, node := range catNodes {
		if node < 0 || node >= n || t.Feature[node] < 0 || (len(types) == n && types[node] != 1) {
			return fmt.Errorf("category split at node %d", node)
		}
		lo, size := catSegs[c], catSizes[c]
		if lo < 0 || size < 0 || lo+size > len(cats) {
			return fmt.Errorf("categories of node %d", node)
		}
		var set []uint64
		for _, v := range cats[lo : lo+size] {
			if v < 0 || v >= 1<<20 {
				return fmt.Errorf("category %d", v)
			}
			for len(set) <= v>>6 {
				set = append(set, 0)
			}
			set[v>>6] |= 1 << (v & 63)
		}
		if t.Cats == nil {
			t.Cats = make([][]uint64, n)
		}
		// XGBoost sends the set right and everything else, unknown
		// codes included, left; mimir sends its set left and the rest
		// right. So the children swap, and with them missing values.
		if set == nil {
			set = []uint64{0}
		}
		t.Cats[node] = set
		t.Left[node], t.Right[node] = t.Right[node], t.Left[node]
		t.MissingLeft[node] = !t.MissingLeft[node]
	}
	for i := range n {
		if types != nil && len(types) == n && types[i] == 1 && (t.Cats == nil || t.Cats[i] == nil) {
			return fmt.Errorf("category split at node %d without categories", i)
		}
	}
	// Every node must be reached from the root once, or prediction could
	// loop or run off the end.
	seen := make([]bool, n)
	stack := []int32{0}
	for len(stack) > 0 {
		i := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		if seen[i] {
			return fmt.Errorf("node %d reached twice", i)
		}
		seen[i] = true
		if t.Feature[i] >= 0 {
			stack = append(stack, t.Left[i], t.Right[i])
		}
	}
	return nil
}

// field returns v's member name, or nil.
func field(v any, name string) any {
	if o, ok := v.(map[string]any); ok {
		return o[name]
	}
	return nil
}

// intOf reads v, a number or a string of one, as an int.
func intOf(v any) (int, bool) {
	f, ok := number(v)
	if !ok || f != math.Trunc(f) || math.Abs(f) > 1<<53 {
		return 0, false
	}
	return int(f), true
}

// floats reads v as numbers: a list, a typed array, one number, or a
// string such as "[5E-1]" or "5E-1".
func floats(v any) ([]float64, error) {
	switch x := v.(type) {
	case []float64:
		return x, nil
	case []any:
		out := make([]float64, len(x))
		for i, e := range x {
			f, ok := number(e)
			if !ok {
				if b, isBool := e.(bool); isBool {
					f, ok = boolNum(b), true
				}
			}
			if !ok {
				return nil, fmt.Errorf("%v is not a number", e)
			}
			out[i] = f
		}
		return out, nil
	case string:
		s := strings.TrimSpace(strings.Trim(strings.TrimSpace(x), "[]"))
		if s == "" {
			return nil, nil
		}
		var out []float64
		for p := range strings.SplitSeq(s, ",") {
			f, err := strconv.ParseFloat(strings.TrimSpace(p), 64)
			if err != nil {
				return nil, err
			}
			out = append(out, f)
		}
		return out, nil
	case nil:
		return nil, nil
	}
	if f, ok := number(v); ok {
		return []float64{f}, nil
	}
	return nil, fmt.Errorf("%T is not a list of numbers", v)
}

// ints is floats as whole numbers.
func ints(v any) ([]int, error) {
	f, err := floats(v)
	if err != nil {
		return nil, err
	}
	out := make([]int, len(f))
	for i, x := range f {
		if x != math.Trunc(x) || math.Abs(x) > 1<<53 {
			return nil, fmt.Errorf("%v is not a whole number", x)
		}
		out[i] = int(x)
	}
	return out, nil
}

func boolNum(b bool) float64 {
	if b {
		return 1
	}
	return 0
}

// ubjReader decodes Universal Binary JSON as XGBoost writes it, into the
// values encoding/json gives, with typed arrays of numbers as []float64.
type ubjReader struct {
	r     *bufio.Reader
	depth int
}

// ubjMaxLen bounds a string or array length, so a corrupt length cannot
// ask for more memory than a model could hold.
const ubjMaxLen = 1 << 31

// xgbMaxValues bounds the leaf values, nodes times outputs over every
// tree, of a model LoadXGBoost reads: 1 GiB of float32s, far above any
// real model's, but below what a crafted file could make it allocate.
const xgbMaxValues = 1 << 28

func (u *ubjReader) byte() (byte, error) { return u.r.ReadByte() }

func (u *ubjReader) value() (any, error) {
	m, err := u.byte()
	if err != nil {
		return nil, err
	}
	return u.typed(m)
}

func (u *ubjReader) typed(m byte) (any, error) {
	switch m {
	case '{':
		return u.object()
	case '[':
		return u.array()
	case 'S', 'H':
		return u.str()
	case 'T':
		return true, nil
	case 'F':
		return false, nil
	case 'Z':
		return nil, nil
	case 'C':
		c, err := u.byte()
		return string(rune(c)), err
	}
	return u.num(m)
}

func (u *ubjReader) num(m byte) (float64, error) {
	var b [8]byte
	var size int
	switch m {
	case 'i', 'U':
		size = 1
	case 'I':
		size = 2
	case 'l', 'd':
		size = 4
	case 'L', 'D':
		size = 8
	default:
		return 0, fmt.Errorf("UBJSON type %q", m)
	}
	if _, err := io.ReadFull(u.r, b[:size]); err != nil {
		return 0, err
	}
	switch m {
	case 'i':
		return float64(int8(b[0])), nil
	case 'U':
		return float64(b[0]), nil
	case 'I':
		return float64(int16(binary.BigEndian.Uint16(b[:]))), nil
	case 'l':
		return float64(int32(binary.BigEndian.Uint32(b[:]))), nil
	case 'L':
		return float64(int64(binary.BigEndian.Uint64(b[:]))), nil
	case 'd':
		return float64(math.Float32frombits(binary.BigEndian.Uint32(b[:]))), nil
	}
	return math.Float64frombits(binary.BigEndian.Uint64(b[:])), nil
}

// length reads a length, a number with its type marker.
func (u *ubjReader) length() (int, error) {
	m, err := u.byte()
	if err != nil {
		return 0, err
	}
	f, err := u.num(m)
	if err != nil {
		return 0, err
	}
	if f < 0 || f > ubjMaxLen || f != math.Trunc(f) {
		return 0, fmt.Errorf("UBJSON length %v", f)
	}
	return int(f), nil
}

func (u *ubjReader) str() (string, error) {
	n, err := u.length()
	if err != nil {
		return "", err
	}
	var buf bytes.Buffer
	if _, err := io.CopyN(&buf, u.r, int64(n)); err != nil {
		return "", err
	}
	return buf.String(), nil
}

// header reads an optimized container's type and count, if it has them.
func (u *ubjReader) header() (typ byte, count int, err error) {
	count = -1
	b, err := u.r.Peek(1)
	if err != nil {
		return 0, 0, err
	}
	if b[0] == '$' {
		u.r.ReadByte()
		if typ, err = u.byte(); err != nil {
			return 0, 0, err
		}
		if strings.IndexByte("ZTFN", typ) >= 0 {
			// Values of no bytes: a count of them could run on with
			// nothing read.
			return 0, 0, fmt.Errorf("UBJSON container of type %q", typ)
		}
		if b, err = u.r.Peek(1); err != nil || b[0] != '#' {
			return 0, 0, fmt.Errorf("UBJSON typed container without a count")
		}
	}
	if b[0] == '#' {
		u.r.ReadByte()
		if count, err = u.length(); err != nil {
			return 0, 0, err
		}
	}
	return typ, count, nil
}

func (u *ubjReader) enter() error {
	if u.depth++; u.depth > 64 {
		return fmt.Errorf("UBJSON nested too deep")
	}
	return nil
}

func (u *ubjReader) array() (any, error) {
	if err := u.enter(); err != nil {
		return nil, err
	}
	defer func() { u.depth-- }()
	typ, count, err := u.header()
	if err != nil {
		return nil, err
	}
	if typ != 0 && strings.IndexByte("iUIlLdD", typ) >= 0 {
		out := make([]float64, 0, min(count, 1<<16))
		for range count {
			f, err := u.num(typ)
			if err != nil {
				return nil, err
			}
			out = append(out, f)
		}
		return out, nil
	}
	var out []any
	for i := 0; count < 0 || i < count; i++ {
		m := typ
		if m == 0 {
			if m, err = u.byte(); err != nil {
				return nil, err
			}
			if count < 0 && m == ']' {
				break
			}
		}
		v, err := u.typed(m)
		if err != nil {
			return nil, err
		}
		out = append(out, v)
	}
	return out, nil
}

func (u *ubjReader) object() (any, error) {
	if err := u.enter(); err != nil {
		return nil, err
	}
	defer func() { u.depth-- }()
	typ, count, err := u.header()
	if err != nil {
		return nil, err
	}
	out := map[string]any{}
	for i := 0; count < 0 || i < count; i++ {
		if count < 0 {
			b, err := u.r.Peek(1)
			if err != nil {
				return nil, err
			}
			if b[0] == '}' {
				u.r.ReadByte()
				break
			}
		}
		key, err := u.str()
		if err != nil {
			return nil, err
		}
		m := typ
		if m == 0 {
			if m, err = u.byte(); err != nil {
				return nil, err
			}
		}
		v, err := u.typed(m)
		if err != nil {
			return nil, err
		}
		out[key] = v
	}
	return out, nil
}
