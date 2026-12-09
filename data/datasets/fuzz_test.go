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

package datasets_test

import (
	"strings"
	"testing"

	"github.com/gsoultan/mimir/data/datasets"
)

// FuzzCSV reads arbitrary text as a CSV table: it may refuse it, but it
// must not panic.
func FuzzCSV(f *testing.F) {
	f.Add("a,b,y\n1,2,cat\n3,4,dog\n", false)
	f.Add("a,y\n1,0.5\n2,1.5\n", false)
	f.Add("y,a\n1,1\n", true)
	f.Fuzz(func(t *testing.T, s string, classes bool) {
		var opts []datasets.CSVOption
		if classes {
			opts = append(opts, datasets.Classes("cat", "dog"))
		}
		tab, err := datasets.CSV(strings.NewReader(s), "y", opts...)
		if err == nil && tab.Len() == 0 {
			t.Fatal("read a table of no rows")
		}
	})
}
