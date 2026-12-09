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

package audio_test

import (
	"bytes"
	"testing"

	"github.com/gsoultan/mimir/audio"
)

// FuzzReadWAV reads arbitrary bytes as a WAV file: it may refuse them, but
// it must not panic or hang.
func FuzzReadWAV(f *testing.F) {
	var ok bytes.Buffer
	if err := audio.WriteWAV(&ok, audio.Clip{Samples: []float32{0, 0.5, -0.5, 1}, Rate: 16000}); err != nil {
		f.Fatal(err)
	}
	f.Add(ok.Bytes())
	f.Add([]byte("RIFF\x00\x00\x00\x00WAVEfmt \xf8\xff\xff\xff"))
	f.Fuzz(func(t *testing.T, b []byte) {
		c, err := audio.ReadWAV(bytes.NewReader(b))
		if err == nil && c.Rate < 1 {
			t.Fatalf("read a clip of rate %d", c.Rate)
		}
	})
}
