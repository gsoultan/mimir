// Copyright (c) 2026 Gembit Soultan Shirazi
// SPDX-License-Identifier: Apache-2.0

//go:build ignore

// gen converts the tiny encoders make.py wrote, each a safetensors file
// and its metadata, into the Mimir Model files embed_test.go reads.
package main

import (
	"encoding/json"
	"log"
	"os"
	"strings"

	mimfile "github.com/gsoultan/mimir-model"
	"github.com/gsoultan/mimir-model/importer"
)

func main() {
	for _, name := range []string{"bert", "bert_rank", "xlmr", "xlmr_rank", "nomic"} {
		b, err := os.ReadFile(name + ".safetensors")
		if err != nil {
			log.Fatal(err)
		}
		src, err := importer.ParseSafetensors(b)
		if err != nil {
			log.Fatal(err)
		}
		raw, err := os.ReadFile(name + ".json")
		if err != nil {
			log.Fatal(err)
		}
		d := json.NewDecoder(strings.NewReader(string(raw)))
		d.UseNumber()
		var md map[string]any
		if err := d.Decode(&md); err != nil {
			log.Fatal(err)
		}
		src.Metadata = mimfile.Metadata{}
		for k, v := range md {
			src.Metadata[k] = value(v)
		}
		w := mimfile.NewWriter()
		if err := src.AddTo(w); err != nil {
			log.Fatal(err)
		}
		if err := w.WriteFile(name + ".mim"); err != nil {
			log.Fatal(err)
		}
		os.Remove(name + ".safetensors")
		os.Remove(name + ".json")
	}
}

// value keeps whole numbers as int64 and the rest as float64.
func value(v any) any {
	switch v := v.(type) {
	case json.Number:
		if i, err := v.Int64(); err == nil && !strings.ContainsAny(v.String(), ".e") {
			return i
		}
		f, _ := v.Float64()
		return f
	case []any:
		if len(v) == 0 {
			return []string{}
		}
		if _, ok := v[0].(string); ok {
			out := make([]string, len(v))
			for i, x := range v {
				out[i] = x.(string)
			}
			return out
		}
		out := make([]float64, len(v))
		for i, x := range v {
			out[i], _ = x.(json.Number).Float64()
		}
		return out
	}
	return v
}
