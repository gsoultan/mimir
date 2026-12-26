# mimir for Rust

The start of mimir's move from Go to Rust. The engine is
[ferrostat](https://github.com/gsoultan/ferrostat); this crate gives it
mimir's name and package layout. The Go packages stay, and stay supported,
until everything they do is here.

```toml
[dependencies]
mimir = { git = "https://github.com/gsoultan/mimir" }
```

| Go package | Here |
| --- | --- |
| `tree`, `linear`, `svm`, `neighbors`, `bayes`, `cluster`, `decompose` | the same names |
| `audio`, `automl`, `data`, `distributions`, `forecast`, `llm`, `metrics`, `nn`, `recommend`, `rl`, `rules`, `survival`, `tensor`, `text`, `train`, `vision` | the same names; some models are still missing |
| `tabular` | `linalg::Matrix` for tables, `preprocessing` for splits and folds |
| `optim` | in `nn` |
| `io` (`.mim` files) | `model` |
| `backend` (CUDA, HIP, Metal) | `backend`: a default device for networks and language models; boosted trees take theirs by `.device(…)` |
| `nn` sharding and placement | not yet |

Names follow Rust, not Go: `tree.GradientBoosting(ctx, d, task, tree.Trees(100))`
is `tree::GradientBoostingRegressor::new(100).fit(&x, &y, &mut rng)`.

Bad input is an error, not a panic. Fits with the same seed are the same on
any number of threads.

Checks: `cargo fmt --check`, `cargo clippy --all-targets`, `cargo test`.
