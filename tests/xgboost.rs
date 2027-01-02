// Copyright (c) 2026 Gembit Soultan Shirazi
// SPDX-License-Identifier: Apache-2.0
//
// This file is part of mimir, a machine learning framework,
// created and owned by Gembit Soultan Shirazi.
// It is licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License in the LICENSE file at the root
// of this repository or at http://www.apache.org/licenses/LICENSE-2.0.
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.

//! XGBoost interoperability: models XGBoost 3 saved (JSON and UBJSON)
//! predict as XGBoost's own `predict` did, and XGBoost parameters set up
//! the same booster.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use mimir::linalg::Matrix;
use mimir::ml::{
    load_xgboost, xgboost_params, FittedGradientBoostingClassifier,
    FittedGradientBoostingRegressor, Predict, PredictProba, XgboostEstimator, XgboostModel,
};

include!("reference/xgboost.rs");

fn rows() -> Matrix {
    Matrix::from_rows(&ROWS.iter().map(|r| r.to_vec()).collect::<Vec<_>>()).unwrap()
}

fn fixture(name: &str, ext: &str) -> Vec<u8> {
    let p = format!(
        "{}/tests/fixtures/xgboost/{name}.{ext}",
        env!("CARGO_MANIFEST_DIR")
    );
    std::fs::read(p).unwrap()
}

/// XGBoost adds its trees in f32: answers agree to f32 rounding.
fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-5 * (1.0 + b.abs())
}

fn check_regressor<const K: usize>(name: &str, want: &[[f64; K]]) {
    for ext in ["json", "ubj"] {
        let m = FittedGradientBoostingRegressor::from_xgboost(&fixture(name, ext)).unwrap();
        let p = m.predict(&rows()).unwrap();
        for (i, (got, w)) in p.iter().zip(want).enumerate() {
            assert!(close(*got, w[0]), "{name}.{ext} row {i}: {got} vs {}", w[0]);
            assert!(close(m.predict_one(&ROWS[i]).unwrap(), w[0]));
        }
    }
}

fn check_classifier<const K: usize>(name: &str, want: &[[f64; K]]) {
    for ext in ["json", "ubj"] {
        let m = FittedGradientBoostingClassifier::from_xgboost(&fixture(name, ext)).unwrap();
        let p = m.predict_proba(&rows()).unwrap();
        for (i, w) in want.iter().enumerate() {
            let probs: Vec<f64> = if K == 1 {
                vec![1.0 - w[0], w[0]]
            } else {
                w.to_vec()
            };
            for (c, &pw) in probs.iter().enumerate() {
                assert!(
                    close(p[(i, c)], pw),
                    "{name}.{ext} row {i} class {c}: {} vs {pw}",
                    p[(i, c)]
                );
            }
        }
    }
}

#[test]
fn xgboost_models_predict_as_xgboost_does() {
    check_regressor("squared", &SQUARED);
    check_regressor("poisson", &POISSON);
    check_regressor("dart", &DART);
    check_regressor("forest", &FOREST);
    check_classifier("logistic", &LOGISTIC);
    check_classifier("softprob", &SOFTPROB);
}

/// Splits on sets of categories, with rows that lack theirs, as the model of
/// `tools/xgboost/make.py` has them.
#[test]
fn categories_split_as_in_xgboost() {
    let of = |name: &str| format!("{}/testdata/xgboost/{name}", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(of("category.answers.json")).unwrap();
    // `{"rows": [[..], ..], "answers": [..]}`, where a missing value is null.
    let (rows, answers) = text.split_once("\"answers\"").unwrap();
    let numbers = |s: &str| -> Vec<f64> {
        s.split([',', '[', ']', '{', '}', ':'])
            .map(str::trim)
            .filter(|w| !w.is_empty() && *w != "\"rows\"")
            .map(|w| w.parse().unwrap_or(f64::NAN))
            .collect()
    };
    let (rows, answers) = (numbers(rows), numbers(answers));
    assert_eq!((rows.len(), answers.len()), (60 * 5, 60 * 2));
    let model = std::fs::read(of("category.json")).unwrap();
    let model = FittedGradientBoostingClassifier::from_xgboost(&model).unwrap();
    let x = Matrix::from_vec(60, 5, rows).unwrap();
    let p = model.predict_proba(&x).unwrap();
    for (i, want) in answers.chunks(2).enumerate() {
        assert!(
            close(p[(i, 0)], want[0]) && close(p[(i, 1)], want[1]),
            "row {i}"
        );
    }
}

#[test]
fn xgboost_models_load_as_their_kind() {
    assert!(matches!(
        load_xgboost(&fixture("squared", "json")).unwrap(),
        XgboostModel::Regressor(_)
    ));
    assert!(matches!(
        load_xgboost(&fixture("softprob", "ubj")).unwrap(),
        XgboostModel::Classifier(_)
    ));
    assert!(FittedGradientBoostingRegressor::from_xgboost(&fixture("logistic", "json")).is_err());
    assert!(FittedGradientBoostingClassifier::from_xgboost(&fixture("poisson", "ubj")).is_err());
    let m = FittedGradientBoostingClassifier::from_xgboost(&fixture("softprob", "json")).unwrap();
    assert_eq!(m.n_classes(), 3);
    assert_eq!(m.n_features(), 5);
    let imp = m.feature_importances();
    assert!((imp.iter().sum::<f64>() - 1.0).abs() < 1e-12);
}

#[test]
fn broken_xgboost_files_are_refused_not_crashed() {
    for name in ["squared", "softprob", "dart"] {
        for ext in ["json", "ubj"] {
            let b = fixture(name, ext);
            // Every cut of the file, and every byte flipped in a stride.
            for n in (0..b.len()).step_by(7) {
                let _ = load_xgboost(&b[..n]);
            }
            for at in (0..b.len()).step_by(13) {
                let mut c = b.clone();
                c[at] ^= 0x5A;
                if let Ok(m) = load_xgboost(&c) {
                    // Whatever loads must predict without trouble.
                    match m {
                        XgboostModel::Regressor(r) => drop(r.predict(&rows())),
                        XgboostModel::Classifier(c) => drop(c.predict_proba(&rows())),
                    }
                }
            }
        }
    }
    assert!(load_xgboost(b"").is_err());
    assert!(load_xgboost(b"{}").is_err());
    assert!(load_xgboost(b"[[[[[[[[[[[[[[[[[[[[").is_err());
}

#[test]
fn xgboost_params_set_up_the_booster() {
    let cfg = xgboost_params(
        r#"{"objective": "multi:softprob", "num_class": 3, "eta": 0.1, "max_depth": 2,
            "n_estimators": 5, "colsample_bylevel": 0.5, "seed": 7, "nthread": 4,
            "monotone_constraints": "(0,0,0)", "verbosity": 0, "missing": NaN}"#,
    )
    .unwrap();
    assert_eq!(cfg.seed, 7);
    let XgboostEstimator::Classifier(c) = cfg.estimator.clone() else {
        panic!("a classifier")
    };
    let x = Matrix::from_rows(
        &(0..60)
            .map(|i| vec![i as f64, (i % 7) as f64, f64::NAN])
            .collect::<Vec<_>>(),
    )
    .unwrap();
    // Labels 0 and 1 only: num_class keeps three classes.
    let y: Vec<usize> = (0..60).map(|i| usize::from(i >= 30)).collect();
    let m = c.fit(&x, &y, &mut cfg.rng()).unwrap();
    assert_eq!(m.n_classes(), 3);
    assert_eq!(m.n_rounds(), 5);

    let XgboostEstimator::Regressor(_) = xgboost_params("{}").unwrap().estimator else {
        panic!("squared error by default")
    };
    for bad in [
        r#"{"booster": "dart"}"#,
        r#"{"objective": "rank:pairwise"}"#,
        r#"{"objective": "multi:softmax"}"#,
        r#"{"max_bin": 1}"#,
        r#"{"base_score": 0.5}"#,
        r#"{"max_leaves": 8}"#,
        r#"{"max_depth": 0}"#,
        r#"{"device": "cuda"}"#,
        r#"{"no_such_parameter": 1}"#,
        r#"{"eta": "fast"}"#,
        r#"{"monotone_constraints": "(2)"}"#,
        "[1, 2]",
        "{",
    ] {
        assert!(xgboost_params(bad).is_err(), "{bad}");
    }
    assert!(
        xgboost_params(r#"{"grow_policy": "lossguide", "max_leaves": 8, "max_depth": 0}"#).is_ok()
    );
}
