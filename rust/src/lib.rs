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

//! mimir for Rust.
//!
//! The engine is ferrostat; this crate gives it mimir's name and the layout
//! of mimir's Go packages, so that a program moving from Go finds each
//! model where it was. The Go packages stay until everything they do is
//! here; the README lists what is and isn't.
//!
//! ```
//! use mimir::prelude::*;
//! use mimir::tree::GradientBoostingRegressor;
//!
//! let x = Matrix::from_rows(&(0..20).map(|i| vec![f64::from(i)]).collect::<Vec<_>>())?;
//! let y: Vec<f64> = (0..20).map(|i| if i < 10 { 1.0 } else { 5.0 }).collect();
//! let model = GradientBoostingRegressor::new(50).fit(&x, &y, &mut Rng::seed_from_u64(1))?;
//! let p = model.predict(&x)?;
//! assert!(p[0] < 1.1 && p[19] > 4.9);
//! # Ok::<(), mimir::Error>(())
//! ```

/// What fallible calls return.
pub use ferrostat::Result;
/// The error of every fallible call.
pub use ferrostat::StatError as Error;

/// What most programs need: tables, seeded randomness, and the traits that
/// fitted models answer through.
pub mod prelude {
    pub use ferrostat::linalg::Matrix;
    pub use ferrostat::ml::{Predict, PredictProba};
    pub use ferrostat::random::Rng;
}

pub use ferrostat::{
    audio, automl, data, distributions, forecast, linalg, llm, metrics, model, nn, preprocessing,
    random, recommend, rl, rules, survival, tensor, text, train, vision,
};

/// Where models compute: the processor, or a GPU by CUDA, ROCm or Metal.
///
/// `set_default_device` is for networks and language models. Boosted trees
/// take a device of their own, as in
/// `GradientBoostingRegressor::new(100).device(Device::Metal)`.
pub mod backend {
    pub use ferrostat::engine::{default_device, set_default_device, Device};
}

/// Decision trees, random forests, boosted trees and isolation forests.
pub mod tree {
    pub use ferrostat::ml::{
        load_xgboost, xgboost_params, Category, ClassCriterion, DecisionTreeClassifier,
        DecisionTreeRegressor, FittedDecisionTreeClassifier, FittedDecisionTreeRegressor,
        FittedGradientBoostingClassifier, FittedGradientBoostingRegressor, FittedIsolationForest,
        FittedRandomForestClassifier, FittedRandomForestRegressor, GradientBoostingClassifier,
        GradientBoostingRegressor, Group, IsolationForest, Loss, MaxFeatures,
        RandomForestClassifier, RandomForestRegressor, XgboostConfig, XgboostEstimator,
        XgboostModel,
    };
}

/// Linear and logistic regression.
pub mod linear {
    pub use ferrostat::ml::{
        FittedLinearRegression, FittedLogisticRegression, LinearRegression, LogisticRegression,
        Solver,
    };
}

/// Support vector machines.
pub mod svm {
    pub use ferrostat::ml::{
        FittedLinearSvc, FittedSvc, FittedSvr, Gamma, Kernel, LinearSvc, LinearSvcSolver, Svc,
        SvcLoss, Svr,
    };
}

/// Nearest neighbours.
pub mod neighbors {
    pub use ferrostat::ml::{
        Distance, FittedKnnClassifier, FittedKnnRegressor, FittedLof, KnnClassifier, KnnRegressor,
        LocalOutlierFactor, Weights,
    };
}

/// Naive Bayes.
pub mod bayes {
    pub use ferrostat::ml::{
        BernoulliNb, FittedBernoulliNb, FittedGaussianNb, FittedMultinomialNb, GaussianNb,
        MultinomialNb,
    };
}

/// Groups of rows found without labels.
pub mod cluster {
    pub use ferrostat::ml::{
        AgglomerativeClustering, CovarianceType, Dbscan, FittedAgglomerative, FittedDbscan,
        FittedGaussianMixture, FittedKMeans, GaussianMixture, KMeans, Linkage, Merge,
    };
}

/// Principal components.
pub mod decompose {
    pub use ferrostat::ml::{FittedPca, Pca};
}
