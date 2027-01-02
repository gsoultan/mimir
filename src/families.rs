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

//! The families of models for tables by the names of the packages that Go
//! mimir had, so that a program finds each model where it was. All of them
//! are in [`ml`](crate::ml) too.

/// Where models compute: the processor, or a GPU by CUDA, ROCm or Metal.
///
/// `set_default_device` is for networks and language models. Boosted trees
/// take a device of their own, as in
/// `GradientBoostingRegressor::new(100).device(Device::Metal)`.
pub mod backend {
    pub use crate::engine::{default_device, set_default_device, Device};
}

/// Decision trees, random forests, boosted trees and isolation forests.
pub mod tree {
    pub use crate::ml::{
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
    pub use crate::ml::{
        FittedLinearRegression, FittedLogisticRegression, LinearRegression, LogisticRegression,
        Solver,
    };
}

/// Support vector machines.
pub mod svm {
    pub use crate::ml::{
        FittedLinearSvc, FittedSvc, FittedSvr, Gamma, Kernel, LinearSvc, LinearSvcSolver, Svc,
        SvcLoss, Svr,
    };
}

/// Nearest neighbours.
pub mod neighbors {
    pub use crate::ml::{
        Distance, FittedKnnClassifier, FittedKnnRegressor, FittedLof, KnnClassifier, KnnRegressor,
        LocalOutlierFactor, Weights,
    };
}

/// Naive Bayes.
pub mod bayes {
    pub use crate::ml::{
        BernoulliNb, FittedBernoulliNb, FittedGaussianNb, FittedMultinomialNb, GaussianNb,
        MultinomialNb,
    };
}

/// Groups of rows found without labels.
pub mod cluster {
    pub use crate::ml::{
        AgglomerativeClustering, CovarianceType, Dbscan, FittedAgglomerative, FittedDbscan,
        FittedGaussianMixture, FittedKMeans, GaussianMixture, KMeans, Linkage, Merge,
    };
}

/// Principal components.
pub mod decompose {
    pub use crate::ml::{FittedPca, Pca};
}
