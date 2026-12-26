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

//! Every family of table models trains and answers through this crate alone.

#![allow(clippy::unwrap_used)]

use mimir::prelude::*;
use mimir::{backend::Device, bayes, cluster, decompose, linear, metrics, neighbors, svm, tree};

/// Two groups of rows, three apart in every column.
fn table() -> (Matrix, Vec<usize>) {
    let mut rng = Rng::seed_from_u64(3);
    let mut x = Matrix::zeros(300, 3);
    rng.fill_standard_normal(x.as_mut_slice());
    let y: Vec<usize> = (0..300).map(|i| i % 2).collect();
    for (i, &c) in y.iter().enumerate() {
        x.row_mut(i).iter_mut().for_each(|v| *v += 3.0 * c as f64);
    }
    (x, y)
}

#[test]
fn classifiers_tell_the_groups_apart() {
    let (x, y) = table();
    let mut rng = Rng::seed_from_u64(4);
    let answers = [
        tree::GradientBoostingClassifier::new(20)
            .fit(&x, &y, &mut rng)
            .unwrap()
            .predict(&x),
        tree::RandomForestClassifier::new(20)
            .fit(&x, &y, &mut rng)
            .unwrap()
            .predict(&x),
        linear::LogisticRegression::new()
            .l2(0.01)
            .fit(&x, &y)
            .unwrap()
            .predict(&x),
        bayes::GaussianNb::new().fit(&x, &y).unwrap().predict(&x),
        neighbors::KnnClassifier::new()
            .fit(&x, &y)
            .unwrap()
            .predict(&x),
        svm::Svc::new().fit(&x, &y).unwrap().predict(&x),
    ];
    for (i, p) in answers.into_iter().enumerate() {
        let right = metrics::accuracy(&y, &p.unwrap()).unwrap();
        assert!(right > 0.97, "model {i}: {right}");
    }
}

#[test]
fn rows_group_and_reduce() {
    let (x, _) = table();
    assert!(cluster::KMeans::new(2)
        .fit(&x, &mut Rng::seed_from_u64(5))
        .is_ok());
    assert!(decompose::Pca::new(2).fit(&x).is_ok());
}

#[test]
fn bad_tables_are_errors() {
    let x = Matrix::from_rows(&[vec![f64::INFINITY], vec![1.0]]).unwrap();
    let r: Result<_, mimir::Error> =
        tree::GradientBoostingRegressor::new(2).fit(&x, &[0.0, 1.0], &mut Rng::seed_from_u64(1));
    assert!(r.is_err());
}

#[test]
fn boosted_trees_take_lines_and_a_device() {
    let x = Matrix::from_vec(400, 1, (0..400).map(f64::from).collect()).unwrap();
    let y: Vec<f64> = (0..400).map(|i| 2.0 * f64::from(i)).collect();
    let m = tree::GradientBoostingRegressor::new(60).linear_leaves(true);
    let fit = |m: tree::GradientBoostingRegressor| m.fit(&x, &y, &mut Rng::seed_from_u64(1));
    let p = fit(m.clone().device(Device::Cpu)).unwrap().predict(&x);
    let off = |(p, y): (&f64, &f64)| (p - y).abs();
    let worst = p.unwrap().iter().zip(&y).map(off).fold(0.0, f64::max);
    assert!(worst < 4.0, "{worst}");
    // A device that is not there is an error.
    assert!(fit(m.device(Device::Cuda(99))).is_err());
}
