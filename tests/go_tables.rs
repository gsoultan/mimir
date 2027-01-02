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

//! What tables' models take over from Go mimir: rows with missing values,
//! groups for new rows, and saved outlier factors.

use mimir::linalg::Matrix;
use mimir::map::Map;
use mimir::ml::*;
use mimir::model::{Feed, Model};
use mimir::preprocessing::{fill_missing, present_means, StandardScaler};
use mimir::random::Rng;
use mimir::recommend::{Als, FittedAls};
use mimir::rl::*;
use mimir::survival::{RandomSurvivalForest, SurvivalNode};
use mimir::Result;

/// Two or more groups of points with some values missing.
fn rows(n: usize, d: usize, gaps: bool) -> (Matrix, Vec<usize>) {
    let mut r = Rng::seed_from_u64(5);
    let y: Vec<usize> = (0..n).map(|i| i % 3).collect();
    let v = (0..n * d).map(|i| {
        let v = (y[i / d] * (i % d + 1)) as f64 + r.standard_normal();
        if gaps && r.standard_normal() > 1.0 {
            f64::NAN
        } else {
            f64::from(v as f32)
        }
    });
    (Matrix::from_vec(n, d, v.collect()).unwrap(), y)
}

fn file(m: &impl Export) -> Model {
    Model::from_map(Map::from_bytes(&m.to_mim().unwrap()).unwrap()).unwrap()
}

/// What the graph of a file answers.
fn runs(file: &Model, x: &Matrix, of: &str) -> Vec<f32> {
    let data: Vec<f32> = x.as_slice().iter().map(|v| *v as f32).collect();
    let mut run = file.session().unwrap();
    let shape = [x.rows(), x.cols()];
    run.run(&[("input", Feed::Floats(&data, &shape))]).unwrap();
    run.floats(of).unwrap().to_vec()
}

fn near(a: impl IntoIterator<Item = f64>, b: impl IntoIterator<Item = f64>, off: f64) {
    let (a, b): (Vec<f64>, Vec<f64>) = (a.into_iter().collect(), b.into_iter().collect());
    assert_eq!(a.len(), b.len());
    for (i, (a, b)) in a.iter().zip(&b).enumerate() {
        assert!((a - b).abs() <= off * (1.0 + b.abs()), "{i}: {a} {b}");
    }
}

fn wide(v: &[f32]) -> impl Iterator<Item = f64> + '_ {
    v.iter().map(|v| f64::from(*v))
}

/// A naive Bayes model answers a row with gaps as one that learned without
/// those columns, in memory and in a file.
fn leaves_out<M: PredictProba + Export + Restore>(
    fit: impl Fn(&Matrix, &[usize]) -> Result<M>,
    joint: impl Fn(&M, &Matrix) -> Result<Matrix>,
    x: &Matrix,
    y: &[usize],
) {
    let m = fit(x, y).unwrap();
    let (p, j) = (m.predict_proba(x).unwrap(), joint(&m, x).unwrap());
    for i in 0..x.rows() {
        let top = j.row(i).iter().copied().fold(f64::MIN, f64::max);
        let sum: f64 = j.row(i).iter().map(|v| (v - top).exp()).sum();
        near(
            j.row(i).iter().map(|v| (v - top).exp() / sum),
            p.row(i).to_vec(),
            1e-12,
        );
        assert!((p.row(i).iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }
    let file = file(&m);
    let again = M::restore(&file).unwrap();
    near(
        again.predict_proba(x).unwrap().into_vec(),
        p.as_slice().to_vec(),
        1e-4,
    );
    near(
        wide(&runs(&file, x, "probabilities")),
        p.as_slice().to_vec(),
        1e-4,
    );
    let table = TableModel::from_model(&file).unwrap().unwrap();
    let data: Vec<f32> = x.as_slice().iter().map(|v| *v as f32).collect();
    let mut out = vec![0.0; p.as_slice().len()];
    table.answer_into(&data, &mut out).unwrap();
    near(wide(&out), p.as_slice().to_vec(), 1e-4);
}

#[test]
fn naive_bayes_leaves_missing_values_out() {
    let (x, y) = rows(90, 4, true);
    let gaussian = GaussianNb::new().missing(true);
    let joint = |m: &FittedGaussianNb, x: &Matrix| m.joint_log_likelihood(x);
    leaves_out(|x, y| gaussian.fit(x, y), joint, &x, &y);
    // The first column's mean of class 0 by hand.
    let of: Vec<f64> = (0..90)
        .step_by(3)
        .map(|i| x[(i, 0)])
        .filter(|v| !v.is_nan())
        .collect();
    let m = gaussian.fit(&x, &y).unwrap();
    near(
        [m.means[(0, 0)]],
        [of.iter().sum::<f64>() / of.len() as f64],
        1e-12,
    );
    assert!(GaussianNb::new().fit(&x, &y).is_err());

    let counts = Matrix::from_vec(
        90,
        4,
        x.as_slice().iter().map(|v| v.abs().floor()).collect(),
    );
    let counts = counts.unwrap();
    let joint = |m: &FittedMultinomialNb, x: &Matrix| m.joint_log_likelihood(x);
    let fit = |x: &Matrix, y: &[usize]| MultinomialNb::new().missing(true).fit(x, y);
    leaves_out(fit, joint, &counts, &y);
    let joint = |m: &FittedBernoulliNb, x: &Matrix| m.joint_log_likelihood(x);
    let fit = |x: &Matrix, y: &[usize]| BernoulliNb::new().missing(true).fit(x, y);
    leaves_out(fit, joint, &x, &y);

    // Without gaps it is the same model as ever.
    let (x, y) = rows(90, 4, false);
    let (a, b) = (gaussian.fit(&x, &y), GaussianNb::new().fit(&x, &y));
    let (a, b) = (a.unwrap(), b.unwrap());
    assert_eq!((a.means, a.variances), (b.means, b.variances));
}

#[test]
fn filled_models_learn_and_answer_with_gaps() {
    let (x, y) = rows(90, 4, true);
    let to: Vec<f64> = y.iter().map(|&c| c as f64).collect();
    let m = Filled::fit(&x, |x| LinearRegression::new().fit(x, &to)).unwrap();
    let mut whole = x.clone();
    fill_missing(&mut whole, &present_means(&x).unwrap()).unwrap();
    let want = LinearRegression::new()
        .fit(&whole, &to)
        .unwrap()
        .predict(&whole)
        .unwrap();
    assert_eq!(m.predict(&x).unwrap(), want);
    let f = file(&m);
    near(wide(&runs(&f, &x, "output")), want.clone(), 1e-4);
    let again = Filled::<FittedLinearRegression>::restore(&f).unwrap();
    near(again.predict(&x).unwrap(), want.clone(), 1e-4);
    let table = TableModel::from_model(&f).unwrap().unwrap();
    let data: Vec<f32> = x.as_slice().iter().map(|v| *v as f32).collect();
    let mut out = vec![0.0; 90];
    table.answer_into(&data, &mut out).unwrap();
    near(wide(&out), want, 1e-4);

    let m = Filled::fit(&x, |x| KnnClassifier::new().fit(x, &y)).unwrap();
    let p = m.predict_proba(&x).unwrap();
    near(
        wide(&runs(&file(&m), &x, "probabilities")),
        p.into_vec(),
        1e-4,
    );
    let m = Filled::fit(&x, |x| Pca::new(2).fit(x)).unwrap();
    let z = m.transform(&x).unwrap();
    near(wide(&runs(&file(&m), &x, "output")), z.into_vec(), 1e-4);
    let share = m.model().ranked(0);
    let axis = m.model().components().row(0);
    assert!(share
        .windows(2)
        .all(|w| axis[w[0]].abs() >= axis[w[1]].abs()));
}

#[test]
fn a_scaler_learns_from_the_values_there_are() {
    let x = Matrix::from_vec(3, 2, vec![1.0, f64::NAN, f64::NAN, 2.0, 3.0, 6.0]).unwrap();
    assert!(StandardScaler::new().fit(&x).is_err());
    let s = StandardScaler::new().fit_present(&x).unwrap();
    assert_eq!(
        (&s.mean[..], &s.scale[..]),
        (&[2.0, 4.0][..], &[1.0, 2.0][..])
    );
    let mut z = x.clone();
    s.transform_present_in_place(&mut z).unwrap();
    assert_eq!(z.as_slice(), [-1.0, 0.0, 0.0, -1.0, 1.0, 1.0]);
    let (x, _) = rows(40, 3, false);
    let (a, b) = (
        StandardScaler::new().fit(&x),
        StandardScaler::new().fit_present(&x),
    );
    near(a.unwrap().scale, b.unwrap().scale, 1e-12);
}

#[test]
fn outlier_factors_are_saved() {
    let (x, _) = rows(120, 3, false);
    let (new, _) = rows(30, 3, false);
    let metrics = [Distance::Euclidean, Distance::Manhattan, Distance::Cosine];
    for metric in metrics {
        let m = LocalOutlierFactor::new(7).metric(metric).fit(&x).unwrap();
        let mut want = vec![0.0; 30];
        m.score_samples_into(&new, &mut want).unwrap();
        let f = file(&m);
        near(
            wide(&runs(&f, &new, "output")),
            want.iter().map(|v| -v),
            2e-3,
        );
        let again = FittedLof::restore(&f).unwrap();
        let mut got = vec![0.0; 30];
        again.score_samples_into(&new, &mut got).unwrap();
        near(got, want.clone(), 1e-4);
        assert_eq!(again.is_outlier(), m.is_outlier());
        let table = TableModel::from_model(&f).unwrap().unwrap();
        assert_eq!(table.unusual_above(), Some(1.5));
        assert_eq!(table.answers(), Answers::Unusual);
    }
}

#[test]
fn a_tree_of_groups_is_cut_again() {
    let (x, _) = rows(60, 2, false);
    for linkage in [Linkage::Ward, Linkage::Single, Linkage::Average] {
        let of = |k| {
            AgglomerativeClustering::new(k)
                .linkage(linkage)
                .fit(&x)
                .unwrap()
        };
        let m = of(5);
        for k in [1, 2, 9, 60] {
            assert_eq!(m.cut(k).unwrap(), of(k));
        }
        assert!(m.cut(0).is_err() && m.cut(61).is_err());
    }
    let m = AgglomerativeClustering::new(3).fit(&x).unwrap();
    let centers = m.centers(&x).unwrap();
    for c in 0..3 {
        let own: Vec<usize> = (0..60).filter(|&i| m.labels()[i] == c).collect();
        let mean = own.iter().map(|&i| x[(i, 1)]).sum::<f64>() / own.len() as f64;
        near([centers.centroids[(c, 1)]], [mean], 1e-12);
    }
    let again = FittedKMeans::restore(&file(&centers)).unwrap();
    assert_eq!(again.predict(&x).unwrap(), centers.predict(&x).unwrap());
}

#[test]
fn new_rows_join_dense_groups() {
    let (x, _) = rows(150, 2, false);
    let m = Dbscan::new(0.5, 5).fit(&x).unwrap();
    assert!(m.n_clusters() > 0);
    let got = m.groups(&x).unwrap().predict(&x).unwrap();
    for i in 0..150 {
        // A border point may be as near to another group's core.
        assert_eq!(got[i].is_some(), m.labels()[i].is_some());
        if m.core()[i] {
            assert_eq!(got[i], m.labels()[i]);
        }
    }
    let none = Dbscan::new(1e-6, 5).fit(&x).unwrap().groups(&x).unwrap();
    assert!(none.predict(&x).unwrap().iter().all(Option::is_none));
}

/// Walks a tree by what it says of itself.
fn walk<'a>(tree: FittedTree<'a>, row: &[f64]) -> (usize, &'a [f64]) {
    let mut i = 0;
    loop {
        match tree.node(i).unwrap() {
            TreeNode::Leaf { leaf, values } => return (leaf, values),
            TreeNode::Split {
                feature,
                question,
                missing_left,
                left,
                right,
            } => {
                let v = row[feature];
                let yes = match question {
                    Question::AtMost(t) => v <= t,
                    Question::OneOf(c) => !v.is_nan() && c.has(v as usize),
                };
                i = if yes || (v.is_nan() && missing_left) {
                    left
                } else {
                    right
                };
            }
        }
    }
}

#[test]
fn trees_can_be_looked_at() {
    let (x, y) = rows(200, 4, true);
    let to: Vec<f64> = (0..200)
        .map(|i| y[i] as f64 + x[(i, 1)].abs().min(3.0))
        .collect();
    let to: Vec<f64> = to
        .iter()
        .map(|v| if v.is_nan() { 7.0 } else { *v })
        .collect();
    let mut rng = Rng::seed_from_u64(3);
    for lines in [false, true] {
        let m = GradientBoostingRegressor::new(20)
            .linear_leaves(lines)
            .fit(&x, &to, &mut rng)
            .unwrap();
        let want = m.predict(&x).unwrap();
        for (i, want) in want.iter().enumerate() {
            let mut sum = m.base()[0];
            for t in m.trees() {
                let (leaf, values) = walk(t, x.row(i));
                sum += values[0];
                for p in t.line(leaf) {
                    let v = x[(i, p.feature)];
                    let v = if v.is_nan() {
                        p.missing
                    } else {
                        v.max(p.from).min(p.to)
                    };
                    sum += p.slope * (v - p.middle);
                }
            }
            near([sum], [*want], 1e-9);
        }
        assert_eq!(m.trees().any(|t| t.line(0).next().is_some()), lines);
    }
    let m = RandomForestClassifier::new(9)
        .fit(&x, &y, &mut rng)
        .unwrap();
    let p = m.predict_proba(&x).unwrap();
    assert_eq!(m.trees().len(), 9);
    for i in 0..200 {
        let mut sum = [0.0; 3];
        for t in m.trees() {
            let (_, values) = walk(t, x.row(i));
            sum.iter_mut().zip(values).for_each(|(s, v)| *s += v / 9.0);
        }
        near(sum, p.row(i).to_vec(), 1e-9);
    }
    let tree = m.trees().next().unwrap();
    assert!(tree.depth() > 1 && tree.node(tree.n_nodes()).is_none());
}

#[test]
fn a_survival_forest_learns_which_way_gaps_go() {
    // Whether the value is missing tells the risk, and nothing else does.
    let mut r = Rng::seed_from_u64(9);
    let n = 300;
    let (mut x, mut time) = (Matrix::zeros(n, 2), vec![0.0; n]);
    for i in 0..n {
        let soon = i % 2 == 0;
        x[(i, 0)] = if soon { f64::NAN } else { r.standard_normal() };
        x[(i, 1)] = r.standard_normal();
        time[i] = (1.0 + r.standard_normal().abs()) * if soon { 1.0 } else { 5.0 };
    }
    let event = vec![true; n];
    let fit = |x: &Matrix| {
        let f = RandomSurvivalForest::new(30).max_features(2);
        f.fit(x, &time, &event, &mut Rng::seed_from_u64(1)).unwrap()
    };
    let m = fit(&x);
    assert!(m.oob_concordance() > 0.7, "{}", m.oob_concordance());
    let risk = m.predict(&x).unwrap();
    // The trees say the same when they are walked from outside.
    for (i, risk) in risk.iter().enumerate().take(50) {
        let mut sum = 0.0;
        for t in m.trees() {
            let mut at = 0;
            sum += loop {
                match t.node(at).unwrap() {
                    SurvivalNode::Leaf { mortality, .. } => break mortality,
                    SurvivalNode::Split {
                        feature,
                        threshold,
                        missing_left,
                        left,
                        right,
                    } => {
                        let v = x[(i, feature)];
                        let left_side = v <= threshold || (v.is_nan() && missing_left);
                        at = if left_side { left } else { right };
                    }
                }
            };
        }
        near([sum / 30.0], [*risk], 1e-9);
    }
    x[(0, 0)] = f64::INFINITY;
    assert!(m.predict(&x).is_err());
}

#[test]
fn recommendations_are_saved() {
    let (users, items) = ([0, 0, 1, 1, 2, 2, 3, 3], [0, 1, 0, 1, 2, 3, 2, 3]);
    let values = [1.0, 2.0, 3.0, 2.0, 5.0, 4.0, 5.0, 3.0];
    for ratings in [false, true] {
        let als = Als::new(3).ratings(ratings);
        let m = als
            .fit(4, 5, &users, &items, &values, &mut Rng::seed_from_u64(1))
            .unwrap();
        let f = file(&m);
        let again = FittedAls::restore(&f).unwrap();
        assert_eq!(again.is_ratings(), ratings);
        let x = Matrix::from_vec(3, 1, vec![2.0, 0.0, 3.0]).unwrap();
        let scores = wide(&runs(&f, &x, "output")).collect::<Vec<_>>();
        for (r, user) in [2, 0, 3].into_iter().enumerate() {
            for item in 0..5 {
                let want = m.score(user, item).unwrap();
                near([again.score(user, item).unwrap()], [want], 1e-5);
                near([scores[r * 5 + item]], [want], 1e-5);
            }
        }
        assert!(FittedLof::restore(&f).is_err());
    }
}

#[test]
fn agents_are_saved() {
    let obs = [0.01f32, -0.2, 0.03, 0.4, 0.5, 0.1, -0.1, 0.0];
    let rows = Matrix::from_vec(2, 4, obs.iter().map(|v| f64::from(*v)).collect()).unwrap();
    let cfg = PpoConfig {
        steps: 512,
        ..PpoConfig::default()
    };
    let mut m = train_ppo(|_| CartPole::new(), &cfg, &mut |_, _| {}).unwrap();
    let f = file(&m);
    let mut again = Ppo::restore(&f).unwrap();
    let (p, v) = (runs(&f, &rows, "probabilities"), runs(&f, &rows, "value"));
    for (i, o) in obs.chunks(4).enumerate() {
        let (mut a, mut b) = ([0.0; 2], [0.0; 2]);
        m.probabilities_into(o, &mut a).unwrap();
        again.probabilities_into(o, &mut b).unwrap();
        assert_eq!(a, b);
        near(wide(&p[2 * i..2 * i + 2]), wide(&a), 1e-5);
        assert_eq!(m.value(o).unwrap(), again.value(o).unwrap());
        near(wide(&v[i..=i]), [f64::from(m.value(o).unwrap())], 1e-5);
    }

    let cfg = DqnConfig {
        steps: 1_200,
        ..DqnConfig::default()
    };
    let mut m = train_dqn(&mut CartPole::new(), &cfg, &mut |_, _| {}).unwrap();
    let f = file(&m);
    let mut again = Dqn::restore(&f).unwrap();
    assert!(Ppo::restore(&f).is_err() && Q::restore(&f).is_err());
    let q = runs(&f, &rows, "output");
    for (i, o) in obs.chunks(4).enumerate() {
        let (mut a, mut b) = ([0.0; 2], [0.0; 2]);
        m.values_into(o, &mut a).unwrap();
        again.values_into(o, &mut b).unwrap();
        assert_eq!((a, m.act(o)), (b, again.act(o)));
        near(wide(&q[2 * i..2 * i + 2]), wide(&a), 1e-5);
    }

    let log = record(&mut CartPole::new(), None, 1.0, 10, 3).unwrap();
    for support in [0.0, 0.3] {
        let cfg = OfflineConfig {
            support,
            iterations: 3,
            ..OfflineConfig::default()
        };
        let m = fitted_q(&log, &cfg).unwrap();
        let again = Q::restore(&file(&m)).unwrap();
        let (mut a, mut b) = ([0.0; 4], [0.0; 4]);
        m.values_into(rows.as_slice(), &mut a).unwrap();
        again.values_into(rows.as_slice(), &mut b).unwrap();
        near(a, b, 1e-4);
        assert_eq!(again.gamma(), m.gamma());
    }
}
