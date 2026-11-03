//! Regression-tree ensembles: the two learner families upstream chooses between per operator.
//!
//! Method: Zhang et al., arXiv:2509.22832, Section III-B (RandomForest or XGBoost per operator, chosen by validation
//! error). Upstream calls scikit-learn's `RandomForestRegressor` and `xgboost.XGBRegressor` with the winning
//! hyperparameters recorded in its index CSVs (`Best_config`). This module is a Rust re-implementation of both
//! learners (CART with variance reduction and bootstrap; exact-greedy second-order boosting with squared loss), not a
//! port of a library, so it is NOT bit-identical to scikit-learn/xgboost: random streams differ, so individual
//! predictions differ by sampling noise. That deviation is UNVERIFIED in magnitude beyond the tests in `regress.rs`.
//!
//! Hyperparameters understood: forest `n_estimators, max_depth, min_samples_split, min_samples_leaf` (`max_features`
//! None only); boosting `n_estimators, learning_rate, max_depth, min_child_weight, gamma, subsample, colsample_bytree`
//! with xgboost's default `lambda = 1` and a mean `base_score`.

use crate::Res;

/// splitmix64: tiny, fast, deterministic.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }

    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Row-major feature matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl Matrix {
    pub fn from_rows(rows: &[Vec<f64>]) -> Res<Matrix> {
        let cols = rows.first().map(|r| r.len()).ok_or("Matrix: no rows")?;
        let mut data = Vec::with_capacity(rows.len() * cols);
        for (i, r) in rows.iter().enumerate() {
            if r.len() != cols {
                return Err(format!("Matrix: row {i} has {} columns, expected {cols}", r.len()));
            }
            if r.iter().any(|v| !v.is_finite()) {
                return Err(format!("Matrix: row {i} has a non-finite value"));
            }
            data.extend_from_slice(r);
        }
        Ok(Matrix { rows: rows.len(), cols, data })
    }

    fn at(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.cols + c]
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ForestParams {
    pub n_estimators: usize,
    pub max_depth: Option<usize>,
    pub min_samples_split: usize,
    pub min_samples_leaf: usize,
    pub seed: u64,
}

impl Default for ForestParams {
    fn default() -> Self {
        ForestParams { n_estimators: 100, max_depth: None, min_samples_split: 2, min_samples_leaf: 1, seed: 42 }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BoostParams {
    pub n_estimators: usize,
    pub learning_rate: f64,
    pub max_depth: usize,
    pub min_child_weight: f64,
    pub gamma: f64,
    pub subsample: f64,
    pub colsample_bytree: f64,
    pub seed: u64,
}

impl Default for BoostParams {
    fn default() -> Self {
        BoostParams {
            n_estimators: 100,
            learning_rate: 0.3,
            max_depth: 6,
            min_child_weight: 1.0,
            gamma: 0.0,
            subsample: 1.0,
            colsample_bytree: 1.0,
            seed: 42,
        }
    }
}

#[derive(Clone, Debug)]
enum Node {
    Leaf(f64),
    Split { feat: usize, thr: f64, left: usize, right: usize },
}

#[derive(Clone, Debug)]
struct Tree {
    nodes: Vec<Node>,
}

impl Tree {
    fn predict(&self, x: &[f64]) -> f64 {
        let mut i = 0;
        loop {
            match &self.nodes[i] {
                Node::Leaf(v) => return *v,
                Node::Split { feat, thr, left, right } => i = if x[*feat] <= *thr { *left } else { *right },
            }
        }
    }
}

struct Grow<'a> {
    x: &'a Matrix,
    y: &'a [f64],
    feats: &'a [usize],
    lambda: f64,
    gamma: f64,
    min_child: usize,
    min_split: usize,
    max_depth: usize,
}

impl Grow<'_> {
    fn build(&self, idx: &mut [usize]) -> Tree {
        let mut nodes = Vec::new();
        self.node(idx, 0, &mut nodes);
        Tree { nodes }
    }

    fn node(&self, idx: &mut [usize], depth: usize, nodes: &mut Vec<Node>) -> usize {
        let me = nodes.len();
        let n = idx.len();
        let g: f64 = idx.iter().map(|&i| self.y[i]).sum();
        let leaf = g / (n as f64 + self.lambda);
        nodes.push(Node::Leaf(leaf));
        if n < self.min_split || n < 2 * self.min_child || depth >= self.max_depth {
            return me;
        }
        let base = g * g / (n as f64 + self.lambda);
        let mut best: Option<(f64, usize, f64)> = None; // (gain, feature, threshold)
        let mut order: Vec<usize> = idx.to_vec();
        for &f in self.feats {
            order.sort_unstable_by(|&a, &b| self.x.at(a, f).total_cmp(&self.x.at(b, f)));
            let mut gl = 0.0;
            for k in 0..n - 1 {
                gl += self.y[order[k]];
                let (v, w) = (self.x.at(order[k], f), self.x.at(order[k + 1], f));
                let nl = k + 1;
                if v == w || nl < self.min_child || n - nl < self.min_child {
                    continue;
                }
                let gr = g - gl;
                let score = gl * gl / (nl as f64 + self.lambda) + gr * gr / ((n - nl) as f64 + self.lambda) - base;
                // Forest (lambda = 0): any strictly positive variance reduction. Boosting: xgboost's gain/2 - gamma > 0.
                let gain = if self.lambda == 0.0 { score } else { 0.5 * score - self.gamma };
                if gain > 1e-12 * base.abs().max(1e-300) && best.is_none_or(|b| gain > b.0) {
                    best = Some((gain, f, 0.5 * (v + w)));
                }
            }
        }
        let Some((_, feat, thr)) = best else { return me };
        // Partition idx in place around the threshold.
        let mut lo = 0;
        for k in 0..n {
            if self.x.at(idx[k], feat) <= thr {
                idx.swap(lo, k);
                lo += 1;
            }
        }
        let (l, r) = idx.split_at_mut(lo);
        let left = self.node(l, depth + 1, nodes);
        let right = self.node(r, depth + 1, nodes);
        nodes[me] = Node::Split { feat, thr, left, right };
        me
    }
}

/// A fitted ensemble. `Forest` averages trees; `Boosted` adds `lr * tree` to a mean base score.
#[derive(Clone, Debug)]
pub struct Model {
    trees: Vec<Tree>,
    base: f64,
    lr: f64,
    forest: bool,
    cols: usize,
}

fn check_xy(x: &Matrix, y: &[f64]) -> Res<()> {
    if x.rows == 0 || x.rows != y.len() {
        return Err(format!("fit: {} rows but {} targets", x.rows, y.len()));
    }
    if y.iter().any(|v| !v.is_finite()) {
        return Err("fit: non-finite target".into());
    }
    Ok(())
}

impl Model {
    pub fn fit_forest(x: &Matrix, y: &[f64], p: &ForestParams) -> Res<Model> {
        check_xy(x, y)?;
        if p.n_estimators == 0 || p.min_samples_split < 2 || p.min_samples_leaf == 0 {
            return Err("forest: n_estimators >= 1, min_samples_split >= 2, min_samples_leaf >= 1 required".into());
        }
        let feats: Vec<usize> = (0..x.cols).collect();
        let grow = Grow {
            x,
            y,
            feats: &feats,
            lambda: 0.0,
            gamma: 0.0,
            min_child: p.min_samples_leaf,
            min_split: p.min_samples_split,
            max_depth: p.max_depth.unwrap_or(usize::MAX),
        };
        let mut trees = Vec::with_capacity(p.n_estimators);
        for t in 0..p.n_estimators {
            let mut rng = Rng::new(p.seed ^ (t as u64).wrapping_mul(0xA24B_AED4_963E_E407));
            let mut idx: Vec<usize> = (0..x.rows).map(|_| rng.below(x.rows)).collect();
            trees.push(grow.build(&mut idx));
        }
        Ok(Model { trees, base: 0.0, lr: 1.0, forest: true, cols: x.cols })
    }

    pub fn fit_boosted(x: &Matrix, y: &[f64], p: &BoostParams) -> Res<Model> {
        check_xy(x, y)?;
        if p.n_estimators == 0
            || p.learning_rate.is_nan()
            || p.learning_rate <= 0.0
            || !(p.subsample > 0.0 && p.subsample <= 1.0)
            || !(p.colsample_bytree > 0.0 && p.colsample_bytree <= 1.0)
            || p.min_child_weight < 0.0
            || p.gamma < 0.0
        {
            return Err("boosting: n_estimators >= 1, learning_rate > 0, subsample and colsample_bytree in (0,1], min_child_weight and gamma >= 0 required".into());
        }
        let n = x.rows;
        let base = y.iter().sum::<f64>() / n as f64;
        let mut pred = vec![base; n];
        let mut trees = Vec::with_capacity(p.n_estimators);
        let mut rng = Rng::new(p.seed);
        let min_child = (p.min_child_weight.ceil() as usize).max(1);
        for _ in 0..p.n_estimators {
            let resid: Vec<f64> = y.iter().zip(&pred).map(|(a, b)| a - b).collect();
            let mut idx: Vec<usize> = (0..n).filter(|_| p.subsample >= 1.0 || rng.unit() < p.subsample).collect();
            if idx.is_empty() {
                idx.push(rng.below(n));
            }
            let kcols = ((p.colsample_bytree * x.cols as f64).ceil() as usize).clamp(1, x.cols);
            let mut feats: Vec<usize> = (0..x.cols).collect();
            for i in 0..kcols {
                let j = i + rng.below(x.cols - i);
                feats.swap(i, j);
            }
            feats.truncate(kcols);
            feats.sort_unstable();
            let grow = Grow { x, y: &resid, feats: &feats, lambda: 1.0, gamma: p.gamma, min_child, min_split: 2, max_depth: p.max_depth };
            let tree = grow.build(&mut idx);
            for (i, pr) in pred.iter_mut().enumerate() {
                *pr += p.learning_rate * tree.predict(&x.data[i * x.cols..(i + 1) * x.cols]);
            }
            trees.push(tree);
        }
        Ok(Model { trees, base, lr: p.learning_rate, forest: false, cols: x.cols })
    }

    pub fn n_features(&self) -> usize {
        self.cols
    }

    pub fn predict(&self, x: &[f64]) -> Res<f64> {
        if x.len() != self.cols {
            return Err(format!("predict: {} features, model was fit on {}", x.len(), self.cols));
        }
        let s: f64 = self.trees.iter().map(|t| t.predict(x)).sum();
        Ok(if self.forest { s / self.trees.len() as f64 } else { self.base + self.lr * s })
    }

    /// (p10, mean, p90) of the per-tree predictions. Only a forest has a spread; a boosted model returns `None`.
    pub fn spread(&self, x: &[f64]) -> Res<Option<(f64, f64, f64)>> {
        if !self.forest {
            return Ok(None);
        }
        if x.len() != self.cols {
            return Err(format!("spread: {} features, model was fit on {}", x.len(), self.cols));
        }
        let mut v: Vec<f64> = self.trees.iter().map(|t| t.predict(x)).collect();
        v.sort_by(f64::total_cmp);
        let q = |p: f64| v[((p * (v.len() - 1) as f64).round() as usize).min(v.len() - 1)];
        Ok(Some((q(0.1), v.iter().sum::<f64>() / v.len() as f64, q(0.9))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid() -> (Matrix, Vec<f64>) {
        let mut rows = vec![];
        let mut y = vec![];
        for a in 1..=12 {
            for b in 1..=8 {
                rows.push(vec![a as f64, b as f64]);
                y.push(3.0 * a as f64 * b as f64 + 5.0);
            }
        }
        (Matrix::from_rows(&rows).unwrap(), y)
    }

    #[test]
    fn forest_and_boosting_recover_a_smooth_function_on_their_training_grid() {
        let (x, y) = grid();
        let f = Model::fit_forest(&x, &y, &ForestParams { n_estimators: 60, ..Default::default() }).unwrap();
        let b = Model::fit_boosted(&x, &y, &BoostParams { n_estimators: 200, learning_rate: 0.3, ..Default::default() }).unwrap();
        for (i, t) in y.iter().enumerate() {
            let r = &x.data[i * 2..i * 2 + 2];
            assert!((f.predict(r).unwrap() - t).abs() / t < 0.15, "forest row {i}");
            assert!((b.predict(r).unwrap() - t).abs() / t < 0.05, "boost row {i}");
        }
    }

    #[test]
    fn same_seed_same_model_different_seed_different_forest() {
        let (x, y) = grid();
        let p = ForestParams { n_estimators: 20, ..Default::default() };
        let a = Model::fit_forest(&x, &y, &p).unwrap().predict(&[5.5, 3.5]).unwrap();
        let b = Model::fit_forest(&x, &y, &p).unwrap().predict(&[5.5, 3.5]).unwrap();
        let c = Model::fit_forest(&x, &y, &ForestParams { seed: 7, ..p }).unwrap().predict(&[5.5, 3.5]).unwrap();
        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn forest_spread_brackets_the_mean_and_boosting_has_none() {
        let (x, y) = grid();
        let f = Model::fit_forest(&x, &y, &ForestParams { n_estimators: 50, ..Default::default() }).unwrap();
        let (lo, mean, hi) = f.spread(&[6.5, 4.5]).unwrap().unwrap();
        assert!(lo <= mean && mean <= hi && lo < hi);
        let b = Model::fit_boosted(&x, &y, &BoostParams::default()).unwrap();
        assert!(b.spread(&[6.5, 4.5]).unwrap().is_none());
    }

    #[test]
    fn depth_limit_and_bad_inputs_are_respected() {
        let (x, y) = grid();
        let stump = Model::fit_forest(&x, &y, &ForestParams { n_estimators: 5, max_depth: Some(0), ..Default::default() }).unwrap();
        // depth 0 = one leaf per tree: every prediction is (about) the mean, so the constant model cannot track the data.
        let lo = stump.predict(&[1.0, 1.0]).unwrap();
        let hi = stump.predict(&[12.0, 8.0]).unwrap();
        assert!((lo - hi).abs() < 1e-9);
        assert!(Model::fit_forest(&x, &y[1..], &ForestParams::default()).is_err());
        assert!(Model::fit_forest(&x, &y, &ForestParams { n_estimators: 0, ..Default::default() }).is_err());
        assert!(Model::fit_boosted(&x, &y, &BoostParams { learning_rate: 0.0, ..Default::default() }).is_err());
        assert!(Matrix::from_rows(&[vec![1.0], vec![1.0, 2.0]]).is_err());
        assert!(Matrix::from_rows(&[vec![f64::NAN]]).is_err());
        assert!(Model::fit_forest(&x, &y, &ForestParams::default()).unwrap().predict(&[1.0]).is_err());
    }
}
