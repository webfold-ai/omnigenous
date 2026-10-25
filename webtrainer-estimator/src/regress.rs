//! Learned operator and collective models over upstream-format sample data, and the hybrid that falls back to the
//! analytic prior where there are no samples.
//!
//! Method: Zhang et al., arXiv:2509.22832, Section III-B and III-C.
//! Logic ported from ICICLE-ai/distributed_training_estimator_of_LLM @712a46f (MIT), `Estimator/predictor.py`
//! (`rebuild_operator_model`, `predict_operator`, `rebuild_nccl_model`, `predict_nccl_operator`): the index CSV picks
//! the learner and its hyperparameters per (function, precision, propagation) or (function, precision, nodes, gpus),
//! the sample CSV is the training set, the model is fit on all samples. Rust port, modified: the learners are ours
//! ([`crate::tree`]), model fitting is lazy and cached, an unknown index row is an error instead of a Python
//! `IndexError`, and extrapolation outside the sampled range is detected.
//!
//! Data layout read (the upstream layout, unchanged): `<operator_dir>/<GPU>.csv` index, `<operator_dir>/<GPU>_<fn>_fp16.csv`
//! samples; `<nccl_dir>/<GPU>.csv` index, `<nccl_dir>/<GPU>_<fn>_fp16[_<nodes>_<gpus>].csv` samples. Times are microseconds.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::comm::{Coll, Fabric, Group};
use crate::compute::{Gpu, Prop};
use crate::ops::{features, is_optimizer, layer_input, EncCfg};
use crate::timeline::{AnalyticSource, Source, Timed};
use crate::tree::{BoostParams, ForestParams, Matrix, Model};
use crate::Res;

/// Prefix of the error returned when the data set has no row for a request (the hybrid falls back on exactly this).
pub const NO_SAMPLES: &str = "no samples:";
/// Prefix of the error returned when the request lies outside the sampled feature range.
pub const OUT_OF_RANGE: &str = "out of range:";

/// Quote-aware CSV line split (the index files quote their Python-dict column).
pub fn split_csv_line(line: &str) -> Vec<String> {
    let mut out = vec![];
    let mut cur = String::new();
    let mut quoted = false;
    for ch in line.chars() {
        match ch {
            '"' => quoted = !quoted,
            ',' if !quoted => out.push(std::mem::take(&mut cur)),
            c => cur.push(c),
        }
    }
    out.push(cur);
    out
}

/// Header + numeric rows of a sample file.
fn read_numeric_csv(path: &Path) -> Res<(Vec<String>, Vec<Vec<f64>>)> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{NO_SAMPLES} cannot read {}: {e}", path.display()))?;
    let mut lines = text.lines();
    let head = split_csv_line(lines.next().ok_or(format!("{}: empty file", path.display()))?);
    let mut rows = vec![];
    for (i, l) in lines.enumerate() {
        if l.trim().is_empty() {
            continue;
        }
        let r: Res<Vec<f64>> = split_csv_line(l)
            .iter()
            .map(|t| t.trim().parse::<f64>().map_err(|e| format!("{}:{}: '{t}': {e}", path.display(), i + 2)))
            .collect();
        let r = r?;
        if r.len() != head.len() {
            return Err(format!("{}:{}: {} columns, header has {}", path.display(), i + 2, r.len(), head.len()));
        }
        rows.push(r);
    }
    if rows.is_empty() {
        return Err(format!("{}: no sample rows", path.display()));
    }
    Ok((head, rows))
}

/// Parses upstream's `Best_config` Python dict literal: `{'max_depth': None, 'n_estimators': 400}`.
pub fn parse_config(s: &str) -> Res<HashMap<String, Option<f64>>> {
    let inner = s.trim().strip_prefix('{').and_then(|x| x.strip_suffix('}')).ok_or(format!("config '{s}' is not a {{...}} literal"))?;
    let mut m = HashMap::new();
    for part in inner.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let (k, v) = part.split_once(':').ok_or(format!("config entry '{part}' has no ':'"))?;
        let k = k.trim().trim_matches('\'').to_string();
        let v = v.trim();
        m.insert(k, if v == "None" { None } else { Some(v.parse::<f64>().map_err(|e| format!("config value '{v}': {e}"))?) });
    }
    Ok(m)
}

#[derive(Clone, Debug, PartialEq)]
struct IndexRow {
    function: String,
    /// Propagation ("fwd" | "bwd" | "dur") for operators; empty for NCCL rows.
    prop: String,
    nodes: u64,
    gpn: u64,
    xgboost: bool,
    config: HashMap<String, Option<f64>>,
}

fn read_index(path: &Path, nccl: bool) -> Res<Vec<IndexRow>> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{NO_SAMPLES} cannot read index {}: {e}", path.display()))?;
    let mut lines = text.lines();
    let head = split_csv_line(lines.next().ok_or("empty index")?);
    let col = |n: &str| head.iter().position(|h| h == n).ok_or(format!("{}: no column '{n}'", path.display()));
    let (cf, cp, cm, cc) = (col("Function")?, col("Precision")?, col("Best_model")?, col("Best_config")?);
    let cprop = if nccl { None } else { Some(col("Propagation")?) };
    let (cn, cg) = if nccl { (Some(col("Nodes")?), Some(col("GPUsPerNode")?)) } else { (None, None) };
    let mut rows = vec![];
    for l in lines.filter(|l| !l.trim().is_empty()) {
        let c = split_csv_line(l);
        if c[cp] != "fp16" {
            continue;
        }
        rows.push(IndexRow {
            function: c[cf].clone(),
            prop: cprop.map(|i| c[i].clone()).unwrap_or_default(),
            nodes: cn.map(|i| c[i].trim().parse().unwrap_or(0)).unwrap_or(0),
            gpn: cg.map(|i| c[i].trim().parse().unwrap_or(0)).unwrap_or(0),
            xgboost: c[cm] == "xgboost",
            config: parse_config(&c[cc])?,
        });
    }
    Ok(rows)
}

struct Fitted {
    model: Model,
    lo: Vec<f64>,
    hi: Vec<f64>,
}

/// The sample directories of one GPU/cluster, with lazily fitted, cached models.
pub struct DataSet {
    op_dir: PathBuf,
    nccl_dir: PathBuf,
    gpu: String,
    op_index: Vec<IndexRow>,
    nccl_index: Vec<IndexRow>,
    /// Upper bound on trees per model. Upstream uses the index's `n_estimators` (up to 400); a cap trades fidelity to
    /// that setting for speed, and the value in force is reported in the estimate's assumptions.
    pub tree_cap: usize,
    cache: Mutex<HashMap<String, Arc<Fitted>>>,
}

fn num(c: &HashMap<String, Option<f64>>, k: &str, default: f64) -> f64 {
    c.get(k).copied().flatten().unwrap_or(default)
}

impl DataSet {
    /// `gpu` is the upstream file prefix, for example `NVIDIAA100-SXM4-80GB`.
    pub fn open(op_dir: &Path, nccl_dir: &Path, gpu: &str, tree_cap: usize) -> Res<DataSet> {
        if tree_cap == 0 {
            return Err("tree_cap must be >= 1".into());
        }
        Ok(DataSet {
            op_index: read_index(&op_dir.join(format!("{gpu}.csv")), false)?,
            nccl_index: read_index(&nccl_dir.join(format!("{gpu}.csv")), true)?,
            op_dir: op_dir.to_path_buf(),
            nccl_dir: nccl_dir.to_path_buf(),
            gpu: gpu.to_string(),
            tree_cap,
            cache: Mutex::new(HashMap::new()),
        })
    }

    pub fn gpu_name(&self) -> &str {
        &self.gpu
    }

    fn fit(&self, key: &str, row: &IndexRow, x: Matrix, y: &[f64]) -> Res<Arc<Fitted>> {
        let cfg = &row.config;
        let cap = self.tree_cap;
        let model = if row.xgboost {
            let p = BoostParams {
                n_estimators: (num(cfg, "n_estimators", 100.0) as usize).min(cap),
                learning_rate: num(cfg, "learning_rate", 0.3),
                max_depth: num(cfg, "max_depth", 6.0) as usize,
                min_child_weight: num(cfg, "min_child_weight", 1.0),
                gamma: num(cfg, "gamma", 0.0),
                subsample: num(cfg, "subsample", 1.0),
                colsample_bytree: num(cfg, "colsample_bytree", 1.0),
                seed: 42,
            };
            // A capped boosting run needs a larger step to reach the same fit (n_trees x lr is the "budget").
            let p =
                BoostParams { learning_rate: (p.learning_rate * num(cfg, "n_estimators", 100.0) / p.n_estimators as f64).min(1.0), ..p };
            Model::fit_boosted(&x, y, &p)?
        } else {
            let p = ForestParams {
                n_estimators: (num(cfg, "n_estimators", 100.0) as usize).min(cap),
                max_depth: cfg.get("max_depth").copied().flatten().map(|d| d as usize),
                min_samples_split: num(cfg, "min_samples_split", 2.0) as usize,
                min_samples_leaf: num(cfg, "min_samples_leaf", 1.0) as usize,
                seed: 42,
            };
            Model::fit_forest(&x, y, &p)?
        };
        let (mut lo, mut hi) = (vec![f64::INFINITY; x.cols], vec![f64::NEG_INFINITY; x.cols]);
        for r in x.data.chunks(x.cols) {
            for (c, v) in r.iter().enumerate() {
                lo[c] = lo[c].min(*v);
                hi[c] = hi[c].max(*v);
            }
        }
        let f = Arc::new(Fitted { model, lo, hi });
        self.cache.lock().map_err(|_| "cache poisoned")?.insert(key.to_string(), f.clone());
        Ok(f)
    }

    fn cached(&self, key: &str) -> Res<Option<Arc<Fitted>>> {
        Ok(self.cache.lock().map_err(|_| "cache poisoned")?.get(key).cloned())
    }

    /// Operator model for (`op`, `prop`) where `prop` is `fwd`, `bwd` or `dur`.
    fn operator_model(&self, op: &str, prop: &str, vocab: f64) -> Res<Arc<Fitted>> {
        let key = format!("op:{op}:{prop}:{vocab}");
        if let Some(f) = self.cached(&key)? {
            return Ok(f);
        }
        let row = self
            .op_index
            .iter()
            .find(|r| r.function == op && r.prop == prop)
            .ok_or(format!("{NO_SAMPLES} index has no row for {op}/{prop} in {}", self.gpu))?;
        let (_, rows) = read_numeric_csv(&self.op_dir.join(format!("{}_{}_fp16.csv", self.gpu, op)))?;
        let n_in = rows[0].len() - if is_optimizer(op) { 1 } else { 2 };
        let ycol = match prop {
            "fwd" => n_in,
            _ => rows[0].len() - 1,
        };
        let mut feats = vec![];
        let mut y = vec![];
        for r in &rows {
            feats.push(if is_optimizer(op) { r[..n_in].to_vec() } else { features(op, &r[..n_in], vocab)? });
            y.push(r[ycol]);
        }
        self.fit(&key, row, Matrix::from_rows(&feats)?, &y)
    }

    /// Collective model: a dedicated (nodes, gpus) file when present, else the pooled file (features include nodes, gpus).
    fn nccl_model(&self, c: Coll, g: Group) -> Res<(Arc<Fitted>, bool)> {
        let f = c.function();
        let key = format!("nccl:{f}:{}x{}", g.0, g.1);
        let dedicated = self.nccl_dir.join(format!("{}_{}_fp16_{}_{}.csv", self.gpu, f, g.0, g.1)).is_file();
        if let Some(m) = self.cached(&key)? {
            return Ok((m, dedicated));
        }
        let (want_n, want_g) = if dedicated { (g.0, g.1) } else { (0, 0) };
        let row = self
            .nccl_index
            .iter()
            .find(|r| r.function == f && r.nodes == want_n && r.gpn == want_g)
            .ok_or(format!("{NO_SAMPLES} index has no row for {f} on {} node(s) x {} GPU(s) in {}", g.0, g.1, self.gpu))?;
        let path = if dedicated { format!("{}_{}_fp16_{}_{}.csv", self.gpu, f, g.0, g.1) } else { format!("{}_{}_fp16.csv", self.gpu, f) };
        let (_, rows) = read_numeric_csv(&self.nccl_dir.join(path))?;
        let cols: &[usize] = if dedicated { &[0] } else { &[0, 1, 2] };
        let x: Vec<Vec<f64>> = rows.iter().map(|r| cols.iter().map(|&i| r[i]).collect()).collect();
        let y: Vec<f64> = rows.iter().map(|r| r[r.len() - 1]).collect();
        Ok((self.fit(&key, row, Matrix::from_rows(&x)?, &y)?, dedicated))
    }
}

/// A [`Source`] that answers only from samples. With `check_range`, a request outside the sampled range is an error.
pub struct RegressionSource {
    pub data: Arc<DataSet>,
    pub check_range: bool,
    /// Prior relative spread of an operator / collective prediction. Guesses (UNVERIFIED): paper Table IX shows
    /// 1-14% on encoder/stage times and up to 50% on communication components; calibration replaces them.
    pub op_sigma: f64,
    pub comm_sigma: f64,
}

impl RegressionSource {
    pub fn new(data: Arc<DataSet>) -> RegressionSource {
        RegressionSource { data, check_range: true, op_sigma: 0.10, comm_sigma: 0.25 }
    }

    fn predict(&self, m: &Fitted, x: &[f64], sigma: f64, what: &str) -> Res<Timed> {
        if self.check_range {
            for (i, v) in x.iter().enumerate() {
                if *v < m.lo[i] || *v > m.hi[i] {
                    return Err(format!("{OUT_OF_RANGE} {what}: feature {i} = {v} outside sampled [{}, {}]", m.lo[i], m.hi[i]));
                }
            }
        }
        let mean = m.model.predict(x)?.max(0.0);
        let rel = match m.model.spread(x)? {
            Some((p10, _, p90)) if mean > 0.0 => ((p90 - p10) / 2.563 / mean).max(0.0),
            _ => 0.0,
        };
        Timed::new(mean, (sigma * sigma + rel * rel).sqrt(), true)
    }
}

impl Source for RegressionSource {
    fn operator(&self, op: &str, prop: Prop, cfg: &EncCfg, vocab: u64) -> Res<Timed> {
        let m = self.data.operator_model(op, prop.label(), vocab as f64)?;
        let x = features(op, &layer_input(op, cfg)?, vocab as f64)?;
        self.predict(&m, &x, self.op_sigma, &format!("{op}/{}", prop.label()))
    }

    fn optimizer(&self, kind: &str, mp: u64, dim: u64, layers: u64, _params: u64) -> Res<Timed> {
        let m = self.data.operator_model(kind, "dur", 0.0)?;
        self.predict(&m, &[mp as f64, dim as f64, layers as f64], self.op_sigma, kind)
    }

    fn collective(&self, c: Coll, elems: u64, g: Group) -> Res<Timed> {
        let (m, dedicated) = self.data.nccl_model(c, g)?;
        let x = if dedicated { vec![elems as f64] } else { vec![elems as f64, g.0 as f64, g.1 as f64] };
        self.predict(&m, &x, self.comm_sigma, &format!("{}/{}x{}", c.function(), g.0, g.1))
    }
}

/// Regression where there are samples, analytic prior where there are none (or the request is outside the samples).
/// Every fallback is recorded, by name, so the estimate can say what it is made of.
pub struct Hybrid {
    pub reg: RegressionSource,
    pub fallback: AnalyticSource,
    fell_back: Mutex<HashSet<String>>,
    used_regression: Mutex<HashSet<String>>,
}

impl Hybrid {
    pub fn new(reg: RegressionSource, fallback: AnalyticSource) -> Hybrid {
        Hybrid { reg, fallback, fell_back: Mutex::new(HashSet::new()), used_regression: Mutex::new(HashSet::new()) }
    }

    /// Sorted names of requests answered by the analytic prior, with the reason.
    pub fn fallbacks(&self) -> Vec<String> {
        let mut v: Vec<String> = self.fell_back.lock().map(|s| s.iter().cloned().collect()).unwrap_or_default();
        v.sort();
        v
    }

    /// Sorted names of requests answered by a fitted regressor.
    pub fn regressed(&self) -> Vec<String> {
        let mut v: Vec<String> = self.used_regression.lock().map(|s| s.iter().cloned().collect()).unwrap_or_default();
        v.sort();
        v
    }

    fn pick(&self, name: String, r: Res<Timed>, fb: impl FnOnce() -> Res<Timed>) -> Res<Timed> {
        match r {
            Ok(t) => {
                if let Ok(mut s) = self.used_regression.lock() {
                    s.insert(name);
                }
                Ok(t)
            }
            Err(e) if e.starts_with(NO_SAMPLES) || e.starts_with(OUT_OF_RANGE) => {
                if let Ok(mut s) = self.fell_back.lock() {
                    s.insert(format!("{name} ({})", e.split(':').next().unwrap_or("fallback")));
                }
                fb()
            }
            Err(e) => Err(e),
        }
    }
}

impl Source for Hybrid {
    fn operator(&self, op: &str, prop: Prop, cfg: &EncCfg, vocab: u64) -> Res<Timed> {
        self.pick(format!("{op}/{}", prop.label()), self.reg.operator(op, prop, cfg, vocab), || {
            self.fallback.operator(op, prop, cfg, vocab)
        })
    }

    fn optimizer(&self, kind: &str, mp: u64, dim: u64, layers: u64, params: u64) -> Res<Timed> {
        self.pick(kind.to_string(), self.reg.optimizer(kind, mp, dim, layers, params), || {
            self.fallback.optimizer(kind, mp, dim, layers, params)
        })
    }

    fn collective(&self, c: Coll, elems: u64, g: Group) -> Res<Timed> {
        self.pick(format!("{}/{}x{}", c.function(), g.0, g.1), self.reg.collective(c, elems, g), || self.fallback.collective(c, elems, g))
    }
}

/// Convenience: a hybrid over a data set with the given analytic fallback hardware.
pub fn hybrid(data: Arc<DataSet>, gpu: Gpu, fabric: Fabric) -> Hybrid {
    Hybrid::new(RegressionSource::new(data), AnalyticSource::new(gpu, fabric))
}

#[cfg(test)]
mod tests {
    use super::*;

    const GPU: &str = "NVIDIAA100-SXM4-80GB";

    fn dir(sub: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/dte").join(sub)
    }

    fn data(cap: usize) -> Arc<DataSet> {
        Arc::new(DataSet::open(&dir("operator"), &dir("nccl"), GPU, cap).unwrap())
    }

    #[test]
    fn config_literal_and_quoted_csv_parse() {
        let c = parse_config("{'max_depth': None, 'min_samples_leaf': 2, 'learning_rate': 0.1}").unwrap();
        assert_eq!(c["max_depth"], None);
        assert_eq!(c["min_samples_leaf"], Some(2.0));
        assert_eq!(c["learning_rate"], Some(0.1));
        assert!(parse_config("max_depth=3").is_err());
        assert_eq!(split_csv_line("a,\"b,c\",d"), vec!["a", "b,c", "d"]);
    }

    #[test]
    fn operator_regressor_tracks_upstream_rows_within_tolerance() {
        // Provenance: shipped results CSV (upstream regressor output, A100). Our learner is a re-implementation, so we
        // accept 20% on these single operators; this measures the replacement, it does not reproduce sklearn.
        let mut s = RegressionSource::new(data(60));
        s.check_range = false;
        let cfg = EncCfg { mp: 2.0, b: 4.0, h: 32.0, l: 4096.0, dim: 4096.0 };
        for (op, p, want) in [
            ("linear1", Prop::Fwd, 3275.2038),
            ("linear3", Prop::Bwd, 7450.79),
            ("flash_atten", Prop::Fwd, 2751.85),
            ("gelu", Prop::Fwd, 366.279),
            ("RMSlayernorm", Prop::Fwd, 827.6),
        ] {
            let t = s.operator(op, p, &cfg, 50257).unwrap();
            assert!((t.us / want - 1.0).abs() < 0.2, "{op} {}: {} vs {want}", p.label(), t.us);
            assert!(t.regressed && t.sd_us > 0.0);
        }
    }

    #[test]
    fn collectives_use_dedicated_files_and_missing_groups_are_no_samples() {
        let mut s = RegressionSource::new(data(60));
        s.check_range = false;
        let t = s.collective(Coll::MpAllReduce, 67_108_864, (1, 2)).unwrap();
        assert!((t.us / 2066.93 - 1.0).abs() < 0.2, "{}", t.us);
        let p = s.collective(Coll::P2p, 33_554_432, (2, 1)).unwrap();
        assert!((p.us / 23223.4 - 1.0).abs() < 0.25, "{}", p.us);
        // (8, 1) all-reduce is not among the fixtures and there is no pooled file: an explicit "no samples", never a number.
        let e = s.collective(Coll::DpAllReduce, 1 << 20, (8, 1)).unwrap_err();
        assert!(e.starts_with(NO_SAMPLES), "{e}");
        assert!(s
            .operator("bmm", Prop::Fwd, &EncCfg { mp: 2.0, b: 4.0, h: 32.0, l: 4096.0, dim: 4096.0 }, 50257)
            .unwrap_err()
            .starts_with(NO_SAMPLES));
    }

    #[test]
    fn range_check_refuses_extrapolation_and_hybrid_falls_back_and_says_so() {
        let d = data(30);
        let h = hybrid(d, Gpu::preset("a100-80gb").unwrap(), Fabric::perlmutter_like());
        // 2^40 elements is far outside the sampled message sizes.
        let t = h.collective(Coll::DpAllReduce, 1 << 40, (1, 2)).unwrap();
        assert!(!t.regressed);
        let t2 = h.collective(Coll::MpAllReduce, 67_108_864, (1, 2)).unwrap();
        assert!(t2.regressed);
        assert!(h.fallbacks().iter().any(|f| f.contains("allreduce_large") && f.contains("out of range")), "{:?}", h.fallbacks());
        assert!(h.regressed().iter().any(|f| f.starts_with("allreduce/")));
        let strict = RegressionSource::new(data(30));
        assert!(strict.collective(Coll::DpAllReduce, 1 << 40, (1, 2)).unwrap_err().starts_with(OUT_OF_RANGE));
    }

    #[test]
    fn bad_dataset_paths_and_caps_are_errors() {
        assert!(DataSet::open(&dir("operator"), &dir("nccl"), "NoSuchGpu", 10).is_err());
        assert!(DataSet::open(&dir("operator"), &dir("nccl"), GPU, 0).is_err());
    }
}
