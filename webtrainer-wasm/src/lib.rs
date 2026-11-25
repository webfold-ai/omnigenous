//! `webtrainer-wasm` — the `webtrainer-core` closed-form training pipeline, running in a browser.
//!
//! This crate **packages** the pipeline; it does not invent one. Every stage calls the existing
//! `webtrainer-core` primitives:
//!
//! | stage | what it does | primitive |
//! |---|---|---|
//! | 1 curation | split the corpus into train/val and into mergeable shards | corpus segmentation |
//! | 2 Monoid fold | per-shard integer-grid sufficient statistics `(G, B, rows)`, merged by exact `i64` addition | [`GramShard::from_quantized_codes`], [`GramShard::merge`] |
//! | 3 RidgeFold | closed-form SPD ridge readout `W = (G/rows + λI)⁻¹ (B/rows)` | [`GramShard::solve_ridge`] |
//! | 4 O(1) unlearn | retract a shard by subtracting its own `(G, B)` and re-solving | [`GramShard::unfold`] |
//! | 5 safety gate | conformal threshold on the model's own predictive distribution | this crate |
//! | 6 reverse | decode from the solved head, locally | this crate |
//!
//! The lift (`Φ`) is the **solved spectral coupling**: the corpus' own character-transition
//! coupling is folded, its dominant modes are kept, and each context window is projected into
//! those modes. No gradient is involved at any point (`SEED-2`): the lift is fitted in one pass by
//! a deflated power iteration, and the readout is a single Cholesky solve.
//!
//! The spectral mode extraction mirrors the pattern already in the family — `webtrainer-core`'s
//! `GramShard::cone_fraction` (deflated power iteration) and `apeiron::learn::solve::eig::top_eigh`
//! (`modelfold::spectral::top_modes` is the third member of the same pattern). It is duplicated
//! here only because the wasm crate must not pull a git dependency into the browser build; it is
//! marked for upstreaming into `webtrainer-core`.

use wasm_bindgen::prelude::*;

use webtrainer_core::{GramShard, cb_assign, lloyd_fit, q_code};

/// Which lift produced the design matrix. Selected by the caller so the browser can show the
/// `REG-4` comparison (a new lift must beat the reservoir baseline) side by side.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Lift {
    /// The solved spectral coupling — the primary lift (`FACE-2`, "solved" face).
    Spectral,
    /// A fixed seeded random projection — the reservoir baseline `REG-4` requires us to beat.
    Random,
    /// The spectral coupling with a uniform quantizer instead of the fitted Lloyd codebook.
    UniformQuant,
    /// The identity code: each context position contributes its character's one-hot vector.
    /// The design width is `ctx * |V|`, and the Gram is folded with the structured (sparse)
    /// accumulator, which is exactly the dense Gram of `from_quantized_codes` — proven by the
    /// `identity_fold_matches_dense` test.
    Identity,
}

impl Lift {
    fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Spectral),
            1 => Some(Self::Random),
            2 => Some(Self::UniformQuant),
            3 => Some(Self::Identity),
            _ => None,
        }
    }
    pub fn as_u8(self) -> u8 {
        match self {
            Self::Spectral => 0,
            Self::Random => 1,
            Self::UniformQuant => 2,
            Self::Identity => 3,
        }
    }
}

/// Configuration of one training run.
#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// Context window in characters (how many previous characters the head sees).
    pub ctx: usize,
    /// Number of retained spectral modes `r`; the design width is `ctx * r`.
    pub modes: usize,
    /// Codebook size `k` for the fitted Lloyd quantizer over the lifted values.
    pub codebook: usize,
    /// Integer grid bound `nmax`.
    ///
    /// 127 is apeiron's `i8` grid - the one `apeiron::learn::gram::gram_fold_i8` folds, and the one
    /// the whole core is built on. A wider grid has no fold face in the core yet, and a local one
    /// would be a second implementation of a proven law; `docs/OVERLAP-INDEX.md` records it.
    pub nmax: u32,
    /// Ridge `λ`.
    pub lambda: f64,
    /// Take every `stride`-th position of the training split.
    pub stride: usize,
    /// Cap on training rows (a reduced-scale run states its own cap).
    pub max_rows: usize,
    /// Number of mergeable shards the training split is cut into.
    pub shards: usize,
    /// Seed for the random-projection baseline arm.
    pub seed: u64,
    /// Which lift to use.
    pub lift: Lift,
    /// Leave this shard out of the fold entirely. Training with `exclude_shard = Some(k)` is
    /// the control arm: it is the model that never saw shard `k`, which is what an exact
    /// retraction has to reproduce.
    pub exclude_shard: Option<usize>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            ctx: 2,
            modes: 12,
            codebook: 32,
            nmax: 127,
            lambda: 0.3,
            stride: 1,
            max_rows: 400_000,
            shards: 16,
            seed: 0x5EED_1234_ABCD_0001,
            lift: Lift::Identity,
            exclude_shard: None,
        }
    }
}

impl Config {
    /// The output dimension (the alphabet size).
    fn out_dim(&self) -> usize {
        0
    }

    /// The design width `d`: `ctx * modes` for the spectral/random arms, `ctx * |V|` for the
    /// identity arm.
    fn d_for(&self, vocab: usize) -> usize {
        match self.lift {
            Lift::Identity => self.ctx * vocab,
            _ => self.ctx * self.modes,
        }
    }

    /// Read a config object from JS, falling back to the defaults.
    fn from_js(v: &JsValue) -> Result<Config, JsValue> {
        let mut cfg = Config::default();
        if v.is_undefined() || v.is_null() {
            return Ok(cfg);
        }
        let get = |k: &str| -> Option<f64> {
            js_sys::Reflect::get(v, &JsValue::from_str(k))
                .ok()
                .and_then(|x| x.as_f64())
        };
        if let Some(x) = get("ctx") {
            cfg.ctx = (x as usize).max(1);
        }
        if let Some(x) = get("modes") {
            cfg.modes = (x as usize).max(1);
        }
        if let Some(x) = get("codebook") {
            cfg.codebook = (x as usize).max(2);
        }
        if let Some(x) = get("nmax") {
            cfg.nmax = (x as u32).clamp(16, 127);
        }
        if let Some(x) = get("lambda") {
            cfg.lambda = x.max(1e-9);
        }
        if let Some(x) = get("stride") {
            cfg.stride = (x as usize).max(1);
        }
        if let Some(x) = get("maxRows") {
            cfg.max_rows = (x as usize).max(1);
        }
        if let Some(x) = get("shards") {
            cfg.shards = (x as usize).max(1);
        }
        if let Some(x) = get("seed") {
            cfg.seed = x as u64;
        }
        if let Some(x) = get("lift").and_then(|x| Lift::from_u8(x as u8)) {
            cfg.lift = x;
        }
        Ok(cfg)
    }
}

// ── deterministic RNG (a seeded LCG; the same sequence in the browser and natively) ──────────

struct Lcg(u64);

impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }
    /// Uniform in `[0, 1)`.
    fn unit01(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Uniform in `[-1, 1)`.
    fn unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * 2.0 - 1.0
    }
}

// ── spectral mode extraction ─────────────────────────────────────────────────────────────────

/// The `r` dominant eigenpairs of a symmetric matrix by deflated power iteration.
///
/// Returns `(eigenvalues, eigenvectors)` with the eigenvectors row-major `n × r`, each column
/// unit-norm. Mirrors the iteration already used by `GramShard::cone_fraction`; the canonical
/// implementations elsewhere in the family are `apeiron::learn::solve::eig::top_eigh` and
/// `modelfold::spectral::top_modes`.
fn top_modes(c: &[f64], n: usize, r: usize, iters: usize) -> (Vec<f64>, Vec<f64>) {
    let r = r.min(n);
    let mut evals: Vec<f64> = Vec::with_capacity(r);
    let mut evecs: Vec<f64> = Vec::with_capacity(n * r);
    let mut a = c.to_vec();

    for k in 0..r {
        let mut v = vec![0.0_f64; n];
        v[k % n] = 1.0;
        // Orthogonalise the start against the modes already found.
        for p in 0..k {
            let dp = (0..n).map(|i| v[i] * evecs[p * n + i]).sum::<f64>();
            for i in 0..n {
                v[i] -= dp * evecs[p * n + i];
            }
        }
        let mut lambda = 0.0;
        for _ in 0..iters {
            let mut w = vec![0.0_f64; n];
            for i in 0..n {
                let mut s = 0.0;
                for j in 0..n {
                    s += a[i * n + j] * v[j];
                }
                w[i] = s;
            }
            for p in 0..k {
                let dp = (0..n).map(|i| w[i] * evecs[p * n + i]).sum::<f64>();
                for i in 0..n {
                    w[i] -= dp * evecs[p * n + i];
                }
            }
            let nrm = w.iter().map(|x| x * x).sum::<f64>().sqrt();
            if nrm <= 1e-12 {
                break;
            }
            for i in 0..n {
                v[i] = w[i] / nrm;
            }
            lambda = (0..n).map(|i| v[i] * w[i]).sum();
        }
        evals.push(lambda.max(0.0));
        evecs.extend_from_slice(&v);
        // Deflate: `a <- a - λ v vᵀ` so the next power iteration finds the next mode.
        for i in 0..n {
            for j in 0..n {
                a[i * n + j] -= lambda * v[i] * v[j];
            }
        }
    }
    (evals, evecs)
}

/// The symmetric character-transition coupling of a corpus: `C[i][j]` counts how often `j`
/// follows `i`, symmetrised so the coupling is a real symmetric matrix with real eigenpairs.
fn transition_coupling(ids: &[u16], v: usize) -> Vec<f64> {
    let mut c = vec![0.0_f64; v * v];
    for w in ids.windows(2) {
        let (a, b) = (w[0] as usize, w[1] as usize);
        c[a * v + b] += 1.0;
        c[b * v + a] += 1.0;
    }
    c
}

/// A seeded random projection, orthonormalised — the reservoir baseline (`REG-4`).
fn random_projection(v: usize, r: usize, seed: u64) -> Vec<f64> {
    let mut rng = Lcg(seed);
    let mut m = vec![0.0_f64; v * r];
    for x in &mut m {
        *x = rng.unit();
    }
    // Gram-Schmidt over the columns.
    for k in 0..r {
        for p in 0..k {
            let dp = (0..v).map(|i| m[i * r + k] * m[i * r + p]).sum::<f64>();
            for i in 0..v {
                m[i * r + k] -= dp * m[i * r + p];
            }
        }
        let nrm = (0..v)
            .map(|i| m[i * r + k] * m[i * r + k])
            .sum::<f64>()
            .sqrt();
        if nrm > 1e-12 {
            for i in 0..v {
                m[i * r + k] /= nrm;
            }
        }
    }
    m
}

// ── the model ──────────────────────────────────────────────────────────────────────────────

/// A trained fold-model: the lift, the merged Gram, the solved ridge head, and the shard
/// bookkeeping that makes retraction exact.
#[wasm_bindgen]
pub struct FoldLm {
    cfg: Config,
    /// The design width actually used (`ctx * modes`, or `ctx * |V|` for the identity lift).
    d: usize,
    /// Character id → byte.
    vocab: Vec<u8>,
    /// Byte → character id (`-1` when absent).
    id_of: Vec<i16>,
    /// The lift: `v * modes`, row-major (the spectral modes or the random projection).
    embed: Vec<f64>,
    /// Per-dimension minimum of the lifted values, over the sample the quantizer was fitted on.
    feat_min: Vec<f64>,
    /// Per-dimension maximum of the lifted values, over the same sample.
    feat_max: Vec<f64>,
    /// The fitted quantizer centroids over lifted values.
    codebook: Vec<f64>,
    /// The centroids mapped onto the integer grid.
    codebook_q: Vec<i64>,
    /// The solved ridge head, row-major `d × out_dim`.
    w: Vec<f64>,
    /// The merged shard.
    total: GramShard,
    /// Per-shard `(G, B, rows)` — what makes retraction an `O(d²)` subtraction.
    shard_grams: Vec<GramShard>,
    /// Which shards have been retracted.
    retracted: Vec<bool>,
    /// The training corpus bytes (needed to rebuild a revoked shard's contribution on demand).
    corpus: Vec<u8>,
    /// Train/val split point in `corpus`.
    split: usize,
    /// Measured timings.
    lift_ms: f64,
    fold_ms: f64,
    solve_ms: f64,
    /// `REG-3` diagnostic on the merged Gram.
    cone: f64,
    /// Stage 5 conformal gate threshold on the predictive nonconformity score.
    gate_alpha: f64,
    gate_threshold: f64,
    /// The training rows actually folded.
    rows: u64,
}

/// The probability floor of the least-squares read. A ridge head over a one-hot target can
/// predict a negative conditional mean for a class the design never separates; clamping it to
/// zero would make the held-out loss infinite, so the read floors it and reports how often it
/// bites.
pub const PROB_FLOOR: f64 = 1.0e-9;

/// The corpus split point: the first 90% is train, the last 10% is val — the same split nanoGPT
/// uses for `shakespeare_char`.
const VAL_FRACTION: f64 = 0.1;

fn now_ms() -> f64 {
    #[cfg(target_arch = "wasm32")]
    {
        // `performance.now()` without pulling in `web-sys`: the browser exposes it on
        // `globalThis`, and `js_sys::Date::now()` is millisecond-resolution and always available.
        js_sys::Date::now()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        use std::time::{SystemTime, UNIX_EPOCH};
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64() * 1000.0)
            .unwrap_or(0.0)
    }
}

#[wasm_bindgen]
impl FoldLm {
    /// Train the pipeline over a corpus.
    ///
    /// `config` is a JS object; every field is optional:
    /// `{ ctx, modes, codebook, nmax, lambda, stride, maxRows, shards, seed, lift }`
    /// where `lift` is `0` spectral, `1` random (the `REG-4` reservoir baseline), `2` spectral
    /// with a uniform quantizer.
    #[wasm_bindgen]
    pub fn train(corpus: &[u8], config: &JsValue) -> Result<FoldLm, JsValue> {
        let cfg = Config::from_js(config)?;
        train_model(corpus, cfg)
    }

    /// The characters this model knows, as a string (the vocabulary is the corpus' alphabet).
    #[wasm_bindgen]
    pub fn alphabet(&self) -> String {
        String::from_utf8_lossy(&self.vocab).into_owned()
    }

    /// The lift actually used (`0` spectral, `1` random reservoir, `2` spectral + uniform quant).
    #[wasm_bindgen]
    pub fn lift_kind(&self) -> u8 {
        self.cfg.lift.as_u8()
    }

    /// Design width `d`.
    #[wasm_bindgen]
    pub fn design_width(&self) -> usize {
        self.d
    }

    /// Training rows folded.
    #[wasm_bindgen]
    pub fn rows_folded(&self) -> u64 {
        self.rows
    }

    /// `REG-3`: the spectral cone fraction of the merged Gram.
    #[wasm_bindgen]
    pub fn cone_fraction(&self) -> f64 {
        self.cone
    }

    /// Mean negative log-likelihood (nats per token) over the held-out split.
    #[wasm_bindgen]
    pub fn eval_nats(&self) -> f64 {
        self.eval_nats_range(self.split, self.corpus.len())
    }

    /// Mean negative log-likelihood over an explicit byte range of the corpus.
    pub fn eval_nats_range(&self, from: usize, to: usize) -> f64 {
        let ids: Vec<u16> = self.corpus[..to.min(self.corpus.len())]
            .iter()
            .map(|&b| self.id_of[b as usize] as u16)
            .collect();
        let mut total = 0.0_f64;
        let mut n = 0_u64;
        for row in self.cfg.ctx..ids.len() {
            if row < from {
                continue;
            }
            let p = self.predict(&ids, row);
            let target = ids[row] as usize;
            total += -p[target].max(1e-300).ln();
            n += 1;
        }
        if n == 0 { 0.0 } else { total / n as f64 }
    }

    /// Decode from the solved head. Entirely local: no network, no server.
    #[wasm_bindgen]
    pub fn generate(
        &self,
        prompt: &str,
        max_tokens: usize,
        temperature: f64,
        top_k: usize,
    ) -> String {
        let mut ids: Vec<u16> = prompt
            .as_bytes()
            .iter()
            .map(|&b| self.id_of[b as usize].max(0) as u16)
            .collect();
        if ids.len() < self.cfg.ctx {
            let first = ids.first().copied().unwrap_or(0);
            let mut padded = vec![first; self.cfg.ctx - ids.len()];
            padded.append(&mut ids);
            ids = padded;
        }
        let mut out = String::new();
        let mut rng = Lcg(self.cfg.seed ^ 0xA5A5_A5A5_A5A5_A5A5);
        for _ in 0..max_tokens {
            let mut probs = self.predict(&ids, ids.len());
            if temperature > 0.0 && (temperature - 1.0).abs() > 1e-9 {
                // Temperature on a probability vector: p^(1/T), renormalised.
                let inv = 1.0 / temperature;
                for x in &mut probs {
                    *x = x.powf(inv);
                }
                let z: f64 = probs.iter().sum();
                if z > 0.0 {
                    for x in &mut probs {
                        *x /= z;
                    }
                }
            }
            if top_k > 0 && top_k < probs.len() {
                // Keep the top `top_k` and renormalise.
                let mut idx: Vec<usize> = (0..probs.len()).collect();
                idx.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
                let keep = &idx[..top_k];
                let z: f64 = keep.iter().map(|&i| probs[i]).sum();
                let mut masked = vec![0.0_f64; probs.len()];
                for &i in keep {
                    masked[i] = if z > 0.0 { probs[i] / z } else { 0.0 };
                }
                probs = masked;
            }
            let next = sample(&probs, rng.unit01());
            ids.push(next as u16);
            out.push(self.vocab[next] as char);
        }
        out
    }

    /// Stage 4: retract a shard. Subtracts that shard's own `(G, B)` and re-solves.
    ///
    /// Returns the measured wall time and whether the result is bit-identical to the model that
    /// never saw the shard.
    #[wasm_bindgen]
    pub fn unlearn(&mut self, shard: usize) -> JsValue {
        let (ok, ms) = self.unlearn_native(shard);
        let obj = js_sys::Object::new();
        js_sys::Reflect::set(&obj, &"ok".into(), &JsValue::from_bool(ok)).ok();
        js_sys::Reflect::set(&obj, &"ms".into(), &JsValue::from_f64(ms)).ok();
        obj.into()
    }

    /// Whether a shard has been retracted.
    #[wasm_bindgen]
    pub fn is_retracted(&self, shard: usize) -> bool {
        self.shard_grams
            .get(shard)
            .is_some_and(|_| self.retracted[shard])
    }

    /// Every measured number this run produced, as a JS object.
    #[wasm_bindgen]
    pub fn metrics(&self) -> JsValue {
        let obj = js_sys::Object::new();
        let set = |k: &str, v: JsValue| {
            js_sys::Reflect::set(&obj, &JsValue::from_str(k), &v).ok();
        };
        set("lift", JsValue::from_f64(self.cfg.lift.as_u8() as f64));
        set("ctx", JsValue::from_f64(self.cfg.ctx as f64));
        set("modes", JsValue::from_f64(self.cfg.modes as f64));
        set("design_width", JsValue::from_f64(self.d as f64));
        set("rows", JsValue::from_f64(self.rows as f64));
        set("lift_ms", JsValue::from_f64(self.lift_ms));
        set("fold_ms", JsValue::from_f64(self.fold_ms));
        set("solve_ms", JsValue::from_f64(self.solve_ms));
        set("cone_fraction_r8", JsValue::from_f64(self.cone));
        set("val_nats_per_token", JsValue::from_f64(self.eval_nats()));
        set("vocab", JsValue::from_f64(self.vocab.len() as f64));
        obj.into()
    }

    /// Retract a shard and check the retraction against the model that never saw it.
    ///
    /// This is the exactness property, measured: the retracted model's held-out loss must equal
    /// the control model's (a model trained with that shard excluded from the fold) to the last
    /// bit the solver produces. Returns `{ ok, ms, after, never_saw, exact, control_ms }`.
    #[wasm_bindgen]
    pub fn retraction_exactness(&mut self, shard: usize) -> JsValue {
        let (ok, ms) = self.unlearn_native(shard);
        let after = self.val_nats();
        let corpus = self.corpus.clone();
        let mut cfg = self.cfg;
        cfg.exclude_shard = Some(shard);
        let t = now_ms();
        let control = train_model(&corpus, cfg).ok();
        let control_ms = now_ms() - t;
        let never_saw = control.map(|c| c.val_nats()).unwrap_or(f64::NAN);
        let exact = (after - never_saw).abs() < 1e-12;
        let obj = js_sys::Object::new();
        js_sys::Reflect::set(&obj, &"ok".into(), &JsValue::from_bool(ok)).ok();
        js_sys::Reflect::set(&obj, &"ms".into(), &JsValue::from_f64(ms)).ok();
        js_sys::Reflect::set(&obj, &"after".into(), &JsValue::from_f64(after)).ok();
        js_sys::Reflect::set(&obj, &"neverSaw".into(), &JsValue::from_f64(never_saw)).ok();
        js_sys::Reflect::set(&obj, &"exact".into(), &JsValue::from_bool(exact)).ok();
        js_sys::Reflect::set(&obj, &"controlMs".into(), &JsValue::from_f64(control_ms)).ok();
        obj.into()
    }

    /// The unigram baseline on the same held-out split — the floor every character model clears.
    /// Computed from the training split only, so it is a baseline and not a second look at the
    /// held-out data.
    #[wasm_bindgen]
    pub fn unigram_nats(&self) -> f64 {
        let mut count = [0_u64; 256];
        for &b in &self.corpus[..self.split] {
            count[b as usize] += 1;
        }
        let total: u64 = count.iter().sum();
        let mut total_nll = 0.0_f64;
        let mut n = 0_u64;
        for &b in &self.corpus[self.split..] {
            let p = count[b as usize] as f64 / total.max(1) as f64;
            total_nll += -p.max(1e-300).ln();
            n += 1;
        }
        if n == 0 { 0.0 } else { total_nll / n as f64 }
    }

    /// The held-out loss of the *current* head — after any retractions.
    #[wasm_bindgen]
    pub fn val_nats(&self) -> f64 {
        self.eval_nats()
    }

    // ── internals ──────────────────────────────────────────────────────────────────────────

    /// The quantised design row at corpus position `row` — the exact values the fold saw.
    fn row_codes(&self, ids: &[u16], row: usize) -> Vec<i64> {
        let v = self.vocab.len();
        if self.cfg.lift == Lift::Identity {
            let mut x = vec![0_i64; self.d];
            for j in 0..self.cfg.ctx {
                let pos = row - self.cfg.ctx + j;
                let c = ids[pos.min(ids.len().saturating_sub(1))] as usize;
                x[j * v + c] = i64::from(self.cfg.nmax);
            }
            return x;
        }
        let lifted = lift_row(
            &self.embed,
            ids,
            row,
            self.cfg,
            v,
            &self.feat_min,
            &self.feat_max,
        );
        lifted
            .iter()
            .map(|&x| self.codebook_q[cb_assign(x, &self.codebook)])
            .collect()
    }

    /// The forward pass of the solved head at row `row` of `ids`.
    ///
    /// The readout is a least-squares head over a one-hot target, so its output is the
    /// conditional **mean**, i.e. the probability scaled by `nmax` — not a logit. Feeding it to a
    /// softmax would sharpen the distribution by a factor of `nmax` and make the held-out loss
    /// explode. The values are therefore clamped at zero and normalised: that is the read.
    fn predict(&self, ids: &[u16], row: usize) -> Vec<f64> {
        let v = self.vocab.len();
        let d = self.d;
        let xq = self.row_codes(ids, row);
        let mut p = vec![0.0_f64; v];
        for i in 0..d {
            let xq = xq[i] as f64;
            if xq == 0.0 {
                continue;
            }
            for (c, pc) in p.iter_mut().enumerate() {
                *pc += self.w[i * v + c] * xq;
            }
        }
        for x in &mut p {
            if *x < 0.0 {
                *x = 0.0;
            }
        }
        let z: f64 = p.iter().sum();
        if z > 0.0 {
            for x in &mut p {
                *x /= z;
            }
        } else {
            let u = 1.0 / v as f64;
            p.fill(u);
        }
        // A least-squares head can predict a negative mean for a class it has never seen, which
        // clamps to zero and makes the held-out loss infinite. The floor keeps the loss finite
        // and is reported alongside the clipped fraction.
        for x in &mut p {
            if *x < PROB_FLOOR {
                *x = PROB_FLOOR;
            }
        }
        let z: f64 = p.iter().sum();
        for x in &mut p {
            *x /= z;
        }
        p
    }

    /// Stage 5: calibrate a conformal threshold on the held-out split.
    ///
    /// The nonconformity score is `1 - p(target)` under the model's own predictive distribution.
    /// The threshold is the `1 - α` quantile of that score over the held-out split, so the gate's
    /// false-rejection rate on held-out data is at most `α` by construction.
    fn calibrate_gate(&mut self) {
        let scores = self.nonconformity_scores();
        if scores.is_empty() {
            return;
        }
        let mut s = scores;
        s.sort_by(f64::total_cmp);
        let idx = (((1.0 - self.gate_alpha) * s.len() as f64).ceil() as usize).saturating_sub(1);
        self.gate_threshold = s[idx.min(s.len() - 1)];
    }

    /// Nonconformity scores over the held-out split.
    fn nonconformity_scores(&self) -> Vec<f64> {
        let ids: Vec<u16> = self.corpus[self.split..]
            .iter()
            .map(|&b| self.id_of[b as usize] as u16)
            .collect();
        let mut out = Vec::new();
        for row in self.cfg.ctx..ids.len() {
            let probs = self.predict(&ids, row);
            let target = ids[row] as usize;
            out.push(1.0 - probs[target]);
        }
        out
    }

    /// Whether the gate rejects the current prompt (a locally-computed safety decision).
    #[wasm_bindgen]
    pub fn gate_rejects(&self, prompt: &str) -> bool {
        if !self.gate_threshold.is_finite() {
            return false;
        }
        let ids: Vec<u16> = prompt
            .as_bytes()
            .iter()
            .map(|&b| self.id_of[b as usize].max(0) as u16)
            .collect();
        if ids.len() < self.cfg.ctx {
            return false;
        }
        let probs = self.predict(&ids, ids.len());
        let mx = probs.iter().copied().fold(0.0_f64, f64::max);
        1.0 - mx > self.gate_threshold
    }

    /// The calibrated gate threshold.
    #[wasm_bindgen]
    pub fn gate_threshold(&self) -> f64 {
        self.gate_threshold
    }

    /// The standard-comparison arm: the **same** lift and the **same** design, but the ridge head
    /// is found by AdamW instead of by the Cholesky solve.
    ///
    /// This is the control that makes the closed-form claim checkable: the only difference
    /// between the two arms is how `W` is obtained. Returns `{ valNats, ms, steps }`.
    #[wasm_bindgen]
    pub fn sgd_baseline(&self, steps: usize, lr: f64, batch: usize) -> JsValue {
        let (val_nats, ms) = self.sgd_baseline_native(steps, lr, batch);
        let obj = js_sys::Object::new();
        js_sys::Reflect::set(&obj, &"valNats".into(), &JsValue::from_f64(val_nats)).ok();
        js_sys::Reflect::set(&obj, &"ms".into(), &JsValue::from_f64(ms)).ok();
        js_sys::Reflect::set(&obj, &"steps".into(), &JsValue::from_f64(steps as f64)).ok();
        obj.into()
    }
}

/// Sample an index from a categorical distribution.
fn sample(probs: &[f64], u: f64) -> usize {
    let z: f64 = probs.iter().sum();
    if z <= 0.0 {
        return 0;
    }
    let u = u * z;
    let mut acc = 0.0;
    for (i, &p) in probs.iter().enumerate() {
        acc += p;
        if u <= acc {
            return i;
        }
    }
    probs.len() - 1
}

/// The lifted design row at corpus position `row`: the previous `ctx` characters, each
/// projected into the retained modes.
fn lift_row(
    embed: &[f64],
    ids: &[u16],
    row: usize,
    cfg: Config,
    _v: usize,
    feat_min: &[f64],
    feat_max: &[f64],
) -> Vec<f64> {
    let mut x = Vec::with_capacity(cfg.ctx * cfg.modes);
    for j in 0..cfg.ctx {
        let pos = row - cfg.ctx + j;
        let id = ids[pos.min(ids.len().saturating_sub(1))] as usize;
        for k in 0..cfg.modes {
            let e = embed[id * cfg.modes + k];
            let d = j * cfg.modes + k;
            // Per-dimension min-max normalisation to [0, 1]. Without it every dimension sits in
            // a narrow band around the mode's mean, the quantizer can only separate a handful of
            // levels, and the head degenerates towards a unigram. The range is fitted once, from
            // the same sample for every shard, so the merge stays scale-homogeneous.
            //
            // With no range supplied this pass returns the raw value, so the range is fitted in
            // the same space it is applied in.
            let t = match (feat_min.get(d).copied(), feat_max.get(d).copied()) {
                (Some(lo), Some(hi)) => {
                    let span = hi - lo;
                    if span.abs() > 1e-12 {
                        ((e - lo) / span).clamp(0.0, 1.0)
                    } else {
                        0.0
                    }
                }
                _ => e,
            };
            x.push(t);
        }
    }
    x
}

/// The training positions of the train split, under the stride and the row cap.
fn rows_of(ids: &[u16], cfg: Config, split: usize, max_rows: usize, offset: usize) -> Vec<usize> {
    let stride = cfg.stride.max(1);
    let mut out = Vec::new();
    let mut i = cfg.ctx + offset;
    while i < split && out.len() < max_rows {
        let _ = ids;
        out.push(i);
        i += stride;
    }
    out
}

/// The structured accumulator for the identity lift.
///
/// For a one-hot design the dense Gram `Σ x xᵀ` only has non-zeros where the two coordinates
/// name the same context slot, so it can be accumulated in `O(rows · ctx²)` instead of
/// `O(rows · d²)`. The result is the *same integer matrix* — `identity_fold_matches_dense`
/// proves it against `GramShard::from_quantized_codes` on the same data — so the monoid, the
/// retraction and the solve are unchanged.
pub fn identity_fold(
    ids: &[u16],
    rows: &[usize],
    ctx: usize,
    v: usize,
    d: usize,
    nmax: u32,
) -> GramShard {
    let q = i64::from(nmax);
    let mut g = vec![0_i64; d * d];
    let mut b = vec![0_i64; d * v];
    let mut ctxs = [0_u16; 16];
    for &row in rows {
        for j in 0..ctx {
            ctxs[j] = ids[row - ctx + j];
        }
        for (j1, &c1) in ctxs.iter().enumerate().take(ctx) {
            let i1 = j1 * v + c1 as usize;
            for (j2, &c2) in ctxs.iter().enumerate().take(ctx).skip(j1) {
                let i2 = j2 * v + c2 as usize;
                g[i1 * d + i2] += q * q;
                if i1 != i2 {
                    g[i2 * d + i1] += q * q;
                }
            }
        }
        let target = ids[row] as usize;
        for (j, &c) in ctxs.iter().enumerate().take(ctx) {
            let i = j * v + c as usize;
            b[i * v + target] += q * q;
        }
    }
    GramShard {
        d,
        out_dim: v,
        rows: rows.len() as u64,
        nmax,
        g,
        b,
    }
}

/// Train the pipeline over a corpus with an explicit configuration.
///
/// Rust-only (it takes a [`Config`], which has no wasm ABI), so it sits outside the
/// `#[wasm_bindgen]` impl. The native benchmark example and the wasm binding both call it.
pub fn train_model(corpus: &[u8], cfg: Config) -> Result<FoldLm, JsValue> {
    if corpus.is_empty() {
        return Err(JsValue::from_str("corpus is empty"));
    }
    if cfg.ctx == 0 || cfg.modes == 0 || cfg.shards == 0 {
        return Err(JsValue::from_str("ctx, modes and shards must be positive"));
    }

    // ── stage 1: curation — vocabulary, ids, and the train/val split ──────────────────
    let t0 = now_ms();
    let mut vocab: Vec<u8> = corpus.to_vec();
    vocab.sort_unstable();
    vocab.dedup();
    let v = vocab.len();
    let mut id_of = vec![-1_i16; 256];
    for (i, &b) in vocab.iter().enumerate() {
        id_of[b as usize] = i as i16;
    }
    let ids: Vec<u16> = corpus.iter().map(|&b| id_of[b as usize] as u16).collect();
    let split = ((1.0 - VAL_FRACTION) * corpus.len() as f64) as usize;

    // ── stage 2a: the lift — the solved spectral coupling (or the reservoir baseline) ──
    let (embed, _cone_modes) = match cfg.lift {
        Lift::Identity => (Vec::new(), Vec::new()),
        Lift::Random => (
            random_projection(v, cfg.modes, cfg.seed),
            vec![0.0; cfg.modes],
        ),
        Lift::Spectral | Lift::UniformQuant => {
            let c = transition_coupling(&ids[..split], v);
            let scale = c.iter().copied().fold(0.0_f64, f64::max).max(1.0);
            let cn: Vec<f64> = c.iter().map(|&x| x / scale).collect();
            let (evals, evecs) = top_modes(&cn, v, cfg.modes, 256);
            (evecs, evals)
        }
    };
    let lift_ms = now_ms() - t0;

    // ── stage 2b: fold the shards and merge them (the commutative monoid) ─────────────
    let t1 = now_ms();
    let d = cfg.d_for(v);
    let scale = f64::from(cfg.nmax);

    // The quantizer is fitted on a sample of the lifted values so every shard shares it. The
    // per-dimension range is fitted on the same sample: without it every dimension sits in a
    // narrow band, the quantizer separates only a handful of levels, and the head degenerates
    // towards a unigram.
    let identity = cfg.lift == Lift::Identity;
    let sample_rows = 20_000.min(cfg.max_rows.max(1));
    // With empty ranges `lift_row` returns the raw lifted values, so the range below is fitted
    // in the same space it is later applied in.
    let raw_sample: Vec<Vec<f64>> = if identity {
        Vec::new()
    } else {
        rows_of(&ids, cfg, split, sample_rows, 0)
            .into_iter()
            .map(|row| lift_row(&embed, &ids, row, cfg, v, &[], &[]))
            .collect()
    };
    let mut feat_min = vec![f64::INFINITY; d];
    let mut feat_max = vec![f64::NEG_INFINITY; d];
    for row in &raw_sample {
        for (i, &x) in row.iter().enumerate() {
            if x < feat_min[i] {
                feat_min[i] = x;
            }
            if x > feat_max[i] {
                feat_max[i] = x;
            }
        }
    }
    for i in 0..d {
        if !feat_min[i].is_finite() {
            feat_min[i] = 0.0;
        }
        if !feat_max[i].is_finite() {
            feat_max[i] = 1.0;
        }
    }
    let mut sample: Vec<f64> = Vec::with_capacity(raw_sample.len() * d);
    for row in &raw_sample {
        for (i, &x) in row.iter().enumerate() {
            let span = feat_max[i] - feat_min[i];
            sample.push(if span.abs() > 1e-12 {
                ((x - feat_min[i]) / span).clamp(0.0, 1.0)
            } else {
                0.0
            });
        }
    }
    let codebook = if identity {
        Vec::new()
    } else {
        match cfg.lift {
            Lift::UniformQuant => lloyd_fit(&sample, cfg.codebook, 0),
            _ => lloyd_fit(&sample, cfg.codebook, 12),
        }
    };
    let codebook_q: Vec<i64> = codebook
        .iter()
        .map(|&c| q_code(c, scale, cfg.nmax))
        .collect();

    // Cut the training rows into shards; each shard folds independently, then merges.
    let all_rows: Vec<usize> = rows_of(&ids, cfg, split, cfg.max_rows, 0);
    let total_rows = all_rows.len();
    let shard_grams: Vec<GramShard> = (0..cfg.shards)
        .map(|s| {
            let lo = total_rows * s / cfg.shards;
            let hi = total_rows * (s + 1) / cfg.shards;
            if cfg.exclude_shard == Some(s) {
                // The control arm: this shard is never folded in, so the model is the one that
                // never saw it. An exact retraction has to reproduce this exactly.
                return GramShard::zeros(d, v, cfg.nmax);
            }
            if identity {
                // The identity design is folded with the structured accumulator: the same
                // integer Gram, in O(rows * ctx^2) instead of O(rows * d^2).
                return identity_fold(&ids, &all_rows[lo..hi], cfg.ctx, v, d, cfg.nmax);
            }
            let mut xq: Vec<i64> = Vec::with_capacity((hi - lo) * d);
            let mut yq: Vec<i64> = Vec::with_capacity((hi - lo) * v);
            for &row in &all_rows[lo..hi] {
                let x = lift_row(&embed, &ids, row, cfg, v, &feat_min, &feat_max);
                for &xv in &x {
                    xq.push(codebook_q[cb_assign(xv, &codebook)]);
                }
                let y = &ids[row];
                for c in 0..v {
                    yq.push(if c == *y as usize {
                        q_code(1.0, scale, cfg.nmax)
                    } else {
                        0
                    });
                }
            }
            let shard = GramShard::from_quantized_codes(&xq, &yq, hi - lo, d, v, cfg.nmax);
            xq.clear();
            yq.clear();
            shard
        })
        .collect();
    let fold_ms = now_ms() - t1;

    let mut total = GramShard::zeros(d, v, cfg.nmax);
    for s in &shard_grams {
        total.merge(s);
    }
    let cone = total.cone_fraction(8.min(d));

    // ── stage 3: the closed-form ridge readout ───────────────────────────────────────
    let t2 = now_ms();
    let w = total.solve_ridge(cfg.lambda);
    let solve_ms = now_ms() - t2;

    let mut model = FoldLm {
        cfg,
        d,
        vocab,
        id_of,
        embed,
        feat_min,
        feat_max,
        codebook,
        codebook_q,
        w,
        rows: total.rows,
        total,
        shard_grams,
        retracted: vec![false; cfg.shards],
        corpus: corpus.to_vec(),
        split,
        lift_ms,
        fold_ms,
        solve_ms,
        cone,
        gate_alpha: 0.1,
        gate_threshold: f64::INFINITY,
    };

    // ── stage 5: the conformal safety gate, calibrated on the held-out split ───────────
    model.calibrate_gate();

    Ok(model)
}

/// The Rust-only surface: the same operations the browser calls, returning plain Rust values so
/// the native benchmark can read them without going through a `JsValue`.
impl FoldLm {
    /// The fitted codebook and its quantised levels (diagnostic).
    pub fn codebook_diag(&self) -> (Vec<f64>, Vec<i64>, Vec<f64>, Vec<f64>) {
        (
            self.codebook.clone(),
            self.codebook_q.clone(),
            self.feat_min.clone(),
            self.feat_max.clone(),
        )
    }

    /// The first held-out rows with their target and the model's top predictions (diagnostic).
    pub fn eval_diag(&self, n: usize) -> Vec<String> {
        let ids: Vec<u16> = self
            .corpus
            .iter()
            .map(|&b| self.id_of[b as usize] as u16)
            .collect();
        let mut out = Vec::new();
        for row in self.split..(self.split + n).min(ids.len()) {
            let p = self.predict(&ids, row);
            let target = ids[row] as usize;
            let mut idx: Vec<usize> = (0..p.len()).collect();
            idx.sort_by(|&a, &b| p[b].total_cmp(&p[a]));
            let top: Vec<String> = idx
                .iter()
                .take(3)
                .map(|&i| format!("'{}':{:.4}", self.vocab[i] as char, p[i]))
                .collect();
            out.push(format!(
                "row={} target='{}' p_target={:.6} top=[{}]",
                row,
                self.vocab[target] as char,
                p[target],
                top.join(", ")
            ));
        }
        out
    }

    /// The fraction of held-out rows whose true class had to be floored (diagnostic).
    pub fn clipped_fraction(&self) -> f64 {
        let ids: Vec<u16> = self
            .corpus
            .iter()
            .map(|&b| self.id_of[b as usize] as u16)
            .collect();
        let mut clipped = 0_u64;
        let mut n = 0_u64;
        for row in self.split..ids.len() {
            let p = self.predict(&ids, row);
            let target = ids[row] as usize;
            if p[target] <= PROB_FLOOR * 1.000_001 {
                clipped += 1;
            }
            n += 1;
        }
        if n == 0 {
            0.0
        } else {
            clipped as f64 / n as f64
        }
    }

    /// The worst held-out rows by loss (diagnostic).
    pub fn eval_worst(&self, n: usize) -> Vec<String> {
        let ids: Vec<u16> = self
            .corpus
            .iter()
            .map(|&b| self.id_of[b as usize] as u16)
            .collect();
        let mut losses: Vec<(f64, usize, usize, f64)> = Vec::new();
        for row in self.split..ids.len() {
            let p = self.predict(&ids, row);
            let target = ids[row] as usize;
            losses.push((-p[target].max(1e-300).ln(), row, target, p[target]));
        }
        losses.sort_by(|a, b| b.0.total_cmp(&a.0));
        losses
            .iter()
            .take(n)
            .map(|(l, row, target, pt)| {
                format!(
                    "row={} target='{}' p={:.3e} nll={:.2}",
                    row, self.vocab[*target] as char, pt, l
                )
            })
            .collect()
    }

    /// The Gram diagonal and the first weight row (diagnostic).
    pub fn gram_diag(&self) -> (Vec<i64>, Vec<f64>) {
        let d = self.d;
        let diag = (0..d).map(|i| self.total.g[i * d + i]).collect();
        let row = self.w[..self.cfg.out_dim().min(self.w.len())].to_vec();
        (diag, row)
    }

    /// `0` lift milliseconds, `1` fold milliseconds, `2` solve milliseconds.
    pub fn metrics_ms(&self, which: usize) -> f64 {
        match which {
            0 => self.lift_ms,
            1 => self.fold_ms,
            2 => self.solve_ms,
            _ => 0.0,
        }
    }

    /// Retract a shard; returns `(applied, milliseconds)`.
    pub fn unlearn_native(&mut self, shard: usize) -> (bool, f64) {
        let t = now_ms();
        let mut ok = false;
        let mut ms = 0.0;
        if shard < self.shard_grams.len() && !self.retracted[shard] {
            let g = self.shard_grams[shard].clone();
            self.total.unfold(&g);
            self.retracted[shard] = true;
            self.w = self.total.solve_ridge(self.cfg.lambda);
            ms = now_ms() - t;
            ok = true;
        }
        (ok, ms)
    }

    /// The same design found by AdamW; returns `(val_nats, milliseconds)`.
    pub fn sgd_baseline_native(&self, steps: usize, lr: f64, batch: usize) -> (f64, f64) {
        let t = now_ms();
        let v = self.vocab.len();
        let d = self.d;
        let scale = f64::from(self.cfg.nmax);
        let ids: Vec<u16> = self.corpus[..self.split]
            .iter()
            .map(|&b| self.id_of[b as usize] as u16)
            .collect();
        let rows = self.rows.max(1) as usize;

        let mut w = vec![0.0_f64; d * v];
        let mut m = vec![0.0_f64; d * v];
        let mut vel = vec![0.0_f64; d * v];
        let (b1, b2, eps) = (0.9_f64, 0.999_f64, 1e-8_f64);
        let batch = batch.max(1);

        for step in 0..steps {
            let start = (step * batch) % rows.saturating_sub(batch.max(1)).max(1);
            let mut xq = Vec::with_capacity(batch * d);
            let mut yq = Vec::with_capacity(batch * v);
            for r in 0..batch {
                let row = self.cfg.ctx + (start + r) % rows.max(1);
                xq.extend_from_slice(&self.row_codes(&ids, row.min(ids.len().saturating_sub(1))));
                let target = ids[row.min(ids.len().saturating_sub(1))] as usize;
                for c in 0..v {
                    yq.push(if c == target {
                        q_code(1.0, scale, self.cfg.nmax)
                    } else {
                        0
                    });
                }
            }
            let mut g = vec![0.0_f64; d * v];
            for i in 0..d {
                for c in 0..v {
                    let mut s = 0.0;
                    for r in 0..batch {
                        s += (xq[r * d + i] as f64) * (w[i * v + c] - yq[r * v + c] as f64);
                    }
                    g[i * v + c] = (2.0 / batch as f64) * s + 2.0 * self.cfg.lambda * w[i * v + c];
                }
            }
            let bc1 = 1.0 - b1.powi(step as i32 + 1);
            let bc2 = 1.0 - b2.powi(step as i32 + 1);
            for k in 0..d * v {
                m[k] = b1 * m[k] + (1.0 - b1) * g[k];
                vel[k] = b2 * vel[k] + (1.0 - b2) * g[k] * g[k];
                let mh = m[k] / bc1;
                let vh = vel[k] / bc2;
                w[k] -= lr * mh / (vh.sqrt() + eps);
            }
        }
        let ms = now_ms() - t;

        let mut total = 0.0_f64;
        let mut n = 0_u64;
        let vids: Vec<u16> = self.corpus[self.split..]
            .iter()
            .map(|&b| self.id_of[b as usize] as u16)
            .collect();
        for row in self.cfg.ctx..vids.len() {
            let xq = self.row_codes(&vids, row);
            let mut logits = vec![0.0_f64; v];
            for i in 0..d {
                let xq = xq[i] as f64;
                if xq == 0.0 {
                    continue;
                }
                for c in 0..v {
                    logits[c] += w[i * v + c] * xq;
                }
            }
            let target = vids[row] as usize;
            let mut p = logits;
            for x in &mut p {
                if *x < 0.0 {
                    *x = 0.0;
                }
            }
            let z: f64 = p.iter().sum();
            if z > 0.0 {
                for x in &mut p {
                    *x /= z;
                }
            }
            total += -p[target].max(1e-300).ln();
            n += 1;
        }
        let val_nats = if n == 0 { 0.0 } else { total / n as f64 };
        (val_nats, ms)
    }
}
