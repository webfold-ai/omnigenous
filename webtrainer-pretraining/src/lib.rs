//! Bounded single-rank native self-supervised training. The mathematical operators are
//! Apeiron/Nous's Q32 dense adjoints and GEMM, and Omnigenous's exact GramShard probe.
//! See PORT.md for upstream objective provenance, validation and unimplemented methods.
#![forbid(unsafe_code)]
use apeiron::crypto::sha256::sha256;
use nous::learn::{
    grad::dense::{linear_bwd_input, linear_bwd_weight, linear_fwd},
    solve::{
        gemm::{gemm_nn, gemm_nt},
        q32::{from_grid, round_q32_even, to_grid},
    },
};
use std::{collections::HashSet, fs, io::Write, path::Path};
use webtrainer_core::GramShard;

pub type Res<T> = Result<T, String>;
const MAGIC: &[u8; 8] = b"WFPRE001";
const LEJEPA_MAGIC: &[u8; 8] = b"WFPRE002";
pub mod lejepa;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Objective {
    SimClr,
    LeJepa,
}
const MAX_DATA: usize = 16 * 1024 * 1024;
const MAX_ROWS: usize = 65_536;
const MAX_DIM: usize = 256;
const MAX_BATCH: usize = 256;
const MAX_STEPS: u64 = 1_000_000;
const MAX_PARAMETER: f64 = 16.0;
const LOGIT_TILE: usize = 32;
fn err(s: &str) -> String {
    s.into()
}
fn q(x: f64) -> Res<i64> {
    to_grid(x, MAX_PARAMETER).ok_or_else(|| err("nonfinite or out-of-range grid value"))
}
fn checked_size(a: usize, b: usize) -> Res<usize> {
    a.checked_mul(b).ok_or_else(|| err("shape overflow"))
}
fn derror<T, E: std::fmt::Debug>(x: Result<T, E>) -> Res<T> {
    x.map_err(|e| format!("Nous refused operation: {e:?}"))
}
#[derive(Clone, Debug)]
struct Sample {
    train: bool,
    class: usize,
    a: Vec<i64>,
    b: Vec<i64>,
}
#[derive(Clone, Debug)]
pub struct Data {
    input: usize,
    rows: Vec<Sample>,
    digest: [u8; 32],
}
impl Data {
    /// UTF-8 TSV: ID<TAB>train|eval<TAB>class<TAB>comma-separated view A<TAB>view B.
    /// Both views are supplied explicitly. No implicit label use in training.
    pub fn parse(bytes: &[u8]) -> Res<Self> {
        if bytes.len() > MAX_DATA {
            return Err(err("input too large"));
        }
        let t = std::str::from_utf8(bytes).map_err(|_| err("dataset must be UTF-8"))?;
        let mut rows = Vec::new();
        let mut ids = HashSet::new();
        let mut input = 0;
        for line in t.lines() {
            let f = line.split('\t').collect::<Vec<_>>();
            if f.len() != 5
                || rows.len() >= MAX_ROWS
                || f[0].is_empty()
                || f[0].len() > 128
                || !f[0]
                    .bytes()
                    .all(|c| c.is_ascii_alphanumeric() || b"_-".contains(&c))
                || !ids.insert(f[0])
            {
                return Err(err("invalid/duplicate sample ID or row shape"));
            }
            let train = match f[1] {
                "train" => true,
                "eval" => false,
                _ => return Err(err("invalid split")),
            };
            let class = f[2].parse::<usize>().map_err(|_| err("invalid class"))?;
            if class >= 64 {
                return Err(err("class outside 0..64"));
            }
            let vec = |s: &str| -> Res<Vec<i64>> {
                let mut v = Vec::new();
                for x in s.split(',') {
                    if v.len() >= MAX_DIM {
                        return Err(err("too many features"));
                    }
                    v.push(q(x.parse::<f64>().map_err(|_| err("invalid feature"))?)?)
                }
                Ok(v)
            };
            let a = vec(f[3])?;
            let b = vec(f[4])?;
            if input == 0 {
                input = a.len()
            }
            if input == 0 || a.len() != input || b.len() != input {
                return Err(err("inconsistent view width"));
            }
            rows.push(Sample { train, class, a, b });
        }
        if rows.iter().filter(|x| x.train).count() < 2 || !rows.iter().any(|x| !x.train) {
            return Err(err("need train and independent eval rows"));
        }
        Ok(Self {
            input,
            rows,
            digest: sha256(bytes),
        })
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub hidden: usize,
    pub projection: usize,
    pub batch: usize,
    pub seed: u64,
    pub lr: i64,
    pub temperature: i64,
}
impl Config {
    pub fn new(
        hidden: usize,
        projection: usize,
        batch: usize,
        seed: u64,
        lr: f64,
        temp: f64,
    ) -> Res<Self> {
        let c = Self {
            hidden,
            projection,
            batch,
            seed,
            lr: q(lr)?,
            temperature: q(temp)?,
        };
        c.validate()?;
        Ok(c)
    }
    fn validate(self) -> Res<()> {
        if !(2..=MAX_DIM).contains(&self.hidden)
            || !(2..=MAX_DIM).contains(&self.projection)
            || !(2..=MAX_BATCH).contains(&self.batch)
            || !(0.000001..=1.0).contains(&from_grid(self.lr))
            || !(0.03..=4.0).contains(&from_grid(self.temperature))
        {
            return Err(err("invalid config bounds"));
        }
        Ok(())
    }
}
fn random(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}
fn unit(s: &mut u64) -> f64 {
    ((random(s) >> 11) as f64) / (1u64 << 53) as f64
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct State {
    pub cfg: Config,
    pub objective: Objective,
    pub input: usize,
    pub step: u64,
    pub digest: [u8; 32],
    pub w1: Vec<i64>,
    pub w2: Vec<i64>,
}
impl State {
    pub fn init(data: &Data, cfg: Config) -> Res<Self> {
        Self::init_with_objective(data, cfg, Objective::SimClr)
    }
    pub fn init_with_objective(data: &Data, cfg: Config, objective: Objective) -> Res<Self> {
        cfg.validate()?;
        if data.rows.iter().filter(|x| x.train).count() < cfg.batch {
            return Err(err("batch exceeds train data"));
        }
        let mut s = cfg.seed;
        let init = |n: usize, i: usize, s: &mut u64| -> Res<Vec<i64>> {
            (0..n)
                .map(|_| q((unit(s) * 2. - 1.) / (i as f64).sqrt()))
                .collect()
        };
        Ok(Self {
            cfg,
            objective,
            input: data.input,
            step: 0,
            digest: data.digest,
            w1: init(checked_size(cfg.hidden, data.input)?, data.input, &mut s)?,
            w2: init(
                checked_size(cfg.projection, cfg.hidden)?,
                cfg.hidden,
                &mut s,
            )?,
        })
    }
    fn validate(&self, data: &Data) -> Res<()> {
        self.cfg.validate()?;
        if self.input != data.input
            || self.digest != data.digest
            || self.step > MAX_STEPS
            || self.w1.len() != checked_size(self.cfg.hidden, self.input)?
            || self.w2.len() != checked_size(self.cfg.projection, self.cfg.hidden)?
            || self
                .w1
                .iter()
                .chain(&self.w2)
                .any(|v| from_grid(*v).abs() > MAX_PARAMETER)
            || data.rows.iter().filter(|x| x.train).count() < self.cfg.batch
        {
            return Err(err("checkpoint/data/config mismatch"));
        }
        Ok(())
    }
    fn encode(&self, x: &[i64], n: usize) -> Res<Vec<i64>> {
        let h = derror(linear_fwd(x, &self.w1, n, self.input, self.cfg.hidden))?;
        h.into_iter().map(|v| q(from_grid(v).tanh())).collect()
    }
    fn batch_indices(&self, data: &Data) -> Vec<usize> {
        let mut a = data
            .rows
            .iter()
            .enumerate()
            .filter(|(_, x)| x.train)
            .map(|(i, _)| i)
            .collect::<Vec<_>>();
        let batches = a.len() / self.cfg.batch;
        let epoch = self.step / batches as u64;
        let slot = (self.step % batches as u64) as usize;
        let mut seed = self.cfg.seed ^ epoch.wrapping_mul(0x517cc1b727220a95);
        for i in (1..a.len()).rev() {
            let j = (random(&mut seed) % (i + 1) as u64) as usize;
            a.swap(i, j)
        }
        a[slot * self.cfg.batch..(slot + 1) * self.cfg.batch].to_vec()
    }
    /// Train one batch transactionally: both gradients use the original weights. No labels enter.
    pub fn train_step(&mut self, data: &Data) -> Res<f64> {
        self.validate(data)?;
        if self.step >= MAX_STEPS {
            return Err(err("step limit"));
        }
        let idx = self.batch_indices(data);
        let n = idx.len() * 2;
        let mut x = Vec::with_capacity(n * self.input);
        for v in [false, true] {
            for &j in &idx {
                x.extend_from_slice(if v { &data.rows[j].b } else { &data.rows[j].a })
            }
        }
        let h = self.encode(&x, n)?;
        let z = derror(linear_fwd(
            &h,
            &self.w2,
            n,
            self.cfg.hidden,
            self.cfg.projection,
        ))?;
        let (loss, dz) = match self.objective {
            Objective::SimClr => ntxent_cached(
                &z,
                idx.len(),
                self.cfg.projection,
                from_grid(self.cfg.temperature),
            )?,
            Objective::LeJepa => {
                let axes = lejepa::directions(
                    self.cfg.projection,
                    lejepa::SLICES,
                    self.cfg.seed,
                    self.step,
                )?;
                let (terms, grad) =
                    lejepa::objective(&z, 2, idx.len(), self.cfg.projection, 1, &axes)?;
                (terms.total, grad)
            }
        };
        let dw2 = derror(linear_bwd_weight(
            &dz,
            &h,
            n,
            self.cfg.hidden,
            self.cfg.projection,
        ))?;
        let dh = derror(linear_bwd_input(
            &dz,
            &self.w2,
            n,
            self.cfg.hidden,
            self.cfg.projection,
        ))?;
        let da = dh
            .iter()
            .zip(&h)
            .map(|(&d, &h)| {
                let a = from_grid(h);
                q(from_grid(d) * (1. - a * a))
            })
            .collect::<Res<Vec<_>>>()?;
        let dw1 = derror(linear_bwd_weight(&da, &x, n, self.input, self.cfg.hidden))?;
        let update = |p: &[i64], g: &[i64]| -> Res<Vec<i64>> {
            p.iter()
                .zip(g)
                .map(|(&p, &g)| {
                    let delta = derror(round_q32_even(i128::from(g) * i128::from(self.cfg.lr)))?;
                    let v = p.checked_sub(delta).ok_or_else(|| err("weight overflow"))?;
                    if from_grid(v).abs() > MAX_PARAMETER {
                        return Err(err("weight outside admitted bound"));
                    }
                    Ok(v)
                })
                .collect()
        };
        let w1 = update(&self.w1, &dw1)?;
        let w2 = update(&self.w2, &dw2)?;
        self.w1 = w1;
        self.w2 = w2;
        self.step += 1;
        Ok(loss)
    }
    /// Eval-only closed-form linear probe over encoder features; fit only on the train split.
    /// Uses Omnigenous GramShard's quantized sharded accumulation and ridge inverse, not backprop.
    pub fn probe(&self, data: &Data) -> Res<(usize, usize)> {
        self.validate(data)?;
        let classes = data
            .rows
            .iter()
            .map(|r| r.class)
            .max()
            .ok_or_else(|| err("empty data"))?
            + 1;
        let k = self.cfg.hidden + 1;
        let mut x = Vec::new();
        let mut y = Vec::new();
        let mut trained = HashSet::new();
        for r in data.rows.iter().filter(|r| r.train) {
            trained.insert(r.class);
            let h = self.encode(&r.a, 1)?;
            x.extend(h.into_iter().map(|a| (from_grid(a) * 64.).round() as i64));
            x.push(64);
            for c in 0..classes {
                y.push(if c == r.class { 64 } else { 0 })
            }
        }
        let n = x.len() / k;
        if n > 4096 || k > 257 || classes > 64 {
            return Err(err("probe admission bound"));
        }
        // nmax=127 integer grid; every design code is in [-64,64]. Bounds avoid owner GramShard panics.
        let gram = GramShard::from_quantized_codes_sharded(&x, &y, n, k, classes, 127, 4);
        let w = gram.solve_ridge(1.0);
        if w.len() != k * classes || w.iter().any(|v| !v.is_finite()) || w.iter().all(|&v| v == 0.)
        {
            return Err(err("probe solve refused"));
        }
        let mut hit = 0;
        let mut total = 0;
        for r in data.rows.iter().filter(|r| !r.train) {
            if !trained.contains(&r.class) {
                return Err(err("eval class absent in train"));
            }
            let h = self.encode(&r.a, 1)?;
            let h = h
                .iter()
                .map(|&a| (from_grid(a) * 64.).round() / 64.)
                .chain([1.])
                .collect::<Vec<_>>();
            let mut best = 0;
            let mut b = f64::NEG_INFINITY;
            for c in 0..classes {
                let z = h
                    .iter()
                    .enumerate()
                    .map(|(i, v)| v * w[i * classes + c])
                    .sum::<f64>();
                if z > b {
                    b = z;
                    best = c
                }
            }
            hit += usize::from(best == r.class);
            total += 1
        }
        Ok((hit, total))
    }
    pub fn bytes(&self) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend(match self.objective {
            Objective::SimClr => MAGIC,
            Objective::LeJepa => LEJEPA_MAGIC,
        });
        for v in [
            self.input as u64,
            self.cfg.hidden as u64,
            self.cfg.projection as u64,
            self.cfg.batch as u64,
            self.cfg.seed,
            self.cfg.lr as u64,
            self.cfg.temperature as u64,
            self.step,
        ] {
            b.extend(v.to_le_bytes())
        }
        b.extend(self.digest);
        for &v in self.w1.iter().chain(&self.w2) {
            b.extend(v.to_le_bytes())
        }
        let h = sha256(&b);
        b.extend(h);
        b
    }
    pub fn from_bytes(b: &[u8], data: &Data) -> Res<Self> {
        if b.len() < 136 || (&b[..8] != MAGIC && &b[..8] != LEJEPA_MAGIC) || b.len() % 8 != 0 {
            return Err(err("invalid checkpoint envelope"));
        }
        let end = b.len() - 32;
        if sha256(&b[..end]) != b[end..] {
            return Err(err("checkpoint digest mismatch"));
        }
        let word = |i: usize| {
            u64::from_le_bytes(b[8 + 8 * i..16 + 8 * i].try_into().expect("fixed header"))
        };
        let input = usize::try_from(word(0)).map_err(|_| err("dimension"))?;
        let cfg = Config {
            hidden: usize::try_from(word(1)).map_err(|_| err("dimension"))?,
            projection: usize::try_from(word(2)).map_err(|_| err("dimension"))?,
            batch: usize::try_from(word(3)).map_err(|_| err("dimension"))?,
            seed: word(4),
            lr: word(5) as i64,
            temperature: word(6) as i64,
        };
        cfg.validate()?;
        if input == 0 || input > MAX_DIM {
            return Err(err("invalid input width"));
        }
        let a = checked_size(input, cfg.hidden)?;
        let c = checked_size(cfg.hidden, cfg.projection)?;
        if end != 104 + (a + c) * 8 {
            return Err(err("checkpoint size mismatch"));
        }
        let digest = b[72..104].try_into().expect("fixed header");
        let weights = b[104..end]
            .chunks_exact(8)
            .map(|v| i64::from_le_bytes(v.try_into().expect("word")))
            .collect::<Vec<_>>();
        let s = Self {
            cfg,
            objective: if &b[..8] == MAGIC {
                Objective::SimClr
            } else {
                Objective::LeJepa
            },
            input,
            step: word(7),
            digest,
            w1: weights[..a].to_vec(),
            w2: weights[a..].to_vec(),
        };
        s.validate(data)?;
        Ok(s)
    }
    pub fn save(&self, path: &Path) -> Res<()> {
        let dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let name = path
            .file_name()
            .ok_or_else(|| err("checkpoint filename required"))?;
        let tmp = dir.join(format!(
            ".{}.tmp-{}",
            name.to_string_lossy(),
            std::process::id()
        ));
        let mut f = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)
            .map_err(|e| e.to_string())?;
        let outcome = (|| -> std::io::Result<()> {
            f.write_all(&self.bytes())?;
            f.sync_all()?;
            fs::rename(&tmp, path)?;
            fs::File::open(dir)?.sync_all()
        })();
        if outcome.is_err() {
            let _ = fs::remove_file(&tmp);
        }
        outcome.map_err(|e| e.to_string())
    }
}
/// Upstream NTXEnt single-rank paired objective: [A;B], positive i+N mod 2N,
/// self-mask only. Tiled actual Nous GEMM computes cosine score products, no 2N²
/// permanent similarity or mask. Candidate and anchor gradients are both accumulated.
pub fn ntxent(z: &[i64], batch: usize, d: usize, temp: f64) -> Res<(f64, Vec<i64>)> {
    let (p, norms) = normalized(z, batch, d, temp)?;
    let n = 2 * batch;
    let mut g = vec![0.; z.len()];
    let mut loss = 0.;
    let mut score = vec![0.; n];
    for start in (0..n).step_by(LOGIT_TILE) {
        let end = (start + LOGIT_TILE).min(n);
        let tile = derror(gemm_nt(&p[start * d..end * d], &p, end - start, d, n))?;
        for i in start..end {
            let positive = (i + batch) % n;
            let row = &tile[(i - start) * n..(i - start + 1) * n];
            let max = row
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, v)| from_grid(*v) / temp)
                .fold(f64::NEG_INFINITY, f64::max);
            let mut denom = 0.;
            for j in 0..n {
                score[j] = if j == i {
                    0.
                } else {
                    (from_grid(row[j]) / temp - max).exp()
                };
                denom += score[j]
            }
            loss += max + denom.ln() - from_grid(row[positive]) / temp;
            for j in 0..n {
                if j == i {
                    continue;
                }
                let a =
                    (score[j] / denom - (if j == positive { 1. } else { 0. })) / (temp * n as f64);
                for k in 0..d {
                    g[i * d + k] += a * from_grid(p[j * d + k]);
                    g[j * d + k] += a * from_grid(p[i * d + k]);
                }
            }
        }
    }
    let mut out = Vec::with_capacity(z.len());
    for i in 0..n {
        let dot = (0..d)
            .map(|k| g[i * d + k] * from_grid(p[i * d + k]))
            .sum::<f64>();
        for k in 0..d {
            out.push(q((g[i * d + k] - dot * from_grid(p[i * d + k])) / norms[i])?)
        }
    }
    Ok((loss / n as f64, out))
}
/// Exact candidate: convert the single authoritative normalized grid once for f64
/// adjoint reuse, avoiding repeated Q32 conversion and aliasing in the pair loop.
pub fn ntxent_cached(z: &[i64], batch: usize, d: usize, temp: f64) -> Res<(f64, Vec<i64>)> {
    let (p, norms) = normalized(z, batch, d, temp)?;
    let n = 2 * batch;
    let pf = p.iter().map(|&v| from_grid(v)).collect::<Vec<_>>();
    let mut g = vec![0.; z.len()];
    let mut loss = 0.;
    let mut score = vec![0.; n];
    for start in (0..n).step_by(LOGIT_TILE) {
        let end = (start + LOGIT_TILE).min(n);
        let tile = derror(gemm_nt(&p[start * d..end * d], &p, end - start, d, n))?;
        for i in start..end {
            let positive = (i + batch) % n;
            let row = &tile[(i - start) * n..(i - start + 1) * n];
            let max = row
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, v)| from_grid(*v) / temp)
                .fold(f64::NEG_INFINITY, f64::max);
            let mut denom = 0.;
            for j in 0..n {
                score[j] = if j == i {
                    0.
                } else {
                    (from_grid(row[j]) / temp - max).exp()
                };
                denom += score[j]
            }
            loss += max + denom.ln() - from_grid(row[positive]) / temp;
            for j in 0..n {
                if j == i {
                    continue;
                }
                let a =
                    (score[j] / denom - (if j == positive { 1. } else { 0. })) / (temp * n as f64);
                // Disjoint rows allow the compiler to vectorize both additions;
                // preserve each coordinate's original pair accumulation order.
                let (gi, gj) = if i < j {
                    let (lo, hi) = g.split_at_mut(j * d);
                    (&mut lo[i * d..(i + 1) * d], &mut hi[..d])
                } else {
                    let (lo, hi) = g.split_at_mut(i * d);
                    (&mut hi[..d], &mut lo[j * d..(j + 1) * d])
                };
                for (dst, &v) in gi.iter_mut().zip(&pf[j * d..(j + 1) * d]) {
                    *dst += a * v;
                }
                for (dst, &v) in gj.iter_mut().zip(&pf[i * d..(i + 1) * d]) {
                    *dst += a * v;
                }
            }
        }
    }
    let mut out = Vec::with_capacity(z.len());
    for i in 0..n {
        let dot = (0..d).map(|k| g[i * d + k] * pf[i * d + k]).sum::<f64>();
        for k in 0..d {
            out.push(q((g[i * d + k] - dot * pf[i * d + k]) / norms[i])?)
        }
    }
    Ok((loss / n as f64, out))
}
fn normalized(z: &[i64], batch: usize, d: usize, temp: f64) -> Res<(Vec<i64>, Vec<f64>)> {
    if !(2..=MAX_BATCH).contains(&batch)
        || !(2..=MAX_DIM).contains(&d)
        || !(0.03..=4.).contains(&temp)
        || z.len() != 2 * batch * d
    {
        return Err(err("invalid NTXent shape"));
    }
    let n = 2 * batch;
    let mut norms = Vec::with_capacity(n);
    let mut p = Vec::with_capacity(z.len());
    for r in z.chunks_exact(d) {
        let s = r.iter().map(|&v| from_grid(v).powi(2)).sum::<f64>().sqrt();
        if !s.is_finite() || s < 1e-12 {
            return Err(err("degenerate embedding norm"));
        }
        norms.push(s);
        for &v in r {
            p.push(q(from_grid(v) / s)?);
        }
    }
    Ok((p, norms))
}
/// Explicit bounded second-pass matrix adjoint. Same objective, but coefficient gradients
/// cross one additional Q32.32 boundary before contraction. This is not byte-equivalent
/// to the scalar f64 adjoint and does not replace its default/checkpoint semantics.
pub fn ntxent_matrix(z: &[i64], batch: usize, d: usize, temp: f64) -> Res<(f64, Vec<i64>)> {
    let (p, norms) = normalized(z, batch, d, temp)?;
    let n = 2 * batch;
    let mut maxes = vec![0.; n];
    let mut sums = vec![0.; n];
    let mut loss = 0.;
    for start in (0..n).step_by(LOGIT_TILE) {
        let end = (start + LOGIT_TILE).min(n);
        let tile = derror(gemm_nt(&p[start * d..end * d], &p, end - start, d, n))?;
        for i in start..end {
            let row = &tile[(i - start) * n..(i - start + 1) * n];
            let max = row
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, v)| from_grid(*v) / temp)
                .fold(f64::NEG_INFINITY, f64::max);
            let sum = row
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, v)| (from_grid(*v) / temp - max).exp())
                .sum::<f64>();
            maxes[i] = max;
            sums[i] = sum;
            loss += max + sum.ln() - from_grid(row[(i + batch) % n]) / temp;
        }
    }
    let mut out = Vec::with_capacity(z.len());
    for start in (0..n).step_by(LOGIT_TILE) {
        let end = (start + LOGIT_TILE).min(n);
        let tile = derror(gemm_nt(&p[start * d..end * d], &p, end - start, d, n))?;
        let mut a = Vec::with_capacity((end - start) * n);
        // dL/dP=(A+A^T)P. Cosine logits are symmetric. Reuse the two row
        // normalizers; no candidate-gradient scatter and no permanent dense score matrix.
        for i in start..end {
            for j in 0..n {
                if j == i {
                    a.push(0);
                    continue;
                }
                let logit = from_grid(tile[(i - start) * n + j]) / temp;
                let c = ((logit - maxes[i]).exp() / sums[i] + (logit - maxes[j]).exp() / sums[j]
                    - (if j == (i + batch) % n { 2. } else { 0. }))
                    / (temp * n as f64);
                a.push(q(c)?);
            }
        }
        let g = derror(gemm_nn(&a, &p, end - start, n, d))?;
        for i in start..end {
            let row = &g[(i - start) * d..(i - start + 1) * d];
            let dot = (0..d)
                .map(|k| from_grid(row[k]) * from_grid(p[i * d + k]))
                .sum::<f64>();
            for k in 0..d {
                out.push(q(
                    (from_grid(row[k]) - dot * from_grid(p[i * d + k])) / norms[i]
                )?)
            }
        }
    }
    Ok((loss / n as f64, out))
}

/// Independent reproducible synthetic paired features (not an image or benchmark dataset).
pub fn fixture() -> String {
    let mut s = 20261228;
    let mut out = String::new();
    for i in 0..96 {
        let split = if i < 64 { "train" } else { "eval" };
        let c = i % 4;
        let base = (0..8)
            .map(|k| (if k == c { 1. } else { 0. }) + (unit(&mut s) - 0.5) * 0.4)
            .collect::<Vec<_>>();
        let a = base
            .iter()
            .map(|v| format!("{:.8}", v + (unit(&mut s) - 0.5) * 0.2))
            .collect::<Vec<_>>()
            .join(",");
        let b = base
            .iter()
            .map(|v| format!("{:.8}", v + (unit(&mut s) - 0.5) * 0.2))
            .collect::<Vec<_>>()
            .join(",");
        out.push_str(&format!("sample-{i}\t{split}\t{c}\t{a}\t{b}\n"));
    }
    out
}
