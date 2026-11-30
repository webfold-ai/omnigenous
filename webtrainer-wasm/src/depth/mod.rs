//! Native host byte-model extension of the small Webtrainer benchmark (item 80).
mod checkpoint;
mod scalar;
use crate::{Lcg, adam::Adam};
use apeiron::{Cell, Sigma, scalar::Ring};
pub use scalar::Work;
use scalar::{Num, Tape};
use std::time::Instant;

pub const WIDTH: usize = 8;
pub const CONTEXT: usize = 2048;
const V: usize = 256;
const SHARED: usize = 2 * WIDTH * V;
const MATRIX: usize = WIDTH * WIDTH;
const GATED: usize = 3 * MATRIX + WIDTH;
type Row<'a> = [Num<'a>; WIDTH];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arm {
    A,
    B,
    C,
    D,
    Attention,
}
impl Arm {
    pub fn name(self) -> &'static str {
        match self {
            Self::A => "A",
            Self::B => "B",
            Self::C => "C",
            Self::D => "D",
            Self::Attention => "attention",
        }
    }
    pub fn parse(s: &str) -> Result<Self, String> {
        [Self::A, Self::B, Self::C, Self::D, Self::Attention]
            .into_iter()
            .find(|a| a.name() == s)
            .ok_or_else(|| format!("unknown arm {s}"))
    }
    pub fn parameters(self) -> usize {
        SHARED
            + match self {
                Self::B => MATRIX,
                Self::D => 2 * GATED,
                Self::Attention => 4 * MATRIX,
                _ => GATED,
            }
    }
    fn visits(self) -> usize {
        if matches!(self, Self::B | Self::C | Self::D) {
            2
        } else {
            1
        }
    }
    fn block(self, visit: usize) -> usize {
        SHARED + if self == Self::D { visit * GATED } else { 0 }
    }
}

fn dot<'a>(x: &Row<'a>, w: &[Num<'a>]) -> Num<'a> {
    x.iter()
        .zip(w)
        .fold(Num::ZERO, |s, (&a, &b)| s.add(a.mul(b)))
}
fn project<'a>(x: &Row<'a>, w: &[Num<'a>]) -> Row<'a> {
    std::array::from_fn(|j| dot(x, &w[j * WIDTH..(j + 1) * WIDTH]))
}
fn softmax_terms<'a>(x: &[Num<'a>]) -> (Num<'a>, Vec<Num<'a>>, Num<'a>) {
    let max = Num::constant(x.iter().map(|a| a.v).fold(f64::NEG_INFINITY, f64::max));
    let terms: Vec<_> = x.iter().map(|a| a.sub(max).exp()).collect();
    let sum = terms.iter().fold(Num::ZERO, |s, &a| s.add(a));
    (max, terms, sum)
}
#[derive(Default, Debug)]
pub struct VisitStats {
    pub count: u64,
    pub gate_sum: f64,
    pub gate_bins: [u64; 10],
    pub delta_squared: f64,
}
struct State<'a> {
    h: Row<'a>,
    previous: Option<u8>,
    kv: Vec<(Row<'a>, Row<'a>)>,
    pos: usize,
}
impl Default for State<'_> {
    fn default() -> Self {
        Self {
            h: [Num::ZERO; WIDTH],
            previous: None,
            kv: Vec::new(),
            pos: 0,
        }
    }
}
impl<'a> State<'a> {
    fn token(
        &mut self,
        arm: Arm,
        w: &[Num<'a>],
        byte: u8,
        mut stats: Option<&mut [VisitStats; 2]>,
    ) {
        assert!(self.pos < CONTEXT);
        let x = std::array::from_fn(|i| {
            let e = w[byte as usize * WIDTH + i];
            self.previous.map_or(e, |p| {
                e.add(w[p as usize * WIDTH + i].mul(Num::constant(0.5)))
            })
        });
        self.previous = Some(byte);
        self.pos += 1;
        if arm == Arm::Attention {
            let m = &w[SHARED..];
            let q = project(&x, m);
            self.kv
                .push((project(&x, &m[MATRIX..]), project(&x, &m[2 * MATRIX..])));
            let scores: Vec<_> = self
                .kv
                .iter()
                .map(|(k, _)| dot(&q, k).mul(Num::constant(0.3535533905932738)))
                .collect();
            let (_, terms, z) = softmax_terms(&scores);
            let inv = z.inv();
            let mut context = [Num::ZERO; WIDTH];
            for ((_, v), term) in self.kv.iter().zip(terms) {
                let prob = term.mul(inv);
                for i in 0..WIDTH {
                    context[i] = context[i].add(prob.mul(v[i]));
                }
            }
            let y = project(&context, &m[3 * MATRIX..]);
            self.h = std::array::from_fn(|i| x[i].add(y[i]));
            return;
        }
        for pass in 0..arm.visits() {
            let w = &w[arm.block(pass)..];
            let cell = project(&x, w);
            let old = self.h;
            let gate = if arm == Arm::B {
                [Num::constant(0.5); WIDTH]
            } else {
                let u = project(&x, &w[MATRIX..]);
                let v = project(&old, &w[2 * MATRIX..]);
                std::array::from_fn(|i| {
                    let t = u[i].add(v[i]).add(w[3 * MATRIX + i]);
                    Num::ONE.add(Num::ZERO.sub(t).exp()).inv()
                })
            };
            for j in (0..WIDTH).step_by(2) {
                let product = Cell::new(cell[j], cell[j + 1])
                    .mul(Sigma::Elliptic, Cell::new(old[j], old[j + 1]));
                for (i, product) in [(j, product.a), (j + 1, product.b)] {
                    let candidate = x[i].add(product).tanh();
                    self.h[i] = old[i].add(gate[i].mul(candidate.sub(old[i])));
                    if let Some(s) = stats.as_deref_mut() {
                        s[pass].count += 1;
                        s[pass].gate_sum += gate[i].v;
                        s[pass].gate_bins[((gate[i].v * 10.) as usize).min(9)] += 1;
                        s[pass].delta_squared += (self.h[i].v - old[i].v).powi(2);
                    }
                }
            }
        }
    }
    fn logits(&self, w: &[Num<'a>]) -> Vec<Num<'a>> {
        w[V * WIDTH..SHARED]
            .chunks_exact(WIDTH)
            .map(|row| dot(&self.h, row))
            .collect()
    }
}
pub struct Model {
    pub arm: Arm,
    weights: Vec<f64>,
    optimizer: Adam,
}
impl Model {
    pub fn new(arm: Arm, seed: u64) -> Self {
        let mut rng = Lcg(seed);
        let mut weights: Vec<_> = (0..arm.parameters()).map(|_| 0.25 * rng.unit()).collect();
        // Identical at initialization, independently stored and updated thereafter.
        if arm == Arm::D {
            weights.copy_within(SHARED..SHARED + GATED, SHARED + GATED);
        }
        Self {
            arm,
            optimizer: Adam::new(weights.len()),
            weights,
        }
    }
    fn leaves<'a>(&self, t: &'a Tape) -> Vec<Num<'a>> {
        self.weights.iter().map(|&x| t.leaf(x)).collect()
    }
    fn loss_gradient(
        &self,
        input: &[u8],
        first_target: usize,
        train: bool,
        stats: &mut [VisitStats; 2],
    ) -> (f64, Vec<f64>, Work) {
        assert!(first_target > 0 && first_target < input.len() && input.len() - 1 <= CONTEXT);
        let tape = Tape::new(train);
        let w = self.leaves(&tape);
        let mut s = State::default();
        let mut loss = Num::ZERO;
        for (i, pair) in input.windows(2).enumerate() {
            s.token(self.arm, &w, pair[0], Some(stats));
            if i + 1 >= first_target {
                let logits = s.logits(&w);
                let (max, _, z) = softmax_terms(&logits);
                loss = loss.add(z.log().add(max).sub(logits[pair[1] as usize]));
            }
        }
        let loss = loss.mul(Num::constant(1. / (input.len() - first_target) as f64));
        assert!(loss.v.is_finite());
        let grad = if train {
            tape.gradient(loss, w.len())
        } else {
            vec![]
        };
        (loss.v, grad, tape.work())
    }
    pub fn fit(
        &mut self,
        input: &[u8],
        first_target: usize,
        stats: &mut [VisitStats; 2],
    ) -> (f64, Work) {
        let (loss, g, mut cost) = self.loss_gradient(input, first_target, true, stats);
        assert!(g.iter().all(|x| x.is_finite()));
        self.optimizer.update(&mut self.weights, &g, 0.003);
        cost.optimizer = 14 * self.weights.len() as u64 + 4;
        (loss, cost)
    }
    pub fn nats(&self, input: &[u8]) -> (f64, Work) {
        let (n, _, c) = self.loss_gradient(input, 1, false, &mut Default::default());
        (n, c)
    }
    pub fn answer(&self, prompt: &[u8], limit: usize) -> Prediction {
        assert!(!prompt.is_empty() && limit > 0 && prompt.len() + limit - 1 <= CONTEXT);
        let tape = Tape::new(false);
        let w = self.leaves(&tape);
        let start = Instant::now();
        let mut s = State::default();
        for &b in prompt {
            s.token(self.arm, &w, b, None);
        }
        let readout = s.h.map(|x| x.v.to_bits());
        let mut logits = s.logits(&w);
        let prefill = start.elapsed().as_nanos();
        let prefill_work = tape.work().forward;
        let mut persistent = Vec::new();
        persistent.extend_from_slice(&(s.pos as u64).to_le_bytes());
        persistent.push(s.previous.unwrap());
        for v in readout {
            persistent.extend_from_slice(&v.to_le_bytes());
        }
        for (k, v) in &s.kv {
            for x in k.iter().chain(v) {
                persistent.extend_from_slice(&x.v.to_le_bytes());
            }
        }
        let persistent_hash = apeiron::crypto::sha256::sha256(&persistent);
        let start = Instant::now();
        let mut bytes = Vec::new();
        for i in 0..limit {
            let mut best = 0;
            for j in 1..V {
                if logits[j].v > logits[best].v {
                    best = j;
                }
            }
            bytes.push(best as u8);
            if (best == 10 && bytes.ends_with(b"\n\n")) || i + 1 == limit {
                break;
            }
            s.token(self.arm, &w, best as u8, None);
            logits = s.logits(&w);
        }
        Prediction {
            bytes,
            readout,
            persistent_hash,
            resident_bytes: std::mem::size_of_val(&s)
                + s.kv.capacity() * std::mem::size_of::<(Row, Row)>(),
            prefill_ns: prefill,
            decode_ns: start.elapsed().as_nanos(),
            prefill_work,
            work: tape.work(),
            state_bytes: 8 * WIDTH + 9,
            kv_bytes: s.kv.len() * 2 * WIDTH * 8,
        }
    }
}
pub struct Prediction {
    pub bytes: Vec<u8>,
    pub persistent_hash: [u8; 32],
    pub resident_bytes: usize,
    pub readout: [u64; WIDTH],
    pub prefill_ns: u128,
    pub decode_ns: u128,
    pub prefill_work: u64,
    pub work: Work,
    pub state_bytes: usize,
    pub kv_bytes: usize,
}

/// Synthetic acceptance gate. Requires a fresh, owned output directory.
pub fn fixture(dir: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
    std::fs::create_dir(dir)?;
    let sample = b"x=1;y=2;?x:1";
    let target = sample.len() - 1;
    let mut c = Model::new(Arm::C, 41);
    let d = Model::new(Arm::D, 41);
    assert_eq!(Arm::C.block(0), Arm::C.block(1));
    assert!(Arm::D.block(0) + GATED <= Arm::D.block(1));
    let (lc, gc, _) = c.loss_gradient(sample, target, true, &mut Default::default());
    let (ld, gd, _) = d.loss_gradient(sample, target, true, &mut Default::default());
    assert_eq!(lc, ld);
    for visit in 0..2 {
        let block = &gd[Arm::D.block(visit)..Arm::D.block(visit) + GATED];
        assert!(block[..MATRIX].iter().any(|v| v.abs() > 1e-12));
        assert!(block[MATRIX..].iter().any(|v| v.abs() > 1e-12));
    }
    for i in 0..GATED {
        assert!((gc[SHARED + i] - gd[SHARED + i] - gd[SHARED + GATED + i]).abs() < 1e-10);
    }
    // Largest analytic derivative in each parameter group versus central differences.
    for (lo, hi) in [
        (0, V * WIDTH),
        (V * WIDTH, SHARED),
        (SHARED, SHARED + MATRIX),
        (SHARED + MATRIX, SHARED + GATED),
    ] {
        let i = (lo..hi)
            .max_by(|&i, &j| gc[i].abs().total_cmp(&gc[j].abs()))
            .unwrap();
        let x = c.weights[i];
        c.weights[i] = x + 1e-5;
        let plus = c
            .loss_gradient(sample, target, false, &mut Default::default())
            .0;
        c.weights[i] = x - 1e-5;
        let minus = c
            .loss_gradient(sample, target, false, &mut Default::default())
            .0;
        c.weights[i] = x;
        assert!(((plus - minus) / 2e-5 - gc[i]).abs() < 1e-7);
    }
    fn trace(m: &Model, seq: &[u8]) -> Vec<Vec<f64>> {
        let t = Tape::new(false);
        let w = m.leaves(&t);
        let mut s = State::default();
        seq.iter()
            .map(|&b| {
                s.token(m.arm, &w, b, None);
                s.logits(&w).iter().map(|v| v.v).collect()
            })
            .collect()
    }
    // Hand-computable anchor, independent of the native loop and checkpoint reader.
    for (arm, mix) in [(Arm::A, 0.5), (Arm::C, 0.75)] {
        let mut m = Model::new(arm, 41);
        m.weights.fill(0.);
        m.weights[b'x' as usize * WIDTH] = 0.25;
        m.weights[V * WIDTH] = 1.;
        let out = trace(&m, b"x");
        assert!((out[0][0] - mix * 0.25_f64.tanh()).abs() < 1e-15);
        assert!(out[0][1..].iter().all(|x| *x == 0.));
    }
    for arm in [Arm::A, Arm::B, Arm::C, Arm::D, Arm::Attention] {
        let mut m = Model::new(arm, 41);
        let before = trace(&m, sample);
        m.fit(sample, target, &mut Default::default());
        let after = trace(&m, sample);
        assert_ne!(before, after);
        if arm == Arm::D {
            assert_ne!(
                m.weights[SHARED..SHARED + GATED],
                m.weights[SHARED + GATED..]
            );
        }
        let file = dir.join(format!("{}.seed", arm.name()));
        m.save(&file)?;
        let replay = Model::load(&file, arm)?;
        assert_eq!(trace(&replay, sample), after);
        let mut changed = sample.to_vec();
        changed[target] ^= 1;
        assert_eq!(trace(&replay, &changed)[..target], after[..target]);
        for end in 1..=sample.len() {
            assert_eq!(
                trace(&replay, &sample[..end]).last().unwrap(),
                &after[end - 1]
            );
        }
        // Native greedy cached generation agrees with separate full-prefix replay.
        let greedy = replay.answer(&sample[..target], 4);
        let mut prefix = sample[..target].to_vec();
        let tape = Tape::new(false);
        let weights = replay.leaves(&tape);
        let mut cache = State::default();
        for &byte in &prefix {
            cache.token(arm, &weights, byte, None);
        }
        for byte in greedy.bytes {
            let z = trace(&replay, &prefix).pop().unwrap();
            assert_eq!(
                cache
                    .logits(&weights)
                    .iter()
                    .map(|z| z.v)
                    .collect::<Vec<_>>(),
                z
            );
            let winner = (0..V).rev().max_by(|&i, &j| z[i].total_cmp(&z[j])).unwrap();
            assert_eq!(byte as usize, winner);
            prefix.push(byte);
            cache.token(arm, &weights, byte, None);
        }
        println!(
            "fixture\t{}\t{} parameters\tpass",
            arm.name(),
            arm.parameters()
        );
    }
    Ok(())
}
