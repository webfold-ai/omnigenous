//! BANKING77 as a fold: 77 intents, one Gram, one Cholesky — the same read `/v1/systemone` does
//! per question, with the intent set as the criteria.
//!
//! ```sh
//! cargo run --release --example banking77_fold -- <banking77_train.tsv> <banking77_test.tsv>
//! ```
//!
//! Compare against the Jev Decision Index's own number for this benchmark (macro-F1 = 0.7994 for
//! Jev 1.14, `data/index.json` benchmark 4) — same public dataset, same metric. Nothing here is a
//! task format: the lift is `decider::lift_i8`, the statistic is `G = XᵀX` folded once, the read is
//! `(Ḡ+λI)W = XᵀY` in Q32.32, and the answer is the argmax over the criteria.

use apeiron::learn::solve::chol::chol_solve;
use apeiron::learn::syrk_i8::syrk_fold;
use std::collections::HashMap;
use std::time::Instant;

const Q32: f64 = 4_294_967_296.0;

fn load(path: &str) -> Vec<(String, String)> {
    std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("read {path}: {e}"))
        .lines()
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| {
            let (t, y) = l.split_once('\t')?;
            Some((t.to_string(), y.to_string()))
        })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (train_path, test_path) = match args.as_slice() {
        [a, b] => (a.clone(), b.clone()),
        _ => panic!("usage: banking77_fold <train.tsv> <test.tsv>"),
    };
    let train = load(&train_path);
    let test = load(&test_path);

    let mut classes: Vec<String> = train.iter().map(|r| r.1.clone()).collect();
    classes.sort();
    classes.dedup();
    let index: HashMap<&str, usize> = classes
        .iter()
        .enumerate()
        .map(|(i, c)| (c.as_str(), i))
        .collect();
    let k = classes.len();

    // The lift: the decider's own `lift_i8` shape (word unigram 1.0, bigram 0.75, byte 4-gram 0.35,
    // signed FNV buckets, unit norm × 96 → i8) at a width `H`. 56 buckets cannot express 77 intents,
    // so width is swept: capacity is a measurement (`REG-3`), not a claim.

    let mut g_all: Vec<i64> = Vec::new();
    let _ = g_all.drain(..);
    for h in [128usize, 256, 512, 1024] {
        let t0 = Instant::now();
        let rows = train.len();
        let mut x: Vec<i8> = Vec::with_capacity(rows * h);
        let mut xty = vec![0_i64; h * k];
        for (t, y) in &train {
            let phi = lift(t, h);
            x.extend_from_slice(&phi);
            let c = index[y.as_str()];
            for (j, &v) in phi.iter().enumerate() {
                xty[j * k + c] += i64::from(v) * 127;
            }
        }
        let g = syrk_fold(vec![0_i64; h * h], &x, rows, h).expect("syrk_fold");
        let scale = (rows as f64) * (127.0 * 127.0);
        let lambda = 1.0_f64;
        let mut a = vec![0_i64; h * h];
        for (i, v) in g.iter().enumerate() {
            a[i] = (((*v as f64) / scale) * Q32).round() as i64;
        }
        let lam = (lambda * Q32).round() as i64;
        for i in 0..h {
            a[i * h + i] = a[i * h + i].saturating_add(lam);
        }
        let b: Vec<i64> = xty
            .iter()
            .map(|v| (((*v as f64) / scale) * Q32).round() as i64)
            .collect();
        let solved = chol_solve(&a, &b, h, k).expect("chol_solve");
        let fit_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let mut w = vec![vec![0.0_f64; h]; k];
        for (c, wrow) in w.iter_mut().enumerate() {
            for (j, wcj) in wrow.iter_mut().enumerate() {
                *wcj = (solved.x[j * k + c] as f64) / Q32;
            }
        }

        let t1 = Instant::now();
        let mut hits = 0usize;
        let mut pred_count = vec![0usize; k];
        let mut true_count = vec![0usize; k];
        let mut tp = vec![0usize; k];
        for (t, y) in &test {
            let phi = lift(t, h);
            let mut best = (f64::NEG_INFINITY, 0usize);
            for (c, wrow) in w.iter().enumerate() {
                let s: f64 = (0..h).map(|j| f64::from(phi[j]) * wrow[j]).sum();
                if s > best.0 {
                    best = (s, c);
                }
            }
            let t_c = index[y.as_str()];
            pred_count[best.1] += 1;
            true_count[t_c] += 1;
            if best.1 == t_c {
                tp[t_c] += 1;
                hits += 1;
            }
        }
        let eval_us = t1.elapsed().as_secs_f64() * 1e6 / test.len().max(1) as f64;
        let mut f1_sum = 0.0_f64;
        for c in 0..k {
            let p = tp[c] as f64 / pred_count[c].max(1) as f64;
            let r = tp[c] as f64 / true_count[c].max(1) as f64;
            f1_sum += if p + r > 0.0 {
                2.0 * p * r / (p + r)
            } else {
                0.0
            };
        }
        let macro_f1 = f1_sum / k as f64;
        // cone fraction of the top-8 modes, the model's own capacity diagnostic
        let eig = apeiron::learn::solve::eig::top_eigh(&a, h, 8).ok();
        let cone = eig
            .map(|e| {
                let tot: f64 = (0..h * h).map(|i| ((a[i] as f64) / Q32).powi(2)).sum();
                let top: f64 = e.evals.iter().map(|v| ((*v as f64) / Q32).powi(2)).sum();
                (top / tot).min(1.0)
            })
            .unwrap_or(0.0);
        println!(
            "H={h:<5} macro-F1 {macro_f1:.4}  acc {:.4}  fit {fit_ms:7.1} ms  read {eval_us:5.1} µs/row  cone8 {cone:.4}",
            hits as f64 / test.len().max(1) as f64
        );
    }

    let mut counts: HashMap<&str, usize> = HashMap::new();
    for (_, y) in &train {
        *counts.entry(y.as_str()).or_default() += 1;
    }
    let best_class = *counts
        .iter()
        .max_by_key(|(_, n)| **n)
        .map(|(c, _)| c)
        .unwrap();
    let majority =
        test.iter().filter(|(_, y)| y == best_class).count() as f64 / test.len().max(1) as f64;
    println!(
        "BANKING77 fold — {} train rows, {} test rows, {} intents · majority-class acc {majority:.4} · Jev 1.14 macro-F1 0.7994",
        train.len(),
        test.len(),
        k
    );
}

/// The decider's lift at width `h`: signed FNV-1a buckets over word unigrams (1.0), word bigrams
/// (0.75) and byte 4-grams (0.35), unit-normalised and scaled to the i8 range.
fn lift(text: &str, h: usize) -> Vec<i8> {
    let mut acc = vec![0.0_f64; h];
    let lower = text.to_ascii_lowercase();
    let words: Vec<&str> = lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    for (i, w) in words.iter().enumerate() {
        let (idx, sgn) = bucket(w.as_bytes(), 0x11, h);
        acc[idx] += sgn;
        if i + 1 < words.len() {
            let mut key = w.as_bytes().to_vec();
            key.push(b'\0');
            key.extend_from_slice(words[i + 1].as_bytes());
            let (idx, sgn) = bucket(&key, 0x22, h);
            acc[idx] += 0.75 * sgn;
        }
    }
    let bytes = text.as_bytes();
    for win in bytes.windows(4).take(4096) {
        let (idx, sgn) = bucket(win, 0x33, h);
        acc[idx] += 0.35 * sgn;
    }
    let norm = acc.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0);
    acc.iter()
        .map(|v| (v / norm * 96.0).round().clamp(-127.0, 127.0) as i8)
        .collect()
}

fn bucket(bytes: &[u8], seed: u64, h: usize) -> (usize, f64) {
    let mut x = 0xcbf2_9ce4_8422_2325_u64 ^ seed;
    for &b in bytes {
        x ^= u64::from(b);
        x = x.wrapping_mul(0x0100_0000_01b3);
    }
    ((x as usize) % h, if (x >> 63) == 0 { 1.0 } else { -1.0 })
}
