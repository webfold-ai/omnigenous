//! Measure `/v1/systemone`'s choice head on the repo's own labelled corpus.
//!
//! ```sh
//! cargo run --release --example systemone_measure
//! ```
//!
//! Two real tasks from `examples/data/harness_requests.tsv` (3 396 real harness requests, each
//! labelled with the model that answered it and whether it needed the large tier):
//!
//! * **tier** — 2-way choice (`large` / `small`), label = `is_large`;
//! * **model** — 8-way choice over the model ids, label = `model`.
//!
//! The answer comes from the Gram basis: `G_q = G + φqφqᵀ`, then `κ_i = φ̂qᵀ(Ḡ_q+λI)⁻¹φ̂c_i`.
//! Reported per task: accuracy against the majority-class baseline on the same held-out rows,
//! and microseconds per row — the three columns, on one split.

use peregrine::serve::decider::{D_TOTAL, DeciderExample, FoldDecider};
use std::collections::HashMap;
use std::time::Instant;

fn main() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/examples/data/harness_requests.tsv"
    );
    let raw = std::fs::read_to_string(path).expect("read harness_requests.tsv");
    let mut rows: Vec<(String, bool, String)> = Vec::new();
    for line in raw
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
    {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 5 {
            continue;
        }
        rows.push((f[4].to_string(), f[2] == "1", f[1].to_string()));
    }
    // Deterministic 70/30 split: every third row goes to the test half.
    let (test, train): (Vec<_>, Vec<_>) = rows.iter().enumerate().partition(|(i, _)| i % 3 == 0);
    let train: Vec<(String, bool, String)> = train.into_iter().map(|(_, r)| r.clone()).collect();
    let test: Vec<(String, bool, String)> = test.into_iter().map(|(_, r)| r.clone()).collect();

    let examples: Vec<DeciderExample> = train
        .iter()
        .map(|(text, is_large, _)| DeciderExample {
            text: text.clone(),
            is_large: *is_large,
            needs_search: false,
            image: None,
        })
        .collect();
    let t0 = Instant::now();
    let dec = FoldDecider::fit(&examples, 0.08).expect("fit");
    let fit_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let tier_criteria = [
        "this request needs the large model tier: code, maths, long reasoning",
        "this request is a small model tier lookup: short chat, simple facts",
    ];
    let mut counts: HashMap<String, usize> = HashMap::new();
    for (_, _, m) in &train {
        *counts.entry(m.clone()).or_default() += 1;
    }
    let mut models: Vec<(String, usize)> = counts.into_iter().collect();
    models.sort_by_key(|x| std::cmp::Reverse(x.1));
    let model_ids: Vec<String> = models.iter().map(|(m, _)| m.clone()).collect();

    let mut tier_hits = 0usize;
    let mut model_hits = 0usize;
    let mut tier_us = 0.0_f64;
    let mut model_us = 0.0_f64;
    for (text, is_large, model) in &test {
        let t = Instant::now();
        let pick = ask(&dec, text, &tier_criteria);
        tier_us += t.elapsed().as_secs_f64() * 1e6;
        if pick == usize::from(!*is_large) {
            tier_hits += 1;
        }
        let t = Instant::now();
        let pick = ask(&dec, text, &model_ids);
        model_us += t.elapsed().as_secs_f64() * 1e6;
        if model_ids.get(pick) == Some(model) {
            model_hits += 1;
        }
    }

    let n = test.len().max(1);
    let large = train.iter().filter(|r| r.1).count();
    let tier_majority = if large * 2 >= train.len() {
        large as f64
    } else {
        (train.len() - large) as f64
    } / train.len().max(1) as f64;
    let model_majority =
        models.first().map(|(_, c)| *c).unwrap_or(0) as f64 / train.len().max(1) as f64;

    println!("corpus: {path}");
    println!(
        "train {} rows, test {} rows, fit {fit_ms:.1} ms, cone_r8={:.4}",
        train.len(),
        n,
        dec.cone_fraction_r8
    );
    println!(
        "tier  (2-way): acc {:.4}  majority baseline {:.4}  {:.0} µs/row",
        tier_hits as f64 / n as f64,
        tier_majority,
        tier_us / n as f64
    );
    println!(
        "model ({} -way): acc {:.4}  majority baseline {:.4}  {:.0} µs/row",
        model_ids.len(),
        model_hits as f64 / n as f64,
        model_majority,
        model_us / n as f64
    );
}

/// The same read `/v1/systemone` performs: anchored shard, one ridge column per criterion, argmax.
fn ask(dec: &FoldDecider, state: &str, criteria: &[impl AsRef<str>]) -> usize {
    let d = D_TOTAL;
    let phi_q = unit(&dec.lift(state));
    let mut g = dec.gram_i64.clone();
    let raw = dec.lift(state);
    let mut q_energy = 0.0_f64;
    for a in 0..d {
        let qa = i64::from(raw[a]);
        q_energy += (qa * qa) as f64;
        for b in a..d {
            g[a * d + b] += qa * i64::from(raw[b]);
        }
    }
    for a in 0..d {
        for b in 0..a {
            g[a * d + b] = g[b * d + a];
        }
    }
    let scale = (dec.rows as f64) * 127.0 * 127.0 + q_energy;
    let heads = dec.head_dirs();
    let head_q: Vec<f64> = heads
        .iter()
        .map(|h| (0..d).map(|j| phi_q[j] * h[j]).sum())
        .collect();
    let phis: Vec<[f64; D_TOTAL]> = criteria
        .iter()
        .map(|c| unit(&dec.lift(c.as_ref())))
        .collect();
    let reads = solve(&g, scale, dec.lambda, &phis);
    let mut best = (f64::NEG_INFINITY, 0usize);
    for (i, phi_c) in phis.iter().enumerate() {
        let mut s: f64 = (0..d).map(|j| phi_q[j] * reads[i][j]).sum();
        for (h, hq) in heads.iter().zip(&head_q) {
            let hc: f64 = (0..d).map(|j| phi_c[j] * h[j]).sum();
            s += hq * hc;
        }
        if s > best.0 {
            best = (s, i);
        }
    }
    best.1
}

fn unit(x: &[i8; D_TOTAL]) -> [f64; D_TOTAL] {
    let n = x
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt();
    let mut o = [0.0_f64; D_TOTAL];
    if n > 0.0 {
        for j in 0..D_TOTAL {
            o[j] = f64::from(x[j]) / n;
        }
    }
    o
}

fn solve(gram: &[i64], scale: f64, lambda: f64, cols: &[[f64; D_TOTAL]]) -> Vec<[f64; D_TOTAL]> {
    const Q32: f64 = 4_294_967_296.0;
    let d = D_TOTAL;
    let k = cols.len();
    let mut a = vec![0_i64; d * d];
    for (i, v) in gram.iter().enumerate() {
        a[i] = (((*v as f64) / scale) * Q32).round() as i64;
    }
    let lam = (lambda.max(1e-4) * Q32).round() as i64;
    for i in 0..d {
        a[i * d + i] = a[i * d + i].saturating_add(lam);
    }
    let mut b = vec![0_i64; d * k];
    for (c, phi) in cols.iter().enumerate() {
        for j in 0..d {
            b[j * k + c] = (phi[j] * Q32).round() as i64;
        }
    }
    let solved = apeiron::learn::solve::chol::chol_solve(&a, &b, d, k).expect("chol");
    (0..k)
        .map(|c| {
            let mut w = [0.0_f64; D_TOTAL];
            for (j, wj) in w.iter_mut().enumerate() {
                *wj = (solved.x[j * k + c] as f64) / Q32;
            }
            w
        })
        .collect()
}
