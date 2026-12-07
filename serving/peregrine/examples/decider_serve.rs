//! Evaluate or serve the pure-Rust closed-form non-causal decider (`peregrine::serve::decider`).
//!
//! ```sh
//! cargo run --release --example decider_serve -- eval <train.tsv> <test.tsv>
//! cargo run --release --example decider_serve -- serve <train.tsv> 127.0.0.1:38110
//! ```

use peregrine::serve::decider::{serve_decider, DeciderExample, FoldDecider, ReservoirBaseline};
use std::sync::Arc;
use std::time::Instant;

fn load_examples(path: &str) -> Vec<DeciderExample> {
    std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("read {path}: {e}"))
        .lines()
        .filter_map(|line| {
            let (label, text) = line.split_once('\t')?;
            let l = label.trim();
            let is_large = l == "1" || l.eq_ignore_ascii_case("large");
            let lower = text.to_ascii_lowercase();
            let needs_search = !is_large
                || lower.contains("current")
                || lower.contains("latest")
                || lower.contains("2025")
                || lower.contains("2026");
            Some(DeciderExample {
                text: text.to_string(),
                is_large,
                needs_search,
                image: None,
            })
        })
        .collect()
}

fn shuffled_examples(rows: &[DeciderExample], seed: u64) -> Vec<DeciderExample> {
    let mut labels: Vec<bool> = rows.iter().map(|r| r.is_large).collect();
    let mut s = seed;
    let mut next = || {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for i in (1..labels.len()).rev() {
        let j = (next() % (i as u64 + 1)) as usize;
        labels.swap(i, j);
    }
    rows.iter()
        .zip(labels)
        .map(|(r, is_large)| DeciderExample {
            text: r.text.clone(),
            is_large,
            needs_search: r.needs_search,
            image: r.image.clone(),
        })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [cmd, train_path, test_path] if cmd == "eval" => {
            let train = load_examples(train_path);
            let test = load_examples(test_path);
            let n_large_tr = train.iter().filter(|r| r.is_large).count();
            let majority_is_large = n_large_tr * 2 >= train.len();
            let majority_acc = test
                .iter()
                .filter(|r| r.is_large == majority_is_large)
                .count() as f64
                / test.len().max(1) as f64;

            let dec = FoldDecider::fit(&train, 0.08).expect("FoldDecider::fit");
            let t_eval = Instant::now();
            let mut correct = 0usize;
            for ex in &test {
                let d = dec.decide(&ex.text);
                if (d.tier == "large") == ex.is_large {
                    correct += 1;
                }
            }
            let eval_us_per_row =
                t_eval.elapsed().as_secs_f64() * 1_000_000.0 / (test.len().max(1) as f64);
            let fold_acc = correct as f64 / test.len().max(1) as f64;

            let t_rff0 = Instant::now();
            let rff = ReservoirBaseline::fit(&train, 0.08, 42).expect("ReservoirBaseline::fit");
            let rff_fit_ms = t_rff0.elapsed().as_secs_f64() * 1000.0;
            let t_rff_eval = Instant::now();
            let rff_correct = test
                .iter()
                .filter(|ex| rff.predict_large(&ex.text) == ex.is_large)
                .count();
            let rff_us_per_row =
                t_rff_eval.elapsed().as_secs_f64() * 1_000_000.0 / (test.len().max(1) as f64);
            let rff_acc = rff_correct as f64 / test.len().max(1) as f64;

            let shuf = shuffled_examples(&train, 7);
            let dec_shuf = FoldDecider::fit(&shuf, 0.08).expect("shuffled fit");
            let shuf_correct = test
                .iter()
                .filter(|ex| (dec_shuf.decide(&ex.text).tier == "large") == ex.is_large)
                .count();
            let shuf_acc = shuf_correct as f64 / test.len().max(1) as f64;

            println!(
                "train={} test={} cone_fraction_r8={:.4} chol_residual_max={}",
                train.len(),
                test.len(),
                dec.cone_fraction_r8,
                dec.chol_residual_max
            );
            println!("arm\theldout_accuracy\tfit_ms\tquery_us\tbaseline_majority_acc");
            println!(
                "FoldDecider(apeiron_gram_i8+chol_q32+CountLM)\t{:.4} ({}/{})\t{:.2}\t{:.2}\t{:.4}",
                fold_acc,
                correct,
                test.len(),
                dec.load_ms,
                eval_us_per_row,
                majority_acc
            );
            println!(
                "ReservoirBaseline(REG-4_RFF+ridge)\t{:.4} ({}/{})\t{:.2}\t{:.2}\t{:.4}",
                rff_acc,
                rff_correct,
                test.len(),
                rff_fit_ms,
                rff_us_per_row,
                majority_acc
            );
            println!(
                "NegativeControl(shuffled_labels)\t{:.4} ({}/{})\t{:.2}\t-\t{:.4}",
                shuf_acc,
                shuf_correct,
                test.len(),
                dec_shuf.load_ms,
                majority_acc
            );
        }
        [cmd, train_path, addr] if cmd == "serve" => {
            let train = load_examples(train_path);
            let dec = Arc::new(FoldDecider::fit(&train, 0.08).expect("FoldDecider::fit"));
            serve_decider(dec, addr).expect("serve_decider");
        }
        _ => {
            eprintln!(
                "usage:\n  decider_serve eval <train.tsv> <test.tsv>\n  decider_serve serve <train.tsv> <addr>"
            );
            std::process::exit(2);
        }
    }
}
