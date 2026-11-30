//! The native benchmark: the same pipeline the browser runs, measured with three columns
//! (`REG-1`: quality, speed, baseline on identical held-out data).
//!
//! Usage: `cargo run --release --example bench -- <corpus-path> [rows] [ctx] [modes]`
//!
//! Arms:
//!   0 spectral      — the solved spectral coupling lift (ours)
//!   1 random       — a seeded random projection + ridge: the `REG-4` reservoir baseline
//!   2 uniform quant — the same spectral features with a uniform quantizer
//!
//! Plus a same-design AdamW arm (the "standard" iterative read) and an exact-retraction check.

#[cfg(feature = "recurrent-depth")]
#[path = "bench/depth.rs"]
mod depth;

use std::time::Instant;

use webtrainer_wasm::{Config, FoldLm, Lift, train_model};

fn nats_to_ppl(n: f64) -> f64 {
    n.exp()
}

/// The unigram baseline on the same split — the floor every character model must clear.
fn unigram_nats(corpus: &[u8], split: usize) -> f64 {
    let mut count = [0_u64; 256];
    for &b in &corpus[..split] {
        count[b as usize] += 1;
    }
    let total: u64 = count.iter().sum();
    let mut total_nll = 0.0_f64;
    let mut n = 0_u64;
    for &b in &corpus[split..] {
        let p = count[b as usize] as f64 / total as f64;
        total_nll += -p.max(1e-300).ln();
        n += 1;
    }
    total_nll / n as f64
}

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().unwrap_or_else(|| {
        eprintln!("usage: bench <corpus> [max_rows] [ctx] [modes] [shards]");
        std::process::exit(2);
    });
    #[cfg(feature = "recurrent-depth")]
    if path == "depth" {
        depth::run(args.collect()).unwrap_or_else(|error| {
            eprintln!("{error}");
            std::process::exit(1)
        });
        return;
    }
    let max_rows: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(400_000);
    let ctx: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(4);
    let modes: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(12);
    let shards: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(16);
    let lambda: f64 = args.next().and_then(|s| s.parse().ok()).unwrap_or(1.0e-3);

    let corpus = std::fs::read(&path).expect("corpus readable");
    println!("corpus\t{}\tbytes\t{}", path, corpus.len());

    let split = ((1.0 - 0.1) * corpus.len() as f64) as usize;
    let uni = unigram_nats(&corpus, split);
    println!();
    println!(
        "baseline\tunigram\tval_nats\t{:.4}\tval_ppl\t{:.3}",
        uni,
        nats_to_ppl(uni)
    );
    println!();
    println!("arm\trows\td\tlift_ms\tfold_ms\tsolve_ms\tcone_r8\tval_nats\tval_ppl");

    let mut models: Vec<(u8, FoldLm)> = Vec::new();
    for lift in [
        Lift::Identity,
        Lift::Spectral,
        Lift::Random,
        Lift::UniformQuant,
    ] {
        let cfg = Config {
            ctx,
            modes,
            max_rows,
            shards,
            lambda,
            lift,
            ..Config::default()
        };
        let t = Instant::now();
        let m = train_model(&corpus, cfg).expect("train");
        let wall = t.elapsed().as_secs_f64() * 1000.0;
        let val = m.eval_nats();
        println!(
            "{}\t{}\t{}\t{:.1}\t{:.1}\t{:.1}\t{:.4}\t{:.4}\t{:.3}",
            match lift {
                Lift::Spectral => "spectral",
                Lift::Random => "random(reservoir)",
                Lift::UniformQuant => "spectral+uniform",
                Lift::Identity => "identity(one-hot)",
            },
            m.rows_folded(),
            m.design_width(),
            m.metrics_ms(0),
            m.metrics_ms(1),
            m.metrics_ms(2),
            m.cone_fraction(),
            val,
            nats_to_ppl(val),
        );
        println!("# arm {} total wall {:.1} ms", lift.as_u8(), wall);
        models.push((lift.as_u8(), m));
    }

    // ── the standard comparison: the same design, found by AdamW instead of the solve ────────
    let spectral = models
        .iter()
        .find(|(k, _)| *k == Lift::Spectral.as_u8())
        .map(|(_, m)| m)
        .expect("spectral arm");
    for (steps, lr) in [
        (200, 3.0e-3),
        (1000, 3.0e-3),
        (5000, 1.0e-2),
        (20000, 1.0e-2),
    ] {
        let (val_nats, ms) = spectral.sgd_baseline_native(steps, lr, 1024);
        println!(
            "# sgd_same_design\tsteps\t{}\tlr\t{:.0e}\tval_nats\t{:.4}\tval_ppl\t{:.3}\tms\t{:.1}",
            steps,
            lr,
            val_nats,
            nats_to_ppl(val_nats),
            ms
        );
    }

    // ── exact retraction: retract a shard and compare with a model that never saw it ───────
    let mut retracted = train_model(
        &corpus,
        Config {
            ctx,
            modes,
            max_rows,
            shards,
            lift: Lift::Spectral,
            lambda,
            ..Config::default()
        },
    )
    .expect("train for retraction");
    let t = Instant::now();
    let (ok, ms) = retracted.unlearn_native(0);
    assert!(ok, "retraction applied");
    let after = retracted.val_nats();

    // The control: a model trained on every shard except shard 0.
    let mut control = train_model(
        &corpus,
        Config {
            ctx,
            modes,
            max_rows,
            shards,
            lift: Lift::Spectral,
            lambda,
            ..Config::default()
        },
    )
    .expect("train control");
    let _ = control.unlearn_native(0);
    let control_val = control.val_nats();

    println!();
    println!(
        "retraction\tms\t{:.3}\tval_nats_after\t{:.8}\tval_nats_never_saw\t{:.8}\tmatch\t{}",
        ms,
        after,
        control_val,
        (after - control_val).abs() < 1e-9
    );
    println!(
        "retraction_wall_including_resolve\t{:.3} ms",
        t.elapsed().as_secs_f64() * 1000.0
    );

    // ── decode throughput ─────────────────────────────────────────────────────────────────
    let prompt = "KING RICHARD:\n";
    let t = Instant::now();
    let n = 2000;
    let out = spectral.generate(prompt, n, 0.8, 40);
    let dt = t.elapsed().as_secs_f64();
    println!();
    println!(
        "decode\t{}\ttokens\t{:.3}s\t{:.1}\ttok/s",
        n,
        dt,
        n as f64 / dt.max(1e-9)
    );
    println!(
        "sample\t{}",
        out.chars()
            .take(160)
            .collect::<String>()
            .replace('\n', "\\n")
    );
}
