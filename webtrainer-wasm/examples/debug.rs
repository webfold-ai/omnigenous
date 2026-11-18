//! A diagnostic: print the internals of one training run so a broken arm can be located.

use webtrainer_wasm::{Config, Lift, train_model};

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        "/home/ctown/projects/.agent-work/cache/wasm-browser/tinyshakespeare.txt".into()
    });
    let corpus = std::fs::read(&path).expect("corpus");
    let lift = match std::env::args().nth(2).as_deref() {
        Some("0") | None => Lift::Spectral,
        Some("1") => Lift::Random,
        Some("2") => Lift::UniformQuant,
        _ => Lift::Spectral,
    };
    let m = train_model(
        &corpus,
        Config {
            ctx: 4,
            modes: 12,
            max_rows: 20_000,
            shards: 4,
            lift,
            ..Config::default()
        },
    )
    .expect("train");

    println!("lift={:?}", lift);
    println!("rows={} d={}", m.rows_folded(), m.design_width());
    println!("cone_r8={}", m.cone_fraction());
    println!("val_nats={}", m.eval_nats());
    println!("gate_threshold={}", m.gate_threshold());
    println!("--- generate ---");
    println!("{:?}", m.generate("KING RICHARD:\n", 120, 0.8, 40));
    let (cb, cbq, fmin, fmax) = m.codebook_diag();
    println!("codebook[:8]={:?}", &cb[..8.min(cb.len())]);
    println!("codebook_q[:8]={:?}", &cbq[..8.min(cbq.len())]);
    println!(
        "codebook min/max=({:.4},{:.4})",
        cb.iter().cloned().fold(f64::INFINITY, f64::min),
        cb.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
    );
    println!("feat_min[:6]={:?}", &fmin[..6.min(fmin.len())]);
    println!("feat_max[:6]={:?}", &fmax[..6.min(fmax.len())]);
    let (diag, wrow) = m.gram_diag();
    println!("gram_diag[:8]={:?}", &diag[..8.min(diag.len())]);
    println!("w_row0[:8]={:?}", &wrow[..8.min(wrow.len())]);
    for line in m.eval_diag(8) {
        println!("{line}");
    }
    for line in m.eval_worst(6) {
        println!("WORST {line}");
    }
    println!("--- sgd same design (200 steps) ---");
    let (v, ms) = m.sgd_baseline_native(200, 3.0e-3, 1024);
    println!("val_nats={} ms={}", v, ms);
}
