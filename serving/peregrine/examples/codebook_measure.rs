//! **The codebook face's measurement bench** — per projection, on the real checkpoint tensors:
//! the Q4 carrier's relative f32 reconstruction error and bits per weight through the crate's own
//! dequant path ([`chart_get_row`]), beside the Lloyd codebook face's error/bpw/fit-time across
//! block sizes, code widths, iteration counts and scale storage widths.
//!
//! ```sh
//! cargo run --release -p peregrine --example codebook_measure -- <model-dir> [tensor-name ...]
//! ```
//!
//! Every number the slice report quotes came out of this run: the baseline (item 1), the block
//! sweep (item 2), the iteration sweep with fit time (item 3), and the f16-vs-f32 scale storage
//! measurement. The reusable measurement functions live in `serve/model/codebook.rs`
//! ([`codebook_rel_error`], [`served_bpw`], [`q4_slab_quality`]) — this binary only wires them
//! to tensors and prints.

use peregrine::serve::model::{
    bf16_to_f32, codebook_rel_error, fit_codebook_blocks, q4_slab_quality, served_bpw, CbScale,
    Proj, Shards,
};
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = args
        .first()
        .cloned()
        .unwrap_or_else(|| panic!("usage: codebook_measure <model-dir> [tensor-name ...]"));
    // a representative slice of the qwen35-0.8b shapes: the recurrent qkv stack, an attention
    // layer's q/o, the two FFN shapes, and a second gateup one layer group up.
    let defaults = [
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.language_model.layers.3.self_attn.q_proj.weight",
        "model.language_model.layers.3.self_attn.o_proj.weight",
        "model.language_model.layers.0.mlp.gate_proj.weight",
        "model.language_model.layers.3.mlp.down_proj.weight",
        "model.language_model.layers.7.mlp.gate_proj.weight",
    ];
    let names: Vec<String> = if args.len() > 1 {
        args[1..].to_vec()
    } else {
        defaults.iter().map(|s| s.to_string()).collect()
    };

    let mut sh = Shards::open(&dir);
    println!("== {dir}");
    for name in &names {
        if !sh.has(name) {
            eprintln!("[skip] {name}: not in the checkpoint");
            continue;
        }
        let shape = sh.shape(name);
        let t = sh.get(name);
        let k = *shape.last().expect("2-d weight");
        let m = t.len() / k;
        let slab: Vec<f32> = t.iter().map(|&h| bf16_to_f32(h)).collect();
        println!("\n── {name}  ({m}x{k}, {} weights)", m * k);

        let t0 = Instant::now();
        let (q4err, q4bpw) = q4_slab_quality(&t, m, k);
        println!(
            "  q4 chart    : rel err {:.3}% · {:.3} bpw · packed+dequant in {:.2} s",
            100.0 * q4err,
            q4bpw,
            t0.elapsed().as_secs_f64()
        );

        // ── the block sweep: 4 and 6 bits, block 32/64/128/256, 8 iters, f16 scales ──
        println!(
            "  {:<7} {:<6} {:>10} {:>10} {:>9} {:>9}",
            "bits", "block", "rel err", "bpw", "s fit", "scale"
        );
        for &bits in &[4u32, 6] {
            for &block in &[32usize, 64, 128, 256] {
                let (p, secs) = fit_proj(&slab, m, k, bits, 8, block, false);
                println!(
                    "  {bits:<7} {block:<6} {:>10.3} {:>10.3} {:>8.1}s f16",
                    100.0 * codebook_rel_error(&p, &slab),
                    served_bpw(&p),
                    secs,
                );
            }
        }

        // ── the scale-storage measurement: f16 vs f32 arms at the same fit ──
        for &bits in &[4u32, 6] {
            let (pf, secs) = fit_proj(&slab, m, k, bits, 8, 128, true);
            println!(
                "  {bits:<7} 128    {:>10.3} {:>10.3} {:>8.1}s f32",
                100.0 * codebook_rel_error(&pf, &slab),
                served_bpw(&pf),
                secs,
            );
        }
    }

    // ── the iteration sweep, one projection, fit time included ──
    let name = "model.language_model.layers.0.mlp.gate_proj.weight";
    if sh.has(name) {
        let shape = sh.shape(name);
        let t = sh.get(name);
        let k = shape[1];
        let m = t.len() / k;
        let slab: Vec<f32> = t.iter().map(|&h| bf16_to_f32(h)).collect();
        println!("\n── ITERS sweep on {name} ({m}x{k}), block 128");
        println!(
            "  {:<7} {:<6} {:>10} {:>10} {:>9}",
            "bits", "iters", "rel err", "bpw", "s fit"
        );
        for &bits in &[4u32, 6] {
            for &iters in &[8u32, 16, 32, 64] {
                let (p, secs) = fit_proj(&slab, m, k, bits, iters, 128, false);
                println!(
                    "  {bits:<7} {iters:<6} {:>10.3} {:>10.3} {:>8.1}s",
                    100.0 * codebook_rel_error(&p, &slab),
                    served_bpw(&p),
                    secs,
                );
            }
        }
    }
}

/// Fit + assemble a served codebook `Proj` from one slab, timing the fit. `wide` picks the f32
/// scale arm (the f16 arm is the default face).
fn fit_proj(
    slab: &[f32],
    m: usize,
    k: usize,
    bits: u32,
    iters: u32,
    block: usize,
    wide: bool,
) -> (Proj, f64) {
    let t0 = Instant::now();
    let (cb, cbc, scales) = fit_codebook_blocks(slab, m, k, bits, iters, block, wide)
        .unwrap_or_else(|e| panic!("fit failed: {e:?}"));
    let secs = t0.elapsed().as_secs_f64();
    let mut p = Proj::empty();
    p.m = m;
    p.k = k;
    p.cb = cb;
    p.cbc = cbc;
    match scales {
        CbScale::F16(v) => p.cbs = v,
        CbScale::F32(v) => p.cbs32 = v,
    }
    (p, secs)
}
