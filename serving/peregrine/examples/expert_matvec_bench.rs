//! WHAT ONE EXPERT COSTS THE CPU, BY WEIGHT FORMAT AND BY BUILD (`peewee/kernel-bench`).
//!
//! The Qwen4 decode's measured CPU floor is about 4 ms of compute per layer per token
//! (8 experts a token, 3.1 M weights an expert): the kernels are bound by their own work,
//! not by DRAM. Before any kernel is rewritten, this example times ONE expert's gate-up
//! and down dot products through the REAL dispatch (`cpu_matvec_f32_with`, the same face
//! and the same per-32 int8 activation quantisation the decode runs) for every weight
//! format the tree can write, as the MINIMUM of `runs` runs (default 200) after a warm-up.
//!
//! The weights are the medium qwen4exp fixture's expert 0 (`gen_medium.py`'s file: Q4_K
//! gate and up, Q5_K down, hidden 2048, dff 512, 256 experts). Each format's face is built
//! with the crate's own writers from the SAME f32 weights — the fixture's own rows
//! dequantised with `Gguf::dequant_range` — the way the loader and the tier fetch build
//! them: `pack_proj_f32` (Q2/Q4 chart), `f16_row_proj` (f16 row chart),
//! `q4k_passthrough_raw` (the file's own Q4_K codes and scales, no re-quantisation) and
//! `native_face_proj` (the file's own Q5_K blocks verbatim). Q6_K and Q8_0 have NO writer
//! anywhere in the tree (`serve/gguf.rs` and apeiron's `format::quant` read, never write)
//! and no file on this machine carries Q6_K or Q8_0 expert slabs, so their rows are LEFT
//! OUT rather than invented.
//!
//! Every row carries the checksum of the kernel result against a float64 reference dot of
//! the face's own dequantised weights (the f32 mirror the pack wrote, or the file's own
//! dequant for the passthrough/native faces), so a fast wrong kernel cannot win. The
//! tolerance is the fetch path's own: the per-element activation half-step bound of
//! `gguf_fetch_slab_raw_packs_a_native_face_that_serves_within_bound`
//! (`Σ_j |w_j|·s_{b(j)}/2`, plus that test's `(bound+1)·2^-32 + 1e-6` on the native faces),
//! extended with an f32 accumulation slack of `(k/32)·2^-23` of the row's absolute
//! magnitude on the DP4A/f16 faces, whose kernels accumulate in f32.
//!
//! ```sh
//! cargo run --release -p peregrine --example expert_matvec_bench -- \
//!     ~/factory/peewee-notes/lazytier/medium-qwen4-00001-of-00002.gguf [runs]
//! ```
//!
//! Pin the process to one idle core (`taskset -c N`) — the row dispatch takes its width
//! from `available_parallelism`, which respects the affinity mask, so one core does the
//! whole dot and the printed width must read 1. Run it twice on the box: default flags
//! (the `target_feature = "avx2"` row kernels of `rowdot.rs` compile out; the scalar
//! fallback runs) and `RUSTFLAGS=-C target-cpu=x86-64-v3`. The native faces' apeiron
//! kernels pick their AVX2 body at RUNTIME (`#[target_feature]` functions behind an
//! `avx: bool`), so on an AVX2-capable CPU they run in BOTH builds; only the rowdot.rs
//! and rowh kernels change with the flags.

use std::hint::black_box;
use std::time::Instant;

use apeiron::engine::chart_native::{act_plan_admitted, build_act_plan};
use apeiron::gpu::simt::Carrier;
use apeiron::map::hashtrinity::par::Pool;
use peregrine::serve::gguf::{dequant_raw, ggml_type_name, Gguf, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K};
use peregrine::serve::model::{
    cpu_matvec_f32_forced, f16_row_proj, f16_to_f32, native_face_proj, pack_proj_f32,
    q4k_passthrough_raw, Proj,
};

const EXPERT: u64 = 0;
const LAYER: usize = 0;
const WARMUP: usize = 5;
const RUNS: usize = 200;

/// Which tolerance formula guards a row: the DP4A/f16 faces take the act half-step term
/// against the chart's own scales (or none for f16), the native faces the fetch bound's
/// exact 2^-32-unit scales and finisher slack.
enum Kind {
    Chart,
    F16,
    Native(u32),
}

struct Timed {
    format: &'static str,
    proj: &'static str,
    p: Proj,
    x: Vec<f64>,
    kind: Kind,
    ref_dot: Vec<f64>,
    bound: Vec<f64>,
    maxdiff: f64,
    bound_at_max: f64,
}

/// A deterministic activation in [-1, 1): the admission the native face needs (|x| well
/// under the narrow Q8_0 bound at pre-shift 0) and the same vector for every format.
fn activation(n: usize, seed: u64) -> Vec<f64> {
    let mut st = seed | 1;
    (0..n)
        .map(|_| {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            ((st >> 40) as f64 / (1u64 << 24) as f64) * 2.0 - 1.0
        })
        .collect()
}

/// The dispatch's own per-32 activation scales (absmax/127), used for the checksum bound.
fn act_scales_chart(xf: &[f32]) -> Vec<f32> {
    xf.chunks_exact(32)
        .map(|seg| {
            let mx = seg.iter().fold(0f32, |m, &v| m.max(v.abs()));
            if mx > 0.0 {
                mx / 127.0
            } else {
                1.0
            }
        })
        .collect()
}

/// The kernel the dispatch names for this face, in THIS build — the same order and the
/// same `target_feature` gates as `cpu_matvec_f32_with`.
fn kernel_name(p: &Proj) -> String {
    let row_avx2 = cfg!(all(target_arch = "x86_64", target_feature = "avx2"));
    if !p.cb.is_empty() {
        return "row_dot_cb".into();
    }
    if !p.rowh.is_empty() {
        return if cfg!(all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "f16c",
            target_feature = "fma"
        )) {
            "row_dot_f16_avx2"
        } else {
            "scalar f16 widen (f16_to_f32 sum)"
        }
        .into();
    }
    if !p.rowq2s.is_empty() {
        return if row_avx2 {
            "row_dot_q2sb_avx2"
        } else {
            "row_dot_q2sb_portable"
        }
        .into();
    }
    if !p.rown.is_empty() {
        let fam = match p.rown_ty {
            peregrine::serve::gguf::GGML_TYPE_Q8_0 => "q8_0",
            peregrine::serve::gguf::GGML_TYPE_Q4_K => "q4_k",
            peregrine::serve::gguf::GGML_TYPE_Q5_K => "q5_k",
            _ => "q6_k",
        };
        // the dispatch serves the native face `fast` (apeiron's row_dot_fast, its AVX2 twin)
        // unless the build has no AVX2 or the run pins SERVEFOLD_ROWS=exact — the same
        // choice matvec.rs makes, named here so the table says what ran
        let fast = cfg!(target_feature = "avx2")
            && !matches!(std::env::var("SERVEFOLD_ROWS").as_deref(), Ok("exact"));
        return if fast {
            format!("row_dot_fast>{fam}(avx2)")
        } else {
            format!("row_dot_plan>q8act_{fam}(avx)")
        };
    }
    if !p.rowq2.is_empty() {
        return if row_avx2 {
            "row_dot_q2_avx2"
        } else {
            "row_dot_portable"
        }
        .into();
    }
    if !p.rowq.is_empty() {
        return if row_avx2 {
            "row_dot_q4_avx2"
        } else {
            "row_dot_portable"
        }
        .into();
    }
    "f32 mirror scalar".into()
}

/// Run the real dispatch once per row set, take the checksum against the f64 reference and
/// the per-row bound, then time `runs` runs and return the minimum in ns. The FIRST call
/// (checksum, warm-up) also warms the pool and the code paths the decode warms.
fn bench_row(t: &mut Timed, runs: usize) -> (f64, usize, f64, f64) {
    let (m, k) = (t.p.m, t.p.k);
    let mut worst_ns = f64::INFINITY;
    for i in 0..WARMUP + runs {
        let t0 = Instant::now();
        let out = cpu_matvec_f32_forced(&t.p, &t.x, false);
        let el = t0.elapsed();
        black_box(&out);
        if i == 0 {
            for (r, got) in out.iter().enumerate() {
                let diff = (*got as f64 - t.ref_dot[r]).abs();
                if diff > t.maxdiff {
                    t.maxdiff = diff;
                    t.bound_at_max = t.bound[r];
                }
                assert!(
                    diff <= t.bound[r],
                    "{} {}: row {r}: kernel {got} vs the f64 reference {} (bound {})",
                    t.format,
                    t.proj,
                    t.ref_dot[r],
                    t.bound[r],
                );
            }
        }
        if i >= WARMUP {
            worst_ns = worst_ns.min(el.as_nanos() as f64);
        }
    }
    let weights = (m * k) as f64;
    let bytes = t.p.served_bytes();
    (
        worst_ns,
        bytes,
        worst_ns * 1024.0 / weights,
        bytes as f64 / worst_ns,
    )
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let Some(path) = args.get(1) else {
        eprintln!("usage: expert_matvec_bench <medium-qwen4-00001-of-00002.gguf> [runs={RUNS}]");
        std::process::exit(2);
    };
    let runs: usize = args
        .get(2)
        .map(|s| s.parse().expect("runs is a number"))
        .unwrap_or(RUNS);

    let g = Gguf::open(path).unwrap_or_else(|e| panic!("open {path}: {e}"));
    let h = usize::try_from(
        g.meta_i64("qwen4exp.embedding_length")
            .expect("embedding_length"),
    )
    .expect("h");
    let dff = usize::try_from(
        g.meta_i64("qwen4exp.expert_feed_forward_length")
            .expect("expert_feed_forward_length"),
    )
    .expect("dff");
    let experts = g.meta_i64("qwen4exp.expert_count").expect("expert_count");

    let gate = format!("blk.{LAYER}.ffn_gate_exps.weight");
    let up = format!("blk.{LAYER}.ffn_up_exps.weight");
    let down = format!("blk.{LAYER}.ffn_down_exps.weight");
    let per = (h * dff) as u64;
    let off = EXPERT * per;

    let (gate_ty, gate_raw) = g
        .raw_range(&gate, off, per)
        .unwrap_or_else(|e| panic!("{gate}: {e}"));
    let (up_ty, up_raw) = g
        .raw_range(&up, off, per)
        .unwrap_or_else(|e| panic!("{up}: {e}"));
    let (down_ty, down_raw) = g
        .raw_range(&down, off, per)
        .unwrap_or_else(|e| panic!("{down}: {e}"));
    assert_eq!(
        gate_ty,
        GGML_TYPE_Q4_K,
        "{gate}: {}",
        ggml_type_name(gate_ty)
    );
    assert_eq!(up_ty, GGML_TYPE_Q4_K, "{up}: {}", ggml_type_name(up_ty));
    assert_eq!(
        down_ty,
        GGML_TYPE_Q5_K,
        "{down}: {}",
        ggml_type_name(down_ty)
    );
    let gate_f32 = g
        .dequant_range(&gate, off, per)
        .unwrap_or_else(|e| panic!("{gate}: {e}"));
    let up_f32 = g
        .dequant_range(&up, off, per)
        .unwrap_or_else(|e| panic!("{up}: {e}"));
    let down_f32 = g
        .dequant_range(&down, off, per)
        .unwrap_or_else(|e| panic!("{down}: {e}"));
    let down_cpu = dequant_raw(&down, down_ty, &down_raw, per as usize)
        .unwrap_or_else(|e| panic!("{down}: {e}"));

    println!("model {path}");
    println!("expert {EXPERT} of layer {LAYER} (file holds {experts}): hidden {h}, dff {dff}, gate/up {} down {}", ggml_type_name(gate_ty), ggml_type_name(down_ty));
    println!(
        "pool width {} (taskset the process to ONE core for the printed numbers)",
        Pool::global().width()
    );
    println!(
        "build: avx2={} f16c={} fma={}",
        cfg!(target_feature = "avx2"),
        cfg!(target_feature = "f16c"),
        cfg!(target_feature = "fma")
    );
    println!();

    let x_gu = activation(h, 0x5EED_0001);
    let x_dn = activation(dff, 0x5EED_0002);
    let gateup_rows = [gate_f32.as_slice(), up_f32.as_slice()];
    let gu_m = 2 * dff;
    let dn_m = h;

    // The reference dots: the f64 dot of each face's OWN dequantised weights (the pack's
    // f32 mirror; for the passthrough/native faces the file's exact dequant), and the
    // per-row tolerance bound from the tree's own fetch-path bound.
    fn prepare(t: &mut Timed) {
        let (m, k) = (t.p.m, t.p.k);
        let xf: Vec<f32> = t.x.iter().map(|&v| v as f32).collect();
        let weights = &t.p.cpu;
        assert_eq!(weights.len(), m * k, "{} {}: mirror face", t.format, t.proj);
        t.ref_dot = (0..m)
            .map(|r| {
                weights[r * k..r * k + k]
                    .iter()
                    .zip(&t.x)
                    .map(|(&w, &x)| w as f64 * x)
                    .sum::<f64>()
            })
            .collect();
        t.bound = match &t.kind {
            Kind::Chart => {
                let scales = act_scales_chart(&xf);
                let blocks = k / 32;
                assert!(
                    !t.p.dfr.is_empty(),
                    "{} {}: the two-level scale face is on (SERVEFOLD_Q4_SUB8?) — the decoded-\
scale bound below reads dfr/lofr",
                    t.format,
                    t.proj
                );
                let slack = (k / 32) as f64 * 2f64.powi(-23);
                (0..m)
                    .map(|r| {
                        let row = &weights[r * k..r * k + k];
                        let mag = row
                            .iter()
                            .zip(&t.x)
                            .map(|(&w, &x)| (w as f64 * x).abs())
                            .sum::<f64>();
                        // The activation error enters the dot scaled by the BLOCK's weight
                        // scale d_b (the integer dot multiplies by d_b), not by |w_j| — decode
                        // d_b exactly the way decode_scales_row widens the f16 pair, then bound
                        // |Σ_b d_b·Σ_j (x_j − s_b·xq_j)| ≤ Σ_b 32·|d_b|·s_b/2.
                        let d_sum: f64 = (0..blocks)
                            .map(|b| {
                                f64::from(f16_to_f32(t.p.dfr[r * blocks + b]).abs())
                                    * f64::from(scales[b])
                            })
                            .sum();
                        d_sum * 16.0 + mag * slack + 1e-6
                    })
                    .collect()
            }
            Kind::F16 => {
                let slack = k as f64 * 2f64.powi(-24);
                (0..m)
                    .map(|r| {
                        let row = &weights[r * k..r * k + k];
                        let mag = row
                            .iter()
                            .zip(&t.x)
                            .map(|(&w, &x)| (w as f64 * x).abs())
                            .sum::<f64>();
                        mag * slack + 1e-6
                    })
                    .collect()
            }
            Kind::Native(ty) => {
                let plan = build_act_plan(&t.x).expect("bounded activations quantize");
                assert!(
                    act_plan_admitted(*ty, k, &plan),
                    "activation plan not admitted for {} ({ty})",
                    ggml_type_name(*ty)
                );
                (0..m)
                    .map(|r| {
                        let row = &weights[r * k..r * k + k];
                        let mut bound = 0f64;
                        for (j, &w) in row.iter().enumerate() {
                            let s = plan.act_scales[j / 32] as f64 / 4_294_967_296.0;
                            bound += f64::from(w.abs()) * s / 2.0;
                        }
                        bound += (bound + 1.0) * 2f64.powi(-32) + 1e-6;
                        bound
                    })
                    .collect()
            }
        };
    }

    let mut rows: Vec<Timed> = Vec::new();
    macro_rules! push {
        ($format:expr, $proj:expr, $p:expr, $x:expr, $kind:expr) => {{
            let mut t = Timed {
                format: $format,
                proj: $proj,
                p: $p,
                x: $x,
                kind: $kind,
                ref_dot: Vec::new(),
                bound: Vec::new(),
                maxdiff: 0.0,
                bound_at_max: 0.0,
            };
            prepare(&mut t);
            rows.push(t);
        }};
    }

    // THE CHART WRITERS, from the fixture's own dequantised f32 — the same
    // `pack_proj_f32` call the GGUF loader's chart path makes.
    push!(
        "Q2 chart",
        "gateup",
        {
            let p = pack_proj_f32(Carrier::Q2, &gateup_rows, h, true);
            assert!(!p.rowq2.is_empty(), "Q2 pack produced no rowq2 face");
            p
        },
        x_gu.clone(),
        Kind::Chart
    );
    push!(
        "Q2 chart",
        "down",
        {
            let p = pack_proj_f32(Carrier::Q2, &[down_f32.as_slice()], dff, true);
            assert!(!p.rowq2.is_empty(), "Q2 pack produced no rowq2 face");
            p
        },
        x_dn.clone(),
        Kind::Chart
    );
    push!(
        "Q4 chart",
        "gateup",
        {
            let p = pack_proj_f32(Carrier::Q4, &gateup_rows, h, true);
            assert!(!p.rowq.is_empty(), "Q4 pack produced no rowq face");
            p
        },
        x_gu.clone(),
        Kind::Chart
    );
    push!(
        "Q4 chart",
        "down",
        {
            let p = pack_proj_f32(Carrier::Q4, &[down_f32.as_slice()], dff, true);
            assert!(!p.rowq.is_empty(), "Q4 pack produced no rowq face");
            p
        },
        x_dn.clone(),
        Kind::Chart
    );
    // THE F16 ROW CHART — `f16_row_proj`, the loader's first-class unquantized face.
    {
        let mut flat = gate_f32.clone();
        flat.extend_from_slice(&up_f32);
        let p = f16_row_proj(&flat, gu_m, h, true);
        assert!(!p.rowh.is_empty(), "f16 pack produced no rowh face");
        push!("f16 row chart", "gateup", p, x_gu.clone(), Kind::F16);
    }
    {
        let p = f16_row_proj(&down_f32, dn_m, dff, true);
        assert!(!p.rowh.is_empty(), "f16 pack produced no rowh face");
        push!("f16 row chart", "down", p, x_dn.clone(), Kind::F16);
    }
    // THE FILE'S OWN BYTES: Q4_K gate/up through the passthrough (the tier fetch's own
    // pack, no re-quantisation) and the Q5_K down through the native face. The passthrough
    // face carries no f32 mirror of its own (the loader keeps the mirror separately), so the
    // checksum's reference here is `dequant_raw` of the SAME bytes — the exact dequant the
    // tree pins the passthrough to — written into `cpu`, which this dispatch arm never reads
    // (rowq wins first).
    push!(
        "Q4_K file",
        "gateup",
        {
            let mut raw = gate_raw.clone();
            raw.extend_from_slice(&up_raw);
            let mut p = q4k_passthrough_raw("gateup file passthrough", raw.clone(), h)
                .unwrap_or_else(|e| panic!("passthrough: {e}"));
            assert!(!p.rowq.is_empty(), "passthrough produced no rowq face");
            let mirror = dequant_raw(
                "gateup file passthrough",
                GGML_TYPE_Q4_K,
                &raw,
                gate_f32.len() + up_f32.len(),
            )
            .unwrap_or_else(|e| panic!("passthrough dequant: {e}"));
            assert_eq!(mirror.len(), p.m * h);
            p.cpu = mirror;
            p
        },
        x_gu.clone(),
        Kind::Chart
    );
    push!(
        "Q5_K file",
        "down",
        {
            let p = native_face_proj(
                "down file native",
                down_ty,
                down_raw.clone(),
                dn_m,
                dff,
                true,
                &down_cpu,
            )
            .unwrap_or_else(|e| panic!("native: {e}"));
            assert!(!p.rown.is_empty(), "native pack produced no rown face");
            p
        },
        x_dn.clone(),
        Kind::Native(down_ty)
    );

    println!(
        "{:<16} {:>6} {:<12} {:<34} {:>10} {:>12} {:>10} {:>8} {:>12} {:>12}",
        "format",
        "proj",
        "face",
        "kernel",
        "bytes",
        "ns min",
        "ns/1024w",
        "GB/s",
        "max|diff|",
        "bound@worst"
    );
    let mut per_format: Vec<(&'static str, f64, f64, usize)> = Vec::new();
    for t in rows.iter_mut() {
        let (ns, bytes, per_1024, gbps) = bench_row(t, runs);
        let face = t.p.cpu_face();
        println!(
            "{:<16} {:>6} {:<12} {:<34} {:>10} {:>12.1} {:>10.2} {:>8.2} {:>12.3e} {:>12.3e}",
            t.format,
            t.proj,
            face,
            kernel_name(&t.p),
            bytes,
            ns,
            per_1024,
            gbps,
            t.maxdiff,
            t.bound_at_max,
        );
        let slot = per_format.iter().position(|(f, _, _, _)| *f == t.format);
        match slot {
            Some(i) => {
                per_format[i].1 += if t.proj == "gateup" { ns } else { 0.0 };
                per_format[i].2 += if t.proj == "down" { ns } else { 0.0 };
                per_format[i].3 += t.p.served_bytes();
            }
            None => per_format.push((
                t.format,
                if t.proj == "gateup" { ns } else { 0.0 },
                if t.proj == "down" { ns } else { 0.0 },
                t.p.served_bytes(),
            )),
        }
    }
    println!();
    println!(
        "{:<16} {:>12} {:>12} {:>14} {:>12} {:>14}",
        "format", "ns gateup", "ns down", "ns per expert", "B per expert", "floor 8/layer"
    );
    for (f, gu, dn, bytes) in &per_format {
        let (gu, dn) = (*gu, *dn);
        let expert = gu + dn;
        let floor = if gu > 0.0 && dn > 0.0 {
            format!("{:.3} ms", expert * 8.0 / 1e6)
        } else {
            "n/a (one dot only)".into()
        };
        println!(
            "{:<16} {:>12.1} {:>12.1} {:>14.1} {:>12} {:>14}",
            f, gu, dn, expert, bytes, floor
        );
    }
    println!();
    println!("Q6_K, Q8_0: rows left out — the tree has no f32 writer for these ggml block");
    println!("types (serve/gguf.rs and apeiron format::quant dequantize, never quantize) and no");
    println!("file on this machine carries Q6_K or Q8_0 expert slabs; the brief refuses invented");
    println!("writers. The mixed-quant ladder's cold formats cannot be served or measured today.");
    println!("The desktop's ~4 ms/layer is a 9950X3D number; everything above is THIS box's CPU.");
}
