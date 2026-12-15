//! `pq2_gpu_selftest` — the as-stored PQ2_0 gemv against the host reference, on real tensors.
//!
//! For each tensor: the chart is laid out as the file stores it ([`AsStored`]), uploaded, and one
//! random activation per trial goes up, is quantized per 32 on the device, and comes back as
//! `W·x`. Three numbers per trial: the device against the exact float product (the activation
//! quantization's error), the device against the kernel's own arithmetic emulated on the host
//! (the kernel's error), and the exact product against that arithmetic (the same quantization
//! error, measured without the device in the way).
//!
//! ```text
//! pq2_gpu_selftest <model.gguf> [tensor ...] [--trials N] [--local 128]
//! ```
//! Every stdout line is one JSON object; notes go to stderr, prefixed `#`.

//! Owner rule e14429: the host references here form a weight value per weight — they are the
//! ORACLE's side of the kernel's control and exist only under the `oracle` feature.
#![cfg(feature = "oracle")]

use std::io::Write;
use std::time::Instant;

use modelfold::gpu::{Dispatch, Gpu, Pipeline};
use modelfold::simt::{gemv_dp4a_pq2_bytes, Carrier};
use modelfold::simt_nn::quantize_vec_bytes;
use peregrine::serve::bonsai::chart::AsStored;
use peregrine::serve::gguf::Gguf;
use rayon::prelude::*;

const DEFAULTS: [&str; 5] = [
    "blk.0.ffn_gate.weight",
    "blk.0.ffn_down.weight",
    "blk.0.ssm_out.weight",
    "blk.3.attn_q.weight",
    "output.weight",
];

fn note(s: &str) {
    let mut o = std::io::stderr().lock();
    let _ = writeln!(o, "# {s}");
}

fn flagu(args: &[String], name: &str, default: usize) -> usize {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).and_then(|v| v.parse().ok()))
        .unwrap_or(default)
}

fn bytes_of<T>(s: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
}

/// A small xorshift: the activations only need to be reproducible, not good.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f32 / (1u64 << 53) as f32) * 2.0 - 1.0
    }
}

fn rms(d: &[f64]) -> f64 {
    (d.iter().map(|v| v * v).sum::<f64>() / d.len().max(1) as f64).sqrt()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(path) = args.first().cloned() else {
        note("usage: pq2_gpu_selftest <model.gguf> [tensor ...] [--trials N] [--local 128]");
        std::process::exit(64);
    };
    let trials = flagu(&args, "--trials", 3);
    let local = flagu(&args, "--local", 128) as u32;
    let mut names: Vec<String> = args
        .iter()
        .skip(1)
        .filter(|a| !a.starts_with("--") && a.parse::<usize>().is_err())
        .cloned()
        .collect();
    if names.is_empty() {
        names.extend(DEFAULTS.iter().map(|s| s.to_string()));
    }
    let g = Gguf::open(&path).unwrap_or_else(|e| {
        note(&format!("open {path}: {e}"));
        std::process::exit(66);
    });
    let gpu = Gpu::new().unwrap_or_else(|e| {
        note(&format!("no Vulkan compute device: {e}"));
        std::process::exit(70);
    });
    let dpw = Carrier::Q2.pack() / 4;
    note(&format!(
        "device {} (Q2 pack {}, activation phases {}), {trials} trials, local {local}",
        gpu.device_name(),
        Carrier::Q2.pack(),
        dpw
    ));
    let mut device_bytes = 0usize;
    for name in &names {
        let t0 = Instant::now();
        let ch = AsStored::from_gguf(&g, name).unwrap_or_else(|e| {
            note(&e);
            std::process::exit(65);
        });
        let t_chart = t0.elapsed().as_secs_f64();
        let (m, k) = (ch.m as u32, ch.k as u32);
        device_bytes += ch.device_bytes();
        let t0 = Instant::now();
        let pipe: Pipeline = gpu.pipeline(&gemv_dp4a_pq2_bytes(m, k, local, 1), 6);
        let p_q = gpu.pipeline(&quantize_vec_bytes(k, dpw), 4);
        let x = gpu.device_buffer(ch.k * 4);
        let xq = gpu.device_buffer((ch.k / 4) * 4);
        let sx = gpu.device_buffer((ch.k / 32) * 4);
        let xs = gpu.device_buffer((ch.k / 32) * 4);
        let (out, out_ptr) = gpu.host_read_buffer(ch.m * 4);
        let wb = gpu.upload(&ch.words);
        let dmb = gpu.upload(&ch.dm);
        let d_q = gpu.bind(&p_q, &[&x, &xq, &sx, &xs]);
        let d_g = gpu.bind(&pipe, &[&wb, &xq, &out, &dmb, &xs, &sx]);
        let t_upload = t0.elapsed().as_secs_f64();
        note(&format!(
            "{name}: {m}×{k}, chart {:.1} MiB in {t_chart:.2}s, pipelines + upload {t_upload:.2}s",
            ch.device_bytes() as f64 / 1048576.0
        ));
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ ch.m as u64 ^ ch.k as u64);
        for trial in 0..trials {
            let xv: Vec<f32> = (0..ch.k).map(|_| rng.next() * 3.0).collect();
            let t0 = Instant::now();
            gpu.staged_dispatch(
                &[(&x, bytes_of(&xv))],
                &[
                    Dispatch {
                        pipe: p_q,
                        dset: d_q,
                        groups: (1, 1),
                    },
                    Dispatch {
                        pipe,
                        dset: d_g,
                        groups: (m.div_ceil(local), 1),
                    },
                ],
            );
            let t_dev = t0.elapsed().as_secs_f64();
            let y: Vec<f64> = unsafe {
                std::slice::from_raw_parts(out_ptr.cast::<f32>(), ch.m)
                    .iter()
                    .map(|v| *v as f64)
                    .collect()
            };
            let t0 = Instant::now();
            let (ex, ke) = ch.matvec_refs(&xv);
            // the two ways a scale-word pairing goes wrong, for a mismatch to name its own cause
            let k0: Vec<f64> = (0..ch.m)
                .into_par_iter()
                .map(|r| ch.dot_kernel_offset(r, &xv, 0.0))
                .collect();
            let k2: Vec<f64> = (0..ch.m)
                .into_par_iter()
                .map(|r| ch.dot_kernel_offset(r, &xv, 2.0))
                .collect();
            let t_ref = t0.elapsed().as_secs_f64();
            let rel =
                |v: &[f64]| rms(&y.iter().zip(v).map(|(a, b)| a - b).collect::<Vec<_>>()) / rms(v);
            let dv_ke: Vec<f64> = y.iter().zip(&ke).map(|(a, b)| a - b).collect();
            let dv_ex: Vec<f64> = y.iter().zip(&ex).map(|(a, b)| a - b).collect();
            let max_ke = dv_ke.iter().fold(0f64, |a, v| a.max(v.abs()));
            let max_ex = dv_ex.iter().fold(0f64, |a, v| a.max(v.abs()));
            let r = serde_json::json!({
                "tensor": name, "m": ch.m, "k": ch.k, "trial": trial,
                "device_bytes": ch.device_bytes(), "chart_s": (t_chart * 1000.0).round() / 1000.0,
                "upload_s": (t_upload * 10000.0).round() / 1000.0,
                "device_ms": (t_dev * 1000.0).round() / 1000.0, "ref_s": (t_ref * 1000.0).round() / 1000.0,
                "rms_out": rms(&ex),
                "device_vs_kernel_rel_rms": rms(&dv_ke) / rms(&ke),
                "device_vs_kernel_max_abs": max_ke,
                "device_vs_exact_rel_rms": rel(&ex),
                "device_vs_exact_max_abs": max_ex,
                "device_vs_kernel_offset0_rel_rms": rel(&k0),
                "device_vs_kernel_offset2_rel_rms": rel(&k2),
                "argmax_agree_kernel": y.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|e| e.0)
                    == ke.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|e| e.0),
            });
            println!("{r}");
            let _ = std::io::stdout().flush();
        }
        // modelfold frees nothing until the device is dropped: this chart stays resident
    }
    let r = serde_json::json!({"kind": "end", "charts_device_bytes": device_bytes});
    println!("{r}");
    std::process::exit(0);
}
