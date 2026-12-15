//! `fwht_selftest` — the device Hadamard stage against the host fold, on the real sign vectors.
//!
//! For each input width the checkpoint folds (5120 hidden, 6144 the grouped GDN value heads,
//! 17408 the FFN), a random activation goes up, the kernel applies `H·(s ⊙ (P·x))` in place and
//! the result comes back; the host's [`HadamardFold::fold_activation`] is the reference. Rel RMS
//! and max abs per trial, the dispatch time, and the device name on stderr.
//!
//! For the grouped width the row also carries the rel error against every other pairing a
//! gather can be built with — no gather, the inverse permutation, signs taken at the source
//! index, the two head indices swapped — so that a mismatch names its own cause; the plain widths
//! report the same fields against their (identical) selves.
//!
//! ```text
//! fwht_selftest <model.gguf> [--trials N] [--local 128]
//! ```

use std::io::Write;
use std::time::Instant;

use modelfold::gpu::{Dispatch, Gpu, Pipeline};
use modelfold::simt_nn::fwht_sign_bytes;
use peregrine::serve::fwht_f32;
use peregrine::serve::gguf::Gguf;
use peregrine::serve::HadamardFold;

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

/// `fold·x` with the gather `g` (grouped index → source index) and the sign rule `sign_at_source`:
/// the host fold is `g = tiled`, `sign_at_source = false`.
fn candidate(
    fold: &HadamardFold,
    k: usize,
    signs: &[f32],
    x: &[f32],
    g: impl Fn(usize) -> usize,
    sign_at_source: bool,
) -> Vec<f32> {
    let mut v: Vec<f32> = (0..k)
        .map(|j| {
            let src = g(j);
            let s = if sign_at_source { signs[src] } else { signs[j] };
            s * x[src]
        })
        .collect();
    for c in v.chunks_mut(fold.block) {
        fwht_f32(c);
    }
    v
}

/// The grouped GDN shape: (head dim, key heads, value heads per key head).
type Grouped = (u32, u32, u32);
/// A self-test case: the tensor whose fold is exercised, its input width, its gather.
type Case = (&'static str, usize, Option<Grouped>);

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(path) = args.first().cloned() else {
        note("usage: fwht_selftest <model.gguf> [--trials N] [--local 128]");
        std::process::exit(64);
    };
    let trials = flagu(&args, "--trials", 3);
    let local = flagu(&args, "--local", 128) as u32;
    let g = Gguf::open(&path).unwrap_or_else(|e| {
        note(&format!("open {path}: {e}"));
        std::process::exit(66);
    });
    let fold = HadamardFold::from_gguf(&g)
        .unwrap_or_else(|e| {
            note(&e);
            std::process::exit(65);
        })
        .unwrap_or_else(|| {
            note("no prism.hadamard.* in this file");
            std::process::exit(65);
        });
    let hd = g.arch_i64("ssm.state_size").unwrap_or(128) as usize;
    let nk = g.arch_i64("ssm.group_count").unwrap_or(16) as usize;
    let nv = g.arch_i64("ssm.time_step_rank").unwrap_or(48) as usize;
    let (rep, rem) = (nv / nk, nv % nk);
    assert_eq!(
        rem, 0,
        "GDN value heads {nv} not a multiple of key heads {nk}"
    );
    let gpu = Gpu::new().unwrap_or_else(|e| {
        note(&format!("no Vulkan compute device: {e}"));
        std::process::exit(70);
    });
    note(&format!(
        "device {}; fold block {}, grouped GDN shape {hd}×{nk}×{rep}",
        gpu.device_name(),
        fold.block
    ));
    let cases: [Case; 4] = [
        ("blk.0.ffn_gate.weight", 5120, None),
        (
            "blk.0.ssm_out.weight",
            hd * nk * rep,
            Some((hd as u32, nk as u32, rep as u32)),
        ),
        ("blk.0.ffn_down.weight", 17408, None),
        ("output.weight", 5120, None),
    ];
    for (name, k, grouped) in cases {
        let Some((_, signs)) = fold.signs.iter().find(|(w, _)| *w == k) else {
            note(&format!("{name}: no sign vector of width {k}"));
            std::process::exit(65);
        };
        let pipe: Pipeline = gpu.pipeline(
            &fwht_sign_bytes(k as u32, fold.block as u32, local, grouped),
            2,
        );
        let (x, x_ptr) = gpu.host_read_buffer(k * 4);
        let sb = gpu.upload(signs);
        let d = gpu.bind(&pipe, &[&x, &sb]);
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ k as u64);
        for trial in 0..trials {
            let xv: Vec<f32> = (0..k).map(|_| rng.next() * 3.0).collect();
            let t0 = Instant::now();
            gpu.staged_dispatch(
                &[(&x, bytes_of(&xv))],
                &[Dispatch {
                    pipe,
                    dset: d,
                    groups: (1, 1),
                }],
            );
            let t_dev = t0.elapsed().as_secs_f64();
            let y: Vec<f64> = unsafe { std::slice::from_raw_parts(x_ptr.cast::<f32>(), k) }
                .iter()
                .map(|v| *v as f64)
                .collect();
            // the reference: gather tiled→grouped, signs at the grouped index
            let mut r = xv.clone();
            fold.fold_activation(
                name,
                k,
                &mut r,
                grouped.map(|(a, b, c)| (a as usize, b as usize, c as usize)),
            )
            .unwrap_or_else(|e| {
                note(&e);
                std::process::exit(65);
            });
            // the other pairings a gather can be built with (identity for the plain widths)
            let (id, inv, srcsign, swap) = match grouped {
                None => (r.clone(), r.clone(), r.clone(), r.clone()),
                Some((hd, nk, rep)) => {
                    let (hd, nk, rep) = (hd as usize, nk as usize, rep as usize);
                    // grouped j = d + hd·r + hd·rep·ki  ↔  tiled t = d + hd·ki + hd·nk·r
                    let to_tiled = |j: usize| {
                        let (d, q) = (j % hd, j / hd);
                        d + (q / rep) * hd + (q % rep) * hd * nk
                    };
                    let to_grouped = |t: usize| {
                        let (d, q) = (t % hd, t / hd);
                        d + (q % nk) * hd + (q / nk) * hd * rep
                    };
                    (
                        candidate(&fold, k, signs, &xv, |j| j, false),
                        candidate(&fold, k, signs, &xv, to_grouped, false),
                        candidate(&fold, k, signs, &xv, to_tiled, true),
                        // the two head indices with their roles swapped: j read as
                        // d + hd·(k_i + rep·r_i) against the tiled d + hd·(r + nk·k_i)
                        candidate(
                            &fold,
                            k,
                            signs,
                            &xv,
                            |j| {
                                let (d, q) = (j % hd, j / hd);
                                d + (q % rep) * hd * nk + (q / rep) * hd
                            },
                            false,
                        ),
                    )
                }
            };
            let rel = |v: &[f32]| {
                let vf: Vec<f64> = v.iter().map(|a| *a as f64).collect();
                rms(&y.iter().zip(&vf).map(|(a, b)| a - b).collect::<Vec<_>>()) / rms(&vf)
            };
            let rf: Vec<f64> = r.iter().map(|v| *v as f64).collect();
            let dv: Vec<f64> = y.iter().zip(&rf).map(|(a, b)| a - b).collect();
            let row = serde_json::json!({
                "case": name, "k": k, "grouped": grouped, "trial": trial,
                "device_ms": (t_dev * 1e3).round() / 1e3,
                "rms_ref": rms(&rf),
                "device_vs_host_rel_rms": rms(&dv) / rms(&rf),
                "device_vs_host_max_abs": dv.iter().fold(0f64, |a, v| a.max(v.abs())),
                "device_vs_no_gather_rel_rms": rel(&id),
                "device_vs_inverse_gather_rel_rms": rel(&inv),
                "device_vs_sign_at_source_rel_rms": rel(&srcsign),
                "device_vs_swapped_heads_rel_rms": rel(&swap),
            });
            println!("{row}");
            let _ = std::io::stdout().flush();
        }
        note(&format!(
            "{name}: kernel, sign buffer and activation stay resident until the device is dropped"
        ));
    }
    std::process::exit(0);
}
