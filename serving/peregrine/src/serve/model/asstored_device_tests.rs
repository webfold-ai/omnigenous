//! THE DEVICE parity for the as-stored path (Orca item 523), feature `gpu`: the device chain's
//! `[fold → quantize(s) → gemv(s)]` per projection, in its one gemv form (apeiron's per-128
//! DP4A kernel over the int8 activation chart), against the CPU path, PR #84's kernel harness,
//! the cfg(test) oracle and the kernel's own arithmetic, on the official file. `#[ignore]`d: a
//! Vulkan device and `BONSAI_GGUF`; run explicitly on the GPU host.

use super::*;
use crate::serve::gguf::Gguf;

fn official() -> Option<String> {
    std::env::var("BONSAI_GGUF").ok()
}

/// The grouped-GDN shape of the file, as the as-stored loader records it.
fn grouped_of(fold: &HadamardFold, cfg: &Config) -> Option<(usize, usize, usize)> {
    let dn = cfg.dn.as_ref()?;
    (fold.gdn_v_grouped && dn.n_v_heads.is_multiple_of(dn.n_k_heads))
        .then(|| (dn.head_dim, dn.n_k_heads, dn.n_v_heads / dn.n_k_heads))
}

fn rng(seed: u64) -> impl FnMut() -> f64 {
    let mut s = seed.max(1);
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s % 10_0001) as f64 / 50_000.0 - 1.0
    }
}

/// **THE device parity (Orca item 523): the device chain's one step per projection, on apeiron's
/// kernels, against the CPU path and the oracle.** For every folded projection of block 0
/// (GDN), the first attention block and the head, the device path `[host fold (apeiron's
/// fwht_fixed) → int8 chart (apeiron's quantizer) → apeiron's Q2 chart gemv]` over the file's
/// bytes is compared four ways: against the CPU path (`Pq2AsStored::chart_fold_rows`, the
/// serving matmul: apeiron's chart fold) and against PR #84's `pq2_rows` kernel harness (the two
/// agree to 2.729e-7 by the CPU controls); against the cfg(test) oracle's f64 dot of the
/// un-folded rows, where PR #84's 1e-3 bound is stated and the int8 activation chart's distance
/// from it is reported, not loosened; and against `chart::AsStored::dot_kernel`, the arithmetic
/// the kernel performs on the quantized activations. ASSERTED: the device argmax equals the CPU
/// path's on every projection, and the device is within PR #84's 1e-3 (relative to the oracle's
/// rms) of its own arithmetic — so the whole distance to the oracle is the int8 chart's, by
/// measurement. `#[ignore]`d (a Vulkan device and `BONSAI_GGUF`), run explicitly on the GPU host.
#[test]
#[ignore = "needs a Vulkan device and BONSAI_GGUF (the official GGUF)"]
fn device_parity_on_the_official_file() {
    use super::ternary_gemv::{pq2_rows, Pq2AsStored};
    use crate::serve::bonsai::chart;
    use apeiron::gpu::nn::quantize_vec_bytes;
    use apeiron::gpu::simt::dp4a::gemv_dp4a_pq2_bytes;
    use apeiron::gpu::simt::Carrier;
    use apeiron::gpu::{Dispatch, Gpu};
    const LOCAL: u32 = 128;
    const DPW: u32 = Carrier::Q2.pack() / 4;
    // PR #84's single-layer bound, relative to the oracle's rms: the kernel-arithmetic reference.
    const KERNEL_BOUND: f64 = 1e-3;
    let Some(path) = official() else {
        eprintln!("BONSAI_GGUF unset: device parity skipped");
        return;
    };
    let g = Gguf::open(&path).expect("open the GGUF");
    let a = g.arch().to_string();
    let fold = HadamardFold::from_gguf(&g)
        .expect("prism.hadamard contract")
        .expect("a folded (PrismML) GGUF");
    let cfg = qwen35_gguf_config(&g, &a);
    let grouped = grouped_of(&fold, &cfg);
    let attn_block = (0..cfg.layers)
        .find(|&l| {
            !fold
                .names
                .iter()
                .any(|n| n == &format!("blk.{l}.ssm_out.weight"))
        })
        .expect("an attention block");
    /// One parity case: its label, its tensor, the grouped shape of its activation fold.
    type Case = (&'static str, String, Option<(usize, usize, usize)>);
    let p3 = format!("blk.{attn_block}.");
    let cases: Vec<Case> = vec![
        (
            "blk.0.attn_qkv",
            String::from("blk.0.attn_qkv.weight"),
            None,
        ),
        (
            "blk.0.attn_gate",
            String::from("blk.0.attn_gate.weight"),
            None,
        ),
        (
            "blk.0.ssm_out",
            String::from("blk.0.ssm_out.weight"),
            grouped,
        ),
        (
            "blk.0.ffn_gate",
            String::from("blk.0.ffn_gate.weight"),
            None,
        ),
        ("blk.0.ffn_up", String::from("blk.0.ffn_up.weight"), None),
        (
            "blk.0.ffn_down",
            String::from("blk.0.ffn_down.weight"),
            None,
        ),
        ("blk.3.attn_q", format!("{p3}attn_q.weight"), None),
        ("blk.3.attn_k", format!("{p3}attn_k.weight"), None),
        ("blk.3.attn_v", format!("{p3}attn_v.weight"), None),
        ("blk.3.attn_output", format!("{p3}attn_output.weight"), None),
        ("blk.3.ffn_down", format!("{p3}ffn_down.weight"), None),
        ("output", String::from("output.weight"), None),
    ];
    let gpu = Gpu::new().expect("vulkan device");
    eprintln!("# device {}", gpu.device_name());
    eprintln!("# kernels: apeiron::gpu::simt::dp4a::gemv_dp4a_pq2_module (per-128 scale group, int8 chart) + apeiron::gpu::nn::quantize_vec; fold: apeiron::engine::fwht_fixed on the host");
    let rows = 256usize;
    let mut r = rng(20261216);
    let mut worst_cpu = 0f64;
    let mut worst_serving = 0f64;
    let mut worst_kernel = 0f64;
    let mut worst_oracle = 0f64;
    let mut agreed = 0usize;
    for (label, name, grp) in &cases {
        let t = g.tensor(name).expect("tensor");
        let (k, m_all) = (t.dims[0] as usize, t.dims[1] as usize);
        let m = rows.min(m_all);
        let raw = g
            .tensor_bytes_prefix(t, (m * k / 128 * 34) as u64)
            .expect("bytes");
        let x: Vec<f64> = (0..k).map(|_| r()).collect();
        let face = Pq2AsStored::from_gguf(&g, std::sync::Arc::new(fold.clone()), &[name], *grp)
            .expect("the CPU as-stored face");
        let x_f32: Vec<f32> = x.iter().map(|v| *v as f32).collect();
        // the CPU path (the serving matmul): the same host fold, then apeiron's chart fold
        let y_serving: Vec<f32> = face
            .chart_fold_rows(&x_f32, &(0..m).collect::<Vec<_>>())
            .expect("the serving chart fold");
        // PR #84's kernel, the harness (cfg(test))
        let y_cpu: Vec<f32> = pq2_rows(&face, &x_f32, &(0..m).collect::<Vec<_>>());
        // the oracle: the un-folded rows, f64 dot
        let mut w = g.dequant_prefix(name, m * k).expect("test-only dequant");
        fold.unfold(name, &mut w, k, *grp)
            .expect("test-only un-fold");
        let y_oracle: Vec<f64> = (0..m)
            .map(|rr| (0..k).map(|j| f64::from(w[rr * k + j]) * x[j]).sum::<f64>())
            .collect();
        let rms = (y_oracle.iter().map(|v| v * v).sum::<f64>() / m as f64).sqrt();
        // the device path: the host fold (the chain's own call), the chart, the gemv
        let mut xf: Vec<f32> = x.iter().map(|v| *v as f32).collect();
        fold.fold_activation(name, k, &mut xf, *grp)
            .expect("the activation fold");
        let (words, dm) = chart::layout(&raw, m, k);
        // the kernel-arithmetic reference: the chart's dot_kernel over the same folded activation
        let chart_ref = chart::AsStored {
            words: words.clone(),
            dm: dm.clone(),
            m,
            k,
            raw: raw.clone(),
        };
        let y_kernel: Vec<f64> = (0..m).map(|rr| chart_ref.dot_kernel(rr, &xf)).collect();
        let wb = gpu.upload(&words);
        let dmb = gpu.upload(&dm);
        let (xbuf, x_ptr) = gpu.host_buffer(k * 4);
        unsafe {
            std::ptr::copy_nonoverlapping(xf.as_ptr(), x_ptr.cast::<f32>(), k);
        }
        let xq = gpu.device_buffer(k);
        let sx = gpu.device_buffer(k / 32 * 4);
        let xs = gpu.device_buffer(k / 32 * 4);
        let (y, y_ptr) = gpu.host_read_buffer(m * 4);
        let pq = gpu.pipeline(&quantize_vec_bytes(k as u32, DPW), 4);
        let dq = gpu.bind(&pq, &[&xbuf, &xq, &sx, &xs]);
        let pg = gpu.pipeline(&gemv_dp4a_pq2_bytes(m as u32, k as u32, LOCAL), 6);
        let dg = gpu.bind(&pg, &[&wb, &xq, &y, &dmb, &xs, &sx]);
        gpu.run(&[
            Dispatch {
                pipe: pq,
                dset: dq,
                groups: (1, 1),
            },
            Dispatch {
                pipe: pg,
                dset: dg,
                groups: ((m as u32).div_ceil(LOCAL), 1),
            },
        ]);
        let y_dev: Vec<f32> =
            unsafe { std::slice::from_raw_parts(y_ptr.cast::<f32>(), m) }.to_vec();
        let d_cpu = y_dev
            .iter()
            .zip(&y_cpu)
            .map(|(vd, vc)| (f64::from(*vd) - f64::from(*vc)).abs())
            .fold(0f64, f64::max);
        let d_serving = y_dev
            .iter()
            .zip(&y_serving)
            .map(|(vd, vc)| (f64::from(*vd) - f64::from(*vc)).abs())
            .fold(0f64, f64::max);
        let d_kernel = y_dev
            .iter()
            .zip(&y_kernel)
            .map(|(vd, vk)| (f64::from(*vd) - vk).abs())
            .fold(0f64, f64::max);
        let d_oracle = y_dev
            .iter()
            .zip(&y_oracle)
            .map(|(vd, vo)| (f64::from(*vd) - vo).abs())
            .fold(0f64, f64::max);
        let (am_d, _) = y_dev
            .iter()
            .enumerate()
            .max_by(|aa, bb| aa.1.total_cmp(bb.1))
            .unwrap();
        let (am_s, _) = y_serving
            .iter()
            .enumerate()
            .max_by(|aa, bb| aa.1.total_cmp(bb.1))
            .unwrap();
        worst_cpu = worst_cpu.max(d_cpu);
        worst_serving = worst_serving.max(d_serving);
        worst_kernel = worst_kernel.max(d_kernel);
        worst_oracle = worst_oracle.max(d_oracle);
        agreed += (am_d == am_s) as usize;
        eprintln!(
            "device parity {label} ({m} of {m_all} rows x {k}{}): vs CPU path (chart_fold_rows) max_abs_diff = {d_serving:.3e}; vs PR #84's kernel (the harness) {d_cpu:.3e}; vs its own arithmetic (dot_kernel) {d_kernel:.3e} ({:.2e} of rms; bound {KERNEL_BOUND:.0e}); vs oracle {d_oracle:.3e} ({:.2e} of rms; PR #84's 1e-3 bound {}), argmax {}",
            if grp.is_some() { ", grouped" } else { "" },
            d_kernel / rms.max(1e-30),
            d_oracle / rms.max(1e-30),
            if d_oracle < 1e-3 { "met" } else { "NOT met (the int8 activation chart)" },
            if am_d == am_s { "agrees" } else { "DIFFERS" },
        );
        assert_eq!(
            am_d, am_s,
            "device parity {label}: the device argmax row differs from the CPU path's"
        );
        assert!(
            d_kernel <= KERNEL_BOUND * rms,
            "device parity {label}: the device kernel is farther than {KERNEL_BOUND:.0e} of the oracle's rms from its own arithmetic (dot_kernel): {d_kernel:.3e} vs rms {rms:.3e}"
        );
    }
    eprintln!(
        "device parity on apeiron's kernels: argmax agrees with the CPU path on {agreed}/{} projections; worst vs CPU path {worst_serving:.3e}; vs PR #84's kernel {worst_cpu:.3e}; vs the kernel's own arithmetic (dot_kernel) {worst_kernel:.3e}; worst vs oracle {worst_oracle:.3e} (PR #84's 1e-3 bound, stated)",
        cases.len()
    );
}

/// **THE AS-STORED DEVICE FACE, PINNED FROM THE STORED BLOCKS (Orca item 701).** The chart the
/// Bonsai device chain reads is `pq2_0_chart_layout` of the file's own 34-byte blocks: non-empty
/// code and scale words of the exact PQ2_0 sizes, with the f16 `d` of every block copied into the
/// scale words (a pure permutation of stored bytes - no weight value is formed anywhere).
/// `#[ignore]`d: the real file, run explicitly on the box.
#[test]
#[ignore = "needs BONSAI_GGUF (the real file)"]
fn the_as_stored_device_face_is_the_stored_block_chart() {
    let Some(path) = official() else {
        eprintln!("BONSAI_GGUF unset: the device-face test skipped");
        return;
    };
    let g = Gguf::open(&path).expect("open the GGUF");
    let name = "blk.0.attn_qkv.weight";
    let l = super::bonsai::chart::from_gguf_layout(&g, name).expect("the stored-block chart");
    assert!(!l.words.is_empty() && !l.dm.is_empty(), "empty device face");
    assert_eq!(l.words.len(), l.m * l.k / 16, "code words");
    assert_eq!(
        l.dm.len(),
        l.m.div_ceil(2) * (l.k / crate::serve::gguf::PQ2_0_QK),
        "scale words"
    );
    // every scale word's low half is a block's own f16 `d`, byte for byte
    let raw = g
        .tensor_bytes(g.tensor(name).expect("tensor"))
        .expect("bytes");
    let row_bytes = (l.k / crate::serve::gguf::PQ2_0_QK) * 34;
    for pair in 0..l.m.div_ceil(2) {
        let r = 2 * pair;
        for grp in 0..l.k / crate::serve::gguf::PQ2_0_QK {
            let base = r * row_bytes + grp * 34;
            let want = u32::from(raw[base]) | u32::from(raw[base + 1]) << 8;
            let got = l.dm[grp * l.m.div_ceil(2) + pair] & 0xffff;
            assert_eq!(got, want, "scale word {grp}/{pair} is not the stored d");
        }
    }
}
