//! THE DEVICE parity for the as-stored path (Orca item 523), feature `gpu`: the device chain's
//! `[fold → quantize(s) → gemv(s)]` per projection, in its three gemv forms, against the cfg(test)
//! oracle on the official file — PR #84's single-layer bound, on the GPU. `#[ignore]`d: a Vulkan
//! device and `BONSAI_GGUF`; run explicitly on the GPU host.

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
/// kernels, against the CPU kernel and the oracle.** For every folded projection of block 0
/// (GDN), the first attention block and the head, the device path `[host fold (apeiron's
/// fwht_fixed) → int8 chart (apeiron's quantizer) → apeiron's Q2 chart gemv]` over the file's
/// bytes is compared twice: against the CPU as-stored kernel (`pq2_rows`, PR #84's, the harness)
/// — the device kernel's parity to the CPU kernel — and against the cfg(test) oracle's f64 dot of
/// the un-folded rows, where PR #84's 1e-3 bound is stated and the int8 activation chart's
/// distance from it is reported, not loosened. `#[ignore]`d (a Vulkan device and `BONSAI_GGUF`),
/// run explicitly on the GPU host.
#[test]
#[ignore = "needs a Vulkan device and BONSAI_GGUF (the official GGUF)"]
fn device_parity_on_the_official_file() {
    use super::ternary_gemv::{pq2_rows, Pq2AsStored};
    use crate::serve::bonsai::chart;
    use apeiron::gpu::nn::quantize_vec_bytes;
    use apeiron::gpu::simt::dp4a::gemv_dp4a_pq2_bytes;
    use apeiron::gpu::simt::Carrier;
    use modelfold::gpu::{Dispatch, Gpu};
    const LOCAL: u32 = 128;
    const DPW: u32 = Carrier::Q2.pack() / 4;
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
    let mut worst_oracle = 0f64;
    for (label, name, grp) in &cases {
        let t = g.tensor(name).expect("tensor");
        let (k, m_all) = (t.dims[0] as usize, t.dims[1] as usize);
        let m = rows.min(m_all);
        let raw = g
            .tensor_bytes_prefix(t, (m * k / 128 * 34) as u64)
            .expect("bytes");
        let x: Vec<f64> = (0..k).map(|_| r()).collect();
        // the CPU kernel (the harness): PR #84's pq2_gemv over the same bytes, the fold applied
        let face = Pq2AsStored::from_gguf(&g, std::sync::Arc::new(fold.clone()), &[name], *grp)
            .expect("the CPU as-stored face");
        let y_cpu: Vec<f32> = pq2_rows(
            &face,
            &x.iter().map(|v| *v as f32).collect::<Vec<_>>(),
            &(0..m).collect::<Vec<_>>(),
        );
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
        let (am_c, _) = y_cpu
            .iter()
            .enumerate()
            .max_by(|aa, bb| aa.1.total_cmp(bb.1))
            .unwrap();
        worst_cpu = worst_cpu.max(d_cpu);
        worst_oracle = worst_oracle.max(d_oracle);
        eprintln!(
            "device parity {label} ({m} of {m_all} rows x {k}{}): vs CPU kernel max_abs_diff = {d_cpu:.3e} (rel {:.2e}); vs oracle max_abs_diff = {d_oracle:.3e} (bound 1e-3 {}), argmax {}",
            if grp.is_some() { ", grouped" } else { "" },
            d_cpu / rms.max(1e-30),
            if d_oracle < 1e-3 { "met" } else { "NOT met (the int8 activation chart)" },
            if am_d == am_c { "agrees" } else { "DIFFERS" },
        );
    }
    eprintln!(
        "device parity on apeiron's kernels: worst vs CPU kernel {worst_cpu:.3e}; worst vs oracle {worst_oracle:.3e} (PR #84's 1e-3 bound, stated)"
    );
}
