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

/// **THE device parity (Orca item 523): the same single-layer bound on the GPU.** For every folded
/// projection of block 0 (GDN), the first attention block and the head, the device chain
/// `[FWHT + signs (+ grouped gather) → gemv]` over the file's bytes, in both forms — the DP4A gemv
/// over int8-quantized activations and the float gemv over the folded activation as it stands —
/// against the cfg(test) oracle's f64 dot of the un-folded rows. The float form is asserted under
/// PR #84's bound (`max_abs_diff < 1e-3`); the int8 form's number is reported beside it, because
/// the activation quantizer's error is what it is and the bound is not loosened for it.
/// `#[ignore]`d (a Vulkan device and `BONSAI_GGUF`), run explicitly on the GPU host.
#[test]
#[ignore = "needs a Vulkan device and BONSAI_GGUF (the official GGUF)"]
fn device_parity_on_the_official_file() {
    use crate::serve::bonsai::chart;
    use modelfold::gpu::{Dispatch, Gpu};
    use modelfold::simt::gemv_dp4a_pq2_bytes;
    use modelfold::simt_nn::add_vec_bytes;
    use modelfold::simt_nn::fwht_sign_bytes;
    use modelfold::simt_nn::gemv_pq2_f32_bytes;
    use modelfold::simt_nn::quantize_residual_vec_bytes;
    use modelfold::simt_nn::quantize_vec_bytes;
    const LOCAL: u32 = 128;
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
    let p0 = format!("blk.0.");
    let p3 = format!("blk.{attn_block}.");
    let cases: Vec<(&str, String, Option<(usize, usize, usize)>)> = vec![
        ("blk.0.attn_qkv", format!("{p0}attn_qkv.weight"), None),
        ("blk.0.attn_gate", format!("{p0}attn_gate.weight"), None),
        ("blk.0.ssm_out", format!("{p0}ssm_out.weight"), grouped),
        ("blk.0.ffn_gate", format!("{p0}ffn_gate.weight"), None),
        ("blk.0.ffn_up", format!("{p0}ffn_up.weight"), None),
        ("blk.0.ffn_down", format!("{p0}ffn_down.weight"), None),
        ("blk.3.attn_q", format!("{p3}attn_q.weight"), None),
        ("blk.3.attn_k", format!("{p3}attn_k.weight"), None),
        ("blk.3.attn_v", format!("{p3}attn_v.weight"), None),
        ("blk.3.attn_output", format!("{p3}attn_output.weight"), None),
        ("blk.3.ffn_down", format!("{p3}ffn_down.weight"), None),
        ("output", "output.weight".to_string(), None),
    ];
    let gpu = Gpu::new().expect("vulkan device");
    eprintln!("# device {}", gpu.device_name());
    let rows = 256usize;
    let mut r = rng(20261216);
    let mut worst_f32 = 0f64;
    let mut worst_i8 = 0f64;
    let mut worst_hl = 0f64;
    let (mut ok_i8, mut n_i8) = (0usize, 0usize);
    for (label, name, grp) in &cases {
        let t = g.tensor(name).expect("tensor");
        let (k, m_all) = (t.dims[0] as usize, t.dims[1] as usize);
        let m = rows.min(m_all);
        let raw = g
            .tensor_bytes_prefix(t, (m * k / 128 * 34) as u64)
            .expect("bytes");
        let x: Vec<f64> = (0..k).map(|_| r()).collect();
        let xb: Vec<u8> = x.iter().flat_map(|v| (*v as f32).to_le_bytes()).collect();
        let signs: Vec<f32> = fold
            .signs
            .iter()
            .find(|(w, _)| *w == k)
            .map(|(_, s)| s.clone())
            .unwrap_or_else(|| vec![1.0; k]);
        // the oracle: the un-folded rows, f64 dot
        let mut w = g.dequant_prefix(name, m * k).expect("test-only dequant");
        fold.unfold(name, &mut w, k, *grp)
            .expect("test-only un-fold");
        let y_oracle: Vec<f64> = (0..m)
            .map(|rr| (0..k).map(|j| f64::from(w[rr * k + j]) * x[j]).sum::<f64>())
            .collect();
        let rms = (y_oracle.iter().map(|v| v * v).sum::<f64>() / m as f64).sqrt();
        // the device, once per form
        let run = |act: chart::Act, worst: &mut f64, under: &mut usize, n: &mut usize| {
            let xbuf = gpu.device_buffer(k * 4);
            let (y, y_ptr) = gpu.host_read_buffer(m * 4);
            let sb = gpu.upload(&signs);
            let p_fw = gpu.pipeline(
                &fwht_sign_bytes(
                    k as u32,
                    fold.block as u32,
                    LOCAL,
                    grp.map(|(h, c, d)| (h as u32, c as u32, d as u32)),
                ),
                2,
            );
            let d_fw = gpu.bind(&p_fw, &[&xbuf, &sb]);
            let mut list = vec![Dispatch {
                pipe: p_fw,
                dset: d_fw,
                groups: (1, 1),
            }];
            let (words, dmw) = match act {
                chart::Act::F32 => modelfold::simt_nn::pq2_f32_layout(&raw, m, k),
                _ => chart::layout(&raw, m, k),
            };
            let wb = gpu.upload(&words);
            let dmb = gpu.upload(&dmw);
            let pipe;
            let groups;
            match act {
                chart::Act::F32 => {
                    pipe = gpu.pipeline(&gemv_pq2_f32_bytes(m as u32, k as u32, LOCAL), 4);
                    let dset = gpu.bind(&pipe, &[&wb, &dmb, &xbuf, &y]);
                    groups = ((m as u32).div_ceil(LOCAL / 32), 1);
                    list.push(Dispatch { pipe, dset, groups });
                }
                chart::Act::Int8 | chart::Act::Int8Hl => {
                    let xq = gpu.device_buffer(k);
                    let sx = gpu.device_buffer(k / 32 * 4);
                    let xs = gpu.device_buffer(k / 32 * 4);
                    let p_q = gpu.pipeline(&quantize_vec_bytes(k as u32, 4), 4);
                    let d_q = gpu.bind(&p_q, &[&xbuf, &xq, &sx, &xs]);
                    list.push(Dispatch {
                        pipe: p_q,
                        dset: d_q,
                        groups: (1, 1),
                    });
                    pipe = gpu.pipeline(&gemv_dp4a_pq2_bytes(m as u32, k as u32, LOCAL, 1), 6);
                    groups = ((m as u32).div_ceil(LOCAL), 1);
                    // the residual pass FIRST (it rewrites the first chart's block sums to the
                    // reconstructed `sx·Σxq`, so the two gemvs' offsets add up to `Σx`), then the
                    // two gemvs and their sum
                    let second = if act == chart::Act::Int8Hl {
                        let xq2 = gpu.device_buffer(k);
                        let sx2 = gpu.device_buffer(k / 32 * 4);
                        let xs2 = gpu.device_buffer(k / 32 * 4);
                        let y2 = gpu.device_buffer(m * 4);
                        let p_r = gpu.pipeline(&quantize_residual_vec_bytes(k as u32, 4), 7);
                        let d_r = gpu.bind(&p_r, &[&xbuf, &xq, &sx, &xq2, &sx2, &xs2, &xs]);
                        list.push(Dispatch {
                            pipe: p_r,
                            dset: d_r,
                            groups: (1, 1),
                        });
                        let d2 = gpu.bind(&pipe, &[&wb, &xq2, &y2, &dmb, &xs2, &sx2]);
                        let p_a = gpu.pipeline(&add_vec_bytes(m as u32, LOCAL), 3);
                        let d_a = gpu.bind(&p_a, &[&y, &y2, &y]);
                        Some((d2, p_a, d_a))
                    } else {
                        None
                    };
                    let dset = gpu.bind(&pipe, &[&wb, &xq, &y, &dmb, &xs, &sx]);
                    list.push(Dispatch { pipe, dset, groups });
                    if let Some((d2, p_a, d_a)) = second {
                        list.push(Dispatch {
                            pipe,
                            dset: d2,
                            groups,
                        });
                        list.push(Dispatch {
                            pipe: p_a,
                            dset: d_a,
                            groups,
                        });
                    }
                }
            }
            gpu.staged_dispatch(&[(&xbuf, &xb)], &list);
            let y_dev: Vec<f64> = unsafe { std::slice::from_raw_parts(y_ptr.cast::<f32>(), m) }
                .iter()
                .map(|v| *v as f64)
                .collect();
            let max = y_dev
                .iter()
                .zip(&y_oracle)
                .map(|(a, b)| (a - b).abs())
                .fold(0f64, f64::max);
            let am = y_dev
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0
                == y_oracle
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0;
            *worst = worst.max(max);
            *n += 1;
            *under += (max < 1e-3) as usize;
            eprintln!(
                "device parity {act:?} {label} ({m} of {m_all} rows x {k}{}): max_abs_diff = {max:.3e}, rel {:.2e}, argmax {} (bound 1e-3)",
                if grp.is_some() { ", grouped" } else { "" },
                max / rms.max(1e-30),
                am
            );
        };
        let (mut under, mut n) = (0usize, 0usize);
        run(chart::Act::Int8Hl, &mut worst_hl, &mut under, &mut n);
        assert_eq!(
            under, 1,
            "{label}: the two-pass int8 form is under the bound"
        );
        (under, n) = (0usize, 0usize);
        run(chart::Act::F32, &mut worst_f32, &mut under, &mut n);
        assert_eq!(under, 1, "{label}: the float form is under the bound");
        (under, n) = (0usize, 0usize);
        run(chart::Act::Int8, &mut worst_i8, &mut under, &mut n);
        ok_i8 += under;
        n_i8 += n;
    }
    eprintln!(
        "# device parity over {} projections (bound 1e-3): two-pass int8 worst max_abs_diff {worst_hl:.3e}; float form worst {worst_f32:.3e}; one-pass int8 worst {worst_i8:.3e}, under the bound on {ok_i8}/{n_i8}",
        cases.len()
    );
    assert!(
        worst_hl < 1e-3,
        "the two-pass int8 form's device parity {worst_hl:.3e} is not under 1e-3"
    );
    assert!(
        worst_f32 < 1e-3,
        "the float form's device parity {worst_f32:.3e} is not under 1e-3"
    );
}
