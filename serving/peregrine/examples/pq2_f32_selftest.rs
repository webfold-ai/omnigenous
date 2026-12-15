//! `pq2_f32_selftest` — the float-form PQ2_0 gemv (`gemv_pq2_f32`) on SYNTHETIC blocks against
//! the CPU kernel (`pq2_gemv`) on the same bytes: the exact arithmetic, no model file. Writes the
//! module to `--spv FILE` when asked (for `spirv-val`).
//!
//! ```text
//! pq2_f32_selftest [--m 1024] [--k 5120] [--local 128] [--spv FILE]
//! ```
#![cfg(feature = "gpu")]

use modelfold::gpu::{Dispatch, Gpu};
use modelfold::simt_nn::gemv_pq2_f32_bytes;
use modelfold::simt_nn::gemv_pq2_f32_module;
use modelfold::simt_nn::gemv_pq2_f32_module_probe;
use modelfold::simt_nn::pq2_f32_layout;
use peregrine::serve::f32_to_f16;
use peregrine::serve::ternary_gemv::pq2_gemv;

/// `--probe 20`: the int8 one-pass, int8 two-pass and float forms of the PQ2_0 gemv on synthetic
/// blocks against the CPU kernel (`pq2_gemv`): the activation-quantization ladder in one run.
#[allow(clippy::too_many_lines)]
fn three_forms(k: usize, m: usize, local: u32) {
    use modelfold::simt::{gemv_dp4a_pq2_bytes, Carrier};
    use modelfold::simt_nn::add_vec_bytes;
    use modelfold::simt_nn::quantize_residual_vec_bytes;
    use modelfold::simt_nn::quantize_vec_bytes;
    let gpu = Gpu::new().expect("vulkan device");
    eprintln!("# three forms on {}, m {m} k {k}", gpu.device_name());
    let dpw = Carrier::Q2.pack() / 4;
    let kb = k / 128;
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f32 / (1u64 << 53) as f32
    };
    let mut raw = vec![0u8; m * kb * 34];
    for b in 0..m * kb {
        let d = 0.01 + 0.02 * next();
        raw[b * 34..b * 34 + 2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
        for j in 0..32 {
            raw[b * 34 + 2 + j] = (next() * 256.0) as u8 & 0b1111_1111;
            // ternary: no q = 3
            if j % 4 == 3 {
                raw[b * 34 + 2 + j] &= 0b11_11_11_11;
            }
        }
    }
    // clear the q = 3 codes to q = 2 (the file never carries 3)
    for byte in raw.chunks_exact_mut(34).flat_map(|c| c[2..34].iter_mut()) {
        let mut v = *byte;
        for l in 0..4 {
            if (v >> (2 * l)) & 3 == 3 {
                v &= !(3 << (2 * l));
                v |= 2 << (2 * l);
            }
        }
        *byte = v;
    }
    let x: Vec<f32> = (0..k).map(|_| next() * 2.0 - 1.0).collect();
    let mut y_cpu = vec![0f32; m];
    pq2_gemv(&mut y_cpu, &x, &raw, k);
    let xb: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let xbuf = gpu.device_buffer(k * 4);
    let (y, y_ptr) = gpu.host_read_buffer(m * 4);
    let (y2, y2_ptr) = gpu.host_read_buffer(m * 4);
    let xq = gpu.device_buffer(k);
    let sx = gpu.device_buffer(k / 32 * 4);
    let xs = gpu.device_buffer(k / 32 * 4);
    let xq2 = gpu.device_buffer(k);
    let sx2 = gpu.device_buffer(k / 32 * 4);
    let xs2 = gpu.device_buffer(k / 32 * 4);
    let (codes, d) = pq2_f32_layout(&raw, m, k);
    let (words, dmw) = {
        // the k-packed chart, as peregrine's chart::layout: W[(b·8+c)·m + r] = the row's code bytes 4c..4c+4
        let mut words = vec![0u32; (k / 16) * m];
        let mut dm = vec![0u32; kb.div_ceil(2) * m];
        for r in 0..m {
            for b in 0..kb {
                let o = (r * kb + b) * 34;
                for c in 0..8 {
                    words[(b * 8 + c) * m + r] = u32::from_le_bytes([
                        raw[o + 2 + c * 4],
                        raw[o + 3 + c * 4],
                        raw[o + 4 + c * 4],
                        raw[o + 5 + c * 4],
                    ]);
                }
                let f16 = u16::from_le_bytes([raw[o], raw[o + 1]]) as u32;
                let w = &mut dm[(b / 2) * m + r];
                if b % 2 == 0 {
                    *w = (*w & 0xffff_0000) | f16;
                } else {
                    *w = (*w & 0x0000_ffff) | (f16 << 16);
                }
            }
        }
        (words, dm)
    };
    let read = |p: *mut u8| unsafe { std::slice::from_raw_parts(p.cast::<f32>(), m) }.to_vec();
    let report = |label: &str, yv: &[f32]| {
        let max = (0..m)
            .map(|r| (yv[r] as f64 - y_cpu[r] as f64).abs())
            .fold(0f64, f64::max);
        let rms = (y_cpu.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / m as f64).sqrt();
        let rel = ((0..m)
            .map(|r| (yv[r] as f64 - y_cpu[r] as f64).powi(2))
            .sum::<f64>()
            / m as f64)
            .sqrt()
            / rms;
        eprintln!(
            "# {label}: max_abs_diff {max:.3e}, rel_rms {rel:.3e} (y rms {rms:.3}); y[0..3] {:?}",
            &yv[..3]
        );
    };
    // (c) float
    {
        let cb = gpu.upload(&codes);
        let db = gpu.upload(&d);
        let pipe = gpu.pipeline(&gemv_pq2_f32_bytes(m as u32, k as u32, local), 4);
        let ds = gpu.bind(&pipe, &[&cb, &db, &xbuf, &y]);
        gpu.staged_dispatch(
            &[(&xbuf, &xb)],
            &[Dispatch {
                pipe,
                dset: ds,
                groups: ((m as u32).div_ceil(local / 32), 1),
            }],
        );
        report("float", &read(y_ptr));
    }
    let wb = gpu.upload(&words);
    let dmb = gpu.upload(&dmw);
    let p_q = gpu.pipeline(&quantize_vec_bytes(k as u32, dpw), 4);
    let p_r = gpu.pipeline(&quantize_residual_vec_bytes(k as u32, dpw), 7);
    let pipe = gpu.pipeline(&gemv_dp4a_pq2_bytes(m as u32, k as u32, local, 1), 6);
    let p_a = gpu.pipeline(&add_vec_bytes(m as u32, local), 3);
    let gg = ((m as u32).div_ceil(local), 1);
    // (a) int8 one pass
    {
        let d_q = gpu.bind(&p_q, &[&xbuf, &xq, &sx, &xs]);
        let ds = gpu.bind(&pipe, &[&wb, &xq, &y, &dmb, &xs, &sx]);
        gpu.staged_dispatch(
            &[(&xbuf, &xb)],
            &[
                Dispatch {
                    pipe: p_q,
                    dset: d_q,
                    groups: (1, 1),
                },
                Dispatch {
                    pipe,
                    dset: ds,
                    groups: gg,
                },
            ],
        );
        report("int8 one pass", &read(y_ptr));
    }
    // (b) int8 two pass
    {
        let d_q = gpu.bind(&p_q, &[&xbuf, &xq, &sx, &xs]);
        let d_r = gpu.bind(&p_r, &[&xbuf, &xq, &sx, &xq2, &sx2, &xs2, &xs]);
        let ds = gpu.bind(&pipe, &[&wb, &xq, &y, &dmb, &xs, &sx]);
        let ds2 = gpu.bind(&pipe, &[&wb, &xq2, &y2, &dmb, &xs2, &sx2]);
        let d_a = gpu.bind(&p_a, &[&y, &y2, &y]);
        gpu.staged_dispatch(
            &[(&xbuf, &xb)],
            &[
                Dispatch {
                    pipe: p_q,
                    dset: d_q,
                    groups: (1, 1),
                },
                Dispatch {
                    pipe: p_r,
                    dset: d_r,
                    groups: (1, 1),
                },
                Dispatch {
                    pipe,
                    dset: ds,
                    groups: gg,
                },
                Dispatch {
                    pipe,
                    dset: ds2,
                    groups: gg,
                },
                Dispatch {
                    pipe: p_a,
                    dset: d_a,
                    groups: gg,
                },
            ],
        );
        report("int8 two pass", &read(y_ptr));
        report("lo pass alone (y2)", &read(y2_ptr));
    }
}

/// `--probe 9`: the quantizer and the residual quantizer against the CPU model of the chart.
fn qr_test(k: usize, probe: u32) {
    use modelfold::simt_nn::quantize_residual_vec_module_probe;
    use modelfold::simt_nn::quantize_vec_bytes;
    let gpu = Gpu::new().expect("vulkan device");
    eprintln!("# quantizer probe, k {k}");
    let mut s = 0x1234_5678_9abc_def0u64;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f32 / (1u64 << 53) as f32
    };
    let x: Vec<f32> = (0..k).map(|_| next() * 4.0 - 2.0).collect();
    let xb: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let xbuf = gpu.device_buffer(k * 4);
    let (xq, xq_p) = gpu.host_read_buffer(k);
    let (sx, sx_p) = gpu.host_read_buffer(k / 32 * 4);
    let (xs, xs_p) = gpu.host_read_buffer(k / 32 * 4);
    let (xq2, xq2_p) = gpu.host_read_buffer(k);
    let (sx2, sx2_p) = gpu.host_read_buffer(k * 4);
    let (xs2, xs2_p) = gpu.host_read_buffer(k / 32 * 4);
    let p_q = gpu.pipeline(&quantize_vec_bytes(k as u32, 4), 4);
    let d_q = gpu.bind(&p_q, &[&xbuf, &xq, &sx, &xs]);
    let p_r = gpu.pipeline(
        &quantize_residual_vec_module_probe(k as u32, 4, probe)
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<u8>>(),
        7,
    );
    let d_r = gpu.bind(&p_r, &[&xbuf, &xq, &sx, &xq2, &sx2, &xs2, &xs]);
    gpu.staged_dispatch(
        &[(&xbuf, &xb)],
        &[
            Dispatch {
                pipe: p_q,
                dset: d_q,
                groups: (1, 1),
            },
            Dispatch {
                pipe: p_r,
                dset: d_r,
                groups: (1, 1),
            },
        ],
    );
    let rd =
        |p: *mut u8, n: usize| unsafe { std::slice::from_raw_parts(p.cast::<f32>(), n) }.to_vec();
    let rd_u =
        |p: *mut u8, n: usize| unsafe { std::slice::from_raw_parts(p.cast::<u8>(), n) }.to_vec();
    let sx_d = rd(sx_p, k / 32);
    let xs_d = rd(xs_p, k / 32);
    let sx2_d = rd(sx2_p, if probe == 0 { k / 32 } else { k });
    let xs2_d = rd(xs2_p, k / 32);
    let xq_d = rd_u(xq_p, k);
    let xq2_d = rd_u(xq2_p, k);
    // the CPU model of the chart's pack: word c's byte b is element (c/4)*16 + (c%4) + 4b
    let code_at = |chart: &[u8], i: usize| -> i32 {
        let c = (i / 16) * 4 + i % 4;
        let b = (i % 16) / 4;
        chart[c * 4 + b] as i8 as i32
    };
    let quant = |v: &[f32]| -> (f32, Vec<i32>, f32) {
        let mx = v.iter().fold(1e-12f32, |a, &b| a.max(b.abs()));
        let sc = mx / 127.0;
        let q: Vec<i32> = v
            .iter()
            .map(|&t| {
                let r = t / sc;
                let a = if r > 0.0 { 0.5 } else { -0.5 };
                (r + a).clamp(-127.0, 127.0) as i32
            })
            .collect();
        (sc, q, v.iter().sum())
    };
    if probe != 0 {
        let (_, q0, _) = quant(&x[..32]);
        let (_, q1, _) = quant(&x[32..64]);
        let (_, q3, _) = quant(&x[96..128]);
        println!(
            "{}",
            serde_json::json!({"probe": probe, "k": k, "dev_first8": sx2_d[..8], "x_first8": x[..8], "cpu_hi_codes_first8": q0[..8],
            "dev_32_40": sx2_d[32..40], "cpu_hi_codes_32_40": q1[..8], "dev_96_104": sx2_d[96..104], "cpu_hi_codes_96_104": q3[..8]})
        );
        return;
    }
    {
        // block 0, in full: the device's residual chart against the CPU model's
        let blk = &x[..32];
        let (sc, q, _) = quant(blk);
        let r: Vec<f32> = (0..32).map(|j| blk[j] - sc * q[j] as f32).collect();
        let (sc2, q2, sm2) = quant(&r);
        let dev: Vec<i32> = (0..32).map(|i| code_at(&xq2_d, i)).collect();
        eprintln!("# block 0: sx2 dev {} cpu {sc2}; xs2 dev {} cpu {sm2}; r cpu first8 {:?}; xq2 dev {:?}; q2 cpu {:?}", sx2_d[0], xs2_d[0], &r[..8], dev, q2);
    }
    let mut hi_bad = 0usize;
    let mut lo_bad = 0usize;
    let (mut lo_bad_u, mut lo_bad_z) = (0usize, 0usize);
    let mut worst = 0f32;
    for b in 0..k / 32 {
        let blk = &x[b * 32..b * 32 + 32];
        let (sc, q, sm) = quant(blk);
        if (sc - sx_d[b]).abs() >= 1e-6 * sc {
            hi_bad += 1;
        }
        let _ = sm;
        let r: Vec<f32> = (0..32).map(|j| blk[j] - sc * q[j] as f32).collect();
        let (sc2, q2, _sm2) = quant(&r);
        // the same with UNSIGNED codes (the sign extension dropped): which model did the device run?
        let ru: Vec<f32> = (0..32)
            .map(|j| blk[j] - sc * (q[j] as i8 as u8) as f32)
            .collect();
        let (_scu, qu, _smu) = quant(&ru);
        for j in 0..32 {
            let i = b * 32 + j;
            lo_bad_u += (code_at(&xq2_d, i) != qu[j]) as usize;
        }
        let rz: Vec<f32> = (0..32).map(|j| blk[j]).collect();
        let (_scz, qz, _smz) = quant(&rz);
        for j in 0..32 {
            let i = b * 32 + j;
            lo_bad_z += (code_at(&xq2_d, i) != qz[j]) as usize;
        }
        worst = worst.max((sc2 - sx2_d[b]).abs() / sc2.max(1e-9));
        for j in 0..32 {
            let i = b * 32 + j;
            hi_bad += (code_at(&xq_d, i) != q[j]) as usize;
            lo_bad += (code_at(&xq2_d, i) != q2[j]) as usize;
        }
    }
    println!(
        "{}",
        serde_json::json!({"k": k, "hi_mismatches": hi_bad, "lo_mismatches": lo_bad, "lo_mismatches_if_unsigned_codes": lo_bad_u, "lo_mismatches_if_no_reconstruction": lo_bad_z,
            "lo_scale_worst_rel": worst, "sx_dev_first4": sx_d[..4], "sx_cpu_first": quant(&x[..32]).0,
            "xq_dev_first16": xq_d[..16], "xq2_dev_first16": xq2_d[..16]})
    );
}

fn flag(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let m: usize = flag(&args, "--m")
        .and_then(|v| v.parse().ok())
        .unwrap_or(1024);
    let k: usize = flag(&args, "--k")
        .and_then(|v| v.parse().ok())
        .unwrap_or(5120);
    let local: u32 = flag(&args, "--local")
        .and_then(|v| v.parse().ok())
        .unwrap_or(128);
    let probe: u32 = flag(&args, "--probe")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    if probe == 20 {
        // the three gemv forms on one synthetic projection against the CPU kernel
        three_forms(k, m, local);
        return;
    }
    if probe == 9 {
        // the two int8 passes on a random vector, read back and checked against the CPU model of
        // the chart (absmax/127 scale, round-half-away int8, true block sum)
        qr_test(k, 0);
        return;
    }
    if (10..=16).contains(&probe) {
        qr_test(k, probe - 9);
        return;
    }
    if probe != 0 {
        let gpu = Gpu::new().expect("vulkan device");
        eprintln!("# probe {probe} on {}", gpu.device_name());
        let kb = k / 128;
        let mut raw = vec![0u8; m * kb * 34];
        for b in 0..m * kb {
            raw[b * 34..b * 34 + 2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
            for j in 0..32 {
                raw[b * 34 + 2 + j] = (b + j) as u8;
            }
        }
        let x: Vec<f32> = (0..k).map(|i| i as f32).collect();
        let (codes, d) = pq2_f32_layout(&raw, m, k);
        let cb = gpu.upload(&codes);
        let db = gpu.upload(&d);
        let xb = gpu.device_buffer(k * 4);
        let (y, y_ptr) = gpu.host_read_buffer(m * 4);
        let pipe = gpu.pipeline(
            &gemv_pq2_f32_module_probe(m as u32, k as u32, local, probe)
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect::<Vec<_>>(),
            4,
        );
        let dset = gpu.bind(&pipe, &[&cb, &db, &xb, &y]);
        let xb_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        gpu.staged_dispatch(
            &[(&xb, &xb_bytes)],
            &[Dispatch {
                pipe,
                dset,
                groups: ((m as u32).div_ceil(local / 32), 1),
            }],
        );
        let y_dev: Vec<f32> =
            unsafe { std::slice::from_raw_parts(y_ptr.cast::<f32>(), m) }.to_vec();
        println!(
            "{}",
            serde_json::json!({"probe": probe, "m": m, "k": k, "y_dev_first8": y_dev[..8.min(m)]})
        );
        return;
    }
    if let Some(dir) = flag(&args, "--spv-all") {
        // every kernel of the as-stored device path, for spirv-val
        let dump = |name: &str, bytes: Vec<u8>| {
            let f = format!("{dir}/{name}.spv");
            std::fs::write(&f, &bytes).expect("write spv");
            eprintln!("# wrote {f} ({} words)", bytes.len() / 4);
        };
        dump("pq2_f32", gemv_pq2_f32_bytes(m as u32, k as u32, local));
        dump(
            "pq2_dp4a",
            modelfold::simt::gemv_dp4a_pq2_bytes(m as u32, k as u32, local, 1),
        );
        dump(
            "quantize_vec",
            modelfold::simt_nn::quantize_vec_bytes(k as u32, 4),
        );
        dump(
            "quantize_residual_vec",
            modelfold::simt_nn::quantize_residual_vec_bytes(k as u32, 4),
        );
        dump(
            "add_vec",
            modelfold::simt_nn::add_vec_bytes(m as u32, local),
        );
        let grp = std::env::var("SPV_GROUPED").ok().and_then(|v| {
            let p: Vec<usize> = v.split(',').filter_map(|s| s.parse().ok()).collect();
            (p.len() == 3).then(|| (p[0] as u32, p[1] as u32, p[2] as u32))
        });
        dump(
            "fwht_sign",
            modelfold::simt_nn::fwht_sign_bytes(k as u32, 1024, local, grp),
        );
    }
    if let Some(f) = flag(&args, "--spv") {
        let w = gemv_pq2_f32_module(m as u32, k as u32, local);
        let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(&f, &bytes).expect("write spv");
        eprintln!("# wrote {} words to {f}", w.len());
    }
    if let Some(f) = flag(&args, "--spv-dp4a") {
        let w = modelfold::simt::gemv_dp4a_pq2_module(m as u32, k as u32, local, 1);
        let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(&f, &bytes).expect("write spv");
        eprintln!("# wrote the DP4A PQ2 module, {} words, to {f}", w.len());
    }
    let gpu = Gpu::new().expect("vulkan device");
    eprintln!("# device {}", gpu.device_name());
    let kb = k / 128;
    // synthetic blocks: codes in {0,1,2,3}, scales in (0, 1)
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f32 / (1u64 << 53) as f32
    };
    let mut raw = vec![0u8; m * kb * 34];
    for b in 0..m * kb {
        let d = 0.25 + 0.5 * next();
        raw[b * 34..b * 34 + 2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
        for j in 0..32 {
            raw[b * 34 + 2 + j] = (next() * 256.0) as u8;
        }
    }
    let x: Vec<f32> = (0..k).map(|_| next() * 2.0 - 1.0).collect();
    let mut y_cpu = vec![0f32; m];
    pq2_gemv(&mut y_cpu, &x, &raw, k);
    let (codes, d) = pq2_f32_layout(&raw, m, k);
    let cb = gpu.upload(&codes);
    let db = gpu.upload(&d);
    let xb = gpu.device_buffer(k * 4);
    let (y, y_ptr) = gpu.host_read_buffer(m * 4);
    let pipe = gpu.pipeline(&gemv_pq2_f32_bytes(m as u32, k as u32, local), 4);
    let dset = gpu.bind(&pipe, &[&cb, &db, &xb, &y]);
    let xb_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let groups = ((m as u32).div_ceil(local / 32), 1);
    gpu.staged_dispatch(&[(&xb, &xb_bytes)], &[Dispatch { pipe, dset, groups }]);
    let y_dev: Vec<f32> = unsafe { std::slice::from_raw_parts(y_ptr.cast::<f32>(), m) }.to_vec();
    let nan = y_dev.iter().filter(|v| v.is_nan()).count();
    let mut max = 0f64;
    for r in 0..m {
        max = max.max((y_dev[r] as f64 - y_cpu[r] as f64).abs());
    }
    let rms = (y_cpu.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / m as f64).sqrt();
    println!(
        "{}",
        serde_json::json!({
            "m": m, "k": k, "local": local, "nan_rows": nan,
            "max_abs_diff_vs_cpu": max, "rel": max / rms, "rms_cpu": rms,
            "y_cpu_first4": y_cpu[..4], "y_dev_first4": y_dev[..4],
        })
    );
    // timing: 20 repetitions (staged upload + dispatch + wait)
    let t0 = std::time::Instant::now();
    for _ in 0..20 {
        gpu.staged_dispatch(&[(&xb, &xb_bytes)], &[Dispatch { pipe, dset, groups }]);
    }
    let us = t0.elapsed().as_secs_f64() * 1e6 / 20.0;
    let bytes = (codes.len() + d.len()) * 4;
    println!(
        "{}",
        serde_json::json!({
            "step_us_incl_upload": us,
            "bytes": bytes,
            "min_gbps": bytes as f64 / (us * 1e-6) / 1e9,
        })
    );
}
