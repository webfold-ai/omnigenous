//! ZAYA1 controls: the pack is the existing packer's pack; the layout check's bound holds; the
//! numerics are right; the native template reproduces the known token counts; and — the one that
//! matters — the production forward agrees with a literal transcription of the reference
//! semantics and with itself across prefill / chunked / token-at-a-time.

use apeiron::gpu::simt::Carrier;

use super::super::{pack_proj_f32, ExpertW, Proj};
use super::chart::{self, BLOCK, PACK};
use super::forward::{argmax, dot, erf, forward, gelu, logits, CpuExec, ZayaCache};
use super::{names, Manifest, ResidualScale, ZayaConfig, ZayaLayer, ZayaWeights};

/// A tiny deterministic LCG, so every test is reproducible.
struct Lcg(u64);
impl Lcg {
    fn new(seed: u64) -> Lcg {
        Lcg(seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407))
    }
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    /// uniform in `[-a, a]`
    fn sym(&mut self, a: f32) -> f32 {
        (self.next_u32() as f32 / u32::MAX as f32) * 2.0 * a - a
    }
}

fn rand_rows(rng: &mut Lcg, m: usize, k: usize, a: f32) -> Vec<Vec<f32>> {
    (0..m)
        .map(|_| (0..k).map(|_| rng.sym(a)).collect())
        .collect()
}

/// Assemble the column-major chart from row chunks — the way the converter writes them.
fn pack_all(rows: &[Vec<f32>], m: usize, k: usize, chunk: usize) -> (Vec<u32>, Vec<u32>) {
    let cw = k / PACK;
    let blocks = k / BLOCK;
    let mut words = vec![0u32; cw * m];
    let mut dm = vec![0u32; blocks * m];
    let mut r0 = 0;
    while r0 < m {
        let n = chunk.min(m - r0);
        let row = |r: usize, o: &mut [f32]| o.copy_from_slice(&rows[r]);
        let c = chart::pack_chunk(m, k, r0, n, &row);
        assert_eq!(c.words.len(), cw * n);
        for i in 0..n {
            for col in 0..cw {
                words[col * m + r0 + i] = c.words[i * cw + col];
            }
            for b in 0..blocks {
                dm[b * m + r0 + i] = c.dm[i * blocks + b];
            }
        }
        r0 += n;
    }
    (words, dm)
}

#[test]
fn q4_pack_is_the_peregrine_packers_pack() {
    let (m, k) = (37, 64);
    let mut rng = Lcg::new(7);
    let rows = rand_rows(&mut rng, m, k, 0.5);
    let refs: Vec<&[f32]> = rows.iter().map(|r| r.as_slice()).collect();
    let p = pack_proj_f32(Carrier::Q4, &refs, k, false);
    assert!(
        !p.rowq.is_empty() && !p.dfr.is_empty() && !p.lofr.is_empty(),
        "precondition: the packer took its row-chart path (set no SERVEFOLD_GPU*/Q4_SUB8 dials for this test)"
    );
    let (words, dm) = pack_all(&rows, m, k, 20);
    let mine = chart::cpu_face(&words, &dm, m, k);
    assert_eq!(mine.rowq, p.rowq, "codes differ from pack_proj_f32");
    assert_eq!(mine.dfr, p.dfr, "d scales differ");
    assert_eq!(mine.lofr, p.lofr, "lo offsets differ");
    assert_eq!(mine.cpu_face(), "rowq");
    // and the file face dequantizes identically to the row face
    let mut a = vec![0f32; k];
    let mut b = vec![0f32; k];
    for r in 0..m {
        chart::dequant_row(&words, &dm, m, k, r, &mut a);
        chart::dequant_row_cpu(&mine, r, &mut b);
        assert_eq!(a, b, "row {r}");
    }
}

#[test]
fn layout_error_is_within_the_block_bound() {
    let (m, k) = (64, 128);
    let mut rng = Lcg::new(11);
    // heavy-tailed magnitudes so some blocks are near-flat and others wide
    let rows: Vec<Vec<f32>> = (0..m)
        .map(|_| {
            (0..k)
                .map(|j| {
                    let v = rng.sym(1.0) * if j % 7 == 0 { 30.0 } else { 0.01 };
                    if j % 50 == 0 {
                        v + 40.0
                    } else {
                        v
                    }
                })
                .collect()
        })
        .collect();
    let (words, dm) = pack_all(&rows, m, k, 16);
    let mut wq = vec![0f32; k];
    let mut worst = 0f32;
    for r in 0..m {
        chart::dequant_row(&words, &dm, m, k, r, &mut wq);
        for blk in 0..k / BLOCK {
            let (d16, lo16) = chart::scales_at(&dm, m, r, blk);
            let bound = d16 / 2.0 + ((lo16.abs() + 15.0 * d16) * 2f32.powi(-10)) + 1e-6;
            for j in 0..BLOCK {
                let e = (wq[blk * BLOCK + j] - rows[r][blk * BLOCK + j]).abs();
                worst = worst.max(e);
                assert!(e <= bound, "row {r} block {blk}: |err| {e} > bound {bound}");
            }
        }
    }
    assert!(worst > 0.0);
}

#[test]
fn streaming_sha256_matches_apeiron() {
    let mut rng = Lcg::new(23);
    for n in [
        0usize, 1, 3, 55, 56, 57, 63, 64, 65, 119, 120, 121, 1000, 70_001,
    ] {
        let data: Vec<u8> = (0..n).map(|_| rng.next_u32() as u8).collect();
        let mut h = super::convert::Sha256::new();
        // fed in deliberately awkward pieces
        let mut i = 0;
        for piece in [1usize, 7, 63, 64, 65, 130, 4096, 3] {
            while i + piece <= data.len() {
                h.update(&data[i..i + piece]);
                i += piece;
            }
        }
        if i < data.len() {
            h.update(&data[i..]);
        }
        let mine = h.finish();
        let want = apeiron::crypto::sha256::sha256(&data);
        assert_eq!(mine, want, "sha256 of {n} bytes");
    }
    // the empty-string vector
    assert_eq!(
        super::convert::Sha256::new().finish()[..4],
        [0xe3, 0xb0, 0xc4, 0x42]
    );
}

#[test]
fn dead_rows_pack_to_their_own_values() {
    // A block whose range is below f16 resolution (the checkpoint's dead expert rows, ranges
    // down to 1e-12): the step keeps the smallest f16 subnormal and the block reconstructs within
    // 1e-6, where the generic packer's unit-step substitution would put it up to 15 off.
    let mut rng = Lcg::new(99);
    let (m, k) = (4, 64);
    let rows: Vec<Vec<f32>> = (0..m)
        .map(|r| {
            (0..k)
                .map(|_| if r < 2 { rng.sym(1e-9) } else { rng.sym(0.5) })
                .collect()
        })
        .collect();
    let (words, dm) = pack_all(&rows, m, k, 2);
    let mut wq = vec![0f32; k];
    for r in 0..m {
        chart::dequant_row(&words, &dm, m, k, r, &mut wq);
        let bound = if r < 2 { 1e-6 } else { 0.1 };
        for j in 0..k {
            assert!(
                (wq[j] - rows[r][j]).abs() < bound,
                "row {r} col {j}: {} vs {}",
                wq[j],
                rows[r][j]
            );
        }
    }
    assert_eq!(chart::scales_at(&dm, m, 0, 0).0, chart::F16_MIN_STEP);
    assert!(chart::scales_at(&dm, m, 3, 0).0 > 0.01);
}

#[test]
fn numerics_known_values() {
    let cases = [
        (0.0f64, 0.0f64),
        (0.1, 0.1124629160182849),
        (0.5, 0.5204998778130465),
        (1.0, 0.8427007929497149),
        (1.5, 0.9661051464753108),
        (2.0, 0.9953222650189527),
        (3.0, 0.9999779095030014),
        (5.0, 0.9999999999984626),
    ];
    for (x, want) in cases {
        let got = erf(x);
        assert!((got - want).abs() < 2e-9, "erf({x}) = {got}, want {want}");
        assert!((erf(-x) + got).abs() < 1e-15, "erf odd at {x}");
    }
    assert!((gelu(1.0) - 0.841_344_7).abs() < 1e-6, "gelu(1)");
    assert!((gelu(0.0)).abs() < 1e-9);
    let a = [1f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 1.0, 2.0];
    let b = [1f32; 10];
    assert_eq!(dot(&a, &b), 39.0);
}

/// The ids `apply_chat_template` produces for the two scored prompts (reference tokenizer,
/// transformers 5.15.0, dumped on the box at 02:41Z): `<bos>`, the empty system turn, the user
/// turn, the generation prompt with `<think>`/`</think>` as single added tokens (262145/262146).
const KNOWN_ARITHMETIC_IDS: [usize; 38] = [
    2, 105, 9731, 107, 106, 107, 105, 2364, 107, 3689, 563, 236743, 236770, 236832, 2915, 236743,
    236778, 236810, 236881, 9657, 1186, 886, 10434, 2495, 607, 11995, 2135, 3890, 236761, 106, 107,
    105, 111457, 107, 262145, 107, 262146, 108,
];
const KNOWN_FORMAT_IDS: [usize; 35] = [
    2, 105, 9731, 107, 106, 107, 105, 2364, 107, 88994, 506, 1806, 11739, 21593, 236761, 9657,
    1186, 886, 10434, 2495, 607, 886, 2483, 2135, 3890, 236761, 106, 107, 105, 111457, 107, 262145,
    107, 262146, 108,
];

#[test]
fn chat_template_reproduces_the_known_token_counts() {
    let dir = match std::env::var("ZAYA_TOKENIZER_DIR") {
        Ok(d) => d,
        Err(_) => {
            eprintln!("ZAYA_TOKENIZER_DIR unset — skipping the token-count check");
            return;
        }
    };
    let tok = super::super::super::Tokenizer::from_file(&format!("{dir}/tokenizer.json"));
    for p in super::template::scored_prompts() {
        let ids = tok.encode(&super::template::render_chat(&p.user, false));
        let known = super::template::KNOWN_PROMPT_TOKENS
            .iter()
            .find(|(n, _)| *n == p.name);
        eprintln!(
            "{}: {} prompt tokens{}",
            p.name,
            ids.len(),
            known
                .map(|(_, k)| format!(" (known {k})"))
                .unwrap_or_default()
        );
        if let Some((_, k)) = known {
            assert_eq!(ids.len(), *k, "{}: native template+tokenizer count", p.name);
        }
        match p.name {
            "arithmetic" => assert_eq!(
                ids, KNOWN_ARITHMETIC_IDS,
                "arithmetic: native ids vs the reference tokenizer's"
            ),
            "format" => assert_eq!(
                ids, KNOWN_FORMAT_IDS,
                "format: native ids vs the reference tokenizer's"
            ),
            _ => {}
        }
        assert_eq!(ids[0], 2, "the template's <bos> is id 2");
        assert!(ids.contains(&106), "the turn ends in <|im_end|> (106)");
    }
    let (user, n) = super::template::long_prompt(&tok, 64, super::template::ARITHMETIC_USER);
    let ids = tok.encode(&super::template::render_chat(&user, false));
    assert_eq!(ids.len(), n);
    assert!(n >= 60 && n <= 64, "long_prompt landed at {n}");
}

// ── the tiny model and the reference transcription ──────────────────────────────────────────────

fn tiny_cfg() -> ZayaConfig {
    ZayaConfig {
        hidden: 64,
        layers: 2,
        nh: 2,
        nkv: 2,
        hd: 16,
        vocab: 97,
        moe_dff: 32,
        experts: 3,
        top_k: 1,
        router_hidden: 32,
        eps: 1e-5,
        rope_theta: 10_000.0,
        rope_dims: 8,
        cca_time0: 2,
        cca_time1: 2,
        bos: 2,
        eos: 5,
        pad: 0,
    }
}

fn proj(rng: &mut Lcg, m: usize, k: usize, a: f32) -> Proj {
    let rows = rand_rows(rng, m, k, a);
    let refs: Vec<&[f32]> = rows.iter().map(|r| r.as_slice()).collect();
    pack_proj_f32(Carrier::Q4, &refs, k, false)
}

fn rs(rng: &mut Lcg, n: usize) -> ResidualScale {
    ResidualScale {
        hs_scale: (0..n).map(|_| 1.0 + rng.sym(0.05)).collect(),
        hs_bias: (0..n).map(|_| rng.sym(0.02)).collect(),
        res_scale: (0..n).map(|_| 1.0 + rng.sym(0.05)).collect(),
        res_bias: (0..n).map(|_| rng.sym(0.02)).collect(),
    }
}

/// The grouped conv in the checkpoint's own layout `[out][in][tap]`, kept beside the model so the
/// reference reads it the way PyTorch does.
struct Tiny {
    w: ZayaWeights,
    /// per layer: `[out][in][tap]` as the checkpoint stores it.
    grouped_torch: Vec<Vec<Vec<Vec<f32>>>>,
}

/// The converter's relayout, restated: `[out][in][2]` → `[out][in·2]` with tap 0 on the older frame.
fn relayout(g: &[Vec<Vec<f32>>]) -> Vec<f32> {
    let cout = g.len();
    let cin = g[0].len();
    let mut re = vec![0f32; cout * cin * 2];
    for c in 0..cout {
        for i in 0..cin {
            re[c * cin * 2 + i] = g[c][i][0];
            re[c * cin * 2 + cin + i] = g[c][i][1];
        }
    }
    re
}

fn tiny(seed: u64) -> Tiny {
    let cfg = tiny_cfg();
    let mut rng = Lcg::new(seed);
    let (h, nh, nkv, hd, dff, rh, e) = (
        cfg.hidden,
        cfg.nh,
        cfg.nkv,
        cfg.hd,
        cfg.moe_dff,
        cfg.router_hidden,
        cfg.experts,
    );
    let cc = cfg.conv_ch();
    let cin = hd;
    let mut layers = Vec::new();
    let mut all_grouped = Vec::new();
    for l in 0..cfg.layers {
        let grouped_torch: Vec<Vec<Vec<f32>>> = (0..cc)
            .map(|_| (0..cin).map(|_| vec![rng.sym(0.3); 2]).collect())
            .collect();
        all_grouped.push(grouped_torch.clone());
        let experts = (0..e)
            .map(|_| ExpertW {
                gateup: proj(&mut rng, 2 * dff, h, 0.3),
                down: proj(&mut rng, h, dff, 0.3),
            })
            .collect();
        layers.push(ZayaLayer {
            qkvd: proj(&mut rng, cfg.qkvd_rows(), h, 0.3),
            o: proj(&mut rng, h, nh * hd, 0.3),
            conv_dw: (0..cc * 2).map(|_| rng.sym(0.5)).collect(),
            conv_dw_b: (0..cc).map(|_| rng.sym(0.1)).collect(),
            conv_g: relayout(&grouped_torch),
            conv_g_b: (0..cc).map(|_| rng.sym(0.1)).collect(),
            qk_temp: (0..nkv).map(|_| 0.5 + rng.sym(0.5)).collect(),
            ln1: (0..h).map(|_| 1.0 + rng.sym(0.2)).collect(),
            ln2: (0..h).map(|_| 1.0 + rng.sym(0.2)).collect(),
            rs_attn: rs(&mut rng, h),
            rs_mlp: rs(&mut rng, h),
            router_down: proj(&mut rng, rh, h, 0.3),
            router_down_b: (0..rh).map(|_| rng.sym(0.1)).collect(),
            router_states_scale: if l == 0 {
                None
            } else {
                Some((0..rh).map(|_| 1.0 + rng.sym(0.1)).collect())
            },
            router_norm: (0..rh).map(|_| 1.0 + rng.sym(0.2)).collect(),
            fc1: (0..rh * rh).map(|_| rng.sym(0.3)).collect(),
            fc1_b: (0..rh).map(|_| rng.sym(0.1)).collect(),
            fc2: (0..rh * rh).map(|_| rng.sym(0.3)).collect(),
            fc2_b: (0..rh).map(|_| rng.sym(0.1)).collect(),
            out_proj: (0..(e + 1) * rh).map(|_| rng.sym(0.5)).collect(),
            balancing_biases: (0..=e)
                .map(|i| if i == e { -1.0 } else { rng.sym(0.05) })
                .collect(),
            experts,
        });
        let _ = names::qkvd(l);
    }
    let manifest = Manifest {
        format: super::FORMAT.into(),
        version: super::CONTAINER_VERSION,
        quant: Default::default(),
        base: super::BasePin {
            repo: "test".into(),
            revision: "test".into(),
            shards: vec![],
        },
        converter: super::ConverterPin {
            name: "test".into(),
            version: "0".into(),
            source_revision: "test".into(),
            apeiron_revision: "test".into(),
            modelfold_revision: "test".into(),
        },
        config: cfg.clone(),
        config_json: String::new(),
        tensors: vec![],
        totals: Default::default(),
    };
    let w = ZayaWeights {
        cfg,
        manifest,
        embed: proj(&mut rng, 97, h, 0.3),
        in_scale: (0..h).map(|_| 1.0 + rng.sym(0.1)).collect(),
        in_bias: (0..h).map(|_| rng.sym(0.05)).collect(),
        layers,
        final_norm: (0..h).map(|_| 1.0 + rng.sym(0.2)).collect(),
        face: super::Face::Cpu,
        map: None,
        index: Default::default(),
        path: "tiny".into(),
    };
    Tiny {
        w,
        grouped_torch: all_grouped,
    }
}

// the reference, in f64, as plain loops

fn prow(p: &Proj, r: usize) -> Vec<f64> {
    let mut o = vec![0f32; p.k];
    chart::dequant_row_cpu(p, r, &mut o);
    o.into_iter().map(f64::from).collect()
}

fn lin(rows: &[Vec<f64>], x: &[f64]) -> Vec<f64> {
    rows.iter()
        .map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum())
        .collect()
}

fn rms(x: &[f64], g: &[f32], eps: f32) -> Vec<f64> {
    let var = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (var + eps as f64).sqrt();
    x.iter()
        .zip(g)
        .map(|(v, gv)| v * inv * (*gv as f64))
        .collect()
}

fn softmax(s: &mut [f64]) {
    let mx = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut sum = 0.0;
    for v in s.iter_mut() {
        *v = (*v - mx).exp();
        sum += *v;
    }
    for v in s.iter_mut() {
        *v /= sum;
    }
}

fn gelu64(x: f64) -> f64 {
    0.5 * x * (1.0 + erf(x * std::f64::consts::FRAC_1_SQRT_2))
}

fn rope64(v: &mut [f64], nheads: usize, hd: usize, p: usize, theta: f64, rdim: usize) {
    for h in 0..nheads {
        let sl = &mut v[h * hd..h * hd + hd];
        for j in 0..rdim / 2 {
            let f = p as f64 * theta.powf(-(2.0 * j as f64) / rdim as f64);
            let (c, s) = (f.cos(), f.sin());
            let (x0, x1) = (sl[j], sl[j + rdim / 2]);
            sl[j] = x0 * c - x1 * s;
            sl[j + rdim / 2] = x0 * s + x1 * c;
        }
    }
}

fn reference(t: &Tiny, toks: &[usize]) -> Vec<f64> {
    let w = &t.w;
    let cfg = &w.cfg;
    let n = toks.len();
    let (h, nh, nkv, hd) = (cfg.hidden as usize, cfg.nh, cfg.nkv, cfg.hd);
    let cc = cfg.conv_ch();
    let cin = hd;
    let (qr, q_rows, kv_rows, vh) = (cfg.qkvd_rows(), nh * hd, nkv * hd, nkv * hd / 2);
    let rep = nh / nkv;
    let mut hs: Vec<Vec<f64>> = toks
        .iter()
        .map(|&tk| {
            let row = prow(&w.embed, tk);
            (0..h)
                .map(|c| (row[c] + w.in_bias[c] as f64) * w.in_scale[c] as f64)
                .collect()
        })
        .collect();
    let mut rstate: Option<Vec<Vec<f64>>> = None;
    for (l, lw) in w.layers.iter().enumerate() {
        let x: Vec<Vec<f64>> = hs.iter().map(|hh| rms(hh, &lw.ln1, cfg.eps)).collect();
        let wq: Vec<Vec<f64>> = (0..qr).map(|r| prow(&lw.qkvd, r)).collect();
        let raw: Vec<Vec<f64>> = x.iter().map(|xx| lin(&wq, xx)).collect();
        // depthwise conv, kernel 2, over the stream left-padded with 2 zeros: n+1 frames
        let mut d = vec![vec![0f64; cc]; n + 1];
        for j in 0..n + 1 {
            for ch in 0..cc {
                let a = if j >= 2 { raw[j - 2][ch] } else { 0.0 };
                let b = if j >= 1 { raw[j - 1][ch] } else { 0.0 };
                d[j][ch] = lw.conv_dw[ch * 2] as f64 * a
                    + lw.conv_dw[ch * 2 + 1] as f64 * b
                    + lw.conv_dw_b[ch] as f64;
            }
        }
        // grouped conv, kernel 2, groups = nh + nkv, on d: n frames
        let gt = &t.grouped_torch[l];
        let mut g = vec![vec![0f64; cc]; n];
        for tt in 0..n {
            for c in 0..cc {
                let blk = (c / cin) * cin;
                let mut s = lw.conv_g_b[c] as f64;
                for i in 0..cin {
                    s += gt[c][i][0] as f64 * d[tt][blk + i]
                        + gt[c][i][1] as f64 * d[tt + 1][blk + i];
                }
                g[tt][c] = s;
            }
        }
        let (mut qs, mut ks) = (vec![vec![0f64; q_rows]; n], vec![vec![0f64; kv_rows]; n]);
        let norm_scale = (hd as f64).sqrt();
        for tt in 0..n {
            let mut qres = vec![0f64; q_rows];
            for hh in 0..nh {
                for dd in 0..hd {
                    qres[hh * hd + dd] =
                        (raw[tt][hh * hd + dd] + raw[tt][q_rows + (hh / rep) * hd + dd]) * 0.5;
                }
            }
            let mut kres = vec![0f64; kv_rows];
            for gg in 0..nkv {
                for dd in 0..hd {
                    kres[gg * hd + dd] = (0..rep)
                        .map(|j| qres[(gg * rep + j) * hd + dd])
                        .sum::<f64>()
                        / rep as f64;
                }
            }
            for hh in 0..nh {
                for dd in 0..hd {
                    qs[tt][hh * hd + dd] = g[tt][hh * hd + dd] + qres[hh * hd + dd];
                }
            }
            for gg in 0..nkv {
                for dd in 0..hd {
                    ks[tt][gg * hd + dd] = g[tt][q_rows + gg * hd + dd] + kres[gg * hd + dd];
                }
            }
            for hh in 0..nh {
                let nrm = qs[tt][hh * hd..hh * hd + hd]
                    .iter()
                    .map(|v| v * v)
                    .sum::<f64>()
                    .sqrt();
                for v in qs[tt][hh * hd..hh * hd + hd].iter_mut() {
                    *v *= norm_scale / nrm.max(super::forward::QK_NORM_EPS as f64);
                }
            }
            for gg in 0..nkv {
                let nrm = ks[tt][gg * hd..gg * hd + hd]
                    .iter()
                    .map(|v| v * v)
                    .sum::<f64>()
                    .sqrt();
                for v in ks[tt][gg * hd..gg * hd + hd].iter_mut() {
                    *v *= norm_scale / nrm.max(super::forward::QK_NORM_EPS as f64)
                        * lw.qk_temp[gg] as f64;
                }
            }
            rope64(&mut qs[tt], nh, hd, tt, cfg.rope_theta, cfg.rope_dims);
            rope64(&mut ks[tt], nkv, hd, tt, cfg.rope_theta, cfg.rope_dims);
        }
        // values: head 0 = current projection, head 1 = the PREVIOUS position's delayed projection
        let vs: Vec<Vec<f64>> = (0..n)
            .map(|tt| {
                let cur = &raw[tt][q_rows + kv_rows..q_rows + kv_rows + vh];
                let del: Vec<f64> = if tt >= 1 {
                    raw[tt - 1][q_rows + kv_rows + vh..q_rows + kv_rows + 2 * vh].to_vec()
                } else {
                    vec![0.0; vh]
                };
                [cur.to_vec(), del].concat()
            })
            .collect();
        let mut attn = vec![vec![0f64; q_rows]; n];
        for tt in 0..n {
            for hh in 0..nh {
                let gg = hh / rep;
                let mut sc: Vec<f64> = (0..=tt)
                    .map(|u| {
                        (0..hd)
                            .map(|dd| qs[tt][hh * hd + dd] * ks[u][gg * hd + dd])
                            .sum::<f64>()
                            * (hd as f64).powf(-0.5)
                    })
                    .collect();
                softmax(&mut sc);
                for dd in 0..hd {
                    attn[tt][hh * hd + dd] = (0..=tt).map(|u| sc[u] * vs[u][gg * hd + dd]).sum();
                }
            }
        }
        let wo: Vec<Vec<f64>> = (0..h).map(|r| prow(&lw.o, r)).collect();
        let att: Vec<Vec<f64>> = attn.iter().map(|a| lin(&wo, a)).collect();
        for tt in 0..n {
            for c in 0..h {
                let a = (att[tt][c] + lw.rs_attn.hs_bias[c] as f64) * lw.rs_attn.hs_scale[c] as f64;
                let b =
                    (hs[tt][c] + lw.rs_attn.res_bias[c] as f64) * lw.rs_attn.res_scale[c] as f64;
                hs[tt][c] = a + b;
            }
        }
        let x2: Vec<Vec<f64>> = hs.iter().map(|hh| rms(hh, &lw.ln2, cfg.eps)).collect();
        let rh = cfg.router_hidden;
        let wr: Vec<Vec<f64>> = (0..rh).map(|r| prow(&lw.router_down, r)).collect();
        let mut r: Vec<Vec<f64>> = x2.iter().map(|xx| lin(&wr, xx)).collect();
        for tt in 0..n {
            for i in 0..rh {
                r[tt][i] += lw.router_down_b[i] as f64;
            }
            if let (Some(s), Some(sc)) = (&rstate, &lw.router_states_scale) {
                for i in 0..rh {
                    r[tt][i] += s[tt][i] * sc[i] as f64;
                }
            }
        }
        let mut mlp = vec![vec![0f64; h]; n];
        for tt in 0..n {
            let z = rms(&r[tt], &lw.router_norm, cfg.eps);
            let a: Vec<f64> = (0..rh)
                .map(|i| {
                    gelu64(
                        lw.fc1[i * rh..(i + 1) * rh]
                            .iter()
                            .zip(&z)
                            .map(|(p, q)| (*p as f64) * q)
                            .sum::<f64>()
                            + lw.fc1_b[i] as f64,
                    )
                })
                .collect();
            let b: Vec<f64> = (0..rh)
                .map(|i| {
                    gelu64(
                        lw.fc2[i * rh..(i + 1) * rh]
                            .iter()
                            .zip(&a)
                            .map(|(p, q)| (*p as f64) * q)
                            .sum::<f64>()
                            + lw.fc2_b[i] as f64,
                    )
                })
                .collect();
            let mut lg: Vec<f64> = (0..cfg.router_classes())
                .map(|i| {
                    lw.out_proj[i * rh..(i + 1) * rh]
                        .iter()
                        .zip(&b)
                        .map(|(p, q)| (*p as f64) * q)
                        .sum()
                })
                .collect();
            softmax(&mut lg);
            let mut sel = 0;
            let mut best = f64::NEG_INFINITY;
            for i in 0..=cfg.experts {
                let v = lg[i] + lw.balancing_biases[i] as f64;
                if v > best {
                    best = v;
                    sel = i;
                }
            }
            if sel < cfg.experts {
                let wgu: Vec<Vec<f64>> = (0..2 * cfg.moe_dff)
                    .map(|rr| prow(&lw.experts[sel].gateup, rr))
                    .collect();
                let wdn: Vec<Vec<f64>> = (0..h).map(|rr| prow(&lw.experts[sel].down, rr)).collect();
                let gu = lin(&wgu, &x2[tt]);
                let dff = cfg.moe_dff;
                let act: Vec<f64> = (0..dff)
                    .map(|i| gu[i] / (1.0 + (-gu[i]).exp()) * gu[dff + i])
                    .collect();
                let out = lin(&wdn, &act);
                for c in 0..h {
                    mlp[tt][c] = lg[sel] * out[c];
                }
            }
        }
        rstate = Some(r);
        for tt in 0..n {
            for c in 0..h {
                let a = (mlp[tt][c] + lw.rs_mlp.hs_bias[c] as f64) * lw.rs_mlp.hs_scale[c] as f64;
                let b = (hs[tt][c] + lw.rs_mlp.res_bias[c] as f64) * lw.rs_mlp.res_scale[c] as f64;
                hs[tt][c] = a + b;
            }
        }
    }
    rms(&hs[n - 1], &w.final_norm, cfg.eps)
}

fn rel_err(a: &[f32], b: &[f64]) -> f32 {
    let se: f64 = a.iter().zip(b).map(|(x, y)| (*x as f64 - y).powi(2)).sum();
    let sv: f64 = b.iter().map(|y| y * y).sum();
    (se / sv.max(1e-30)).sqrt() as f32
}

#[test]
fn forward_matches_the_reference_transcription() {
    let t = tiny(3);
    let toks: Vec<usize> = (0..11).map(|i| (i * 7 + 1) % 97).collect();
    let mut cache = ZayaCache::new(&t.w.cfg, 32);
    let mut ex = CpuExec;
    let got = forward(&t.w, &mut ex, &mut cache, &toks);
    let want = reference(&t, &toks);
    let e = rel_err(&got, &want);
    eprintln!("reference control: rel RMS of the final hidden state = {e:.3e}");
    assert!(e < 1e-2, "final hidden vs reference: rel RMS {e}");
    // …and the logits agree on their argmax, which is what greedy decoding reads
    let lg = logits(&t.w, &mut ex, &got);
    let wr: Vec<Vec<f64>> = (0..t.w.cfg.vocab).map(|r| prow(&t.w.embed, r)).collect();
    let want_lg = lin(&wr, &want);
    assert_eq!(
        argmax(&lg),
        argmax(&want_lg.iter().map(|&v| v as f32).collect::<Vec<_>>())
    );
}

#[test]
fn streaming_cache_matches_whole_sequence_prefill() {
    let t = tiny(5);
    let toks: Vec<usize> = (0..9).map(|i| (i * 13 + 2) % 97).collect();
    let mut ex = CpuExec;
    let mut c1 = ZayaCache::new(&t.w.cfg, 32);
    let whole = forward(&t.w, &mut ex, &mut c1, &toks);
    // token at a time
    let mut c2 = ZayaCache::new(&t.w.cfg, 32);
    let mut step = Vec::new();
    for (i, &tk) in toks.iter().enumerate() {
        step = forward(&t.w, &mut ex, &mut c2, &[tk]);
        assert_eq!(c2.len, i + 1);
    }
    // mixed chunks
    let mut c3 = ZayaCache::new(&t.w.cfg, 32);
    let mut mixed = Vec::new();
    for part in [&toks[..4], &toks[4..7], &toks[7..]] {
        mixed = forward(&t.w, &mut ex, &mut c3, part);
    }
    let scale = whole.iter().fold(0f32, |a, &v| a.max(v.abs()));
    for (name, other) in [("token-at-a-time", &step), ("mixed chunks", &mixed)] {
        let md = whole
            .iter()
            .zip(other.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        eprintln!("{name}: max |Δhidden| = {md:.3e} (scale {scale:.3})");
        assert!(
            md < 2e-3 * scale.max(1.0),
            "{name}: cache control failed ({md})"
        );
    }
    // and the state the cache carries really is used: a fresh cache gives a different answer
    let mut c4 = ZayaCache::new(&t.w.cfg, 32);
    let fresh = forward(&t.w, &mut ex, &mut c4, &toks[toks.len() - 1..]);
    let same = whole
        .iter()
        .zip(fresh.iter())
        .all(|(a, b)| (a - b).abs() < 1e-6);
    assert!(
        !same,
        "the cache state must change the answer of the last token"
    );
}
