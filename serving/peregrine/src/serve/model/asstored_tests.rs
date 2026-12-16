//! THE FORWARD'S OWN CONTROL for the as-stored path (Orca item 523): the qwen35 forward over the
//! official PrismML-folded GGUF, served from the stored blocks, against the test-only un-fold
//! oracle — the single-layer parity of PR #84, run through the forward's own dispatch
//! (`cpu_matvec`, `Model::embed_row`, `cpu_step_qwen35`) on every folded projection of one GDN
//! block and one attention block, the embedding, the head, and the whole two-block forward.
//!
//! `BONSAI_GGUF` names the file; unset, each test skips with a line so the suite stays green off
//! the box. Every weight value formed here is formed in the TEST, by the `#[cfg(test)]`
//! dequantizer and the `#[cfg(test)]` un-fold — the oracle — never by the path under test.

use super::ternary_gemv::Pq2AsStored;
use super::*;
use crate::serve::gguf::{Gguf, PQ2_0_QK};
use std::sync::Arc;

fn official() -> Option<String> {
    std::env::var("BONSAI_GGUF").ok()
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

/// The grouped-GDN shape of the file, as the as-stored loader records it.
fn grouped_of(fold: &HadamardFold, cfg: &Config) -> Option<(usize, usize, usize)> {
    let dn = cfg.dn.as_ref()?;
    (fold.gdn_v_grouped && dn.n_v_heads.is_multiple_of(dn.n_k_heads))
        .then(|| (dn.head_dim, dn.n_k_heads, dn.n_v_heads / dn.n_k_heads))
}

/// The ORACLE's rows of a projection: the listed rows, each read from its constituent tensor
/// (test-only dequant of a block-aligned range) and un-folded (test-only). A fused face holds its
/// constituents back to back, so a face row `r` is constituent `i`'s row `r − base_i`.
fn oracle_rows(
    g: &Gguf,
    fold: &HadamardFold,
    names: &[&str],
    k: usize,
    rows: &[usize],
    grouped: Option<(usize, usize, usize)>,
) -> Vec<f32> {
    let mut w = vec![0f32; rows.len() * k];
    let mut base = 0usize;
    for n in names {
        let t = g.tensor(n).expect("tensor");
        let m = t.dims[1] as usize;
        let here: Vec<(usize, usize)> = rows
            .iter()
            .enumerate()
            .filter(|(_, &r)| (base..base + m).contains(&r))
            .map(|(i, &r)| (i, r - base))
            .collect();
        if !here.is_empty() {
            let lo = here.iter().map(|&(_, r)| r).min().unwrap();
            let hi = here.iter().map(|&(_, r)| r).max().unwrap() + 1;
            let mut v = g
                .dequant_range(n, (lo * k) as u64, ((hi - lo) * k) as u64)
                .unwrap_or_else(|e| panic!("{n}: {e}"));
            fold.unfold(n, &mut v, k, grouped)
                .expect("test-only un-fold");
            for (i, r) in here {
                w[i * k..(i + 1) * k].copy_from_slice(&v[(r - lo) * k..(r - lo + 1) * k]);
            }
        }
        base += m;
    }
    w
}

/// The face's rows to check: the first `per` rows of every constituent (the fused faces are read
/// as the forward reads them: gate then up, q then k then v).
fn rows_per_constituent(names: &[&str], g: &Gguf, per: usize) -> Vec<usize> {
    let mut rows = Vec::new();
    let mut base = 0usize;
    for n in names {
        let m = g.tensor(n).expect("tensor").dims[1] as usize;
        rows.extend(base..base + per.min(m));
        base += m;
    }
    rows
}

/// THE single-layer parity of PR #84 through the forward's dispatch: for one projection, the
/// as-stored `Proj` (fold on the activation + the direct kernel) against the f64 dot of the
/// un-folded oracle rows, on the same random activation. Returns the max_abs_diff.
fn parity(
    g: &Gguf,
    fold: &HadamardFold,
    label: &str,
    p: &Proj,
    names: &[&str],
    grouped: Option<(usize, usize, usize)>,
    x: &[f64],
    per: usize,
) -> f64 {
    let (k, m) = (p.k, p.m);
    assert_eq!(
        p.cpu_face(),
        "pq2-as-stored",
        "{label}: the face under test"
    );
    assert_eq!(p.pq2.as_ref().map(|f| f.names.len()), Some(names.len()));
    let rs = rows_per_constituent(names, g, per);
    assert!(rs.iter().all(|&r| r < m), "{label}: rows past the face");
    let w = oracle_rows(g, fold, names, k, &rs, grouped);
    let y = cpu_matvec_f32_rows(p, x, &rs);
    let mut max = 0f64;
    for (i, _) in rs.iter().enumerate() {
        let want: f64 = (0..k).map(|j| f64::from(w[i * k + j]) * x[j]).sum::<f64>();
        max = max.max((f64::from(y[i]) - want).abs());
    }
    eprintln!(
        "as-stored parity {label} ({} of {m} rows x {k}{}): max_abs_diff = {max:.3e} (bound 1e-3)",
        rs.len(),
        if grouped.is_some() { ", grouped" } else { "" }
    );
    max
}

/// The whole control on the official file: every folded projection of block 0 (GDN) and the first
/// attention block, the embedding row, the head, then the two-block forward's logits — each against
/// the oracle. PR #84's bound, `max_abs_diff < 1e-3`, is asserted per projection; the forward's
/// logits are asserted on the argmax and the difference reported (the oracle's own forward runs
/// on the f32 mirror, so the two accumulations differ by its f32 rounding).
#[test]
fn forward_control_against_the_unfold_oracle() {
    let Some(path) = official() else {
        eprintln!("BONSAI_GGUF unset: as-stored forward control skipped");
        return;
    };
    let g = Gguf::open(&path).expect("open the GGUF");
    let a = g.arch().to_string();
    assert!(a == "qwen35" || a == "qwen35moe", "arch {a}");
    let fold = Arc::new(
        HadamardFold::from_gguf(&g)
            .expect("prism.hadamard contract")
            .expect("a folded (PrismML) GGUF"),
    );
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
    assert_eq!(
        attn_block,
        cfg.full_attn_interval.max(1) - 1,
        "the first attention block sits at full_attention_interval − 1"
    );
    let which = [0usize, attn_block];
    eprintln!(
        "as-stored forward control: blocks {which:?} of {} on {path}",
        cfg.layers
    );
    let m = load_model_qwen35_as_stored(&g, &a, cfg.clone(), fold.clone(), Some(&which));
    // the loader filled the vocab from the embedding's rows; everything below reads the loaded cfg
    let cfg = m.cfg.clone();
    assert!(m.layers[0].dn.is_some(), "block 0 is a GDN block");
    assert!(
        m.layers[1].dn.is_none(),
        "block {attn_block} is an attention block"
    );
    assert_eq!(m.embed.cpu_face(), "pq2-as-stored");
    assert_eq!(m.lm.as_ref().map(Proj::cpu_face), Some("pq2-as-stored"));
    for l in &m.layers {
        for p in [&l.qkv, &l.o, &l.gateup, &l.down] {
            if p.m > 0 {
                assert_eq!(p.cpu_face(), "pq2-as-stored");
            }
        }
        if let Some(d) = &l.dn {
            for p in [&d.qkv, &d.z, &d.out] {
                assert_eq!(p.cpu_face(), "pq2-as-stored");
            }
            for p in [&d.beta, &d.alpha] {
                assert_eq!(
                    p.cpu_face(),
                    "f32-mirror",
                    "beta/alpha are F32 in the file, not folded"
                );
                assert!(p.pq2.is_none());
            }
        }
    }
    let dn = m.layers[0].dn.as_ref().expect("block 0 GDN");
    let at = &m.layers[1];
    let hidden = cfg.hidden;
    let rows = 256usize;
    let mut r = rng(20261215);
    // every projection gets its own activation of its own input width (the attention output
    // projection reads the heads' `nh·hd`, the GDN readout `value_dim`): random in [−1, 1)
    let p0 = format!("blk.0.");
    let p3 = format!("blk.{attn_block}.");
    let mut worst = 0f64;
    let mut run = |label: &str, p: &Proj, names: &[&str], grp: Option<(usize, usize, usize)>| {
        let x: Vec<f64> = (0..p.k).map(|_| r()).collect();
        let d = parity(&g, &fold, label, p, names, grp, &x, rows);
        assert!(d < 1e-3, "{label}: max_abs_diff {d:.3e} is not under 1e-3");
        worst = worst.max(d);
    };
    run(
        &format!("{p0}attn_qkv"),
        &dn.qkv,
        &[&format!("{p0}attn_qkv.weight")],
        None,
    );
    run(
        &format!("{p0}attn_gate"),
        &dn.z,
        &[&format!("{p0}attn_gate.weight")],
        None,
    );
    run(
        &format!("{p0}ssm_out"),
        &dn.out,
        &[&format!("{p0}ssm_out.weight")],
        grouped,
    );
    run(
        &format!("{p0}ffn_gate+up"),
        &m.layers[0].gateup,
        &[
            &format!("{p0}ffn_gate.weight"),
            &format!("{p0}ffn_up.weight"),
        ],
        None,
    );
    run(
        &format!("{p0}ffn_down"),
        &m.layers[0].down,
        &[&format!("{p0}ffn_down.weight")],
        None,
    );
    run(
        &format!("{p3}attn_q+k+v"),
        &at.qkv,
        &[
            &format!("{p3}attn_q.weight"),
            &format!("{p3}attn_k.weight"),
            &format!("{p3}attn_v.weight"),
        ],
        None,
    );
    run(
        &format!("{p3}attn_output"),
        &at.o,
        &[&format!("{p3}attn_output.weight")],
        None,
    );
    run(
        &format!("{p3}ffn_gate+up"),
        &at.gateup,
        &[
            &format!("{p3}ffn_gate.weight"),
            &format!("{p3}ffn_up.weight"),
        ],
        None,
    );
    run(
        &format!("{p3}ffn_down"),
        &at.down,
        &[&format!("{p3}ffn_down.weight")],
        None,
    );
    run(
        "output",
        m.lm.as_ref().expect("untied head"),
        &["output.weight"],
        None,
    );
    eprintln!(
        "as-stored parity: worst max_abs_diff over every folded projection = {worst:.3e} (bound 1e-3)"
    );

    // ── the embedding row: the stored inverse after the lookup, against the oracle's ──
    let h = hidden;
    let kb = h / PQ2_0_QK;
    let toks: Vec<usize> = [0usize, 1, 42, 911, 100_000, 200_000]
        .into_iter()
        .filter(|&t| t < m.cfg.vocab)
        .collect();
    let mut worst_e = 0f64;
    for &t in &toks {
        let e = m.embed_row(t);
        let mut row = g
            .dequant_range("token_embd.weight", (t * h) as u64, h as u64)
            .expect("oracle row");
        assert_eq!(row.len(), h);
        fold.unfold("token_embd.weight", &mut row, h, None)
            .expect("oracle un-fold");
        let max = e
            .iter()
            .zip(&row)
            .map(|(a, b)| (a - f64::from(*b)).abs())
            .fold(0f64, f64::max);
        worst_e = worst_e.max(max);
        let raw = &m.embed.pq2.as_ref().expect("as-stored embedding").raw;
        assert_eq!(
            raw.len(),
            m.cfg.vocab * kb * 34,
            "the embedding is its blocks, nothing else"
        );
    }
    eprintln!(
        "as-stored parity token_embd ({} rows x {h}): worst max_abs_diff = {worst_e:.3e}",
        toks.len()
    );
    assert!(
        worst_e < 1e-3,
        "embedding inverse: max_abs_diff {worst_e:.3e}"
    );

    // ── the whole two-block forward: the as-stored model against the oracle model ──
    let shape = |names: &[&str], grouped: Option<(usize, usize, usize)>| -> (usize, usize) {
        let f = Pq2AsStored::from_gguf(&g, fold.clone(), names, grouped).expect("oracle shape");
        (f.k, f.m)
    };
    let oracle_proj = |names: &[&str], grouped: Option<(usize, usize, usize)>| -> Proj {
        let (k, mm) = shape(names, grouped);
        let all: Vec<usize> = (0..mm).collect();
        let w = oracle_rows(&g, &fold, names, k, &all, grouped);
        let mut o = Proj::empty();
        o.k = k;
        o.m = mm;
        o.cpu = w;
        o
    };
    let f32t = |n: &str| g.dequant(n).expect("F32 tensor");
    let oracle_layer = |l: usize, src: &LayerW| -> LayerW {
        let p = format!("blk.{l}.");
        let dn = src.dn.as_ref().map(|d| DeltaNetW {
            qkv: oracle_proj(&[&format!("{p}attn_qkv.weight")], None),
            z: oracle_proj(&[&format!("{p}attn_gate.weight")], None),
            beta: Proj {
                cpu: f32t(&format!("{p}ssm_beta.weight")),
                k: d.beta.k,
                m: d.beta.m,
                ..Proj::empty()
            },
            alpha: Proj {
                cpu: f32t(&format!("{p}ssm_alpha.weight")),
                k: d.alpha.k,
                m: d.alpha.m,
                ..Proj::empty()
            },
            out: oracle_proj(&[&format!("{p}ssm_out.weight")], grouped),
            conv1d: d.conv1d.clone(),
            dt_bias: d.dt_bias.clone(),
            a: d.a.clone(),
            norm: d.norm.clone(),
        });
        let (qkv, o, q_norm, k_norm) = if dn.is_some() {
            (Proj::empty(), Proj::empty(), None, None)
        } else {
            (
                oracle_proj(
                    &[
                        &format!("{p}attn_q.weight"),
                        &format!("{p}attn_k.weight"),
                        &format!("{p}attn_v.weight"),
                    ],
                    None,
                ),
                oracle_proj(&[&format!("{p}attn_output.weight")], None),
                Some(f32t(&format!("{p}attn_q_norm.weight"))),
                Some(f32t(&format!("{p}attn_k_norm.weight"))),
            )
        };
        LayerW {
            qa: Proj::empty(),
            qb: Proj::empty(),
            kva: Proj::empty(),
            kvb: Proj::empty(),
            qa_ln: vec![],
            kva_ln: vec![],
            dff: src.dff,
            qkv,
            qkv_bias: None,
            o,
            gateup: oracle_proj(
                &[&format!("{p}ffn_gate.weight"), &format!("{p}ffn_up.weight")],
                None,
            ),
            down: oracle_proj(&[&format!("{p}ffn_down.weight")], None),
            router: Proj::empty(),
            experts: vec![],
            tiers: None,
            shared: None,
            shared_gate: Proj::empty(),
            router_bias: None,
            dn,
            hc: None,
            idx: None,
            ple: None,
            ln1: src.ln1.clone(),
            ln2: src.ln2.clone(),
            q_norm,
            k_norm,
        }
    };
    let mut om = Model {
        cfg: cfg.clone(),
        layers: vec![
            oracle_layer(0, &m.layers[0]),
            oracle_layer(attn_block, &m.layers[1]),
        ],
        embed: Proj::empty(),
        lm: None,
        final_norm: m.final_norm.clone(),
        head_hc: None,
        ple_table: None,
        embed_raw: None,
    };
    // the oracle's embedding and head: un-folded f32 mirrors (the whole tables — the forward
    // looks up arbitrary tokens)
    let mut et = g.dequant("token_embd.weight").expect("oracle embedding");
    fold.unfold("token_embd.weight", &mut et, h, None)
        .expect("oracle un-fold");
    om.embed.k = h;
    om.embed.m = et.len() / h;
    om.embed.cpu = et;
    let mut ot = g.dequant("output.weight").expect("oracle head");
    fold.unfold("output.weight", &mut ot, h, None)
        .expect("oracle un-fold");
    let mut lm = Proj::empty();
    lm.k = h;
    lm.m = ot.len() / h;
    lm.cpu = ot;
    om.lm = Some(lm);
    assert_eq!(om.embed.cpu_face(), "f32-mirror");

    let seq: Vec<usize> = [
        151644usize,
        872,
        198,
        1131,
        264,
        16948,
        11,
        1788,
        422,
        13,
        151645,
    ]
    .into_iter()
    .filter(|&t| t < cfg.vocab)
    .collect();
    let mut sa = HybridState::new(&cfg);
    let mut so = HybridState::new(&cfg);
    let mut worst_l = 0f64;
    let mut argmax_ok = true;
    for (i, &t) in seq.iter().enumerate() {
        let ya = cpu_step_qwen35(&m, &mut sa, t);
        let yo = cpu_step_qwen35(&om, &mut so, t);
        let (ia, ma) = ya
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .expect("argmax");
        let (io, mo) = yo
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .expect("argmax");
        let d = ya
            .iter()
            .zip(&yo)
            .map(|(a, b)| (a - b).abs())
            .fold(0f64, f64::max);
        worst_l = worst_l.max(d);
        argmax_ok &= ia == io;
        eprintln!(
            "as-stored forward step {i} (tok {t}): argmax as-stored {ia} ({ma:.4}) vs oracle {io} ({mo:.4}); max_abs_diff over the vocab {d:.3e}"
        );
    }
    eprintln!(
        "as-stored two-block forward over {} tokens: worst logit max_abs_diff {worst_l:.3e}, argmax agreement {argmax_ok}",
        seq.len()
    );
    assert!(
        argmax_ok,
        "the as-stored forward's argmax must agree with the oracle's at every step"
    );
    // the logits too: the fold's Q32.32 rounding and the kernel's f32 block sums against the
    // oracle's f64 — measured 3.624e-5 at the re-base (11 tokens, two blocks); 1e-4 is the bound
    // (2.8× the measurement, 1 % of PR #84's single-layer bound), stated here so a regression
    // past it fails rather than prints
    assert!(
        worst_l < 1e-4,
        "the as-stored forward's logits must stay within 1e-4 of the oracle's over the vocab (worst {worst_l:.3e})"
    );
}

// ── the as-stored carrier refuses BY NAME ───────────────────────────────────────────────────
//
// `as-stored` serves a PrismML-folded qwen35 GGUF whose folded tensors are PQ2_0, and nothing
// else: an unrotated GGUF, a qwen4exp file, a hybrid directory are refused with the file's name
// and the reason at every site the carrier can be selected (engine.rs's hybrid arm, the plain
// loaders); and the mirror image holds — a folded file is refused under every other carrier
// (the compile-time lock of PR #84, from both sides).

/// A minimal GGUF: version 3, one KV (`general.architecture = "qwen35"`), no tensors.
fn write_unrotated_qwen35_gguf(path: &std::path::Path) {
    let mut b: Vec<u8> = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes()); // n_tensors
    b.extend_from_slice(&1u64.to_le_bytes()); // n_kv
    let key = b"general.architecture";
    b.extend_from_slice(&(key.len() as u64).to_le_bytes());
    b.extend_from_slice(key);
    b.extend_from_slice(&8u32.to_le_bytes()); // string
    let val = b"qwen35";
    b.extend_from_slice(&(val.len() as u64).to_le_bytes());
    b.extend_from_slice(val);
    std::fs::write(path, b).expect("write the fixture");
}

/// The refusal: the load must have panicked; its text is returned.
fn refusal(r: Result<crate::serve::Engine, Box<dyn std::any::Any + Send>>, why: &str) -> String {
    let e = match r {
        Ok(_) => panic!("{why}"),
        Err(e) => e,
    };
    if let Some(s) = e.downcast_ref::<String>() {
        return s.clone();
    }
    e.downcast_ref::<&str>()
        .map(|s| s.to_string())
        .unwrap_or_default()
}

#[test]
fn as_stored_refuses_a_hybrid_directory_by_name() {
    let dir =
        std::env::temp_dir().join(format!("item523-as-stored-refusal-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("mkdir");
    std::fs::write(
        dir.join("config.json"),
        r#"{"hidden_size": 8, "linear_key_head_dim": 4}"#,
    )
    .expect("config");
    let r = std::panic::catch_unwind(|| {
        crate::serve::Engine::load(dir.to_str().unwrap(), crate::serve::Precision::AsStored, 0)
    });
    let _ = std::fs::remove_dir_all(&dir);
    let msg = refusal(
        r,
        "a hybrid directory must be refused under `as-stored`, never served as Q4",
    );
    assert!(
        msg.contains("carrier `as-stored` serves a PrismML-folded qwen35 GGUF")
            && msg.contains("is a hybrid directory"),
        "the refusal must be by name and name the reason: {msg}"
    );
}

#[test]
fn as_stored_refuses_an_unrotated_qwen35_gguf_by_name() {
    let path = std::env::temp_dir().join(format!("item523-unrotated-{}.gguf", std::process::id()));
    write_unrotated_qwen35_gguf(&path);
    let r = std::panic::catch_unwind(|| {
        crate::serve::Engine::load(path.to_str().unwrap(), crate::serve::Precision::AsStored, 0)
    });
    let _ = std::fs::remove_file(&path);
    let msg = refusal(
        r,
        "an unrotated qwen35 GGUF must be refused under `as-stored`, never served as Q4",
    );
    assert!(
        msg.contains("as-stored")
            && msg.contains("carries no prism.hadamard contract")
            && msg.contains("item523-unrotated-"),
        "the refusal must be by name and name the file: {msg}"
    );
}

#[test]
fn a_folded_gguf_is_refused_under_every_other_carrier_by_name() {
    let Some(path) = official() else {
        eprintln!("BONSAI_GGUF unset: folded-file refusal under Q4 skipped");
        return;
    };
    // the refusal comes before a single tensor is read and before any carrier arithmetic
    let r = std::panic::catch_unwind(|| {
        crate::serve::Engine::load(&path, crate::serve::Precision::Q4, 0)
    });
    let msg = refusal(
        r,
        "a folded GGUF must be refused under the Q4 carrier by name, never served as stored silently",
    );
    assert!(
        msg.contains("is a PrismML-folded GGUF") && msg.contains("as-stored") && msg.contains("Q4"),
        "the refusal must be by name and name the carrier: {msg}"
    );
}

/// The host fold's cost, timed (the device chain's lever until the device fold lands — item
/// 573): the activation fold at the three widths the chain folds, on the official file's
/// contract. Ignored; prints microseconds per call.
#[test]
#[ignore = "needs BONSAI_GGUF (the fold contract); a timing, not a control"]
fn host_fold_cost_at_the_chain_widths() {
    let Some(path) = official() else {
        eprintln!("BONSAI_GGUF unset: host fold cost skipped");
        return;
    };
    let g = Gguf::open(&path).expect("open the GGUF");
    let fold = HadamardFold::from_gguf(&g)
        .expect("prism.hadamard contract")
        .expect("a folded (PrismML) GGUF");
    let grouped = grouped_of(&fold, &qwen35_gguf_config(&g, &g.arch().to_string()));
    let mut r = rng(7);
    for (k, name, grp) in [
        (5120usize, "blk.0.attn_qkv.weight", None),
        (6144, "blk.0.ssm_out.weight", grouped),
        (17408, "blk.0.ffn_down.weight", None),
    ] {
        let mut x: Vec<f32> = (0..k).map(|_| r() as f32).collect();
        for _ in 0..3 {
            fold.fold_activation(name, k, &mut x, grp).expect("fold");
        }
        let n = 40;
        let t0 = std::time::Instant::now();
        for _ in 0..n {
            fold.fold_activation(name, k, &mut x, grp).expect("fold");
        }
        let us = t0.elapsed().as_secs_f64() * 1e6 / n as f64;
        eprintln!(
            "host fold {name} (k = {k}, {} blocks{}): {us:.0} us per call (rayon over blocks, {} threads)",
            k / fold.block,
            if grp.is_some() { ", grouped" } else { "" },
            rayon::current_num_threads()
        );
    }
}
