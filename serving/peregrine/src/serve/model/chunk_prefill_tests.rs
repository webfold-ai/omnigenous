//! **The chunked hybrid prefill's equivalence pins** — the measured counterpart of the
//! `SERVEFOLD_CHUNKED_PREFILL` gate. Five claims, each with its measured number:
//!
//! 1. dial OFF: `Engine::prefill` of a fixed token list is BIT-IDENTICAL to the committed path —
//!    the per-token `advance_h` loop — on the logits and on the whole carry (conv, recur, KV,
//!    position), `to_bits()` everywhere.
//! 2. dial ON: `Engine::prefill` routes the hybrid faces through the chunked read, which agrees
//!    with the chunk-level entry bit for bit.
//! 3. chunk 1 vs N sequential `cpu_step_qwen35`: NOT bit-exact — the kernel carries the recurrence
//!    on the Q32.32 grid (and the projections' encodings are rounded to it) where the sequential
//!    oracle carries it on f32 — and the measured maximum is recorded in the assert message.
//! 4. chunk 64 (across a chunk boundary) vs sequential: measured maxima against the kernel's own
//!    `B(64)` — quoted for context, not asserted against: `B(C)` bounds the kernel against ITS
//!    oracle, and the f32 sequential oracle is a coarser grid than Q32.32, so the measured
//!    sequential comparison is dominated by f32, not by the kernel's composition.
//! 5. head level: C calls of `delta_head_step_ref` against one `delta_head_chunk` through the
//!    SAME encodings the serving path uses (`q32_word`) — exact at C = 1, within the ported
//!    `chunk_discrepancy_bounds` at C > 1.
//!
//! The fixture is the smallest hybrid stack the forward accepts: one delta-net layer, one
//! attention layer, built in code the way `moe_fixture` builds its layer — no model files.
//!
//! ⚠ The dial is read once per process: run this module with `SERVEFOLD_CHUNKED_PREFILL` unset
//! (the two schedule tests set the dial through [`set_chunked_prefill`] and serialize on a lock).
#![cfg(not(feature = "gpu"))]

use super::*;
use crate::serve::{DecodeState, Engine, Precision};
use std::sync::Mutex;

/// The fixture engine: base model, no adapter, no spectral — the minimum `Engine::prefill` needs.
fn fixture_engine(m: Model) -> Engine {
    Engine {
        model: m,
        precision: Precision::F16,
        spectral: None,
        adapter: None,
    }
}

fn xorshift(rng: &mut u64) -> u64 {
    *rng ^= *rng << 13;
    *rng ^= *rng >> 7;
    *rng ^= *rng << 17;
    *rng
}

/// A `Proj` whose serving face is the f32 mirror (`cpu` filled, every chart empty — the dispatch's
/// documented fallback), weights uniform in `±scale`.
fn mirror_proj(m: usize, k: usize, rng: &mut u64, scale: f32) -> Proj {
    let mut cpu = Vec::with_capacity(m * k);
    for _ in 0..m * k {
        cpu.push((xorshift(rng) % 2001) as f32 / 1000.0 * scale - scale);
    }
    Proj {
        cpu,
        m,
        k,
        ..Proj::empty()
    }
}

fn ones(rng: &mut u64, n: usize, spread: f32) -> Vec<f32> {
    (0..n)
        .map(|_| 1.0 + (xorshift(rng) % 2001) as f32 / 1000.0 * spread)
        .collect()
}

/// The smallest hybrid stack the forward accepts: layer 0 delta-net, layer 1 attention.
fn fixture_model() -> Model {
    let hidden = 16usize;
    let (nh, nkv, hd) = (2usize, 1usize, 4usize);
    let dff = 8usize;
    let vocab = 32usize;
    let dncfg = DeltaNetCfg {
        head_dim: 8,
        n_k_heads: 2,
        n_v_heads: 4,
        d_conv: 4,
        eps: 1e-6,
        gate_sigmoid: false,
    };
    let cfg = Config {
        q_lora: 0,
        kv_lora: 0,
        qk_rope: 0,
        v_head: 0,
        hidden,
        layers: 2,
        nh,
        nkv,
        hd,
        dff,
        vocab,
        eps: 1e-6,
        theta: 10000.0,
        has_bias: false,
        has_qk_norm: true,
        n_experts: 0,
        n_experts_used: 0,
        moe_dff: 0,
        norm_topk_prob: true,
        scoring: MoeScoring::Softmax,
        shared_dff: 0,
        routed_scale: 1.0,
        dn: Some(dncfg),
        full_attn_interval: 4,
        attn_gate: true,
        rope_dims: hd,
        hc: 0,
        hc_low_rank: 0,
        idx_heads: 0,
        idx_dim: 0,
        idx_top_k: 0,
        compress: vec![0; 2],
        ple: None,
    };

    let mut rng = 0x1234_5678_9abc_def0u64;
    let (vd, cd) = (dncfg.value_dim(), dncfg.conv_dim());
    let dn_layer = DeltaNetW {
        qkv: mirror_proj(cd, hidden, &mut rng, 0.05),
        z: mirror_proj(vd, hidden, &mut rng, 0.05),
        conv1d: (0..cd * dncfg.d_conv)
            .map(|_| (xorshift(&mut rng) % 2001) as f32 / 1000.0 * 0.2 - 0.1)
            .collect(),
        beta: mirror_proj(dncfg.n_v_heads, hidden, &mut rng, 0.05),
        alpha: mirror_proj(dncfg.n_v_heads, hidden, &mut rng, 0.05),
        dt_bias: (0..dncfg.n_v_heads)
            .map(|_| (xorshift(&mut rng) % 1001) as f32 / 1000.0 - 0.5)
            .collect(),
        // `a` already holds −exp(A_log): it must be NEGATIVE or the decay explodes
        a: (0..dncfg.n_v_heads)
            .map(|_| -(0.5 + (xorshift(&mut rng) % 1001) as f32 / 1000.0))
            .collect(),
        norm: ones(&mut rng, dncfg.head_dim, 0.2),
        out: mirror_proj(hidden, vd, &mut rng, 0.05),
    };
    let attn_layer = LayerW {
        qkv: mirror_proj(nh * 2 * hd + 2 * nkv * hd, hidden, &mut rng, 0.05),
        qkv_bias: None,
        o: mirror_proj(hidden, nh * hd, &mut rng, 0.05),
        gateup: mirror_proj(2 * dff, hidden, &mut rng, 0.05),
        down: mirror_proj(hidden, dff, &mut rng, 0.05),
        ln1: ones(&mut rng, hidden, 0.1),
        ln2: ones(&mut rng, hidden, 0.1),
        q_norm: Some(ones(&mut rng, hd, 0.1)),
        k_norm: Some(ones(&mut rng, hd, 0.1)),
        qa: Proj::empty(),
        qb: Proj::empty(),
        kva: Proj::empty(),
        kvb: Proj::empty(),
        qa_ln: Vec::new(),
        kva_ln: Vec::new(),
        dff,
        router: Proj::empty(),
        experts: Vec::new(),
        tiers: None,
        shared: None,
        shared_gate: Proj::empty(),
        router_bias: None,
        dn: None,
        hc: None,
        idx: None,
        ple: None,
    };
    Model {
        cfg,
        layers: vec![
            LayerW {
                qkv: Proj::empty(),
                qkv_bias: None,
                o: Proj::empty(),
                gateup: mirror_proj(2 * dff, hidden, &mut rng, 0.05),
                down: mirror_proj(hidden, dff, &mut rng, 0.05),
                ln1: ones(&mut rng, hidden, 0.1),
                ln2: ones(&mut rng, hidden, 0.1),
                q_norm: None,
                k_norm: None,
                qa: Proj::empty(),
                qb: Proj::empty(),
                kva: Proj::empty(),
                kvb: Proj::empty(),
                qa_ln: Vec::new(),
                kva_ln: Vec::new(),
                dff,
                router: Proj::empty(),
                experts: Vec::new(),
                tiers: None,
                shared: None,
                shared_gate: Proj::empty(),
                router_bias: None,
                dn: Some(dn_layer),
                hc: None,
                idx: None,
                ple: None,
            },
            attn_layer,
        ],
        embed: mirror_proj(vocab, hidden, &mut rng, 0.1),
        lm: None,
        final_norm: ones(&mut rng, hidden, 0.1),
        head_hc: None,
        ple_table: None,
        embed_raw: None,
    }
}

fn token_list(n: usize) -> Vec<usize> {
    (0..n).map(|i| (i * 13 + 5) % 32).collect()
}

fn max_abs_delta(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f64, f64::max)
}

fn recur_max_delta(a: &DeltaNetState, b: &DeltaNetState) -> f64 {
    a.recur
        .iter()
        .zip(&b.recur)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max) as f64
}

/// The carry pieces that must survive a chunk EXACTLY: conv history (f32, same code both arms)
/// and the position. Asserted bit-for-bit.
fn assert_conv_and_pos_exact(a: &DeltaNetState, b: &DeltaNetState) {
    assert!(
        a.conv
            .iter()
            .zip(&b.conv)
            .all(|(x, y)| x.to_bits() == y.to_bits()),
        "conv history diverged — the chunked path must run the identical conv"
    );
}

/// Serializes the two schedule tests: the dial is one static per process. `pub(crate)`: the
/// qwen4exp prefill tests set the same dial and share this lock — one process, one dial, and
/// concurrent tests would race whichever set it last.
pub(crate) static SCHEDULE_LOCK: Mutex<()> = Mutex::new(());

// ── (1) dial OFF is the committed path, bit for bit ─────────────────────────────────────────────

#[test]
fn gate_off_prefill_is_the_committed_sequential_path() {
    let _g = SCHEDULE_LOCK.lock().unwrap();
    set_chunked_prefill(0);
    let engine = fixture_engine(fixture_model());
    let toks = token_list(97);

    let mut st_pre = DecodeState::Hybrid(Box::new(HybridState::new(&engine.model.cfg)));
    let (pre_l, pre_h) = engine.prefill(&mut st_pre, &toks);
    assert!(pre_h.is_none(), "the hybrid read returns no hidden");

    // the committed path: the same loop `prefill`'s fallback runs, driven by hand
    let mut st_seq = DecodeState::Hybrid(Box::new(HybridState::new(&engine.model.cfg)));
    let mut seq_last = Vec::new();
    for (i, &t) in toks.iter().enumerate() {
        let (l, _) = engine.advance_h(&mut st_seq, i, t);
        seq_last = l;
    }

    assert!(
        pre_l
            .iter()
            .zip(&seq_last)
            .all(|(x, y)| x.to_bits() == y.to_bits()),
        "dial-off prefill logits differ from the sequential loop"
    );
    let (DecodeState::Hybrid(a), DecodeState::Hybrid(b)) = (&st_pre, &st_seq) else {
        unreachable!()
    };
    assert_eq!(a.pos, b.pos, "position diverged on the dial-off path");
    assert_eq!(a.k.len(), b.k.len());
    for (l, (ka, kb)) in a.k.iter().zip(&b.k).enumerate() {
        assert!(
            ka.iter().zip(kb).all(|(x, y)| x.to_bits() == y.to_bits()),
            "attention KV (layer {l}) diverged on the dial-off path"
        );
    }
    for (l, (da, db)) in a.dn.iter().zip(&b.dn).enumerate() {
        assert_conv_and_pos_exact(da, db);
        assert!(
            da.recur
                .iter()
                .zip(&db.recur)
                .all(|(x, y)| x.to_bits() == y.to_bits()),
            "delta-net recur (layer {l}) diverged on the dial-off path"
        );
    }
}

// ── (2) dial ON routes the hybrid faces through the chunked read ────────────────────────────────

#[test]
fn gate_on_prefill_matches_the_chunk_level_read_bit_for_bit() {
    let _g = SCHEDULE_LOCK.lock().unwrap();
    set_chunked_prefill(64);
    let engine = fixture_engine(fixture_model());
    let toks = token_list(97);

    let mut st_pre = DecodeState::Hybrid(Box::new(HybridState::new(&engine.model.cfg)));
    let (pre_l, _) = engine.prefill(&mut st_pre, &toks);
    set_chunked_prefill(0);

    let mut st_chk = HybridState::new(&engine.model.cfg);
    let rows = cpu_prefill_qwen35_chunked_with(&engine.model, &mut st_chk, &toks, 64);
    let want: Vec<f32> = rows.last().unwrap().iter().map(|&x| x as f32).collect();
    assert!(
        pre_l
            .iter()
            .zip(&want)
            .all(|(x, y)| x.to_bits() == y.to_bits()),
        "the gated Engine::prefill disagrees with cpu_prefill_qwen35_chunked_with(64)"
    );
    let DecodeState::Hybrid(a) = &st_pre else {
        unreachable!()
    };
    assert_eq!(a.pos, st_chk.pos);
    for (l, (da, db)) in a.dn.iter().zip(&st_chk.dn).enumerate() {
        assert!(
            da.recur
                .iter()
                .zip(&db.recur)
                .all(|(x, y)| x.to_bits() == y.to_bits()),
            "recur (layer {l}) differs between the routed prefill and the chunk-level read"
        );
    }
}

// ── (3) chunk 1 vs N sequential steps, measured ─────────────────────────────────────────────────

#[test]
fn chunk1_versus_sequential_measured() {
    let m = fixture_model();
    let toks = token_list(48);

    let mut s_seq = HybridState::new(&m.cfg);
    let seq: Vec<Vec<f64>> = toks
        .iter()
        .map(|&t| cpu_step_qwen35(&m, &mut s_seq, t))
        .collect();
    let mut s_chk = HybridState::new(&m.cfg);
    let got = cpu_prefill_qwen35_chunked_with(&m, &mut s_chk, &toks, 1);

    let max_dl = seq
        .iter()
        .zip(&got)
        .map(|(a, b)| max_abs_delta(a, b))
        .fold(0.0f64, f64::max);
    assert_eq!(s_seq.pos, s_chk.pos);
    for (da, db) in s_seq.dn.iter().zip(&s_chk.dn) {
        assert_conv_and_pos_exact(da, db);
    }
    let max_drecur = recur_max_delta(&s_seq.dn[0], &s_chk.dn[0]);
    eprintln!(
        "[chunk1] max |Δlogit| = {max_dl:.3e} · max |Δrecur| = {max_drecur:.3e} = {:.1} Q32.32 LSB \
         (conv bits equal, pos equal; NOT bit-exact: the kernel carries the recurrence on the \
         Q32.32 grid — entry encodings rounded to 2^-32 — where the sequential oracle carries it \
         on f32)",
        max_drecur * 4294967296.0
    );
    assert!(
        max_dl < 1e-4,
        "chunk-1 logits drifted {max_dl:.3e} from the sequential oracle — the encodings or the \
         kernel wiring are wrong (structural bugs land at 1e-2 and above)"
    );
    assert!(
        max_drecur < 1e-4,
        "chunk-1 exit state drifted {max_drecur:.3e} from the sequential oracle"
    );
}

// ── (4) chunk 64 (across a boundary) vs sequential, measured against B(64) ──────────────────────

/// apeiron `mixer/tests.rs::chunk_discrepancy_bounds`, ported verbatim: the largest allowed
/// `|chunked − sequential|` of a readout word and of an exit-state word, in whole Q32.32 LSB, for
/// a chunk of `chunk` steps. The derivation lives with the original — this is a quote, not a
/// second opinion.
fn chunk_discrepancy_bounds(chunk: usize) -> (i64, i64) {
    let c = i64::try_from(chunk).expect("chunk <= CHUNK_MAX");
    // The least integer `q` with `q·b >= a`, for `a >= 0` and `b > 0` — apeiron's `ceil_div`.
    let ceil_div = |a: i64, b: i64| (a + b - 1) / b;
    let s1 = c * (c + 1) / 2;
    let s2 = c * (c - 1) * (2 * c - 1) / 6;
    let a = 256 * c * (743_000 + 60_375 * c);
    let z = ceil_div(41 * (61_000 * c + (174_000 + 15_375 * c) * s1), 10)
        + 11_000 * c
        + (164_000 + 15_375 * c) * s2;
    let state = a + z + (2 * c + 257) * 10_000;
    let readout = ceil_div(3 * (a + z), 10)
        + 256 * (137_000 + 18_375 * c)
        + 23_000
        + c * (62_000 + 4_875 * c)
        + 2_560_000;
    (
        ceil_div(readout, 512 * 10_000),
        ceil_div(state, 512 * 10_000),
    )
}

#[test]
fn chunk64_versus_sequential_measured() {
    let m = fixture_model();
    // 100 tokens: one 64 chunk plus a 36 tail — the boundary re-rounding is part of the claim
    let toks = token_list(100);

    let mut s_seq = HybridState::new(&m.cfg);
    let seq: Vec<Vec<f64>> = toks
        .iter()
        .map(|&t| cpu_step_qwen35(&m, &mut s_seq, t))
        .collect();
    let mut s_chk = HybridState::new(&m.cfg);
    let got = cpu_prefill_qwen35_chunked_with(&m, &mut s_chk, &toks, 64);

    let max_dl = seq
        .iter()
        .zip(&got)
        .map(|(a, b)| max_abs_delta(a, b))
        .fold(0.0f64, f64::max);
    let argmax_agree = seq
        .iter()
        .zip(&got)
        .filter(|(a, b)| {
            a.iter()
                .enumerate()
                .max_by(|(_, x), (_, y)| x.total_cmp(y))
                .map(|(i, _)| i)
                == b.iter()
                    .enumerate()
                    .max_by(|(_, x), (_, y)| x.total_cmp(y))
                    .map(|(i, _)| i)
        })
        .count();
    assert_eq!(s_seq.pos, s_chk.pos);
    for (da, db) in s_seq.dn.iter().zip(&s_chk.dn) {
        assert_conv_and_pos_exact(da, db);
    }
    let max_drecur = recur_max_delta(&s_seq.dn[0], &s_chk.dn[0]);
    let (b_o, b_s) = chunk_discrepancy_bounds(64);
    eprintln!(
        "[chunk64] max |Δlogit| = {max_dl:.3e} · max |Δrecur| = {max_drecur:.3e} = {:.1} Q32.32 LSB \
         · argmax agree {argmax_agree}/{} · kernel B(64) = readout {b_o} LSB / state {b_s} LSB \
         ({:.2e} real) — the kernel-vs-its-own-oracle bound; the sequential comparison is \
         dominated by the f32 oracle grid, which B(64) does not cover",
        max_drecur * 4294967296.0,
        toks.len(),
        b_s as f64 * 2f64.powi(-32)
    );
    assert!(
        max_dl < 5e-3,
        "chunk-64 logits drifted {max_dl:.3e} from the sequential oracle"
    );
    assert!(
        max_drecur < 1e-3,
        "chunk-64 exit state drifted {max_drecur:.3e} from the sequential oracle"
    );
    assert_eq!(
        argmax_agree,
        toks.len(),
        "chunked prefill changed the greedy token under the fixture"
    );
}

// ── the cold tier twin ──────────────────────────────────────────────────────────────────────────

#[test]
fn cold_chunked_versus_sequential_cold_measured() {
    let m = fixture_model();
    let toks = token_list(70);

    let mut s_seq = HybridCold::new(&m, 8, 4);
    let seq: Vec<Vec<f64>> = toks
        .iter()
        .map(|&t| cpu_step_qwen35_cold(&m, &mut s_seq, t))
        .collect();
    let mut s_chk = HybridCold::new(&m, 8, 4);
    let got = cpu_prefill_qwen35_cold_chunked_with(&m, &mut s_chk, &toks, 64);

    let max_dl = seq
        .iter()
        .zip(&got)
        .map(|(a, b)| max_abs_delta(a, b))
        .fold(0.0f64, f64::max);
    assert_eq!(s_seq.pos, s_chk.pos);
    for (da, db) in s_seq.dn.iter().zip(&s_chk.dn) {
        assert_conv_and_pos_exact(da, db);
    }
    let max_drecur = recur_max_delta(&s_seq.dn[0], &s_chk.dn[0]);
    eprintln!(
        "[cold-chunk64] max |Δlogit| = {max_dl:.3e} · max |Δrecur| = {max_drecur:.3e} \
         (conv bits equal, pos equal)"
    );
    assert!(
        max_dl < 5e-3,
        "cold chunked logits drifted {max_dl:.3e} from the sequential cold oracle"
    );
}

// ── (5) head level: C step-oracle calls vs one chunk, through the serving encodings ─────────────

/// One drawn head: `(q, k, v, beta, alpha, entry-state row)`.
type HeadCase = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f32>);

/// One head of the bound's input family, drawn from `rng`: ‖k‖ = 1, ‖q‖ = 0.25, |v| < 2⁻³,
/// β ∈ [0.25, 0.75), α ∈ [0.98, 0.99), entry |s| < 2⁻² — the norms `chunk_discrepancy_bounds`
/// derives against.
fn head_case(
    hd: usize,
    clen: usize,
    rng: &mut u64,
) -> HeadCase {
    let unit = |rng: &mut u64| -> Vec<f64> {
        let raw: Vec<f64> = (0..hd)
            .map(|_| ((xorshift(rng) % 2001) as f64 / 1000.0 - 1.0))
            .collect();
        let n = raw.iter().map(|x| x * x).sum::<f64>().sqrt();
        raw.into_iter().map(|x| x / n).collect()
    };
    let mut q = Vec::with_capacity(clen * hd);
    let mut k = Vec::with_capacity(clen * hd);
    let mut v = Vec::with_capacity(clen * hd);
    let mut beta = Vec::with_capacity(clen);
    let mut decay = Vec::with_capacity(clen);
    for _ in 0..clen {
        for x in unit(rng) {
            q.push(x * 0.25);
        }
        for x in unit(rng) {
            k.push(x);
        }
        for _ in 0..hd {
            v.push((xorshift(rng) % 2001) as f64 / 1000.0 / 8.0 - 0.125);
        }
        beta.push(0.25 + (xorshift(rng) % 500) as f64 / 1000.0);
        decay.push(0.98 + (xorshift(rng) % 10) as f64 / 1000.0);
    }
    let entry: Vec<f32> = (0..hd * hd)
        .map(|_| (xorshift(rng) % 2001) as f32 / 1000.0 / 4.0 - 0.25)
        .collect();
    (q, k, v, beta, decay, entry)
}

#[test]
fn head_chunk_equals_c_step_ref_calls_within_the_kernel_bound() {
    let hd = 8usize; // the fixture head width; dk = dv = hd
    let mut rng = 0x5eed_1111_2222_3333u64;
    for &clen in &[1usize, 2, 3, 17, 64] {
        let (q, k, v, beta, decay, entry) = head_case(hd, clen, &mut rng);
        let qw: Vec<i64> = q.iter().map(|&x| q32_word(x)).collect();
        let kw: Vec<i64> = k.iter().map(|&x| q32_word(x)).collect();
        let vw: Vec<i64> = v.iter().map(|&x| q32_word(x)).collect();
        let dw: Vec<i64> = decay.iter().map(|&x| q32_word(x)).collect();
        let bw: Vec<i64> = beta.iter().map(|&x| q32_word(x)).collect();

        // the oracle: C step calls from the encoded entry
        let mut s_seq: Vec<i64> = entry.iter().map(|&x| q32_word(x as f64)).collect();
        let mut c_seq = 1i64 << 32;
        let mut o_seq: Vec<i64> = Vec::with_capacity(clen * hd);
        for t in 0..clen {
            let o = apeiron::engine::delta_head_step_ref(
                &mut s_seq,
                &mut c_seq,
                &qw[t * hd..(t + 1) * hd],
                &kw[t * hd..(t + 1) * hd],
                &vw[t * hd..(t + 1) * hd],
                dw[t],
                bw[t],
            )
            .expect("oracle step");
            o_seq.extend(o);
        }

        // the composition: one chunk call from the same encoded entry
        let mut s_chk: Vec<i64> = entry.iter().map(|&x| q32_word(x as f64)).collect();
        let mut c_chk = 1i64 << 32;
        let o_chk = apeiron::engine::delta_head_chunk(
            &mut s_chk, &mut c_chk, &qw, &kw, &vw, &dw, &bw, hd, hd, clen,
        )
        .expect("chunk");

        let max_o = o_seq
            .iter()
            .zip(&o_chk)
            .map(|(a, b)| (a - b).abs())
            .max()
            .unwrap();
        // exit states compared as the real value c·s, the exact i128 product (c is deferred on
        // the oracle arm, 2^32 on the chunk arm)
        let max_s = s_seq
            .iter()
            .zip(&s_chk)
            .map(|(a, b)| {
                (i128::from(c_seq) * i128::from(*a) - i128::from(c_chk) * i128::from(*b)).abs()
            })
            .max()
            .unwrap();
        let (b_o, b_s) = chunk_discrepancy_bounds(clen);
        if clen == 1 {
            assert_eq!(max_o, 0, "C = 1 readout differs from the step oracle");
            assert_eq!(max_s, 0, "C = 1 exit state differs from the step oracle");
            assert_eq!(c_seq, c_chk);
        } else {
            assert!(
                max_o <= b_o,
                "C = {clen}: readout off by {max_o} LSB, bound {b_o}"
            );
            assert!(
                max_s <= i128::from(b_s) << 32,
                "C = {clen}: exit state off by {} LSB, bound {b_s}",
                max_s >> 32
            );
        }
        eprintln!(
            "[head C={clen:>2}] max |Δreadout| = {max_o} LSB (bound {b_o}) · max |Δexit·c| = {} \
             LSB (bound {b_s})",
            max_s >> 32
        );
    }
}
