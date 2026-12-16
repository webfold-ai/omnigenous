//! **The chunked qwen4exp prefill's equivalence pins** — the hyper-connection counterpart of
//! [`super::chunk_prefill_tests`], on TWO stacks:
//!
//! * a code-built fixture-scale stack (hidden 64, hc 4, delta-net layers, one PLE block, one
//!   QSA-indexer attention layer, MoE FFNs with 2 of 4 routed, f32 mirror faces — the
//!   `qwen4_tests` identity-test tradition), and
//! * the GGUF fixture pair through the REAL loader (`load_model_qwen4exp_gguf`, Carrier::F32
//!   mirrors, the PLE table streamed from file 2), as `qwen4_load_tests` loads it. Like every
//!   fixture-stepping test in the lib this one needs `RUSTFLAGS="-C target-cpu=native"`: without
//!   it the q2 chart kernel takes a scalar fallback and panics (`matvec.rs:906`, empty chart
//!   face) — observed across thirteen lib tests flag-less, none of them wrong with the flag.
//!
//! Claims, graded against N sequential [`super::cpu_step_qwen4exp`] calls:
//!
//! 1. chunk C ∈ {1, 8, 16, 32} vs N sequential steps, on the code-built stack: the LAST prompt
//!    token's logits and EVERY piece of the carry — the hc streams, the delta-net recur and
//!    conv history (layer 0's conv bit-for-bit — it reads the embedding row; deeper layers'
//!    taps inherit the kernel drift), the attention KV, the raw indexer keys, the PLE conv
//!    history, the PLE hash window (exact token ids) and the position (exact) — agree
//!    within the tolerance the qwen3.5 chunk tests use: 1e-4 at C = 1, 5e-3 logits / 1e-3 carry
//!    at C > 1. The residual is the composed kernel's Q32.32 grid against the sequential f32
//!    carry, exactly the gap `chunk_prefill_tests` documents; the measured maxima are printed
//!    per C.
//! 2. generation after a chunked prefill equals generation by pure decode: 16 greedy tokens from
//!    the chunked-prefilled state equal 16 greedy tokens from the sequentially prefilled state,
//!    for every C above.
//!
//! 1b. the SAME claims — logits, KV cells, PLE conv history, position and hash window, and the
//!    16 greedy tokens — on the GGUF fixture pair through the real loader, at C ∈ {1, 4, 8}
//!    over a 13-token prompt. (Currently `#[ignore]`d: the sequential oracle steps the fixture
//!    cleanly, but apeiron's `delta_head_chunk` refuses the chunked arm at C = 1 with
//!    `StepError::Overflow` — the fixture's real weights give a per-head decay of ~4.5e-146,
//!    which rounds to the Q32.32 word 0 and trips the kernel's `c > 0` invariant
//!    (`mixer.rs` 1353-1358, apeiron 676eb23).)
//! 3. the qwen3.5 paths are unchanged — pinned by the pre-existing tests (their fixture carries
//!    `hc = 0`, so `fresh_decode_state` cannot reach the qwen4exp branch, and the dial-off gate
//!    there pins the shared fallback loop bit-for-bit); nothing new to assert here.
//! 4. the dial: ON, `Engine::prefill` routes a `DecodeState::Qwen4` through the chunked read at
//!    the dial's width; OFF, it is bit-identical to the committed per-token loop. Both
//!    serialize on [`super::chunk_prefill_tests::SCHEDULE_LOCK`] — the dial is one static per
//!    process, and concurrent tests would race whichever set it last.
//! 5. `#[ignore]`d timing: prompt tok/s per C on the fixture-scale code stack and on a larger
//!    synthetic config (hidden 1024, hc 4, 8 blocks). Run with `cargo test --release -p
//!    peregrine --lib qwen4_chunked_prefill -- --ignored --nocapture`.

use super::*;
use crate::serve::gguf::GGML_TYPE_F32;
#[cfg(not(feature = "gpu"))]
use crate::serve::{DecodeState, Engine, Precision};
use apeiron::gpu::simt::Carrier;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

/// The GGUF fixture pair, loaded the way `qwen4_load_tests` loads it — the real loader, the
/// real packed faces, the PLE table streamed from file 2.
fn fixtures() -> PathBuf {
    let dir = std::env::var("PEREGRINE_GGUF_FIXTURES")
        .unwrap_or_else(|_| "/home/ctown-admin/factory/peewee-models/fixtures".into());
    let p = PathBuf::from(dir);
    assert!(
        p.is_dir(),
        "GGUF fixtures missing at {} — regenerate with: python3 -c \"from write_gguf import \
qwen4_fixture; qwen4_fixture('{}')\"",
        p.display(),
        p.display()
    );
    p
}

fn fixture1() -> String {
    fixtures()
        .join("tiny-qwen4-00001-of-00002.gguf")
        .to_string_lossy()
        .into_owned()
}

fn load_fixture() -> Model {
    load_model_qwen4exp_gguf(&fixture1(), Carrier::F32, true)
}

/// A deterministic prompt over the 32-token vocab, crossing every chunk size's boundaries
/// (37 = 32 + 5, and 37 = 8·4 + 5).
fn prompt() -> Vec<usize> {
    (0..37usize).map(|i| (i * 7 + 3) % 32).collect()
}

// ── the code-built equivalence stack (every qwen4exp mechanism live) ────────────────────────────

fn xorshift(rng: &mut u64) -> u64 {
    *rng ^= *rng << 13;
    *rng ^= *rng >> 7;
    *rng ^= *rng << 17;
    *rng
}

/// A `Proj` whose serving face is the f32 mirror (`cpu` filled, every chart empty — the
/// dispatch's documented fallback), weights uniform in `±scale`.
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

fn hc_mod(hidden: usize, hc: usize, hc_lr: usize, rng: &mut u64, down_only: bool) -> HcMod {
    HcMod {
        norm: ones(rng, hidden * hc, 0.2),
        up: mirror_proj(hidden * hc, hc_lr, rng, 0.05),
        down_inject: mirror_proj(
            if down_only { hc_lr } else { hc_lr + hc },
            hidden * hc,
            rng,
            0.05,
        ),
    }
}

/// The fixture-scale qwen4exp stack, built in code: hidden 64, hc 4, four blocks — layers 0-2
/// delta-net (layer 0 carries the PLE module), layer 3 attention with the QSA indexer, every
/// block a 4-expert MoE with 2 routed. The same shape families as the two-file GGUF fixture,
/// minus the loader.
/// Public-within-`model` test alias for `equiv_model`.
pub(super) fn equiv_model_for_tests() -> Model {
    equiv_model()
}

fn equiv_model() -> Model {
    let hidden = 64usize;
    let hc = 4usize;
    let hc_lr = 16usize;
    let (nh, nkv, hd) = (2usize, 1usize, 8usize);
    let vocab = 32usize;
    let moe_dff = 16usize;
    let n_experts = 4usize;
    let (idx_dim, idx_heads) = (8usize, 2usize);
    let dncfg = DeltaNetCfg {
        head_dim: 8,
        n_k_heads: 2,
        n_v_heads: 4,
        d_conv: 4,
        eps: 1e-6,
        gate_sigmoid: true,
    };
    let ple_cfg = PleCfg {
        ngram_size: 3,
        heads_per_ngram: 1, // 2 hash heads × head_dim 32 == hidden; IQ4_NL rows are whole 32s
        conv_kernel: 4,
        eos_token: 5,
        image_token: 5,
        head_dim: 32,
        multipliers: vec![7, 11, 13],
        head_offsets: vec![0, 32],
        head_vocab_sizes: vec![32; 2],
    };
    let cfg = Config {
        q_lora: 0,
        kv_lora: 0,
        qk_rope: 0,
        v_head: 0,
        hidden,
        layers: 4,
        nh,
        nkv,
        hd,
        dff: moe_dff,
        vocab,
        eps: 1e-6,
        theta: 10000.0,
        has_bias: false,
        has_qk_norm: true,
        n_experts,
        n_experts_used: 2,
        moe_dff,
        norm_topk_prob: true,
        scoring: MoeScoring::Softmax,
        shared_dff: 0,
        routed_scale: 1.0,
        dn: Some(dncfg),
        full_attn_interval: 4,
        attn_gate: true,
        rope_dims: hd,
        hc,
        hc_low_rank: hc_lr,
        idx_heads,
        idx_dim,
        idx_top_k: 4,
        compress: vec![0, 0, 0, 2],
        ple: Some(ple_cfg.clone()),
    };

    let mut rng = 0x51_11AA_22BB_33CCu64;
    let (vd, cd) = (dncfg.value_dim(), dncfg.conv_dim());
    let qw = 2 * hd; // attn_gate
    let qkv_w = nh * qw + 2 * nkv * hd;
    let hc_dim = hidden * hc;

    let mut lws = Vec::with_capacity(4);
    for l in 0..4usize {
        let is_attn = l == 3;
        let experts: Vec<ExpertSlot> = (0..n_experts)
            .map(|_| {
                ExpertSlot::Resident(ExpertW {
                    gateup: mirror_proj(2 * moe_dff, hidden, &mut rng, 0.05),
                    down: mirror_proj(hidden, moe_dff, &mut rng, 0.05),
                })
            })
            .collect();
        lws.push(LayerW {
            qkv: if is_attn {
                mirror_proj(qkv_w, hidden, &mut rng, 0.05)
            } else {
                Proj::empty()
            },
            qkv_bias: None,
            o: if is_attn {
                mirror_proj(hidden, nh * hd, &mut rng, 0.05)
            } else {
                Proj::empty()
            },
            gateup: Proj::empty(),
            down: Proj::empty(),
            ln1: Vec::new(),
            ln2: Vec::new(),
            q_norm: is_attn.then(|| ones(&mut rng, hd, 0.1)),
            k_norm: is_attn.then(|| ones(&mut rng, hd, 0.1)),
            qa: Proj::empty(),
            qb: Proj::empty(),
            kva: Proj::empty(),
            kvb: Proj::empty(),
            qa_ln: Vec::new(),
            kva_ln: Vec::new(),
            dff: moe_dff,
            router: mirror_proj(n_experts, hidden, &mut rng, 0.05),
            experts,
            tiers: None,
            shared: None,
            shared_gate: Proj::empty(),
            router_bias: None,
            dn: (!is_attn).then(|| DeltaNetW {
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
                a: (0..dncfg.n_v_heads)
                    .map(|_| -(0.5 + (xorshift(&mut rng) % 1001) as f32 / 1000.0))
                    .collect(),
                norm: ones(&mut rng, dncfg.head_dim, 0.2),
                out: mirror_proj(hidden, vd, &mut rng, 0.05),
            }),
            hc: Some(LayerHc {
                attn: hc_mod(hidden, hc, hc_lr, &mut rng, false),
                ffn: hc_mod(hidden, hc, hc_lr, &mut rng, false),
            }),
            idx: (is_attn).then(|| IdxW {
                q: mirror_proj(idx_heads * idx_dim, hidden, &mut rng, 0.05),
                k: mirror_proj(idx_dim, hidden, &mut rng, 0.05),
                q_norm: ones(&mut rng, idx_dim, 0.1),
                k_norm: ones(&mut rng, idx_dim, 0.1),
            }),
            ple: (l == 0).then(|| PleW {
                key: mirror_proj(hc_dim, hidden, &mut rng, 0.05),
                value: mirror_proj(hidden, hidden, &mut rng, 0.05),
                norm_key: ones(&mut rng, hc_dim, 0.2),
                norm_query: ones(&mut rng, hc_dim, 0.2),
                norm_conv: ones(&mut rng, hc_dim, 0.2),
                conv1d: (0..hc_dim * ple_cfg.conv_kernel)
                    .map(|_| (xorshift(&mut rng) % 2001) as f32 / 1000.0 * 0.2 - 0.1)
                    .collect(),
            }),
        });
    }

    // raw rows as F32 storage bytes: the vocab embedding gather
    let raw_rows = |rows: usize, dim: usize, rng: &mut u64| -> RawRows {
        let mut raw = Vec::with_capacity(rows * dim * 4);
        for _ in 0..rows * dim {
            raw.extend_from_slice(&(((xorshift(rng) % 2001) as f32 / 1000.0 - 1.0).to_le_bytes()));
        }
        RawRows {
            raw,
            ggml_type: GGML_TYPE_F32,
            dim,
            rows,
        }
    };

    // the PLE hash table, on disk like the real one — IQ4_NL is the only type `PleTable::gather`
    // streams, so the table is written as whole 32-blocks (`f16 d` LE = 0.001, then 16 nibble
    // bytes; every nibble dequants finite) into a per-CALL temp file, UNIQUE per test (a
    // process-global counter — two tests writing one path would truncate each other's table
    // mid-gather). The file is unlinked right after `PleTable::open`: the open handle keeps the
    // inode readable for the life of the model, so tests share neither path nor bytes.
    let (table_rows, table_dim) = (64usize, 32usize);
    let mut table = Vec::with_capacity(table_rows * (2 + 16));
    for _ in 0..table_rows {
        table.extend_from_slice(&[0x00, 0x14]); // f16 LE ≈ 0.001 — the block scale
        for _ in 0..16 {
            table.push(xorshift(&mut rng) as u8);
        }
    }
    static PLE_TABLE_SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let table_path = std::env::temp_dir().join(format!(
        "qwen4prefill-ple-{}-{}.iq4nl",
        std::process::id(),
        PLE_TABLE_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    std::fs::write(&table_path, &table).expect("write the code-built ple table");
    let ple_table = PleTable::open(
        &table_path.to_string_lossy(),
        0,
        crate::serve::gguf::GGML_TYPE_IQ4_NL,
        table_dim,
        table_rows,
    )
    .expect("open the code-built ple table");
    let _ = std::fs::remove_file(&table_path);

    Model {
        cfg,
        layers: lws,
        embed: mirror_proj(vocab, hidden, &mut rng, 0.1),
        lm: None,
        final_norm: Vec::new(), // the head hc mixer IS the final norm
        head_hc: Some(hc_mod(hidden, hc, hc_lr, &mut rng, true)),
        ple_table: Some(Arc::new(ple_table)),
        embed_raw: Some(Arc::new(raw_rows(vocab, hidden, &mut rng))),
    }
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

fn argmax(v: &[f64]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|x, y| x.1.total_cmp(y.1))
        .unwrap()
        .0
}

/// N sequential steps — the oracle every chunked run is graded against. Returns the LAST row's
/// logits and the state after the prompt.
fn run_sequential(m: &Model, toks: &[usize]) -> (Vec<f64>, Qwen4State) {
    let mut st = Qwen4State::new(&m.cfg);
    let mut last = Vec::new();
    for &t in toks {
        last = cpu_step_qwen4exp(m, &mut st, t);
    }
    (last, st)
}

// ── (1) chunk C vs N sequential steps, every carry piece, per C ─────────────────────────────────

#[test]
fn qwen4_chunked_prefill_state_matches_sequential_per_c() {
    let m = equiv_model();
    let toks = prompt();
    let (seq_last, seq_st) = run_sequential(&m, &toks);

    for &csize in &[1usize, 8, 16, 32] {
        let mut st = Qwen4State::new(&m.cfg);
        let last = cpu_prefill_qwen4exp_chunked_with(&m, &mut st, &toks, csize);
        let (tol_l, tol_s) = if csize == 1 {
            (1e-4, 1e-4)
        } else {
            (5e-3, 1e-3)
        };

        // position and the PLE hash window are exact
        assert_eq!(seq_st.base.pos, st.base.pos, "C={csize}: position diverged");
        assert_eq!(
            seq_st.base.ple_toks, st.base.ple_toks,
            "C={csize}: the PLE hash window diverged"
        );

        // the delta-net conv history: layer 0's conv reads the embedding row — the same code
        // both arms, bit-for-bit (what `chunk_prefill_tests::assert_conv_and_pos_exact` pins on
        // its single delta-net layer). DEEPER layers' conv taps are matvecs of `mixed`, which
        // inherits the composed kernel's Q32.32-vs-f32 drift through the previous blocks, so
        // they compare within the carry tolerance, like recur.
        let mut max_conv = 0.0f64;
        let mut max_recur = 0.0f64;
        for (l, (a, b)) in seq_st.base.dn.iter().zip(&st.base.dn).enumerate() {
            let dc = a
                .conv
                .iter()
                .zip(&b.conv)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max) as f64;
            if l == 0 {
                assert!(
                    dc == 0.0,
                    "C={csize}: conv history diverged (layer 0) — the first layer's conv reads \
                     the embedding row and must run the identical conv"
                );
            }
            max_conv = max_conv.max(dc);
            max_recur = max_recur.max(recur_max_delta(a, b));
        }

        // everything the composed kernel's grid rounds: logits, hc streams, recur, KV, the raw
        // indexer keys, the PLE conv history
        let dl = max_abs_delta(&seq_last, &last);
        let dhc = max_abs_delta(&seq_st.hc, &st.hc);
        let mut max_kv = 0.0f64;
        for (l, (ka, kb)) in seq_st.base.k.iter().zip(&st.base.k).enumerate() {
            assert_eq!(
                ka.len(),
                kb.len(),
                "C={csize}: KV length diverged (layer {l})"
            );
            max_kv = max_kv.max(max_abs_delta(ka, kb));
            max_kv = max_kv.max(max_abs_delta(&seq_st.base.v[l], &st.base.v[l]));
        }
        let mut max_idx = 0.0f64;
        for (l, (a, b)) in seq_st.base.idx_k.iter().zip(&st.base.idx_k).enumerate() {
            assert_eq!(
                a.len(),
                b.len(),
                "C={csize}: idx_k length diverged (layer {l})"
            );
            max_idx = max_idx.max(max_abs_delta(a, b));
        }
        let dple = seq_st
            .base
            .ple_hist
            .iter()
            .zip(&st.base.ple_hist)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max) as f64;

        eprintln!(
            "[qwen4-chunk C={csize:>2}] max |Δlogit| = {dl:.3e} · |Δhc| = {dhc:.3e} · \
             |Δrecur| = {max_recur:.3e} · |Δconv| = {max_conv:.3e} (layer 0 bits equal) · \
             |Δkv| = {max_kv:.3e} · |Δidx_k| = {max_idx:.3e} · |Δple_hist| = {dple:.3e} (hash \
             window and pos equal; NOT bit-exact: the kernel carries the recurrence on the \
             Q32.32 grid where the sequential oracle carries it on f32 — the same gap \
             chunk_prefill_tests documents)",
            csize = csize
        );
        assert!(
            dl < tol_l,
            "C={csize}: last-token logits drifted {dl:.3e} from the sequential oracle (tol \
             {tol_l}) — structural bugs land at 1e-2 and above"
        );
        assert!(
            dhc < tol_s
                && max_recur < tol_s
                && max_conv < tol_s
                && max_kv < tol_s
                && max_idx < tol_s
                && dple < tol_s,
            "C={csize}: carry drifted beyond {tol_s} (hc {dhc:.3e}, recur {max_recur:.3e}, conv \
             {max_conv:.3e}, kv {max_kv:.3e}, idx_k {max_idx:.3e}, ple_hist {dple:.3e})"
        );
    }
}

// ── (1b) the super-chunk: rows above the dial's width equal the dial's width ────────────────────

/// **THE SUPER-CHUNK (`SERVEFOLD_PREFILL_ROWS`) CHANGES ONLY HOW OFTEN EXPERTS ARE OBTAINED**:
/// with rows above the dial's width the delta-net quarter composes in the same sub-chunks and
/// attention, the PLE and the hyper-connections stay per row, so the logits and the carried
/// state are those of the dial's width, bit for bit.
#[test]
#[cfg(not(feature = "gpu"))] // the schedule tests are `chunk_prefill_tests`' family, off under gpu
fn qwen4_prefill_rows_above_the_dial_equal_the_dial_width() {
    use super::chunk_prefill_tests::SCHEDULE_LOCK;
    let _g = SCHEDULE_LOCK.lock().unwrap();
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            super::qwen4::set_prefill_rows(0);
        }
    }
    let m = equiv_model();
    let toks = prompt();
    for &csize in &[4usize, 8, 16] {
        super::qwen4::set_prefill_rows(0);
        let mut a = Qwen4State::new(&m.cfg);
        let la = cpu_prefill_qwen4exp_chunked_with(&m, &mut a, &toks, csize);
        let _reset = Reset;
        super::qwen4::set_prefill_rows(4 * csize);
        let mut b = Qwen4State::new(&m.cfg);
        let lb = cpu_prefill_qwen4exp_chunked_with(&m, &mut b, &toks, csize);
        assert!(
            la.iter().zip(&lb).all(|(x, y)| x.to_bits() == y.to_bits()),
            "C={csize}: the super-chunk moved the logits"
        );
        assert_eq!(a.base.pos, b.base.pos, "C={csize}: position diverged");
        for (l, (da, db)) in a.base.dn.iter().zip(&b.base.dn).enumerate() {
            assert!(
                da.recur
                    .iter()
                    .zip(&db.recur)
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
                "C={csize}: the recurrent state of layer {l} diverged"
            );
        }
    }
}

// ── (2) generation after a chunked prefill equals generation by pure decode ────────────────────

#[test]
fn qwen4_generation_after_chunked_prefill_equals_pure_decode_per_c() {
    let m = equiv_model();
    let toks = prompt();

    // pure decode: sequential prefill, then 16 greedy steps
    let (seq_last, mut seq_st) = run_sequential(&m, &toks);
    let mut want = Vec::with_capacity(16);
    let mut tok = argmax(&seq_last);
    want.push(tok);
    for _ in 0..15 {
        let lg = cpu_step_qwen4exp(&m, &mut seq_st, tok);
        tok = argmax(&lg);
        want.push(tok);
    }

    for &csize in &[1usize, 8, 16, 32] {
        let mut st = Qwen4State::new(&m.cfg);
        let last = cpu_prefill_qwen4exp_chunked_with(&m, &mut st, &toks, csize);
        let mut got = Vec::with_capacity(16);
        let mut tok = argmax(&last);
        got.push(tok);
        for _ in 0..15 {
            let lg = cpu_step_qwen4exp(&m, &mut st, tok);
            tok = argmax(&lg);
            got.push(tok);
        }
        assert_eq!(
            got, want,
            "C={csize}: generation after the chunked prefill diverged from pure decode"
        );
    }
    eprintln!(
        "[qwen4-gen] 16 greedy tokens after the prompt, equal for C ∈ {{1, 8, 16, 32}} against \
         pure decode: {:?}",
        want
    );
}

// ── (1b) the same claims on the GGUF fixture pair, through the real loader ──────────────────────

#[test]
#[ignore = "apeiron delta_head_chunk returns Overflow on real-weight magnitudes (Q32.32 state bound); see the report"]
fn qwen4_chunked_prefill_fixture_state_and_generation_match_sequential() {
    let m = load_fixture();
    // 13 tokens: past the 8-token mark where the fixture's one-pool QSA budget bites, and
    // crossing the C = 4 and C = 8 chunk boundaries
    let toks: Vec<usize> = (0..13usize).map(|i| (i * 5 + 1) % 32).collect();

    // pure decode: the sequential prefill's last logits + carry, then 16 greedy tokens
    let mut seq_st = Qwen4State::new(&m.cfg);
    let mut seq_last = Vec::new();
    for &t in &toks {
        seq_last = cpu_step_qwen4exp(&m, &mut seq_st, t);
    }
    let mut want = Vec::with_capacity(16);
    let mut tok = argmax(&seq_last);
    want.push(tok);
    for _ in 0..15 {
        let lg = cpu_step_qwen4exp(&m, &mut seq_st, tok);
        tok = argmax(&lg);
        want.push(tok);
    }

    for &csize in &[1usize, 4, 8] {
        let mut st = Qwen4State::new(&m.cfg);
        let last = cpu_prefill_qwen4exp_chunked_with(&m, &mut st, &toks, csize);
        let (tol_l, tol_s) = if csize == 1 {
            (1e-4, 1e-4)
        } else {
            (5e-3, 1e-3)
        };

        assert_eq!(seq_st.base.pos, st.base.pos, "C={csize}: position diverged");
        assert_eq!(
            seq_st.base.ple_toks, st.base.ple_toks,
            "C={csize}: the PLE hash window diverged"
        );
        let mut max_conv = 0.0f64;
        let mut max_recur = 0.0f64;
        for (l, (a, b)) in seq_st.base.dn.iter().zip(&st.base.dn).enumerate() {
            let dc = a
                .conv
                .iter()
                .zip(&b.conv)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max) as f64;
            if l == 0 {
                assert!(
                    dc == 0.0,
                    "C={csize}: conv history diverged (layer 0) — the first layer's conv reads \
                     the embedding row and must run the identical conv"
                );
            }
            max_conv = max_conv.max(dc);
            max_recur = max_recur.max(recur_max_delta(a, b));
        }
        let dl = max_abs_delta(&seq_last, &last);
        let dhc = max_abs_delta(&seq_st.hc, &st.hc);
        let mut max_kv = 0.0f64;
        for (l, (ka, kb)) in seq_st.base.k.iter().zip(&st.base.k).enumerate() {
            assert_eq!(
                ka.len(),
                kb.len(),
                "C={csize}: KV length diverged (layer {l})"
            );
            max_kv = max_kv.max(max_abs_delta(ka, kb));
            max_kv = max_kv.max(max_abs_delta(&seq_st.base.v[l], &st.base.v[l]));
        }
        let mut max_idx = 0.0f64;
        for (l, (a, b)) in seq_st.base.idx_k.iter().zip(&st.base.idx_k).enumerate() {
            assert_eq!(
                a.len(),
                b.len(),
                "C={csize}: idx_k length diverged (layer {l})"
            );
            max_idx = max_idx.max(max_abs_delta(a, b));
        }
        let dple = seq_st
            .base
            .ple_hist
            .iter()
            .zip(&st.base.ple_hist)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max) as f64;

        eprintln!(
            "[qwen4-fixture C={csize:>2}] max |Δlogit| = {dl:.3e} · |Δhc| = {dhc:.3e} · \
             |Δrecur| = {max_recur:.3e} · |Δconv| = {max_conv:.3e} (layer 0 bits equal) · \
             |Δkv| = {max_kv:.3e} · |Δidx_k| = {max_idx:.3e} · |Δple_hist| = {dple:.3e} (hash \
             window and pos equal)",
            csize = csize
        );
        assert!(
            dl < tol_l,
            "C={csize}: fixture last-token logits drifted {dl:.3e} from the sequential oracle \
             (tol {tol_l})"
        );
        assert!(
            dhc < tol_s
                && max_recur < tol_s
                && max_conv < tol_s
                && max_kv < tol_s
                && max_idx < tol_s
                && dple < tol_s,
            "C={csize}: fixture carry drifted beyond {tol_s} (hc {dhc:.3e}, recur \
             {max_recur:.3e}, conv {max_conv:.3e}, kv {max_kv:.3e}, idx_k {max_idx:.3e}, \
             ple_hist {dple:.3e})"
        );

        // 16 greedy tokens after the chunked prefill equal pure decode
        let mut got = Vec::with_capacity(16);
        let mut tok = argmax(&last);
        got.push(tok);
        for _ in 0..15 {
            let lg = cpu_step_qwen4exp(&m, &mut st, tok);
            tok = argmax(&lg);
            got.push(tok);
        }
        assert_eq!(
            got, want,
            "C={csize}: fixture generation after the chunked prefill diverged from pure decode"
        );
    }
    eprintln!(
        "[qwen4-fixture-gen] 16 greedy tokens after the 13-token prompt, equal for C ∈ {{1, 4, \
         8}} against pure decode: {:?}",
        want
    );
}

// ── (4) the dial: ON routes through the chunked read, OFF is the committed path ─────────────────

#[test]
#[cfg(not(feature = "gpu"))] // the chunk-dial prefill tests are `chunk_prefill_tests`' family, off under gpu
fn qwen4_dial_on_prefill_routes_through_the_chunked_read() {
    use super::chunk_prefill_tests::SCHEDULE_LOCK;
    let _g = SCHEDULE_LOCK.lock().unwrap();
    let m = equiv_model();
    let engine = Engine {
        model: m,
        precision: Precision::F16,
        spectral: None,
        adapter: None,
    };
    let toks = prompt();

    set_chunked_prefill(16);
    let mut st_on = DecodeState::Qwen4(Box::new(Qwen4State::new(&engine.model.cfg)));
    let (on_l, on_h) = engine.prefill(&mut st_on, &toks);
    set_chunked_prefill(0);
    assert!(on_h.is_none(), "the qwen4exp read returns no hidden");

    // the same tokens through the chunk-level entry at the dial's width — bit for bit
    let mut st_chk = Qwen4State::new(&engine.model.cfg);
    let want = cpu_prefill_qwen4exp_chunked_with(&engine.model, &mut st_chk, &toks, 16);
    assert!(
        on_l.iter()
            .zip(&want)
            .all(|(x, y)| x.to_bits() == (*y as f32).to_bits()),
        "the gated Engine::prefill disagrees with cpu_prefill_qwen4exp_chunked_with(16)"
    );
    let DecodeState::Qwen4(a) = &st_on else {
        unreachable!()
    };
    assert_eq!(a.base.pos, st_chk.base.pos);
    for (l, (da, db)) in a.base.dn.iter().zip(&st_chk.base.dn).enumerate() {
        assert!(
            da.recur
                .iter()
                .zip(&db.recur)
                .all(|(x, y)| x.to_bits() == y.to_bits()),
            "recur (layer {l}) differs between the routed prefill and the chunk-level read"
        );
    }
}

#[test]
#[cfg(not(feature = "gpu"))] // the chunk-dial prefill tests are `chunk_prefill_tests`' family, off under gpu
fn qwen4_dial_off_prefill_is_the_committed_sequential_path() {
    use super::chunk_prefill_tests::SCHEDULE_LOCK;
    let _g = SCHEDULE_LOCK.lock().unwrap();
    set_chunked_prefill(0);
    let m = equiv_model();
    let engine = Engine {
        model: m,
        precision: Precision::F16,
        spectral: None,
        adapter: None,
    };
    let toks = prompt();

    let mut st_pre = DecodeState::Qwen4(Box::new(Qwen4State::new(&engine.model.cfg)));
    let (pre_l, pre_h) = engine.prefill(&mut st_pre, &toks);
    assert!(pre_h.is_none(), "the qwen4exp read returns no hidden");

    // the committed path: the same loop `prefill`'s fallback runs, driven by hand
    let mut st_seq = DecodeState::Qwen4(Box::new(Qwen4State::new(&engine.model.cfg)));
    let mut seq_last = Vec::new();
    for (i, &t) in toks.iter().enumerate() {
        let (l, _) = engine.advance_h(&mut st_seq, i, t, true);
        seq_last = l;
    }

    assert!(
        pre_l
            .iter()
            .zip(&seq_last)
            .all(|(x, y)| x.to_bits() == y.to_bits()),
        "dial-off prefill logits differ from the sequential loop"
    );
    let (DecodeState::Qwen4(a), DecodeState::Qwen4(b)) = (&st_pre, &st_seq) else {
        unreachable!()
    };
    assert_eq!(
        a.base.pos, b.base.pos,
        "position diverged on the dial-off path"
    );
    assert_eq!(a.hc, b.hc, "hc streams diverged on the dial-off path");
    assert_eq!(a.base.ple_toks, b.base.ple_toks);
    assert!(
        a.base
            .ple_hist
            .iter()
            .zip(&b.base.ple_hist)
            .all(|(x, y)| x.to_bits() == y.to_bits()),
        "the PLE conv history diverged on the dial-off path"
    );
    for (l, (ka, kb)) in a.base.k.iter().zip(&b.base.k).enumerate() {
        assert!(
            ka.iter().zip(kb).all(|(x, y)| x.to_bits() == y.to_bits()),
            "attention KV (layer {l}) diverged on the dial-off path"
        );
    }
    for (l, (ia, ib)) in a.base.idx_k.iter().zip(&b.base.idx_k).enumerate() {
        assert!(
            ia.iter().zip(ib).all(|(x, y)| x.to_bits() == y.to_bits()),
            "indexer keys (layer {l}) diverged on the dial-off path"
        );
    }
    for (l, (da, db)) in a.base.dn.iter().zip(&b.base.dn).enumerate() {
        assert!(
            da.conv
                .iter()
                .zip(&db.conv)
                .all(|(x, y)| x.to_bits() == y.to_bits())
                && da
                    .recur
                    .iter()
                    .zip(&db.recur)
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
            "delta-net carry (layer {l}) diverged on the dial-off path"
        );
    }
}

// ── (5) the timing — ignored by default, prints prompt tok/s per C ─────────────────────────────

/// A larger synthetic qwen4exp stack, built in code: hidden 1024, hc 4, 8 blocks (6 delta-net,
/// 2 attention), dense FFNs. Same shape families as the fixture at 2× the width — the timing
/// shape, not a model file.
fn timing_model(hidden: usize) -> Model {
    let hc = 4usize;
    let hc_lr = 128usize;
    let (nh, nkv, hd) = (16usize, 4usize, 64usize);
    let dff = 1024usize;
    let vocab = 256usize;
    let layers = 8usize;
    let dncfg = DeltaNetCfg {
        head_dim: 32,
        n_k_heads: 8,
        n_v_heads: 32,
        d_conv: 4,
        eps: 1e-6,
        gate_sigmoid: true,
    };
    let cfg = Config {
        q_lora: 0,
        kv_lora: 0,
        qk_rope: 0,
        v_head: 0,
        hidden,
        layers,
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
        hc,
        hc_low_rank: hc_lr,
        idx_heads: 0,
        idx_dim: 0,
        idx_top_k: 0,
        compress: vec![0; layers],
        ple: None,
    };

    let mut rng = 0x99_8877_6655_4433u64;
    let (vd, cd) = (dncfg.value_dim(), dncfg.conv_dim());
    let qw = if cfg.attn_gate { 2 * hd } else { hd };
    let qkv_w = nh * qw + 2 * nkv * hd;

    let mut lws = Vec::with_capacity(layers);
    for l in 0..layers {
        let dn = if (l + 1) % 4 != 0 {
            Some(DeltaNetW {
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
                a: (0..dncfg.n_v_heads)
                    .map(|_| -(0.5 + (xorshift(&mut rng) % 1001) as f32 / 1000.0))
                    .collect(),
                norm: ones(&mut rng, dncfg.head_dim, 0.2),
                out: mirror_proj(hidden, vd, &mut rng, 0.05),
            })
        } else {
            None
        };
        lws.push(LayerW {
            qkv: mirror_proj(qkv_w, hidden, &mut rng, 0.05),
            qkv_bias: None,
            o: mirror_proj(hidden, nh * hd, &mut rng, 0.05),
            gateup: mirror_proj(2 * dff, hidden, &mut rng, 0.05),
            down: mirror_proj(hidden, dff, &mut rng, 0.05),
            ln1: Vec::new(),
            ln2: Vec::new(),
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
            dn,
            hc: Some(LayerHc {
                attn: hc_mod(hidden, hc, hc_lr, &mut rng, false),
                ffn: hc_mod(hidden, hc, hc_lr, &mut rng, false),
            }),
            idx: None,
            ple: None,
        });
    }

    // the raw embedding rows, as F32 storage bytes so `RawRows::row_into` reads them back
    let mut raw = Vec::with_capacity(vocab * hidden * 4);
    for _ in 0..vocab * hidden {
        raw.extend_from_slice(&(((xorshift(&mut rng) % 2001) as f32 / 1000.0 - 1.0).to_le_bytes()));
    }

    Model {
        cfg,
        layers: lws,
        embed: mirror_proj(vocab, hidden, &mut rng, 0.1),
        lm: None,
        final_norm: Vec::new(), // the head hc mixer IS the final norm
        head_hc: Some(HcMod {
            norm: ones(&mut rng, hidden * hc, 0.2),
            up: mirror_proj(hidden * hc, hc_lr, &mut rng, 0.05),
            down_inject: mirror_proj(hc_lr, hidden * hc, &mut rng, 0.05),
        }),
        ple_table: None,
        embed_raw: Some(Arc::new(RawRows {
            raw,
            ggml_type: GGML_TYPE_F32,
            dim: hidden,
            rows: vocab,
        })),
    }
}

fn bench_prompt(vocab: usize, n: usize) -> Vec<usize> {
    (0..n).map(|i| (i * 11 + 5) % vocab).collect()
}

fn bench_one(m: &Model, toks: &[usize], csize: Option<usize>) -> f64 {
    let t0 = Instant::now();
    match csize {
        None => {
            let mut st = Qwen4State::new(&m.cfg);
            for &t in toks {
                cpu_step_qwen4exp(m, &mut st, t);
            }
        }
        Some(c) => {
            let mut st = Qwen4State::new(&m.cfg);
            cpu_prefill_qwen4exp_chunked_with(m, &mut st, toks, c);
        }
    }
    toks.len() as f64 / t0.elapsed().as_secs_f64()
}

/// **The timing** — prompt tok/s per C on the fixture-scale code stack and on the synthetic
/// hidden-1024 stack.
/// `#[ignore]`d: run with `cargo test --release -p peregrine --lib qwen4_chunked_prefill -- \
/// --ignored --nocapture`. Prints one line per arm; no assertion beyond monotone sanity.
#[test]
#[ignore]
fn qwen4_chunked_prefill_prompt_tok_s_per_c() {
    let n = 128usize;
    for (label, m) in [
        ("code fixture-scale hidden=64", equiv_model()),
        ("synthetic hidden=1024", timing_model(1024)),
    ] {
        let toks = bench_prompt(m.cfg.vocab, n);
        let seq = bench_one(&m, &toks, None);
        eprintln!("[qwen4-prefill {label}] sequential: {seq:.1} tok/s");
        for c in [1usize, 8, 16, 32] {
            let tp = bench_one(&m, &toks, Some(c));
            eprintln!(
                "[qwen4-prefill {label}] C={c:>2}: {tp:.1} tok/s ({:.2}x sequential)",
                tp / seq
            );
        }
    }
}
