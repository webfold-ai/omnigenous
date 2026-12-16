//! Tests for the expert tier table (`SERVEFOLD_MOE_TIERS`): the gate-off identity, the planner
//! laws on a real fixture the loader accepts, gated loading, fetch-equivalent serving, and the
//! LRU bound. The fixture is the smallest MoE checkpoint `load_model_moe` accepts — a BF16
//! safetensors file under a temp directory, written here, no real checkpoint needed.

use super::*;
use apeiron::engine::PlannerError;
use apeiron::gpu::simt::Carrier;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;

/// Serializes the tests that touch `SERVEFOLD_MOE_TIERS` — env vars are process-global and the
/// test harness runs in parallel. Shared with `tiers_gguf_tests`, whose GGUF tier tests touch
/// the same env vars and the same process-global counters.
pub(crate) static ENV_LOCK: Mutex<()> = Mutex::new(());
/// Serializes the tests that READ the process-global fetch counters against the tests that MOVE
/// them: a parallel test's fetches would otherwise inflate another test's delta. Shared with
/// `tiers_gguf_tests`, whose GGUF tier tests move the same counters.
pub(crate) static COUNTER_LOCK: Mutex<()> = Mutex::new(());
static FIXTURE_SEQ: AtomicU64 = AtomicU64::new(0);

// ── the fixture ─────────────────────────────────────────────────────────────────────────────────

/// Deterministic bf16 words: f32 values in [-0.5, 0.5) truncated to bf16 — finite, pack-safe.
fn fixture_words(n: usize, seed: u64) -> Vec<u16> {
    let mut st = seed | 1;
    (0..n)
        .map(|_| {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            let v = (st >> 40) as f32 / 8388608.0 - 0.5;
            (v.to_bits() >> 16) as u16
        })
        .collect()
}

/// A single-file BF16 safetensors checkpoint, the dtype `Shards::get` requires.
fn write_checkpoint(dir: &Path, names: &[String], shapes: &[Vec<usize>], words: &[Vec<u16>]) {
    let mut header = String::from("{");
    let mut off = 0usize;
    for (i, name) in names.iter().enumerate() {
        let bytes = words[i].len() * 2;
        if i > 0 {
            header.push(',');
        }
        let shape = shapes[i]
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",");
        header.push_str(&format!(
            r#""{name}":{{"dtype":"BF16","shape":[{shape}],"data_offsets":[{off},{}]}}"#,
            off + bytes
        ));
        off += bytes;
    }
    header.push('}');
    while (8 + header.len()) % 8 != 0 {
        header.push(' '); // safetensors wants the data blob 8-byte aligned
    }
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    for t in words {
        for h in t {
            out.extend_from_slice(&h.to_le_bytes());
        }
    }
    std::fs::write(dir.join("model.safetensors"), out).expect("write safetensors");
}

/// The smallest MoE checkpoint `load_model_moe` accepts: `layers` MoE layers of `n_experts`
/// top-2 experts at hidden 64, expert width 32, vocab 64, tied embeddings, softmax scoring, no
/// shared expert, no biases. Returns the temp directory (removed by [`rm_fixture`]).
fn moe_dir(tag: &str, layers: usize, n_experts: usize) -> PathBuf {
    let (hidden, dff) = (64usize, 32usize);
    let dir = std::env::temp_dir().join(format!(
        "peregrine-tiers-{tag}-{}-{}",
        std::process::id(),
        FIXTURE_SEQ.fetch_add(1, Relaxed)
    ));
    std::fs::create_dir_all(&dir).expect("create fixture dir");
    std::fs::write(
        dir.join("config.json"),
        format!(
            r#"{{"num_attention_heads":1,"hidden_size":{hidden},"num_hidden_layers":{layers},"num_key_value_heads":1,"head_dim":{hidden},"num_experts":{n_experts},"num_experts_per_tok":2,"intermediate_size":{dff},"moe_intermediate_size":{dff},"vocab_size":64,"rms_norm_eps":1e-06,"rope_theta":10000.0,"tie_word_embeddings":true,"norm_topk_prob":true,"routed_scaling_factor":1.0}}"#
        ),
    )
    .expect("write config.json");
    let mut names: Vec<String> = Vec::new();
    let mut shapes: Vec<Vec<usize>> = Vec::new();
    let mut push = |name: String, shape: Vec<usize>| {
        names.push(name);
        shapes.push(shape);
    };
    for l in 0..layers {
        for t in [
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
        ] {
            push(format!("model.layers.{l}.{t}"), vec![hidden, hidden]);
        }
        push(
            format!("model.layers.{l}.input_layernorm.weight"),
            vec![hidden],
        );
        push(
            format!("model.layers.{l}.post_attention_layernorm.weight"),
            vec![hidden],
        );
        push(
            format!("model.layers.{l}.mlp.gate.weight"),
            vec![n_experts, hidden],
        );
        for e in 0..n_experts {
            push(
                format!("model.layers.{l}.mlp.experts.{e}.gate_proj.weight"),
                vec![dff, hidden],
            );
            push(
                format!("model.layers.{l}.mlp.experts.{e}.up_proj.weight"),
                vec![dff, hidden],
            );
            push(
                format!("model.layers.{l}.mlp.experts.{e}.down_proj.weight"),
                vec![hidden, dff],
            );
        }
    }
    push("model.embed_tokens.weight".to_string(), vec![64, hidden]);
    push("model.norm.weight".to_string(), vec![hidden]);
    let words: Vec<Vec<u16>> = shapes
        .iter()
        .enumerate()
        .map(|(i, s)| {
            fixture_words(
                s.iter().product(),
                0x9e37_79b9 ^ (i as u64).wrapping_mul(0x2545_f491),
            )
        })
        .collect();
    write_checkpoint(&dir, &names, &shapes, &words);
    dir
}

fn rm_fixture(dir: &Path) {
    let _ = std::fs::remove_dir_all(dir);
}

/// The plan bytes of one fixture expert (the loader computes the same quantity).
fn fixture_expert_bytes() -> u64 {
    expert_plan_bytes(Carrier::Q4, &q2_keep_set(), 64, 32)
}

/// A deterministic f64 in [-1, 1).
fn next_f64(st: &mut u64) -> f64 {
    *st ^= *st << 13;
    *st ^= *st >> 7;
    *st ^= *st << 17;
    ((*st >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

// ── (a) the gate off is the committed model ─────────────────────────────────────────────────────

/// **GATE OFF: the model is the committed one.** Every slot resident, no tier table, and
/// `cpu_ffn`'s output equals the committed formula — router → top-k → Σ weight·swiglu —
/// recomputed here from the packed faces, bit for bit.
#[test]
fn tiers_gate_off_is_the_committed_model() {
    let dir = moe_dir("gateoff", 2, 4);
    let m = load_model_moe_tiers(dir.to_str().unwrap(), Carrier::Q4, false, None);
    assert!(
        m.layers.iter().all(|l| l.tiers.is_none()),
        "gate off: no tier table"
    );
    for l in &m.layers {
        assert!(l.shared.is_none(), "the fixture has no shared expert");
        assert_eq!(l.experts.len(), m.cfg.n_experts);
        for s in &l.experts {
            assert!(s.resident().is_some(), "gate off packs every expert");
            assert!(s.loc().is_none(), "gate off leaves no file locations");
        }
    }
    let cfg = m.cfg.clone();
    let mut st = 0x5eed_c0de_cafe_f00du64;
    for _ in 0..4 {
        let h2: Vec<f64> = (0..cfg.hidden).map(|_| next_f64(&mut st)).collect();
        for l in 0..cfg.layers {
            let lw = &m.layers[l];
            let logits = cpu_matvec(&lw.router, &h2);
            let mut want = vec![0f64; cfg.hidden];
            for &(e, w) in &route_topk(&cfg, &logits, lw.router_bias.as_deref()) {
                let ex = lw.experts[e].resident().expect("gate off: resident");
                let gu = cpu_matvec(&ex.gateup, &h2);
                let a: Vec<f64> = (0..cfg.moe_dff)
                    .map(|i| gu[i] / (1.0 + (-gu[i]).exp()) * gu[cfg.moe_dff + i])
                    .collect();
                let d = cpu_matvec(&ex.down, &a);
                for i in 0..cfg.hidden {
                    want[i] += w * d[i];
                }
            }
            let got = cpu_ffn(&cfg, lw, l, &h2);
            assert_eq!(
                got, want,
                "layer {l}: cpu_ffn diverged from the committed formula"
            );
        }
    }
    rm_fixture(&dir);
}

// ── (b) the planner laws on the fixture ─────────────────────────────────────────────────────────

/// **THE FIXTURE'S PLAN SATISFIES P1 TO P3, AND THE SLOTS AGREE WITH IT.** Uniform traffic over
/// equal byte sizes orders experts by index, so a device cap of two experts and a CPU cap of one
/// place `[0, 0, 1, 2]`: every tier within its cap, every expert one home, and the disk expert
/// had no room in either hotter tier.
#[test]
fn tiers_fixture_plan_satisfies_p1_to_p3() {
    let dir = moe_dir("plan", 2, 4);
    let bpe = fixture_expert_bytes();
    let opts = TierOpts {
        device_budget: 2 * bpe,
        cpu_budget: bpe,
        traffic: None,
    };
    let m = load_model_moe_tiers(dir.to_str().unwrap(), Carrier::Q4, false, Some(opts));
    let caps = tier_caps(2 * bpe, bpe);
    for (li, l) in m.layers.iter().enumerate() {
        let t = l.tiers.as_ref().expect("gate on: the table exists");
        assert_eq!(t.tier, vec![0, 0, 1, 2], "layer {li}");
        assert_eq!(t.bytes, vec![bpe; 4]);
        assert_eq!(t.cpu_budget, bpe);
        assert_eq!(t.device_budget, 2 * bpe);
        for (e, s) in l.experts.iter().enumerate() {
            if t.tier[e] <= 1 {
                assert!(
                    s.resident().is_some(),
                    "layer {li} expert {e}: tier {} must be packed",
                    t.tier[e]
                );
                assert!(s.loc().is_none());
            } else {
                let loc = s.loc().expect("tier 2 is a file location");
                assert_eq!(loc.dir, dir.to_str().unwrap());
                assert_eq!(loc.layer, li);
                assert_eq!(loc.expert, e);
                assert!(loc
                    .gate
                    .ends_with(&format!("mlp.experts.{e}.gate_proj.weight")));
                assert!(loc.up.ends_with(&format!("mlp.experts.{e}.up_proj.weight")));
                assert!(loc
                    .down
                    .ends_with(&format!("mlp.experts.{e}.down_proj.weight")));
            }
        }
        // P1: every tier's bytes fit its cap (P2 is the plan length and tier range above)
        let mut used = [0u64; 3];
        for (e, &home) in t.tier.iter().enumerate() {
            used[usize::from(home)] += t.bytes[e];
        }
        for tier in 0..3 {
            assert!(
                used[tier] <= caps[tier],
                "P1: tier {tier} holds {} > cap {}",
                used[tier],
                caps[tier]
            );
        }
        // P3: every expert outweighs the room left in every hotter tier
        for (e, &home) in t.tier.iter().enumerate() {
            for hotter in 0..usize::from(home) {
                let free = caps[hotter] - used[hotter];
                assert!(
                    t.bytes[e] > free,
                    "P3: expert {e} fits tier {hotter} (free {free})"
                );
            }
        }
    }
    rm_fixture(&dir);
}

/// **THE PLAN PRICES TRAFFIC AND REFUSES LIKE THE PLANNER.** Hot traffic fills the device tier
/// first and the rest cascades to disk; a refusal comes back verbatim, so the loader's
/// log-and-fall-back is reachable in principle.
#[test]
fn tiers_plan_prices_traffic_and_refuses_like_the_planner() {
    let bpe = fixture_expert_bytes();
    let caps = tier_caps(bpe, bpe);
    let plan = plan_expert_tiers(&[100, 1, 1, 1], &[bpe; 4], &caps).expect("disk is unbounded");
    assert_eq!(
        plan,
        vec![0, 1, 2, 2],
        "the hot expert takes the device tier"
    );
    assert_eq!(
        plan_expert_tiers(&[1, 1, 1, 1], &[4, 4, 6, 6], &[10, 10]),
        Err(PlannerError::Unplaceable { expert: 3 })
    );
}

// ── (c) serving with fetches is bit-identical ───────────────────────────────────────────────────

/// **THE SAME TOKENS THROUGH A TIERED MODEL GIVE THE SAME OUTPUTS, AND THE FETCH COUNT IS THE
/// ROUTED USE OF NON-RESIDENT EXPERTS.** One expert per layer lives on disk; the sequence routes
/// to it; every fetched expert is packed from the same bytes by the same pack call, so outputs
/// match the all-resident run bit for bit, `TIER_FETCHES` counts exactly the routed uses of the
/// disk experts (hits + misses = uses), and the tiered model holds fewer resident bytes.
#[test]
fn tiers_serving_with_fetches_is_bit_identical() {
    let dir = moe_dir("serve", 2, 4);
    let bpe = fixture_expert_bytes();
    let base = load_model_moe_tiers(dir.to_str().unwrap(), Carrier::Q4, false, None);
    let gated = load_model_moe_tiers(
        dir.to_str().unwrap(),
        Carrier::Q4,
        false,
        Some(TierOpts {
            device_budget: 2 * bpe,
            cpu_budget: bpe,
            traffic: None,
        }),
    );
    let cfg = base.cfg.clone();
    let mut st = 0xf00d_1234_5678_9abcu64;
    let tokens: Vec<Vec<f64>> = (0..16)
        .map(|_| (0..cfg.hidden).map(|_| next_f64(&mut st)).collect())
        .collect();
    // the routed uses of tier-2 experts the sequence makes, per the gated plan
    let mut want_uses = 0usize;
    for l in 0..cfg.layers {
        let t = gated.layers[l].tiers.as_ref().expect("gate on");
        assert_eq!(t.tier, vec![0, 0, 1, 2]);
        assert_eq!(t.bytes, vec![bpe; 4]);
        for h2 in &tokens {
            let logits = cpu_matvec(&gated.layers[l].router, h2);
            for &(e, _) in &route_topk(&cfg, &logits, gated.layers[l].router_bias.as_deref()) {
                if t.tier[e] == 2 {
                    want_uses += 1;
                }
            }
        }
    }
    assert!(
        want_uses > 0,
        "the token sequence must route to the on-disk experts"
    );
    let _g = COUNTER_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let (uses0, misses0, hits0) = (
        TIER_FETCHES.load(Relaxed),
        TIER_FETCH_MISSES.load(Relaxed),
        TIER_CACHE_HITS.load(Relaxed),
    );
    let mut want = Vec::new();
    let mut got = Vec::new();
    for h2 in &tokens {
        for l in 0..cfg.layers {
            want.push(cpu_ffn(&cfg, &base.layers[l], l, h2));
            got.push(cpu_ffn(&cfg, &gated.layers[l], l, h2));
        }
    }
    assert_eq!(
        got, want,
        "a fetched expert must reproduce the packed resident one bit for bit"
    );
    let uses = (TIER_FETCHES.load(Relaxed) - uses0) as usize;
    let misses = (TIER_FETCH_MISSES.load(Relaxed) - misses0) as usize;
    let hits = (TIER_CACHE_HITS.load(Relaxed) - hits0) as usize;
    // THE PARALLEL-FETCH SEAM: the reads and the pack run ahead of the uses, but the ONE
    // commit (touch or insert, counters included) sits at each use in the routed order —
    // the fallback packs through `fetch_expert_weights`, which commits nothing — so the
    // counts ARE the serial path's: every routed use of a disk expert fetches exactly
    // once, hit or miss.
    assert_eq!(
        uses, want_uses,
        "fetch count must equal the routed uses of non-resident experts"
    );
    assert_eq!(misses + hits, want_uses, "every use is a miss or a hit");
    assert!(
        misses >= cfg.layers,
        "every layer packs its on-disk expert at least once"
    );
    // the accounting shrank: expert 3 costs zero resident bytes
    let (b_gated, _) = gated.served_bytes();
    let (b_base, _) = base.served_bytes();
    assert!(b_gated < b_base, "gate on must hold fewer resident bytes");
    drop(_g);
    rm_fixture(&dir);
}

// ── (d) the LRU never exceeds the tier budget ───────────────────────────────────────────────────

/// **THE LRU IS BOUNDED BY THE TIER BUDGET, EVEN WHILE THRASHING.** Two experts live on disk and
/// the budget holds exactly one of them, so every alternation evicts — the cache stays within the
/// budget after every call, evictions happen, and outputs still match the all-resident run.
#[test]
fn tiers_lru_never_exceeds_the_budget() {
    let dir = moe_dir("lru", 2, 4);
    let bpe = fixture_expert_bytes();
    let base = load_model_moe_tiers(dir.to_str().unwrap(), Carrier::Q4, false, None);
    let gated = load_model_moe_tiers(
        dir.to_str().unwrap(),
        Carrier::Q4,
        false,
        Some(TierOpts {
            device_budget: bpe,
            cpu_budget: bpe,
            traffic: None,
        }),
    );
    let cfg = base.cfg.clone();
    for l in &gated.layers {
        let t = l.tiers.as_ref().expect("gate on");
        assert_eq!(
            t.tier,
            vec![0, 1, 2, 2],
            "two experts on disk, one per hotter tier"
        );
    }
    let _g = COUNTER_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let ev0 = TIER_EVICTIONS.load(Relaxed);
    let mut st = 0x0d0e_5111_2222_3333u64;
    for _ in 0..64 {
        let h2: Vec<f64> = (0..cfg.hidden).map(|_| next_f64(&mut st)).collect();
        for l in 0..cfg.layers {
            let want = cpu_ffn(&cfg, &base.layers[l], l, &h2);
            let got = cpu_ffn(&cfg, &gated.layers[l], l, &h2);
            assert_eq!(got, want, "thrashing must not change the output");
            for t in gated.layers.iter().filter_map(|l| l.tiers.as_ref()) {
                assert!(
                    t.cache_bytes() <= t.cpu_budget,
                    "the LRU holds {} B above the {} B budget",
                    t.cache_bytes(),
                    t.cpu_budget
                );
                assert!(
                    t.cache_entries() <= 1,
                    "a one-expert budget must hold at most one cached expert"
                );
            }
        }
    }
    assert!(
        TIER_EVICTIONS.load(Relaxed) - ev0 > 0,
        "the fixture must exercise eviction, not just fit"
    );
    drop(_g);
    rm_fixture(&dir);
}

// ── (e) the gate ────────────────────────────────────────────────────────────────────────────────

#[test]
fn tiers_env_gate_parses_the_budget() {
    let _g = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    std::env::set_var("SERVEFOLD_MOE_TIERS", "123456");
    let o = tier_opts_from_env().expect("the gate is set");
    std::env::remove_var("SERVEFOLD_MOE_TIERS");
    assert_eq!(o.cpu_budget, 123456);
    assert_eq!(o.device_budget, DEVICE_TIER0_BYTES);
    assert!(
        tier_opts_from_env().is_none(),
        "the gate unset is the gate off"
    );
}

#[test]
fn tiers_env_gate_refuses_junk_loudly() {
    let _g = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    std::env::set_var("SERVEFOLD_MOE_TIERS", "big");
    let r = std::panic::catch_unwind(|| {
        let _ = tier_opts_from_env();
    });
    std::env::remove_var("SERVEFOLD_MOE_TIERS");
    let err = r.expect_err("a mistyped gate must refuse");
    let msg = err
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| err.downcast_ref::<&str>().map(|s| (*s).to_string()))
        .expect("a string panic");
    assert!(msg.contains("not a byte count"), "got: {msg}");
}

// ── (f) traffic from the process tally ──────────────────────────────────────────────────────────
/// **A COMPLETED WINDOW IN THE PROCESS TALLY IS THE PLANNER'S TRAFFIC.** Feeding the tally 4096
/// selections folds one window; `stored_traffic` then holds exactly those counts, and before any
/// window it holds nothing (the loader plans uniform traffic then).
#[test]
fn tiers_takes_traffic_from_the_process_tally() {
    let dir = moe_dir("tally", 1, 4);
    let m = load_model_moe_tiers(dir.to_str().unwrap(), Carrier::Q4, false, None);
    assert!(
        stored_traffic().is_none(),
        "no window yet: a gated load would plan uniform traffic"
    );
    for _ in 0..2048 {
        moe_tally_feed(&m.cfg, 0, &[(0, 0.5), (1, 0.5)]);
    }
    let traffic = stored_traffic().expect("a window completed");
    assert_eq!(traffic.len(), m.cfg.layers);
    // 2048 feeds × top-2 = 4096 selections = one window at `ROUTE_WINDOW`, split evenly
    assert_eq!(traffic[0], vec![2048, 2048, 0, 0]);
    rm_fixture(&dir);
}

/// **THE FIXTURE'S RESIDENCY NUMBERS, BEFORE AND AFTER THE PLAN.** The mem report runs for real
/// under `SERVEFOLD_MEM` (printed below the test output), and the numbers it must show are
/// asserted exactly: gate off holds all 8 experts; the plan moves one expert per layer to disk,
/// so tiers hold 4/2/2 experts and the face bytes shrink by a quarter. On this fixture the face
/// bytes per packed expert equal the plan bytes (the shed pass drops words/dm/dmf/cpu and a Q4
/// pack keeps rowq+dfr+lofr = exactly the chart).
#[test]
fn tiers_fixture_residency_numbers() {
    let _g = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    std::env::set_var("SERVEFOLD_MEM", "1");
    let dir = moe_dir("mem", 2, 4);
    let bpe = fixture_expert_bytes();
    let base = load_model_moe_tiers(dir.to_str().unwrap(), Carrier::Q4, false, None);
    mem_report(&base, "tiers fixture, gate off");
    let gated = load_model_moe_tiers(
        dir.to_str().unwrap(),
        Carrier::Q4,
        false,
        Some(TierOpts {
            device_budget: 2 * bpe,
            cpu_budget: bpe,
            traffic: None,
        }),
    );
    mem_report(&gated, "tiers fixture, gate on");
    std::env::remove_var("SERVEFOLD_MEM");
    drop(_g);
    let mut counts = [0usize; 3];
    let mut resident = [0usize; 3];
    for l in &gated.layers {
        let t = l.tiers.as_ref().expect("gate on: the table exists");
        for (e, s) in l.experts.iter().enumerate() {
            counts[usize::from(t.tier[e])] += 1;
            if let Some(w) = s.resident() {
                let face = |p: &Proj| p.face_bytes().iter().map(|(_, b)| *b).sum::<usize>();
                resident[usize::from(t.tier[e])] += face(&w.gateup) + face(&w.down);
            }
        }
    }
    assert_eq!(counts, [4, 2, 2], "experts per tier across both layers");
    assert_eq!(
        resident,
        [4 * bpe as usize, 2 * bpe as usize, 0],
        "face bytes per tier"
    );
    let (b_base, _) = base.served_bytes();
    let (b_gated, _) = gated.served_bytes();
    assert_eq!(
        b_base - b_gated,
        2 * bpe as usize,
        "the two disk experts cost zero"
    );
    rm_fixture(&dir);
}

// ── (g) the freq policy (`SERVEFOLD_TIER_POLICY`) ───────────────────────────────────────────────

/// **THE SAME SERVING SEQUENCE UNDER BOTH POLICIES IS BIT-IDENTICAL, AND THE FETCH COUNTS ARE
/// THE POLICY'S OWN.** The fixture routes 17 uses of on-disk experts; the cache holds exactly
/// one expert per layer (one on-disk expert, a one-slot budget) so neither policy ever evicts:
/// both fetch each layer's on-disk expert exactly once (2 fetches, 15 hits). The policy is read
/// when the loader builds each layer's tier cache, so the env flip between the two loads
/// selects it. The `[tiers-freq]` lines print the per-policy fetch counts the slice reports.
#[test]
fn tiers_serving_with_fetches_is_bit_identical_under_freq() {
    let dir = moe_dir("freq", 2, 4);
    let bpe = fixture_expert_bytes();
    let base = load_model_moe_tiers(dir.to_str().unwrap(), Carrier::Q4, false, None);
    let opts = TierOpts {
        device_budget: 2 * bpe,
        cpu_budget: bpe,
        traffic: None,
    };
    let _env = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    std::env::set_var("SERVEFOLD_TIER_POLICY", "freq");
    let gated_freq = load_model_moe_tiers(
        dir.to_str().unwrap(),
        Carrier::Q4,
        false,
        Some(opts.clone()),
    );
    std::env::remove_var("SERVEFOLD_TIER_POLICY");
    let gated_lru = load_model_moe_tiers(dir.to_str().unwrap(), Carrier::Q4, false, Some(opts));
    assert!(
        gated_freq.layers.iter().all(|l| l
            .tiers
            .as_ref()
            .is_some_and(|t| t.cache_policy() == PolicyKind::Freq)),
        "the env flip must select freq for every layer's cache"
    );
    assert!(
        gated_lru.layers.iter().all(|l| l
            .tiers
            .as_ref()
            .is_some_and(|t| t.cache_policy() == PolicyKind::Lru)),
        "the unset gate is lru"
    );
    drop(_env);

    let cfg = base.cfg.clone();
    let mut st = 0xf00d_1234_5678_9abcu64;
    let tokens: Vec<Vec<f64>> = (0..16)
        .map(|_| (0..cfg.hidden).map(|_| next_f64(&mut st)).collect())
        .collect();
    // the routed uses of tier-2 experts the sequence makes, per the gated plan — the 17 the
    // slice quotes
    let mut want_uses = 0usize;
    for l in 0..cfg.layers {
        let t = gated_lru.layers[l].tiers.as_ref().expect("gate on");
        assert_eq!(t.tier, vec![0, 0, 1, 2]);
        for h2 in &tokens {
            let logits = cpu_matvec(&gated_lru.layers[l].router, h2);
            for &(e, _) in &route_topk(&cfg, &logits, gated_lru.layers[l].router_bias.as_deref()) {
                if t.tier[e] == 2 {
                    want_uses += 1;
                }
            }
        }
    }
    assert_eq!(
        want_uses, 17,
        "the fixture must route the 17 uses the slice quotes"
    );

    let _g = COUNTER_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let snap = || {
        (
            TIER_FETCHES.load(Relaxed),
            TIER_FETCH_MISSES.load(Relaxed),
            TIER_CACHE_HITS.load(Relaxed),
            TIER_EVICTIONS.load(Relaxed),
        )
    };
    let before = snap();
    let mut want_base = Vec::new();
    for h2 in &tokens {
        for l in 0..cfg.layers {
            want_base.push(cpu_ffn(&cfg, &base.layers[l], l, h2));
        }
    }
    let mut got_lru = Vec::new();
    for h2 in &tokens {
        for l in 0..cfg.layers {
            got_lru.push(cpu_ffn(&cfg, &gated_lru.layers[l], l, h2));
        }
    }
    let after_lru = snap();
    let mut got_freq = Vec::new();
    for h2 in &tokens {
        for l in 0..cfg.layers {
            got_freq.push(cpu_ffn(&cfg, &gated_freq.layers[l], l, h2));
        }
    }
    let after_freq = snap();
    drop(_g);
    assert_eq!(
        got_freq, want_base,
        "freq must reproduce the resident model"
    );
    assert_eq!(got_lru, want_base, "lru must reproduce the resident model");
    let report = |name: &str, from: (u64, u64, u64, u64), to: (u64, u64, u64, u64)| {
        let (uses, misses, hits, evictions) = (
            (to.0 - from.0) as usize,
            (to.1 - from.1) as usize,
            (to.2 - from.2) as usize,
            (to.3 - from.3) as usize,
        );
        eprintln!(
            "[tiers-freq] policy {name}: {uses} uses, {misses} fetches (misses), {hits} hits, {evictions} evictions"
        );
        (uses, misses, hits, evictions)
    };
    let lru = report("lru ", before, after_lru);
    let freq = report("freq", after_lru, after_freq);
    for (name, (uses, misses, hits, evictions)) in [("lru ", lru), ("freq", freq)] {
        assert_eq!(
            uses, want_uses,
            "{name}: fetch count must equal the routed uses"
        );
        assert_eq!(
            misses, cfg.layers,
            "{name}: one on-disk expert per layer, one-slot cache, nothing competes — each layer fetches exactly once"
        );
        assert_eq!(hits, uses - misses);
        assert_eq!(
            evictions, 0,
            "{name}: the sole cached expert is never evicted"
        );
    }
    for t in [&gated_lru, &gated_freq]
        .iter()
        .flat_map(|m| m.layers.iter().filter_map(|l| l.tiers.as_ref()))
    {
        assert!(t.cache_bytes() <= t.cpu_budget, "over budget");
        assert!(t.cache_entries() <= 1, "one-slot budget");
    }
    rm_fixture(&dir);
}

/// **THE POLICY GATE PARSES LIKE THE BUDGET GATE.** `lru` and `freq` select; unset and empty
/// mean lru; junk refuses loudly.
#[test]
fn tiers_env_gate_parses_the_policy() {
    let _g = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    std::env::remove_var("SERVEFOLD_TIER_POLICY");
    assert_eq!(tier_policy_from_env(), PolicyKind::Lru, "unset is lru");
    std::env::set_var("SERVEFOLD_TIER_POLICY", "freq");
    assert_eq!(tier_policy_from_env(), PolicyKind::Freq);
    std::env::set_var("SERVEFOLD_TIER_POLICY", "lru");
    assert_eq!(tier_policy_from_env(), PolicyKind::Lru);
    std::env::set_var("SERVEFOLD_TIER_POLICY", "  freq  ");
    assert_eq!(tier_policy_from_env(), PolicyKind::Freq, "the gate trims");
    std::env::set_var("SERVEFOLD_TIER_POLICY", "");
    assert_eq!(tier_policy_from_env(), PolicyKind::Lru, "empty is unset");
    std::env::set_var("SERVEFOLD_TIER_POLICY", "lfu");
    let r = std::panic::catch_unwind(tier_policy_from_env);
    std::env::remove_var("SERVEFOLD_TIER_POLICY");
    let err = r.expect_err("a mistyped policy gate must refuse");
    let msg = err
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| err.downcast_ref::<&str>().map(|s| (*s).to_string()))
        .expect("a string panic");
    assert!(msg.contains("not a tier policy"), "got: {msg}");
}

// ── (h) the profile policy (`SERVEFOLD_TIER_POLICY=profile:<file>`) ─────────────────────────────

/// A temp directory for standalone tally files (removed by [`rm_fixture`]).
fn tally_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "peregrine-tiers-{tag}-{}-{}",
        std::process::id(),
        FIXTURE_SEQ.fetch_add(1, Relaxed)
    ));
    std::fs::create_dir_all(&dir).expect("create tally dir");
    dir
}

/// The message of a refusal caught with [`std::panic::catch_unwind`]: a string panic, or nothing.
fn panic_msg<T: std::fmt::Debug>(r: std::thread::Result<T>) -> String {
    let err = r.expect_err("the refusal must fire");
    err.downcast_ref::<String>()
        .cloned()
        .or_else(|| err.downcast_ref::<&str>().map(|s| (*s).to_string()))
        .expect("a string panic")
}

/// **THE PROFILE PARSE: THE TALLY THE ORACLE READS.** A `<layers> <experts>` header, then
/// `<layer> <expert> <count>` lines; duplicate lines accumulate into one count.
#[test]
fn tiers_profile_parses_the_tally() {
    let dir = tally_dir("profparse");
    let p = dir.join("tally.txt");
    std::fs::write(&p, "2 4\n0 1 7\n0 1 8\n1 3 5\n1 0 2\n0 3 1\n").expect("write tally");
    let t = profile_traffic_from_file(p.to_str().unwrap());
    assert_eq!(t, vec![vec![0, 15, 0, 1], vec![2, 0, 0, 5]]);
    rm_fixture(&dir);
}

/// **THE PROFILE REFUSES LOUDLY: MISSING, UNPARSEABLE, A LAYER WITH NO USES.** Every refusal
/// names the gate and the file; nothing plans from a half-read profile.
#[test]
fn tiers_profile_refuses_missing_unparseable_and_useless_layers() {
    let dir = tally_dir("proffail");
    let p = dir.join("tally.txt");
    // the file does not exist yet: the read itself refuses
    let msg = panic_msg(std::panic::catch_unwind(|| {
        profile_traffic_from_file(p.to_str().unwrap())
    }));
    assert!(
        msg.contains("profile") && msg.contains(p.to_str().unwrap()),
        "the missing file is named: {msg}"
    );
    let cases: &[(&str, &str)] = &[
        ("empty", ""),
        ("header is one field", "2\n0 1 2\n"),
        ("short line", "2 4\n0 1\n"),
        ("junk count", "2 4\n0 1 seven\n"),
        ("index outside the shape", "2 4\n1 4 2\n"),
        ("a layer with no uses", "2 4\n0 1 9\n"),
        ("zero layers", "0 4\n"),
    ];
    for &(tag, text) in cases {
        std::fs::write(&p, text).expect("write tally");
        let msg = panic_msg(std::panic::catch_unwind(|| {
            profile_traffic_from_file(p.to_str().unwrap())
        }));
        assert!(
            msg.contains("profile"),
            "{tag}: the refusal names the gate: {msg}"
        );
    }
    rm_fixture(&dir);
}

/// **THE PROFILED PLACEMENT: HOTTEST FIRST, WITHIN THE BYTE BUDGET, ONE HOME EACH.** Tier 0
/// disabled (the desktop's shape) and a two-expert RAM budget: with counts naming expert 1 the
/// hottest and expert 2 next, the RAM tier holds exactly {1, 2} — the hotter over the colder —
/// and experts 0 and 3 go to disk. Budget (P1), one home (P2) and the resident/disk split are
/// asserted on the loaded table.
#[test]
fn tiers_profile_placement_hot_first_within_the_budget() {
    let dir = moe_dir("profplan", 2, 4);
    let bpe = fixture_expert_bytes();
    let opts = TierOpts {
        device_budget: 0,
        cpu_budget: 2 * bpe,
        traffic: Some(vec![vec![1, 100, 50, 1]; 2]),
    };
    let m = load_model_moe_tiers(dir.to_str().unwrap(), Carrier::Q4, false, Some(opts));
    let caps = tier_caps(0, 2 * bpe);
    for (li, l) in m.layers.iter().enumerate() {
        let t = l.tiers.as_ref().expect("gate on: the table exists");
        assert_eq!(
            t.tier,
            vec![2, 1, 1, 2],
            "layer {li}: the hotter experts take the RAM tier, the colder go to disk"
        );
        // P2: one home per expert, every home a tier below the count
        assert_eq!(t.tier.len(), 4, "layer {li}");
        assert!(t.tier.iter().all(|&h| h <= 2), "layer {li}");
        // P1: the RAM tier's bytes fit its budget (tier 0 is off, disk is unbounded)
        let used: u64 = t
            .tier
            .iter()
            .zip(&t.bytes)
            .filter(|&(&h, _)| h == 1)
            .map(|(_, &b)| b)
            .sum();
        assert!(
            used <= caps[1],
            "P1: layer {li} RAM tier holds {used} > cap {}",
            caps[1]
        );
        for (e, s) in l.experts.iter().enumerate() {
            assert_eq!(
                s.resident().is_some(),
                t.tier[e] <= 1,
                "layer {li} expert {e}: the tier says where it lives"
            );
        }
    }
    rm_fixture(&dir);
}

/// **ON EQUAL COUNTS THE LOWER INDEX TAKES THE LAST RAM SLOT.** Three experts share the hottest
/// count and the budget holds two: experts 0 and 1 stay resident, expert 2 — equally hot — goes
/// to disk with the cold one.
#[test]
fn tiers_profile_placement_ties_take_the_lower_index() {
    let dir = moe_dir("proftie", 1, 4);
    let bpe = fixture_expert_bytes();
    let opts = TierOpts {
        device_budget: 0,
        cpu_budget: 2 * bpe,
        traffic: Some(vec![vec![7, 7, 7, 1]]),
    };
    let m = load_model_moe_tiers(dir.to_str().unwrap(), Carrier::Q4, false, Some(opts));
    let t = m.layers[0]
        .tiers
        .as_ref()
        .expect("gate on: the table exists");
    assert_eq!(t.tier, vec![1, 1, 2, 2], "ties go to the lower index");
    rm_fixture(&dir);
}

/// **A PROFILE SHORTER THAN THE MODEL PLANS ITS TAIL UNIFORM.** Layer 0 gets the profiled
/// placement; layer 1, which the tally does not name, has no profiled order and plans uniform
/// traffic — equal counts, so the first two experts by index stay resident there.
#[test]
fn tiers_profile_short_tally_plans_its_tail_uniform() {
    let dir = moe_dir("profshort", 2, 4);
    let bpe = fixture_expert_bytes();
    let opts = TierOpts {
        device_budget: 0,
        cpu_budget: 2 * bpe,
        traffic: Some(vec![vec![1, 100, 50, 1]]),
    };
    let m = load_model_moe_tiers(dir.to_str().unwrap(), Carrier::Q4, false, Some(opts));
    let t0 = m.layers[0]
        .tiers
        .as_ref()
        .expect("gate on: the table exists");
    assert_eq!(
        t0.tier,
        vec![2, 1, 1, 2],
        "the profiled layer follows the counts"
    );
    let t1 = m.layers[1]
        .tiers
        .as_ref()
        .expect("gate on: the table exists");
    assert_eq!(t1.tier, vec![1, 1, 2, 2], "the unnamed layer plans uniform");
    rm_fixture(&dir);
}

/// **THE PROFILE SEAM AT THE GATE: `profile:<file>` FEEDS THE PLANNER'S TRAFFIC, THE CACHE
/// STAYS LRU, THE OLD POLICIES ARE UNCHANGED.** With the gate on, `profile:<file>` reads the
/// file into `TierOpts.traffic`; `freq` still reads the process tally; `profile:` with no path
/// and a missing file refuse loudly, the way a mistyped gate must.
#[test]
fn tiers_env_gate_profile_seam() {
    let _g = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let dir = tally_dir("profenv");
    let p = dir.join("tally.txt");
    std::fs::write(&p, "1 4\n0 3 9\n0 1 4\n").expect("write tally");
    std::env::set_var("SERVEFOLD_MOE_TIERS", "123456");
    std::env::set_var(
        "SERVEFOLD_TIER_POLICY",
        format!("profile:{}", p.to_str().unwrap()),
    );
    let profile_traffic = tier_opts_from_env().expect("the gate is set").traffic;
    let profile_policy = tier_policy_from_env();
    std::env::set_var("SERVEFOLD_TIER_POLICY", "freq");
    let freq_traffic = tier_opts_from_env().expect("the gate is set").traffic;
    std::env::set_var("SERVEFOLD_TIER_POLICY", "profile:");
    let empty_path = std::panic::catch_unwind(tier_opts_from_env);
    std::env::set_var(
        "SERVEFOLD_TIER_POLICY",
        format!("profile:{}", dir.join("absent.txt").to_str().unwrap()),
    );
    let missing_file = std::panic::catch_unwind(tier_opts_from_env);
    std::env::remove_var("SERVEFOLD_TIER_POLICY");
    std::env::remove_var("SERVEFOLD_MOE_TIERS");

    assert_eq!(
        profile_traffic,
        Some(vec![vec![0, 4, 0, 9]]),
        "the profile's counts are the planner's traffic"
    );
    assert_eq!(
        profile_policy,
        PolicyKind::Lru,
        "the fetch cache keeps its LRU under the profile"
    );
    assert_ne!(
        freq_traffic,
        Some(vec![vec![0, 4, 0, 9]]),
        "freq keeps the process tally — never the profile's matrix (a parallel test may be \
         feeding that tally, so only the inequality is asserted)"
    );
    assert!(
        panic_msg(empty_path).contains("needs a tally file"),
        "`profile:` with no path refuses"
    );
    assert!(
        panic_msg(missing_file).contains("profile"),
        "the missing file's refusal names the gate"
    );
    rm_fixture(&dir);
}

/// The parallel fetch's read split: every miss read exactly once, in order, and no thread's
/// slice past the end. `len = 34` on the default 8 threads is the shape that panicked on
/// Qwen4-35B-A3B (`range start index 35 out of range for slice of length 34`): the split
/// rounded up (chunk 5) and the last thread's start was not clamped.
#[test]
fn parallel_fetch_read_slices_cover_every_miss_in_order_and_never_past_the_end() {
    use super::tiers::read_slice;
    for len in [0usize, 1, 7, 8, 9, 16, 33, 34, 35, 64, 257] {
        for threads in 1..=8usize {
            let nthreads = threads.min(len).max(1);
            let mut seen = Vec::new();
            for t in 0..nthreads {
                let (start, end) = read_slice(len, nthreads, t);
                assert!(
                    start <= end && end <= len,
                    "len={len} threads={nthreads} t={t}: {start}..{end} is not inside 0..{len}"
                );
                seen.extend(start..end);
            }
            assert_eq!(
                seen,
                (0..len).collect::<Vec<_>>(),
                "len={len} threads={nthreads}: the slices must be a partition in order"
            );
        }
    }
}

/// **THE JOINT PLACEMENT'S EXCLUSION: tier 1 holds the ranks the pool does not.** The pool's
/// static row (the tally's top ranks under the layer's share of the static budget) zeroed in
/// the plan's traffic sends those experts to DISK, so the hottest-first plan gives tier 1 the
/// NEXT ranks by count — and the tier-1 set is DISJOINT from the static set: a pool miss can
/// never find its expert resident in both the pool and tier 1. Beside the pool's own tests
/// (`vram_pool`), which pin the static set the same row places.
#[test]
fn tier_plan_skips_the_pool_s_static_ranks() {
    let n = 16usize;
    let bpe = 100u64;
    // rank = id order: expert 0 hottest … expert 15 coldest, every expert used
    let tally: Vec<u64> = (1..=n as u64).rev().collect();
    // tier 0 holds 2 experts, tier 1 three, disk unbounded — the same caps both plans run
    let caps = tier_caps(200, 300);
    let bytes = vec![bpe; n];
    let unmasked = plan_expert_tiers(&tally, &bytes, &caps).expect("the unmasked plan places");
    assert_eq!(
        &unmasked[..5],
        &[0u32, 0, 1, 1, 1],
        "hottest first without the mask: two in tier 0, three in tier 1"
    );
    // THE PLACEMENT: budget 2400, share 0.5 over four layers → per-layer 300 = the top THREE
    let static_set = static_placement_row(&tally, 4, bpe, 2400, 0.5);
    assert_eq!(static_set, vec![0, 1, 2], "the pool's static ranks");
    let mut masked = tally.clone();
    for &e in &static_set {
        masked[e] = 0;
    }
    let plan = plan_expert_tiers(&masked, &bytes, &caps).expect("the masked plan places");
    for &e in &static_set {
        assert_eq!(
            plan[e], 2,
            "static expert {e} must sit on disk, not in tier {}",
            plan[e]
        );
    }
    let tier1: Vec<usize> = (0..n).filter(|&e| plan[e] == 1).collect();
    assert!(
        tier1.iter().all(|e| !static_set.contains(e)),
        "tier 1 {tier1:?} overlaps the static set {static_set:?}"
    );
    assert_eq!(tier1, vec![5, 6, 7], "tier 1 took the NEXT ranks by count");
}
