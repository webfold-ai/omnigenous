//! Tests for the layer-ahead prefetch (`SERVEFOLD_ROUTE_HEADS`): the heads file's checked
//! reader, the env gate's refusals, the pending-record accounting on a bare tier table, and
//! the decode-path invariant — with the heads armed, 32 decode tokens give logits
//! bit-identical to the prefetch-off run and every prefetch read settles into a hit or a
//! wasted. The fixture is the tiny qwen4exp GGUF pair the GGUF tier tests use; the heads file
//! is hand-made (random matrices are fine — the invariant does not care whether the
//! predictions are any good). The env is process-global, so everything here holds the same
//! locks the tier tests do.

use super::tiers_tests::{COUNTER_LOCK, ENV_LOCK};
use super::*;
use apeiron::gpu::simt::Carrier;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::Arc;

static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A temp directory (removed by [`rm_dir`]).
fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "peregrine-prefetch-{tag}-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Relaxed)
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn rm_dir(dir: &Path) {
    let _ = std::fs::remove_dir_all(dir);
}

/// A hand-made heads file: `pairs` pair records of `n` experts, mean 0, scale 1, random bias
/// and weights (deterministic xorshift) — everything the loader checks is structurally right.
fn write_heads_file(path: &Path, pairs: usize, n: usize, seed: u64) {
    let mut st = seed | 1;
    let mut next_f32 = || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        ((st >> 40) as f32 / 8388608.0) - 1.0
    };
    let mut buf = Vec::new();
    buf.extend_from_slice(b"SFHEAD01");
    buf.extend_from_slice(&(pairs as u32).to_le_bytes());
    buf.extend_from_slice(&(n as u32).to_le_bytes());
    for i in 0..pairs {
        buf.extend_from_slice(&(i as u32).to_le_bytes());
        buf.extend_from_slice(
            &vec![0f32; n]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        buf.extend_from_slice(
            &vec![1f32; n]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        );
        for _ in 0..n + n * n {
            buf.extend_from_slice(&next_f32().to_le_bytes());
        }
    }
    std::fs::write(path, buf).expect("write heads file");
}

// ── the heads file's checked reader ─────────────────────────────────────────────────────────────

/// **THE READER REFUSES WHAT IT CANNOT TRUST.** A good file parses back exactly what went in;
/// a wrong magic, a truncated file, a padded file, a zero count, and an out-of-order layer
/// index are refused with the fault named. No refusal panics — the caller turns it into one
/// stderr line and the prefetch stays off.
#[test]
fn prefetch_heads_parse_refuses_bad_files() {
    let dir = temp_dir("parse");
    let p0 = dir.join("heads.f32");
    write_heads_file(&p0, 2, 4, 0x11);
    let good = std::fs::read(&p0).unwrap();
    let heads = RouteHeads::parse(&good).expect("the well-formed file parses");
    assert_eq!(heads.n, 4);
    assert_eq!(heads.pairs.len(), 2);
    assert_eq!(heads.pairs[1].layer, 1);
    assert_eq!(heads.pairs[0].w.len(), 16);

    let refuses = |name: &str, bytes: Vec<u8>| match RouteHeads::parse(&bytes) {
        Err(err) => assert!(!err.is_empty(), "{name}: the refusal names the fault"),
        Ok(_) => panic!("{name} must be refused"),
    };
    let mut bad_magic = good.clone();
    bad_magic[0] = b'X';
    refuses("wrong magic", bad_magic);
    refuses("empty file", Vec::new());
    refuses("header cut short", good[..12].to_vec());
    refuses("body cut short", good[..good.len() - 8].to_vec());
    let mut padded = good.clone();
    padded.push(0);
    refuses("a byte too many", padded);
    let mut zero = good.clone();
    zero[8..12].copy_from_slice(&0u32.to_le_bytes());
    refuses("zero pairs", zero);
    let mut wrong_width = good.clone();
    wrong_width[12..16].copy_from_slice(&5u32.to_le_bytes());
    refuses("width disagrees with the body", wrong_width);
    let mut reordered = good.clone();
    reordered[16..20].copy_from_slice(&1u32.to_le_bytes());
    refuses("pair 0 names layer 1", reordered);
    rm_dir(&dir);
}

// ── the env gate ────────────────────────────────────────────────────────────────────────────────

/// **THE GATE: UNSET, EMPTY, MISSING, MALFORMED, AND SHAPE-MISMATCHED ALL STAY OFF — WITHOUT
/// PANICKING.** A diagnostic must not take the model load down with it: every refusal here is
/// `None` plus one stderr line, never a panic.
#[test]
fn prefetch_env_gate_refuses_without_panicking() {
    let dir = temp_dir("gate");
    let p = dir.join("heads.f32");
    write_heads_file(&p, 3, 4, 0x33);
    let _g = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    std::env::remove_var("SERVEFOLD_ROUTE_HEADS");
    assert!(route_heads_from_env().is_none(), "unset is off");
    std::env::set_var("SERVEFOLD_ROUTE_HEADS", "");
    assert!(route_heads_from_env().is_none(), "empty is off");
    std::env::set_var(
        "SERVEFOLD_ROUTE_HEADS",
        dir.join("absent.f32").to_str().unwrap(),
    );
    assert!(
        route_heads_from_env().is_none(),
        "a missing file is off, not a panic"
    );
    std::env::set_var(
        "SERVEFOLD_ROUTE_HEADS",
        dir.join("heads.f32").to_str().unwrap(),
    );
    let heads = route_heads_from_env().expect("the well-formed file loads");
    // the shape check against a model: 3 pair heads of 4 experts fit a 4-layer, 4-expert model
    assert!(route_heads_for_model(4, 4).is_some(), "matching shape arms");
    assert!(
        route_heads_for_model(5, 4).is_none(),
        "a pair count that disagrees with the layers stays off"
    );
    assert!(
        route_heads_for_model(4, 256).is_none(),
        "an expert count that disagrees with the model stays off"
    );
    assert_eq!(heads.n, 4, "and the loaded heads are the file's");
    std::env::remove_var("SERVEFOLD_ROUTE_HEADS");
    drop(_g);
    rm_dir(&dir);
}

// ── the pending-record accounting ───────────────────────────────────────────────────────────────

/// **EVERY READ SETTLES INTO EXACTLY ONE OUTCOME, ON A BARE TIER TABLE.** The issue counts one
/// read per missing candidate and records it pending; a demand insert of the expert consumes
/// the record as a prefetch hit; an eviction of a still-pending expert settles it wasted; the
/// settle sweeps whatever survived the token's demand pass; a read already outstanding is not
/// issued twice and a cached candidate is only refreshed. Reads = hits + wasted, always.
#[test]
fn prefetch_pending_accounting_on_a_bare_table() {
    let dir = temp_dir("bare");
    // SafetensorsSource::open reads no weight bytes for a single-file checkpoint — an empty
    // file is enough; nothing here ever fetches through it
    std::fs::write(dir.join("model.safetensors"), b"").expect("write empty checkpoint");
    let table = TierTable {
        tier: vec![1, 1, 2, 2],
        bytes: vec![100, 100, 100, 100],
        device_budget: 0,
        cpu_budget: 100,
        gateup_carrier: Carrier::Q4,
        down_carrier: Carrier::Q4,
        mirror: false,
        hidden: 64,
        moe_dff: 32,
        heads: None,
        profile: None,
        decode_priority: std::sync::Mutex::new(None),
        src: std::sync::Mutex::new(TierSource::Safetensors(SafetensorsSource::open(
            dir.to_str().unwrap(),
        ))),
        cache: std::sync::Mutex::new(TierCache::default()),
    };
    let w = Arc::new(ExpertW {
        gateup: Proj::empty(),
        down: Proj::empty(),
    });
    let _g = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    std::env::remove_var("SERVEFOLD_TIER_POLICY"); // the default lru
    let _c = COUNTER_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let snap = || {
        (
            TIER_PREFETCH_READS.load(Relaxed),
            TIER_PREFETCH_HITS.load(Relaxed),
            TIER_PREFETCH_WASTED.load(Relaxed),
            TIER_EVICTIONS.load(Relaxed),
        )
    };
    let before = snap();

    // the issue: expert 3 is not cached — one read, one pending record
    assert_eq!(
        table.prefetch_candidates(&[3]),
        vec![3],
        "the miss is issued"
    );
    // a read already outstanding is not issued twice
    assert!(
        table.prefetch_candidates(&[3]).is_empty(),
        "the outstanding read is deduped"
    );
    // a cached candidate is only refreshed: put expert 2 in by demand first
    table
        .cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert_demand(2, w.clone(), 100, 100);
    assert!(
        table.prefetch_candidates(&[2]).is_empty(),
        "the cached candidate is refreshed, not re-read"
    );

    // the prefetch's own payload lands (expert 3), evicting expert 2 — whose record was
    // never pending; then a demand insert of expert 1 evicts the still-pending expert 3:
    // that is one wasted
    table
        .cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert_prefetch(3, w.clone(), 100, 100);
    table
        .cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert_demand(1, w.clone(), 100, 100);

    // the settle: nothing is outstanding, so it moves nothing
    table.settle_prefetch_wasted();

    // one more round: issue expert 0, land it by DEMAND (the route fetched its own copy) —
    // the record is consumed as a prefetch hit
    assert_eq!(table.prefetch_candidates(&[0]), vec![0]);
    table
        .cache
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert_demand(0, w.clone(), 100, 100);

    let (reads, hits, wasted, evictions) = (
        TIER_PREFETCH_READS.load(Relaxed) - before.0,
        TIER_PREFETCH_HITS.load(Relaxed) - before.1,
        TIER_PREFETCH_WASTED.load(Relaxed) - before.2,
        TIER_EVICTIONS.load(Relaxed) - before.3,
    );
    assert_eq!(reads, 2, "two reads issued (experts 3 and 0)");
    assert_eq!(hits, 1, "expert 0's record consumed by the demand insert");
    assert_eq!(wasted, 1, "expert 3's record settled by its eviction");
    assert_eq!(reads, hits + wasted, "reads = hits + wasted, always");
    assert_eq!(evictions, 3, "the one-expert budget evicted 2, 3 and 1");
    assert!(
        table.cache_bytes() <= table.cpu_budget,
        "the LRU stays within the budget"
    );
    drop(_c);
    drop(_g);
    rm_dir(&dir);
}

// ── the decode-path invariant on the fixture ────────────────────────────────────────────────────

/// **32 DECODE TOKENS WITH THE HEADS ARMED: LOGITS BIT-IDENTICAL, COUNTERS ADD UP.** The same
/// tiered GGUF fixture, one load with `SERVEFOLD_ROUTE_HEADS` armed (a hand-made file of
/// random matrices) and one without, driven through the REAL decode step
/// ([`cpu_step_qwen4exp`], the serving decode's own path) for 32 tokens: the outputs are the
/// resident model's, token for token, and every prefetch read the armed run issued is a hit
/// or a wasted by the time the run is done.
#[test]
fn prefetch_decode_logits_bit_identical_and_counters_add_up() {
    let fixtures = std::env::var("PEREGRINE_GGUF_FIXTURES")
        .unwrap_or_else(|_| "/home/ctown-admin/factory/peewee-models/fixtures".into());
    let path = PathBuf::from(fixtures).join("tiny-qwen4-00001-of-00002.gguf");
    let heads_dir = temp_dir("decode");
    let heads_path = heads_dir.join("heads.f32");

    let base = load_model_qwen4exp_gguf_tiers(path.to_str().unwrap(), Carrier::Q4, false, None);
    let cfg = base.cfg.clone();
    let bpe = expert_plan_bytes(Carrier::Q4, &q2_keep_set(), cfg.hidden, cfg.moe_dff);
    write_heads_file(&heads_path, cfg.layers - 1, cfg.n_experts, 0xa5a5_5a5a_u64);

    let _g = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    // the GGUF tier test's own budgets — a device cap of one expert's plan bytes and NO CPU
    // tier: one resident expert and one DISK expert per layer, so the prefetch has file
    // locations to work on (a tier-1 budget would pack tier 1 resident at load)
    let opts = TierOpts {
        device_budget: bpe,
        cpu_budget: 0,
        traffic: None,
    };
    std::env::set_var("SERVEFOLD_ROUTE_HEADS", heads_path.to_str().unwrap());
    let armed = load_model_qwen4exp_gguf_tiers(
        path.to_str().unwrap(),
        Carrier::Q4,
        false,
        Some(opts.clone()),
    );
    std::env::remove_var("SERVEFOLD_ROUTE_HEADS");
    let plain =
        load_model_qwen4exp_gguf_tiers(path.to_str().unwrap(), Carrier::Q4, false, Some(opts));
    drop(_g);
    // the heads ride on every tier table of the armed load, and the LAST layer has no pair
    // head to apply — pairs.get(last) is None, so it predicts nothing
    for (l, lw) in armed.layers.iter().enumerate() {
        let t = lw.tiers.as_ref().expect("the gate is on");
        assert!(
            t.heads.is_some(),
            "layer {l}: the armed load carries the heads"
        );
    }
    assert!(
        armed.layers[cfg.layers - 1]
            .tiers
            .as_ref()
            .unwrap()
            .heads
            .as_ref()
            .unwrap()
            .pairs
            .get(cfg.layers - 1)
            .is_none(),
        "the last layer predicts nothing"
    );
    assert!(
        plain
            .layers
            .iter()
            .all(|lw| lw.tiers.as_ref().unwrap().heads.is_none()),
        "the unarmed load carries no heads"
    );
    // the plan leaves a disk expert per layer, and the fixture routes through it
    for (l, lw) in armed.layers.iter().enumerate() {
        let t = lw.tiers.as_ref().unwrap();
        assert_eq!(
            t.tier.iter().filter(|&&x| x == 2).count(),
            1,
            "layer {l}: one disk expert ({:?})",
            t.tier
        );
    }

    let _c = COUNTER_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let snap = || {
        (
            TIER_FETCHES.load(Relaxed),
            TIER_FETCH_MISSES.load(Relaxed),
            TIER_CACHE_HITS.load(Relaxed),
            TIER_PREFETCH_READS.load(Relaxed),
            TIER_PREFETCH_HITS.load(Relaxed),
            TIER_PREFETCH_WASTED.load(Relaxed),
        )
    };
    let before = snap();
    let (mut st_base, mut st_plain, mut st_armed) = (
        Qwen4State::new(&cfg),
        Qwen4State::new(&cfg),
        Qwen4State::new(&cfg),
    );
    for tok in 0..32 {
        let a = cpu_step_qwen4exp(&base, &mut st_base, tok);
        let b = cpu_step_qwen4exp(&plain, &mut st_plain, tok);
        let c = cpu_step_qwen4exp(&armed, &mut st_armed, tok);
        assert_eq!(
            b, a,
            "token {tok}: the tiered model without heads is the resident one"
        );
        assert_eq!(
            c, b,
            "token {tok}: the prefetch armed must not move a logit"
        );
    }
    let (uses, misses, hits, reads, pf_hits, wasted) = {
        let after = snap();
        (
            after.0 - before.0,
            after.1 - before.1,
            after.2 - before.2,
            after.3 - before.3,
            after.4 - before.4,
            after.5 - before.5,
        )
    };
    eprintln!(
        "[moe-prefetch] decode: {uses} demand uses ({misses} fetches, {hits} cache hits), \
         {reads} prefetch reads ({pf_hits} hit, {wasted} wasted)"
    );
    assert!(reads > 0, "the heads must have issued prefetch reads");
    assert_eq!(
        reads,
        pf_hits + wasted,
        "every prefetched expert is either hit or wasted at exit"
    );
    assert_eq!(misses + hits, uses, "the demand counters conserve the uses");
    drop(_c);
    rm_dir(&heads_dir);
}
