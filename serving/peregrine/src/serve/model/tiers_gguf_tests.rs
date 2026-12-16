//! Tests for the GGUF tier source (`tiers_gguf`) — the on-disk expert path of
//! `SERVEFOLD_MOE_TIERS` behind `load_model_qwen4exp_gguf_tiers`, on the tiny qwen4exp fixture
//! pair. Pins:
//! - **(a)** gate-on serving is bit-identical to the gate-off run, and the fetch counters move
//!   with the routed uses of disk experts.
//! - **(b)** resident bytes with the gate on shrink by exactly the disk experts' share, printed
//!   through the existing memory report.
//! - **(c)** a fetched expert's packed weights equal the resident ones, tensor for tensor, at the
//!   serving carrier (Q4) and the reference carrier (F32 + mirrors).
//! - **(e)** a tensor living in the SECOND split file is fetched from that file. The fixture's
//!   second file carries only the PLE table, so the cross-split fetch itself runs on a synthetic
//!   two-file GGUF pair written here; the fixture-side test asserts where its own expert tensors
//!   live and states what it therefore does not cover.
//! - the per-expert fetch cost (read + decode + pack) is timed in isolation and printed, so the
//!   per-expert cost on the real file can be estimated from the real tensor sizes.

use super::*;
use crate::serve::gguf::{Gguf, GGML_TYPE_F32};
use apeiron::gpu::simt::Carrier;
use std::path::PathBuf;
use std::sync::atomic::Ordering::Relaxed;

/// The env and counter locks are SHARED with `tiers_tests` — one mutex per hazard, not one per
/// module: my GGUF tier tests set `SERVEFOLD_MEM`, move the same fetch counters, and load GGUF
/// models that any leaked `SERVEFOLD_MOE_TIERS` would tier.
use super::tiers_tests::{COUNTER_LOCK, ENV_LOCK};
static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Fixture dir; override with `PEREGRINE_GGUF_FIXTURES` when not on the build box.
fn fixtures() -> PathBuf {
    let dir = std::env::var("PEREGRINE_GGUF_FIXTURES")
        .unwrap_or_else(|_| "/home/ctown-admin/factory/peewee-models/fixtures".into());
    let p = PathBuf::from(dir);
    assert!(p.is_dir(), "GGUF fixtures missing at {}", p.display());
    p
}

fn fixture1() -> String {
    fixtures()
        .join("tiny-qwen4-00001-of-00002.gguf")
        .to_string_lossy()
        .into_owned()
}

/// Deterministic f64 in [0, 1): the same xorshift the safetensors tier tests use.
fn next_f64(st: &mut u64) -> f64 {
    *st ^= *st << 13;
    *st ^= *st >> 7;
    *st ^= *st << 17;
    ((*st >> 11) as f64) / ((1u64 << 53) as f64)
}

/// The gate-off load: every expert packed resident, the pre-tiers loader byte for byte.
fn gate_off(carrier: Carrier, mirror: bool) -> Model {
    load_model_qwen4exp_gguf_tiers(&fixture1(), carrier, mirror, None)
}

/// The gate-on load with pinned budgets (never through the env gate: the device tier's 8 GB
/// default would hold the whole toy fixture resident, which is exactly what the real gate does).
fn gate_on(carrier: Carrier, mirror: bool, device: u64, cpu: u64) -> Model {
    load_model_qwen4exp_gguf_tiers(
        &fixture1(),
        carrier,
        mirror,
        Some(TierOpts {
            device_budget: device,
            cpu_budget: cpu,
            traffic: None,
        }),
    )
}

/// One packed expert's resident face bytes (gateup + down), off a model.
fn one_expert_face_bytes(m: &Model) -> usize {
    let face = |p: &Proj| p.face_bytes().iter().map(|(_, b)| *b).sum::<usize>();
    let w = m.layers[0]
        .experts
        .iter()
        .find_map(|s| s.resident())
        .expect("a resident expert");
    face(&w.gateup) + face(&w.down)
}

// ── (a) bit-identical serving + the fetch counters ──────────────────────────────────────────────

/// **(a) GATE-ON SERVING WITH FETCHES IS BIT-IDENTICAL TO THE GATE-OFF RUN.** The plan holds one
/// expert per layer on the device tier and leaves the other on disk; every routed use of the disk
/// expert is fetched through the GGUF tier source and must reproduce the resident expert's
/// arithmetic exactly. The counters move with the routed uses: `TIER_FETCHES` equals the uses the
/// plan makes of tier-2 experts, and misses + hits conserve it.
#[test]
fn gguf_tiers_serving_with_fetches_is_bit_identical() {
    let base = gate_off(Carrier::Q4, false);
    let bpe = expert_plan_bytes(
        Carrier::Q4,
        &q2_keep_set(),
        base.cfg.hidden,
        base.cfg.moe_dff,
    );
    let gated = gate_on(Carrier::Q4, false, bpe, 0);
    let cfg = base.cfg.clone();

    // the plan: one device expert and one disk expert per layer (the device cap is exactly one
    // expert's plan bytes; the CPU cap is zero)
    for (l, lw) in gated.layers.iter().enumerate() {
        let t = lw
            .tiers
            .as_ref()
            .unwrap_or_else(|| panic!("layer {l}: no tier table with the gate on"));
        assert_eq!(
            t.tier.iter().filter(|&&x| x == 0).count(),
            1,
            "layer {l}: {:?}",
            t.tier
        );
        assert_eq!(
            t.tier.iter().filter(|&&x| x == 2).count(),
            1,
            "layer {l}: {:?}",
            t.tier
        );
    }

    // the tokens, deterministic; the routed uses of tier-2 experts the sequence must make
    let mut st = 0xfeed_beef_cafe_f00du64;
    let tokens: Vec<Vec<f64>> = (0..16)
        .map(|_| (0..cfg.hidden).map(|_| next_f64(&mut st)).collect())
        .collect();
    let mut want_uses = 0usize;
    for h2 in &tokens {
        for l in 0..cfg.layers {
            let t = gated.layers[l].tiers.as_ref().expect("gate on");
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
        "the fixture must route through disk experts, or this test proves nothing"
    );

    let _g = COUNTER_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let snap = || {
        (
            TIER_FETCHES.load(Relaxed),
            TIER_FETCH_MISSES.load(Relaxed),
            TIER_CACHE_HITS.load(Relaxed),
        )
    };
    let before = snap();
    let mut want = Vec::new();
    let mut got = Vec::new();
    for h2 in &tokens {
        for l in 0..cfg.layers {
            want.push(cpu_ffn(&cfg, &base.layers[l], l, h2));
            got.push(cpu_ffn(&cfg, &gated.layers[l], l, h2));
        }
    }
    let after = snap();
    drop(_g);
    assert_eq!(
        got, want,
        "gate-on serving with fetches must be bit-identical to the gate-off model"
    );
    let (uses, misses, hits) = (
        (after.0 - before.0) as usize,
        (after.1 - before.1) as usize,
        (after.2 - before.2) as usize,
    );
    eprintln!(
        "[tiers-gguf] serving: {uses} uses of disk experts ({want_uses} expected), {misses} disk fetches, {hits} cache hits"
    );
    assert_eq!(
        uses, want_uses,
        "every routed use of a disk expert must count one fetch"
    );
    assert_eq!(
        misses + hits,
        uses,
        "the fetch counters must conserve the routed uses"
    );
    assert!(misses > 0, "the disk fetch path must actually run");
}

// ── (b) resident bytes ──────────────────────────────────────────────────────────────────────────

/// **(b) RESIDENT BYTES SHRINK BY EXACTLY THE DISK EXPERTS' SHARE.** Both models print through
/// the existing memory report (`SERVEFOLD_MEM=1`, under the env lock); the numbers it must show
/// are asserted exactly: one disk expert per layer costs zero resident bytes, the gate-on total
/// shrinks by four packed experts, and a packed expert's face bytes equal the planner bytes the
/// caps are denominated in.
#[test]
fn gguf_tiers_resident_bytes_shrink_by_the_disk_experts_share() {
    let _g = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    std::env::set_var("SERVEFOLD_MEM", "1");
    let base = gate_off(Carrier::Q4, false);
    let bpe = expert_plan_bytes(
        Carrier::Q4,
        &q2_keep_set(),
        base.cfg.hidden,
        base.cfg.moe_dff,
    );
    mem_report(&base, "gguf tiers fixture, gate off");
    let gated = gate_on(Carrier::Q4, false, bpe, 0);
    mem_report(&gated, "gguf tiers fixture, gate on");
    std::env::remove_var("SERVEFOLD_MEM");
    drop(_g);

    // one packed expert's face bytes equal the planner bytes on the same carrier — the plan and
    // the pack cannot disagree about a size
    let one = one_expert_face_bytes(&base);
    assert_eq!(
        one, bpe as usize,
        "face bytes per packed expert vs plan bytes"
    );

    let face = |p: &Proj| p.face_bytes().iter().map(|(_, b)| *b).sum::<usize>();
    let resident_experts = |m: &Model| -> usize {
        m.layers
            .iter()
            .map(|l| {
                l.experts
                    .iter()
                    .filter_map(|s| s.resident())
                    .map(|w| face(&w.gateup) + face(&w.down))
                    .sum::<usize>()
            })
            .sum()
    };
    let disk_experts = 4usize; // one per layer × 4 layers
    assert_eq!(
        resident_experts(&base) - resident_experts(&gated),
        disk_experts * one,
        "the disk experts must cost zero resident bytes"
    );
    let (b_base, _) = base.served_bytes();
    let (b_gated, _) = gated.served_bytes();
    assert_eq!(
        b_base - b_gated,
        disk_experts * one,
        "served bytes shrink by the same share"
    );
    eprintln!(
        "[tiers-gguf] resident: gate off {b_base} B, gate on {b_gated} B (−{} B = {disk_experts} disk experts × {one} B)",
        b_base - b_gated
    );
}

// ── (c) fetched equals resident, tensor for tensor ──────────────────────────────────────────────

fn assert_proj_eq(a: &Proj, b: &Proj, what: &str) {
    assert_eq!((a.m, a.k), (b.m, b.k), "{what}: shape");
    assert_eq!(a.words, b.words, "{what}: words");
    assert_eq!(a.dm, b.dm, "{what}: dm");
    assert_eq!(a.dmf, b.dmf, "{what}: dmf");
    assert_eq!(a.rowq, b.rowq, "{what}: rowq");
    assert_eq!(a.rowq2, b.rowq2, "{what}: rowq2");
    assert_eq!(a.rowq2s, b.rowq2s, "{what}: rowq2s");
    assert_eq!(a.dsb, b.dsb, "{what}: dsb");
    assert_eq!(a.rowh, b.rowh, "{what}: rowh");
    assert_eq!(a.cb, b.cb, "{what}: cb");
    assert_eq!(a.cbc, b.cbc, "{what}: cbc");
    assert_eq!(a.cbs, b.cbs, "{what}: cbs");
    assert_eq!(a.cbs32, b.cbs32, "{what}: cbs32");
    assert_eq!(a.dfr, b.dfr, "{what}: dfr");
    assert_eq!(a.lofr, b.lofr, "{what}: lofr");
    assert_eq!(a.qsub, b.qsub, "{what}: qsub");
    assert_eq!(a.qsup, b.qsup, "{what}: qsup");
    assert_eq!(a.cpu, b.cpu, "{what}: cpu");
    assert_eq!(a.planes, b.planes, "{what}: planes");
}

/// **(c) A FETCHED EXPERT EQUALS THE RESIDENT ONE, TENSOR FOR TENSOR.** All experts on disk
/// (zero budgets); every expert of the gated model is fetched once and compared field for field
/// against the same expert of the gate-off model, at Carrier::Q4 (the serving dispatch) and
/// Carrier::F32 with mirrors (the reference path).
#[test]
fn gguf_fetched_expert_equals_the_resident_one() {
    for (carrier, mirror, tag) in [
        (Carrier::Q4, false, "q4"),
        (Carrier::F32, true, "f32+mirror"),
    ] {
        let base = gate_off(carrier, mirror);
        let gated = gate_on(carrier, mirror, 0, 0);
        let mut fetched = 0usize;
        // the fetches move the process-global counters — hold the counter lock so a parallel
        // counter-reading test sees no fetches from this one
        let _c = COUNTER_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (l, (lb, lg)) in base.layers.iter().zip(gated.layers.iter()).enumerate() {
            let table = lg
                .tiers
                .as_ref()
                .unwrap_or_else(|| panic!("{tag} layer {l}: no tier table"));
            for e in 0..base.cfg.n_experts {
                assert_eq!(table.tier[e], 2, "{tag} layer {l} expert {e}: the plan");
                let loc = lg.experts[e]
                    .loc()
                    .unwrap_or_else(|| panic!("{tag} layer {l} expert {e}: not on disk"));
                let resident = lb.experts[e]
                    .resident()
                    .unwrap_or_else(|| panic!("{tag} layer {l} expert {e}: not resident"));
                let got = fetch_expert(table, l, e, loc).expect("fetch");
                assert_proj_eq(
                    &got.gateup,
                    &resident.gateup,
                    &format!("{tag} layer {l} expert {e} gateup"),
                );
                assert_proj_eq(
                    &got.down,
                    &resident.down,
                    &format!("{tag} layer {l} expert {e} down"),
                );
                fetched += 1;
            }
        }
        eprintln!(
            "[tiers-gguf] {tag}: {fetched} fetched experts equal the residents tensor for tensor"
        );
    }
}

// ── (e) a tensor in the second split file ───────────────────────────────────────────────────────

fn put_gguf_str(b: &mut Vec<u8>, s: &str) {
    b.extend((s.len() as u64).to_le_bytes());
    b.extend_from_slice(s.as_bytes());
}

/// Emit a GGUF v3 file with `split.no`/`split.count` and the named F32 tensors; every tensor's
/// payload is appended after the aligned data-section start. The header length is
/// offset-independent (each offset is a fixed `u64`), so `data0` is computable in one pass.
fn write_split(
    dir: &std::path::Path,
    tag: &str,
    no: u64,
    count: u64,
    tensors: &[(&str, Vec<u64>, Vec<u8>)],
) -> String {
    let header_len = {
        let mut b = Vec::new();
        put_gguf_header(&mut b, no, count, tensors, &|_| 0u64);
        b.len()
    };
    let data0 = header_len.div_ceil(32) * 32;
    let mut off = 0u64;
    let mut offs = Vec::new();
    for (_, _, data) in tensors {
        offs.push(off);
        off += data.len() as u64;
    }
    let mut b = Vec::new();
    put_gguf_header(&mut b, no, count, tensors, &|i| offs[i]);
    while b.len() < data0 {
        b.push(0);
    }
    for (_, _, data) in tensors {
        b.extend_from_slice(data);
    }
    let path = dir
        .join(format!(
            "tiers-gguf-{tag}-0000{}-of-0000{}.gguf",
            no + 1,
            count
        ))
        .to_string_lossy()
        .into_owned();
    std::fs::write(&path, b).expect("write split");
    path
}

fn put_gguf_header(
    b: &mut Vec<u8>,
    no: u64,
    count: u64,
    tensors: &[(&str, Vec<u64>, Vec<u8>)],
    off: &dyn Fn(usize) -> u64,
) {
    b.extend_from_slice(b"GGUF");
    b.extend(3u32.to_le_bytes());
    b.extend((tensors.len() as u64).to_le_bytes());
    b.extend(2u64.to_le_bytes()); // split.no + split.count
    put_gguf_str(b, "split.no");
    b.extend(10u32.to_le_bytes()); // GGUF type u64
    b.extend(no.to_le_bytes());
    put_gguf_str(b, "split.count");
    b.extend(10u32.to_le_bytes());
    b.extend(count.to_le_bytes());
    for (i, (name, dims, _)) in tensors.iter().enumerate() {
        put_gguf_str(b, name);
        b.extend((dims.len() as u32).to_le_bytes());
        for d in dims {
            b.extend(d.to_le_bytes());
        }
        b.extend(GGML_TYPE_F32.to_le_bytes());
        b.extend(off(i).to_le_bytes());
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

/// **(e) A TENSOR IN THE SECOND SPLIT FILE IS FETCHED FROM THAT FILE.** The fixture's second file
/// carries only the PLE table, so no fixture expert tensor crosses the split — the cross-split
/// fetch runs on a synthetic two-file pair written here: gate and up in file 1, down in file 2,
/// two experts per tensor. The fetched slabs equal the bytes written, per expert, including the
/// second expert's slab read from the handles kept open.
#[test]
fn gguf_tier_source_fetches_from_the_second_split() {
    let dir = std::env::temp_dir().join(format!(
        "peregrine-tiers-gguf-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Relaxed)
    ));
    std::fs::create_dir_all(&dir).expect("mkdir");
    // fused tensors: [64, 32, 2] gate/up and [32, 64, 2] down — 2048 elements per expert slab
    let gw: Vec<f32> = (0..64 * 32 * 2).map(|i| (i as f32) * 0.25 - 8.0).collect();
    let uw: Vec<f32> = (0..64 * 32 * 2)
        .map(|i| ((i * 7 % 256) as f32) / 16.0 - 8.0)
        .collect();
    let dw: Vec<f32> = (0..32 * 64 * 2)
        .map(|i| ((i * 13 % 512) as f32) / 32.0 - 8.0)
        .collect();
    let p1 = write_split(
        &dir,
        "x",
        0,
        2,
        &[
            (
                "blk.0.ffn_gate_exps.weight",
                vec![64, 32, 2],
                f32_bytes(&gw),
            ),
            ("blk.0.ffn_up_exps.weight", vec![64, 32, 2], f32_bytes(&uw)),
        ],
    );
    let _p2 = write_split(
        &dir,
        "x",
        1,
        2,
        &[(
            "blk.0.ffn_down_exps.weight",
            vec![32, 64, 2],
            f32_bytes(&dw),
        )],
    );
    let g = Gguf::open(&p1).expect("open the pair");
    assert_eq!(g.splits.len(), 1, "the second split is open");
    let mut src = GgufTierSource::open(
        &g,
        [
            "blk.0.ffn_gate_exps.weight",
            "blk.0.ffn_up_exps.weight",
            "blk.0.ffn_down_exps.weight",
        ],
    );
    // expert 0 and expert 1 of each tensor; the down tensor lives in FILE 2
    assert_eq!(src.slab("blk.0.ffn_gate_exps.weight", 0, 2048), gw[..2048]);
    assert_eq!(
        src.slab("blk.0.ffn_gate_exps.weight", 2048, 2048),
        gw[2048..]
    );
    assert_eq!(src.slab("blk.0.ffn_up_exps.weight", 0, 2048), uw[..2048]);
    assert_eq!(
        src.slab("blk.0.ffn_down_exps.weight", 0, 2048),
        dw[..2048],
        "the down tensor lives in the second split and is read from it"
    );
    assert_eq!(
        src.slab("blk.0.ffn_down_exps.weight", 2048, 2048),
        dw[2048..]
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// **(e, fixture side) THE FIXTURE'S OWN EXPERT TENSORS ALL LIVE IN FILE 1.** The second file
/// carries only the PLE table, so the fixture covers the tier source's record-keeping and the
/// same-file fetch, and NOT a cross-split expert fetch — that is the synthetic pair's job above,
/// which exercises the same owner lookup the loader's records take.
#[test]
fn gguf_tier_source_records_where_the_fixture_expert_tensors_live() {
    let g = Gguf::open(&fixture1()).expect("open fixture");
    for l in 0..g.arch_i64("block_count").unwrap_or(0) as usize - 1 {
        for name in [
            format!("blk.{l}.ffn_gate_exps.weight"),
            format!("blk.{l}.ffn_up_exps.weight"),
            format!("blk.{l}.ffn_down_exps.weight"),
        ] {
            let owner = g
                .owner(&name)
                .unwrap_or_else(|| panic!("{name}: no owning file"));
            assert_eq!(
                owner.path, g.path,
                "{name} must live in file 1 (the fixture's second file holds only the PLE table)"
            );
        }
    }
    assert_eq!(g.splits.len(), 1);
    assert_eq!(g.splits[0].tensors.len(), 1);
    assert_eq!(g.splits[0].tensors[0].name, "per_layer_token_embd.weight");
}

// ── (4) the per-expert fetch cost, in isolation ─────────────────────────────────────────────────

/// **THE PER-EXPERT FETCH COST (READ + DECODE + PACK), TIMED IN ISOLATION.** All experts on disk,
/// the fetch cache held to one entry, experts alternated so every call is a disk fetch. Prints
/// the cold first fetch and the steady-state distribution with the slab bytes each fetch moves,
/// so the per-expert cost on the real file can be estimated from the real tensor sizes.
#[test]
fn gguf_tier_fetch_timing_reports_the_per_expert_cost() {
    let gated = gate_on(Carrier::Q4, false, 0, 0);
    // slab bytes per expert, straight off the file's own tensor table
    let g = Gguf::open(&fixture1()).expect("open fixture");
    let ne = gated.cfg.n_experts as u64;
    let slab_bytes: u64 = [
        "blk.0.ffn_gate_exps.weight",
        "blk.0.ffn_up_exps.weight",
        "blk.0.ffn_down_exps.weight",
    ]
    .iter()
    .map(|n| g.tensor(n).unwrap().n_bytes().unwrap() / ne)
    .sum();
    let mut times_us: Vec<(bool, f64)> = Vec::new(); // (cold first fetch?, µs)
                                                     // the fetches move the process-global counters — hold the counter lock
    let _c = COUNTER_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for (l, lw) in gated.layers.iter().enumerate() {
        let table = lw.tiers.as_ref().expect("gate on: the table");
        for round in 0..16u32 {
            let e = (round % 2) as usize; // alternate: the one-entry cache never hits
            let loc = lw.experts[e].loc().expect("on disk");
            let t0 = std::time::Instant::now();
            let _w = fetch_expert(table, l, e, loc).expect("fetch");
            times_us.push((l == 0 && round == 0, t0.elapsed().as_secs_f64() * 1e6));
        }
    }
    let mut xs: Vec<f64> = times_us.iter().map(|t| t.1).collect();
    xs.sort_by(|a, b| a.total_cmp(b));
    let n = xs.len();
    let cold = times_us.iter().find(|t| t.0).map(|t| t.1);
    eprintln!(
        "[tiers-gguf-timing] {n} disk fetches: median {:.0} µs, p10 {:.0} µs, p90 {:.0} µs, min {:.0} µs, max {:.0} µs; cold first {} µs; slab {} B/fetch (read + decode + pack)",
        xs[n / 2],
        xs[n / 10],
        xs[(9 * n) / 10],
        xs[0],
        xs[n - 1],
        cold.map(|c| format!("{c:.0}")).unwrap_or_else(|| "n/a".into()),
        slab_bytes
    );
    assert_eq!(n, gated.cfg.layers * 16);
}

// ── (5) tier 0 at zero: the real-file gate ──────────────────────────────────────────────────────

/// **(TIER 0 AT ZERO) WITH THE DEVICE TIER DISABLED AND A TIER-1 BUDGET OF EXACTLY ONE EXPERT,
/// THE EXPERTS SPLIT BETWEEN THE RAM RESIDENT SET AND DISK, AND SERVING STAYS BIT-IDENTICAL.**
/// This is the gate the real pair needs: the resident load's 20.9 GiB is above the target's 14
/// GB, so tier 0 must be disablable (`SERVEFOLD_MOE_TIER0_BYTES=0`) with the survivors in tier 1
/// (pinned resident at load) and the rest on disk fetched through the GGUF tier source. Pins: the
/// plan is tier0 0 / tier1 1 / tier2 1 per layer; the tier-1 expert is resident and the tier-2
/// expert `OnDisk`; every routed use of the disk expert is fetched and reproduces the resident
/// expert's arithmetic exactly.
#[test]
fn gguf_tiers_tier0_at_zero_splits_experts_between_ram_and_disk_bit_identically() {
    let base = gate_off(Carrier::Q4, false);
    let bpe = expert_plan_bytes(
        Carrier::Q4,
        &q2_keep_set(),
        base.cfg.hidden,
        base.cfg.moe_dff,
    );
    let gated = gate_on(Carrier::Q4, false, 0, bpe);
    let cfg = base.cfg.clone();

    for (l, lw) in gated.layers.iter().enumerate() {
        let t = lw
            .tiers
            .as_ref()
            .unwrap_or_else(|| panic!("layer {l}: no tier table with the gate on"));
        let counts = |tier: u8| t.tier.iter().filter(|&&x| x == tier).count();
        assert_eq!(counts(0), 0, "layer {l}: tier 0 must hold nothing at cap 0");
        assert_eq!(counts(1), 1, "layer {l}: one RAM expert at budget bpe");
        assert_eq!(counts(2), 1, "layer {l}: one disk expert past the budget");
        assert!(
            lw.experts.iter().filter(|s| s.resident().is_some()).count() == 1,
            "layer {l}: exactly the tier-1 expert is resident"
        );
        assert!(
            lw.experts.iter().filter(|s| s.loc().is_some()).count() == 1,
            "layer {l}: exactly the tier-2 expert is on disk"
        );
    }

    // the tokens, deterministic; the routed uses of tier-2 experts the sequence must make
    let mut st = 0xfeed_beef_cafe_f00du64;
    let tokens: Vec<Vec<f64>> = (0..16)
        .map(|_| (0..cfg.hidden).map(|_| next_f64(&mut st)).collect())
        .collect();
    let mut want_uses = 0usize;
    for h2 in &tokens {
        for l in 0..cfg.layers {
            let t = gated.layers[l].tiers.as_ref().expect("gate on");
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
        "the fixture must route through disk experts, or this test proves nothing"
    );

    let _g = COUNTER_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let snap = || {
        (
            TIER_FETCHES.load(Relaxed),
            TIER_FETCH_MISSES.load(Relaxed),
            TIER_CACHE_HITS.load(Relaxed),
        )
    };
    let before = snap();
    let mut want = Vec::new();
    let mut got = Vec::new();
    for h2 in &tokens {
        for l in 0..cfg.layers {
            want.push(cpu_ffn(&cfg, &base.layers[l], l, h2));
            got.push(cpu_ffn(&cfg, &gated.layers[l], l, h2));
        }
    }
    let after = snap();
    drop(_g);
    assert_eq!(
        got, want,
        "tier-0-disabled serving with fetches must be bit-identical to the gate-off model"
    );
    let (uses, misses, hits) = (
        (after.0 - before.0) as usize,
        (after.1 - before.1) as usize,
        (after.2 - before.2) as usize,
    );
    eprintln!(
        "[tiers-gguf] tier0 at zero: {uses} uses of disk experts ({want_uses} expected), {misses} disk fetches, {hits} cache hits"
    );
    assert_eq!(uses, want_uses, "every disk use must count one fetch");
    assert_eq!(misses + hits, uses, "the counters must conserve the uses");
    assert!(misses > 0, "the disk fetch path must actually run");
}

/// **THE TIER-0 BUDGET DIAL PARSES LIKE ITS SIBLING.** Unset and empty both default to
/// [`DEVICE_TIER0_BYTES`] (nothing changes when the dial is absent), a value is read per layer,
/// `0` disables the tier — and junk refuses loudly, the way a mistyped gate must.
#[test]
fn gguf_tiers_tier0_budget_env_defaults_and_parses() {
    let _g = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    std::env::set_var("SERVEFOLD_MOE_TIERS", "1");
    std::env::remove_var("SERVEFOLD_MOE_TIER0_BYTES");
    let opts = tier_opts_from_env().expect("the tier-1 gate is set");
    assert_eq!(opts.device_budget, DEVICE_TIER0_BYTES, "unset: the default");

    std::env::set_var("SERVEFOLD_MOE_TIER0_BYTES", "   ");
    let opts = tier_opts_from_env().expect("the tier-1 gate is set");
    assert_eq!(opts.device_budget, DEVICE_TIER0_BYTES, "empty: the default");

    std::env::set_var("SERVEFOLD_MOE_TIER0_BYTES", "0");
    let opts = tier_opts_from_env().expect("the tier-1 gate is set");
    assert_eq!(opts.device_budget, 0, "0: the tier is disabled");

    std::env::set_var("SERVEFOLD_MOE_TIER0_BYTES", " 1073741824 ");
    let opts = tier_opts_from_env().expect("the tier-1 gate is set");
    assert_eq!(opts.device_budget, 1_073_741_824, "a value: read per layer");

    std::env::remove_var("SERVEFOLD_MOE_TIER0_BYTES");
    std::env::remove_var("SERVEFOLD_MOE_TIERS");
    drop(_g);
}

/// **THE TIER-0 BUDGET DIAL REFUSES JUNK LOUDLY** (only when the tier gate itself is on — with
/// the gate off nothing reads it). The refusal is caught rather than `should_panic` so the env
/// lock is never released with the junk still set: the next test under [`ENV_LOCK`] must not
/// inherit it.
#[test]
fn gguf_tiers_tier0_budget_env_refuses_junk_loudly() {
    let _g = ENV_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    std::env::set_var("SERVEFOLD_MOE_TIERS", "1");
    std::env::set_var("SERVEFOLD_MOE_TIER0_BYTES", "8gb");
    let payload = std::panic::catch_unwind(tier_opts_from_env).expect_err("junk must refuse");
    let msg = payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_string()))
        .expect("the refusal carries a message");
    assert!(
        msg.contains("SERVEFOLD_MOE_TIER0_BYTES=8gb: not a byte count"),
        "the refusal names the dial: {msg}"
    );
    std::env::remove_var("SERVEFOLD_MOE_TIER0_BYTES");
    std::env::remove_var("SERVEFOLD_MOE_TIERS");
    drop(_g);
}

// ── the face-dispatch refusals ──────────────────────────────────────────────────────────────────

/// **A FETCH WHOSE FACES THE DISPATCHER CANNOT SERVE IS REFUSED AT FETCH, WITH THE FACE KIND
/// NAMED.** `Carrier::Q8` is the reference carrier: its CPU face is the f32 mirror, and with
/// `mirror = false` the shed pass clears that mirror, so the packed expert has NO stream the
/// CPU dispatch reads. The old path packed it anyway, cached it, and panicked a matvec worker
/// indexing an empty face; the fetch now refuses with a [`TierError`], and the cache and the
/// fetch counters stay untouched — a refusal is not a fetch.
#[test]
fn gguf_tiers_fetch_refuses_a_face_the_dispatcher_cannot_serve() {
    let gated = gate_on(Carrier::Q8, false, 0, 0);
    let _c = COUNTER_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let before = (TIER_FETCHES.load(Relaxed), TIER_FETCH_MISSES.load(Relaxed));
    let (l, lw) = gated.layers.iter().enumerate().next().unwrap();
    let table = lw
        .tiers
        .as_ref()
        .unwrap_or_else(|| panic!("layer {l}: no tier table with the gate on"));
    let e = table
        .tier
        .iter()
        .position(|&t| t == 2)
        .expect("a disk expert (zero budgets)");
    let loc = gated.layers[l].experts[e].loc().expect("on disk");
    let err = match fetch_expert(table, l, e, loc) {
        Err(err) => err,
        Ok(_) => panic!("the Q8 mirror-less pack must refuse — face `f32-mirror` is empty"),
    };
    assert_eq!(
        err.face, "f32-mirror",
        "the refusal names the face kind: {err}"
    );
    // the half named is whichever the table carrier cannot serve: on this fixture the
    // gate/up slabs are Q4_K and fetch at the file's own precision (their own chart),
    // so the carrier's shed mirror face is the DOWN half's.
    assert!(
        matches!(err.tensor, "gateup" | "down"),
        "the refusal names the half: {err}"
    );
    assert!(err.detail.contains("empty"), "the refusal says why: {err}");
    assert_eq!(
        err.to_string(),
        format!(
            "tiers: layer {l} expert {e}: refusing `{}` — face `f32-mirror` cannot be served ({})",
            err.tensor, err.detail
        ),
        "the Display carries layer, expert and face"
    );
    assert_eq!(
        table.cache_entries(),
        0,
        "a refused fetch must not enter the cache"
    );
    let after = (TIER_FETCHES.load(Relaxed), TIER_FETCH_MISSES.load(Relaxed));
    assert_eq!(before, after, "a refused fetch moves no counter");
}

/// **A FETCHED EXPERT'S ROW DOT RUNS THROUGH EVERY FACE KIND IT CARRIES, IN BOTH ROUTES — and
/// equals the resident expert's dot bitwise on each route.** The GGUF tier source dequantizes
/// the on-disk slabs and repacks at the load's carrier, so the face kinds a fetched expert
/// carries here are `rowq` (the 4-bit row chart: every Carrier::Q4 projection, and at
/// Carrier::Q2 every role the mixed recipe keeps at Q4, `down` among them) and `rowq2` (the
/// 2-bit chart: Carrier::Q2's other roles) and the f32 mirror (a mirror load). A native Q4_K
/// passthrough face does not exist at this tree — the GGUF fetch path dequantizes (including
/// native Q4_K slabs) and repacks; that face belongs to the native-faces lane. Each fetched
/// Proj must carry the RESIDENT's dispatch face (`served_cpu_face`), and the fetched weights
/// must dot identically to the resident ones through BOTH the kernel and the portable route —
/// the fetch is the resident load's twin or it serves a different model. Runs under the
/// counter lock: its fetches must not land in a parallel counter-counting window.
#[test]
fn gguf_tiers_fetched_expert_row_dot_runs_every_face_kind_in_both_routes() {
    let _c = COUNTER_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut seen_faces: std::collections::BTreeSet<&'static str> = Default::default();
    for (carrier, mirror, tag) in [
        (Carrier::Q4, false, "q4"),
        (Carrier::Q2, false, "q2"),
        (Carrier::Q4, true, "q4+mirror"),
        (Carrier::F32, true, "f32+mirror"),
    ] {
        let base = gate_off(carrier, mirror);
        let gated = gate_on(carrier, mirror, 0, 0);
        let l = 0;
        let table = gated.layers[l]
            .tiers
            .as_ref()
            .unwrap_or_else(|| panic!("{tag}: no tier table with the gate on"));
        let e = table
            .tier
            .iter()
            .position(|&t| t == 2)
            .unwrap_or_else(|| panic!("{tag}: no disk expert"));
        let loc = gated.layers[l].experts[e].loc().expect("on disk");
        let resident = base.layers[l].experts[e]
            .resident()
            .unwrap_or_else(|| panic!("{tag}: the gate-off expert is not resident"));
        let got = fetch_expert(table, l, e, loc).expect("fetch");
        for (name, (a, b)) in [
            ("gateup", (&got.gateup, &resident.gateup)),
            ("down", (&got.down, &resident.down)),
        ] {
            let face = a.served_cpu_face().expect("a servable face");
            assert_eq!(
                Some(face),
                b.served_cpu_face(),
                "{tag} {name}: the fetched expert must carry the resident's dispatch face"
            );
            seen_faces.insert(face);
            let mut st = 0x5eed_c0de_u64;
            let mut rnd = move || {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                next_f64(&mut st) - 0.5
            };
            let x: Vec<f64> = (0..a.k).map(|_| rnd()).collect();
            for &portable in &[false, true] {
                let ga = cpu_matvec_f32_forced(a, &x, portable);
                let gb = cpu_matvec_f32_forced(b, &x, portable);
                assert_eq!(ga.len(), a.m, "{tag} {name}: row count");
                for (r, (u, v)) in ga.iter().zip(&gb).enumerate() {
                    assert_eq!(
                        u.to_bits(),
                        v.to_bits(),
                        "{tag} {name} row {r} portable {portable}: fetched vs resident"
                    );
                }
            }
        }
    }
    for want in ["rowq", "f32-mirror"] {
        assert!(
            seen_faces.contains(want),
            "the sweep must cover the {want} face (saw {seen_faces:?})"
        );
    }
}

// ── the fetch path packs natively ───────────────────────────────────────────────────────────────

/// Emit a GGUF v3 file with per-tensor ggml types (the [`write_split`] shape, typed).
fn write_split_typed(
    dir: &std::path::Path,
    tag: &str,
    no: u64,
    count: u64,
    tensors: &[(&str, Vec<u64>, u32, Vec<u8>)],
) -> String {
    let header_len = {
        let mut b = Vec::new();
        put_gguf_header_typed(&mut b, no, count, tensors, &|_| 0u64);
        b.len()
    };
    let data0 = header_len.div_ceil(32) * 32;
    let mut off = 0u64;
    let mut offs = Vec::new();
    for (_, _, _, data) in tensors {
        offs.push(off);
        off += data.len() as u64;
    }
    let mut b = Vec::new();
    put_gguf_header_typed(&mut b, no, count, tensors, &|i| offs[i]);
    while b.len() < data0 {
        b.push(0);
    }
    for (_, _, _, data) in tensors {
        b.extend_from_slice(data);
    }
    let path = dir
        .join(format!(
            "tiers-gguf-{tag}-0000{}-of-0000{}.gguf",
            no + 1,
            count
        ))
        .to_string_lossy()
        .into_owned();
    std::fs::write(&path, b).expect("write split");
    path
}

fn put_gguf_header_typed(
    b: &mut Vec<u8>,
    no: u64,
    count: u64,
    tensors: &[(&str, Vec<u64>, u32, Vec<u8>)],
    off: &dyn Fn(usize) -> u64,
) {
    b.extend_from_slice(b"GGUF");
    b.extend(3u32.to_le_bytes());
    b.extend((tensors.len() as u64).to_le_bytes());
    b.extend(2u64.to_le_bytes()); // split.no + split.count
    put_gguf_str(b, "split.no");
    b.extend(10u32.to_le_bytes());
    b.extend(no.to_le_bytes());
    put_gguf_str(b, "split.count");
    b.extend(10u32.to_le_bytes());
    b.extend(count.to_le_bytes());
    for (i, (name, dims, ty, _)) in tensors.iter().enumerate() {
        put_gguf_str(b, name);
        b.extend((dims.len() as u32).to_le_bytes());
        for d in dims {
            b.extend(d.to_le_bytes());
        }
        b.extend(ty.to_le_bytes());
        b.extend(off(i).to_le_bytes());
    }
}

/// **THE FETCH PATH PACKS A NATIVE FACE THAT SERVES THE FILE WITHIN THE ACTIVATION BOUND.**
/// The synthetic pair carries Q5_K expert slabs (the real file's down family, which the tiny
/// fixture's Q4_K experts do not cover): `slab_raw` hands back the file's own bytes with the
/// file's own type id, `ty_of` names the family the fetch dispatches on, and the packed face
/// — the exact `native_face_proj` call the fetch makes — serves the dequantized f64 reference
/// within the activation quantization bound, exactly like a resident native face.
#[test]
fn gguf_fetch_slab_raw_packs_a_native_face_that_serves_within_bound() {
    use crate::serve::gguf::{dequant_raw, GGML_TYPE_Q5_K};
    use apeiron::engine::chart_native::build_act_plan;

    let dir = std::env::temp_dir().join(format!(
        "peregrine-tiers-gguf-native-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Relaxed)
    ));
    std::fs::create_dir_all(&dir).expect("mkdir");
    // k = 256 (one super-block per row), 8 rows per slab; each 256-row is 176 B of Q5_K
    let (m, k, blocks, bb) = (8usize, 256usize, 1usize, 176usize);
    let mut st = 0x9E37_79B9_7F4A_7C15u64;
    let mut slab = |n_bytes: usize| -> Vec<u8> {
        let mut raw = vec![0u8; n_bytes];
        for row in 0..m {
            let at = row * blocks * bb;
            raw[at] = 0x00; // d = 0x3400 = 0.25
            raw[at + 1] = 0x34;
            raw[at + 2] = 0x00; // dmin = 2^-9
            raw[at + 3] = 0x08;
            for b in &mut raw[at + 4..at + 16] {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                *b = 0x88;
            }
            for b in &mut raw[at + 16..at + blocks * bb] {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                *b = (st >> 24) as u8;
            }
        }
        raw
    };
    let graw = slab(m * blocks * bb);
    let uraw = slab(m * blocks * bb);
    let draw = slab(m * blocks * bb);
    let p1 = write_split_typed(
        &dir,
        "n",
        0,
        2,
        &[
            (
                "blk.0.ffn_gate_exps.weight",
                vec![k as u64, m as u64],
                GGML_TYPE_Q5_K,
                graw.clone(),
            ),
            (
                "blk.0.ffn_up_exps.weight",
                vec![k as u64, m as u64],
                GGML_TYPE_Q5_K,
                uraw.clone(),
            ),
        ],
    );
    let _p2 = write_split_typed(
        &dir,
        "n",
        1,
        2,
        &[(
            "blk.0.ffn_down_exps.weight",
            vec![m as u64, k as u64],
            GGML_TYPE_Q5_K,
            draw.clone(),
        )],
    );
    let g = Gguf::open(&p1).expect("open the pair");
    let mut src = GgufTierSource::open(
        &g,
        [
            "blk.0.ffn_gate_exps.weight",
            "blk.0.ffn_up_exps.weight",
            "blk.0.ffn_down_exps.weight",
        ],
    );
    // the fetch's dispatch reads these types off the source
    for (name, raw) in [
        ("blk.0.ffn_gate_exps.weight", &graw),
        ("blk.0.ffn_up_exps.weight", &uraw),
        ("blk.0.ffn_down_exps.weight", &draw),
    ] {
        assert_eq!(src.ty_of(name), GGML_TYPE_Q5_K, "{name}: the file's type");
        let (ty, got) = src.slab_raw(name, 0, (m * k) as u64);
        assert_eq!(ty, GGML_TYPE_Q5_K, "{name}: slab_raw names the family");
        assert_eq!(got, *raw, "{name}: slab_raw is the file's own bytes");
        // the exact pack call the fetch's native arm makes, then the served value against
        // the dequantized f64 reference within the activation quantization bound
        let p = crate::serve::model::quant::native_face_proj(name, ty, got, m, k, false, &[])
            .expect("the fetch-shaped native face");
        let x: Vec<f64> = (0..k).map(|j| ((j * 11 % 16) as f64 - 7.5) / 2.0).collect();
        let plan = build_act_plan(&x).expect("bounded activations quantize");
        let row = dequant_raw(name, ty, raw, m * k).expect("dequant");
        for r in 0..m {
            let got_row = cpu_matvec_f32_rows_with(&p, &x, &[r], false)[0] as f64;
            let ref_dot: f64 = row[r * k..(r + 1) * k]
                .iter()
                .zip(&x)
                .map(|(&d, &v)| d as f64 * v)
                .sum();
            let mut bound = 0f64;
            for (j, &d) in row[r * k..(r + 1) * k].iter().enumerate() {
                let s = plan.act_scales[j / 32] as f64 / 4_294_967_296.0;
                bound += f64::from(d.abs()) * s / 2.0;
            }
            bound += (bound + 1.0) * 2f64.powi(-32) + 1e-6;
            assert!(
                (got_row - ref_dot).abs() <= bound,
                "{name} row {r}: {got_row} vs the f64 reference {ref_dot} (bound {bound})"
            );
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// **THE FAST NATIVE ROW STAYS INSIDE THE FETCH BOUND, AND `exact` IS TODAY'S PATH BIT FOR
/// BIT.** A Q5_K and a Q6_K slab (the file's own down families) pack through the fetch's own
/// `native_face_proj` and serve through the dispatch twice: `SERVEFOLD_ROWS=fast` (apeiron's
/// `row_dot_fast`, the AVX2 twin a build with AVX2 compiles) and `SERVEFOLD_ROWS=exact`
/// (today's `row_dot_plan`). The two agree within the SAME activation half-step bound the
/// fetch test above pins — each side is within it of the dequantized f64 reference, so the
/// fast twin buys speed without widening the fetch contract — and the exact run reproduces
/// the old arm's own call (`row_dot_plan` → `native_dot_to_f32`, times the pre-shift scale)
/// bit for bit.
#[test]
fn servefold_rows_fast_stays_inside_the_fetch_bound_and_exact_is_todays() {
    use crate::serve::gguf::{dequant_raw, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K};
    use apeiron::engine::chart_native::{
        act_plan_admitted, build_act_plan, native_dot_to_f32, row_dot_plan,
    };

    let (m, k) = (8usize, 256usize);
    // Q5_K: `f16 d` = 0.25, `f16 dmin`, 12 `qh` bytes at 0x88, then 160 `ql` bytes of
    // xorshift noise — the fetch test's slab shape. Q6_K (the tree's layout, `gguf.rs`):
    // 128 `ql`, 64 `qh`, 16 `i8` group scales — every noise byte legal — and the `f16 d`
    // LAST. `dequant_raw` of these same bytes is the f64 reference.
    let slab = |seed: u64, ty: u32| -> Vec<u8> {
        let bb = crate::serve::gguf::block_geom(ty).expect("known family").1;
        let mut st = seed;
        let mut raw = vec![0u8; m * bb];
        for row in 0..m {
            let at = row * bb;
            if ty == GGML_TYPE_Q5_K {
                raw[at] = 0x00; // d = 0x3400 = 0.25
                raw[at + 1] = 0x34;
                raw[at + 2] = 0x00; // dmin
                raw[at + 3] = 0x08;
                for b in &mut raw[at + 4..at + 16] {
                    st ^= st << 13;
                    st ^= st >> 7;
                    st ^= st << 17;
                    *b = 0x88;
                }
                for b in &mut raw[at + 16..at + bb] {
                    st ^= st << 13;
                    st ^= st >> 7;
                    st ^= st << 17;
                    *b = (st >> 24) as u8;
                }
            } else {
                for b in &mut raw[at..at + bb - 2] {
                    st ^= st << 13;
                    st ^= st >> 7;
                    st ^= st << 17;
                    *b = (st >> 24) as u8;
                }
                raw[at + bb - 2] = 0x00; // d = 0x3400 = 0.25, where the reader reads it
                raw[at + bb - 1] = 0x34;
            }
        }
        raw
    };

    let x: Vec<f64> = (0..k).map(|j| ((j * 11 % 16) as f64 - 7.5) / 2.0).collect();
    let rows: Vec<usize> = (0..m).collect();
    for (name, ty) in [("q5_k", GGML_TYPE_Q5_K), ("q6_k", GGML_TYPE_Q6_K)] {
        let raw = slab(0x9E37_79B9_7F4A_7C15u64.rotate_left(ty), ty);
        let p =
            crate::serve::model::quant::native_face_proj(name, ty, raw.clone(), m, k, false, &[])
                .expect("the fetch-shaped native face");
        let ref_row = dequant_raw(name, ty, &raw, m * k).expect("dequant");
        // the two runs flip SERVEFOLD_ROWS around each call under the env lock, and the var
        // comes off so the next test under the lock sees the default (the SERVEFOLD_MEM
        // tests above do the same dance)
        let _g = ENV_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        std::env::set_var("SERVEFOLD_ROWS", "fast");
        let got_fast = cpu_matvec_f32_rows_with(&p, &x, &rows, false);
        std::env::set_var("SERVEFOLD_ROWS", "exact");
        let got_exact = cpu_matvec_f32_rows_with(&p, &x, &rows, false);
        std::env::remove_var("SERVEFOLD_ROWS");
        drop(_g);
        // the plan and pre-shift scale the dispatch's own admission search lands on (these
        // activations sit far below every bound, so it is t = 0)
        let (plan, scale) = {
            let mut t = 0i32;
            loop {
                let scaled: Vec<f64> = if t == 0 {
                    x.clone()
                } else {
                    x.iter().map(|&v| v * 2f64.powi(-t)).collect()
                };
                if let Some(pl) = build_act_plan(&scaled) {
                    if act_plan_admitted(ty, k, &pl) {
                        break (pl, 2f32.powi(t));
                    }
                }
                t += 4;
                assert!(t <= 96, "{name}: the activations never admit");
            }
        };
        let (qk, bb) = crate::serve::gguf::block_geom(ty).expect("known family");
        let blocks = k / qk;
        for r in 0..m {
            // today's path, the identical call the exact arm makes (avx on, pre-shift scale)
            let row = &raw[r * blocks * bb..(r + 1) * blocks * bb];
            let todays = match row_dot_plan(ty, row, blocks, &plan, true) {
                Ok(acc) => native_dot_to_f32(acc) * scale,
                Err(_) => f32::NAN,
            };
            assert_eq!(
                got_exact[r].to_bits(),
                todays.to_bits(),
                "{name} row {r}: exact served {} but today's path serves {todays}",
                f32::from_bits(got_exact[r].to_bits())
            );
            let ref_dot: f64 = ref_row[r * k..(r + 1) * k]
                .iter()
                .zip(&x)
                .map(|(&d, &v)| d as f64 * v)
                .sum();
            let mut bound = 0f64;
            for (j, &d) in ref_row[r * k..(r + 1) * k].iter().enumerate() {
                let s = plan.act_scales[j / 32] as f64 / 4_294_967_296.0;
                bound += f64::from(d.abs()) * s / 2.0;
            }
            bound += (bound + 1.0) * 2f64.powi(-32) + 1e-6;
            assert!(
                (f64::from(got_fast[r]) - ref_dot).abs() <= bound,
                "{name} row {r}: fast {} vs the f64 reference {ref_dot} (bound {bound})",
                got_fast[r]
            );
            assert!(
                (f64::from(got_fast[r]) - f64::from(got_exact[r])).abs() <= bound,
                "{name} row {r}: fast {} vs exact {} (bound {bound})",
                got_fast[r],
                got_exact[r]
            );
        }
    }
}

/// **THE PARALLEL FETCH IS THE SERIAL FETCH** — the same routed picks fetched twice on two
/// independent fixture loads (the serial [`fetch_expert`] vs
/// [`fetch_experts_parallel`]: the misses pread together, then packed and committed in the
/// routed order), the faces byte-identical — a layer's concurrent misses change nothing
/// the tokens see. The loads are separate so neither run's cache answers the other's.
#[test]
fn parallel_fetch_matches_the_serial_fetch() {
    use crate::serve::model::fetch_experts_parallel;
    use crate::serve::model::tiers::fetch_expert;
    // the fetch counters are process-global: hold the shared counter lock so this test's
    // fetches cannot drift the serving tests' counter deltas (they assert exact counts)
    let _counters = COUNTER_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let m_serial = gate_on(Carrier::Q4, false, 0, 1024);
    let m_parallel = gate_on(Carrier::Q4, false, 0, 1024);
    let layer = 0;
    let table_s = m_serial.layers[layer]
        .tiers
        .as_ref()
        .expect("a tiered fixture load");
    let table_p = m_parallel.layers[layer]
        .tiers
        .as_ref()
        .expect("a tiered fixture load");
    // the routed picks: every OnDisk expert of the layer, capped at 8 — the small device
    // budget keeps most of the fixture's experts as file locations
    let picks_s: Vec<(usize, &crate::serve::model::ExpertLoc)> = m_serial.layers[layer]
        .experts
        .iter()
        .enumerate()
        .filter_map(|(e, s)| s.loc().map(|loc| (e, loc)))
        .take(8)
        .collect();
    assert!(
        !picks_s.is_empty(),
        "the fixture left no expert on disk to fetch"
    );
    let picks_p: Vec<(usize, &crate::serve::model::ExpertLoc)> = m_parallel.layers[layer]
        .experts
        .iter()
        .enumerate()
        .filter_map(|(e, s)| s.loc().map(|loc| (e, loc)))
        .take(8)
        .collect();

    /// The faces and the shape the serial and the parallel fetch must match on, tuple for
    /// tuple (the alias keeps the closure's signature readable for the compiler's lint).
    type Faces = (Vec<u8>, Vec<u16>, Vec<u16>, Vec<u8>, u32, usize, usize);
    let faces = |w: &crate::serve::model::ExpertW| -> Faces {
        (
            w.gateup.rowq.clone(),
            w.gateup.dfr.clone(),
            w.gateup.lofr.clone(),
            w.down.rown.clone(),
            w.down.rown_ty,
            w.gateup.m,
            w.gateup.k,
        )
    };

    for (k, &(e, loc)) in picks_s.iter().enumerate() {
        let serial = fetch_expert(table_s, layer, e, loc).expect("serial fetch");
        let (e2, loc2) = picks_p[k];
        assert_eq!(e, e2);
        let par = fetch_experts_parallel(table_p, layer, &[(e2, loc2)])
            .into_iter()
            .next()
            .expect("one pick")
            .expect("parallel fetch");
        let (sq, sd, sl, sn, sty, sm, sk) = faces(&serial);
        let (pq, pd, pl, pn, pty, pm, pk) = faces(&par.weights);
        assert_eq!((sm, sk), (pm, pk), "pick {k}: shape");
        assert_eq!(sq, pq, "pick {k}: gateup rowq");
        assert_eq!(sd, pd, "pick {k}: gateup dfr");
        assert_eq!(sl, pl, "pick {k}: gateup lofr");
        assert_eq!(sn, pn, "pick {k}: down rown");
        assert_eq!(sty, pty, "pick {k}: down native type");
    }
    // and ONE multi-miss parallel call over the whole pick set on a third load — the
    // routed-order commit the layer loop actually takes
    let m3 = gate_on(Carrier::Q4, false, 0, 1024);
    let table3 = m3.layers[layer].tiers.as_ref().expect("tiered");
    let picks3: Vec<(usize, &crate::serve::model::ExpertLoc)> = m3.layers[layer]
        .experts
        .iter()
        .enumerate()
        .filter_map(|(e, s)| s.loc().map(|loc| (e, loc)))
        .take(8)
        .collect();
    let batch = fetch_experts_parallel(table3, layer, &picks3);
    for (k, r) in batch.iter().enumerate() {
        let serial =
            fetch_expert(table_s, layer, picks_s[k].0, picks_s[k].1).expect("serial refetch");
        let par = r.as_ref().expect("parallel fetch ok");
        assert_eq!(faces(&serial), faces(&par.weights), "batch pick {k}");
    }
}

// ── (g) THE TIER LOAD'S PAGE-CACHE CHARGE ───────────────────────────────────────────────────────

/// xorshift32 byte source for the tier-load model's payload (never yields 0).
struct TierLoadXor(u32);
impl TierLoadXor {
    fn byte(&mut self) -> u8 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 & 0xFF) as u8
    }
}

/// One template block of `ty` whose f16 scale fields are the small exact normal (2^-14), the
/// rest xorshift bytes, repeated over the whole tensor. LOAD-ONLY: the weights are never
/// forwarded, only packed — the shapes and ggml types are what the tier fill reads.
fn tierload_payload(ty: u32, n_elem: u64, seed: u32) -> Vec<u8> {
    use crate::serve::gguf::{
        block_geom, GGML_TYPE_IQ4_NL, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q8_0,
    };
    let (qk, bb) = block_geom(ty).unwrap_or_else(|| panic!("tierload: no block geometry for {ty}"));
    assert!(
        n_elem.is_multiple_of(qk as u64),
        "tierload: {n_elem} elements is not whole {qk}-blocks"
    );
    let mut rng = TierLoadXor(seed | 1);
    let mut block = vec![0u8; bb];
    for x in block.iter_mut() {
        *x = rng.byte();
    }
    let tiny = [0x00u8, 0x02]; // f16 LE 2^-14
    if ty == GGML_TYPE_Q8_0 || ty == GGML_TYPE_IQ4_NL {
        block[0..2].copy_from_slice(&tiny);
    } else if ty == GGML_TYPE_Q4_K || ty == GGML_TYPE_Q5_K {
        block[0..4].copy_from_slice(&[0x00, 0x02, 0x00, 0x02]);
        block[4..16].iter_mut().for_each(|x| *x &= 0x3F); // small scales
    } else if ty == GGML_TYPE_F32 {
        for c in block.chunks_exact_mut(4) {
            c.copy_from_slice(&0x3D800000u32.to_le_bytes()); // 0.0625
        }
    } else {
        panic!("tierload: ggml type {ty} is not templated");
    }
    block.repeat((n_elem / qk as u64) as usize)
}

/// KV values the tier-load model needs, at the widths write_gguf.py writes (u64 ints, f64
/// floats, GGUF strings, bool/u32 arrays).
enum TlKv {
    U64(u64),
    F64(f64),
    Str(&'static str),
    BoolArr(Vec<bool>),
    U32Arr(Vec<u32>),
}

fn put_tl_kv(b: &mut Vec<u8>, k: &str, v: &TlKv) {
    put_gguf_str(b, k);
    match v {
        TlKv::U64(x) => {
            b.extend(10u32.to_le_bytes());
            b.extend(x.to_le_bytes());
        }
        TlKv::F64(x) => {
            b.extend(12u32.to_le_bytes());
            b.extend(x.to_le_bytes());
        }
        TlKv::Str(s) => {
            b.extend(8u32.to_le_bytes());
            put_gguf_str(b, s);
        }
        TlKv::BoolArr(a) => {
            b.extend(9u32.to_le_bytes());
            b.extend(7u32.to_le_bytes());
            b.extend((a.len() as u64).to_le_bytes());
            for &x in a {
                b.push(u8::from(x));
            }
        }
        TlKv::U32Arr(a) => {
            b.extend(9u32.to_le_bytes());
            b.extend(4u32.to_le_bytes());
            b.extend((a.len() as u64).to_le_bytes());
            for &x in a {
                b.extend(x.to_le_bytes());
            }
        }
    }
}

/// A loadable single-file qwen4exp model at the REAL file's expert layout — fused tensors
/// `[hidden, dff, experts]`, gate/up Q4_K, down Q5_K — scaled to a test-sized file: hidden
/// 1024, dff 256, 128 experts, three all-delta-net trunk blocks, no PLE, no output head, no
/// tokenizer. 64 experts a layer of THIS file is ~30.4 MB of raw slab bytes.
fn write_tierload_model(dir: &std::path::Path) -> String {
    use crate::serve::gguf::{GGML_TYPE_IQ4_NL, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q8_0};
    let (h, dff, exp) = (1024u64, 256u64, 128u64);
    let hc_dim = 4 * h;
    let key_dim = 8 * 2u64; // ssm hd × hk
    let value_dim = 8 * 4u64; // ssm hd × hv
    let kv: Vec<(&str, TlKv)> = vec![
        ("general.architecture", TlKv::Str("qwen4exp")),
        ("qwen4exp.embedding_length", TlKv::U64(h)),
        ("qwen4exp.block_count", TlKv::U64(4)),
        ("qwen4exp.nextn_predict_layers", TlKv::U64(1)),
        ("qwen4exp.full_attention_interval", TlKv::U64(4)),
        ("qwen4exp.attention.head_count", TlKv::U64(4)),
        ("qwen4exp.attention.head_count_kv", TlKv::U64(1)),
        ("qwen4exp.attention.key_length", TlKv::U64(32)),
        ("qwen4exp.attention.layer_norm_rms_epsilon", TlKv::F64(1e-5)),
        (
            "qwen4exp.attention.recurrent_layers",
            TlKv::BoolArr(vec![true, true, true, false]),
        ),
        (
            "qwen4exp.attention.compress_ratios",
            TlKv::U32Arr(vec![0, 0, 0, 0]),
        ),
        ("qwen4exp.rope.freq_base", TlKv::F64(1_000_000.0)),
        ("qwen4exp.rope.dimension_count", TlKv::U64(16)),
        ("qwen4exp.expert_count", TlKv::U64(exp)),
        ("qwen4exp.expert_used_count", TlKv::U64(8)),
        ("qwen4exp.expert_feed_forward_length", TlKv::U64(dff)),
        ("qwen4exp.expert_shared_feed_forward_length", TlKv::U64(dff)),
        ("qwen4exp.hyper_connection.count", TlKv::U64(4)),
        ("qwen4exp.hyper_connection.low_rank", TlKv::U64(32)),
        ("qwen4exp.attention.indexer.head_count", TlKv::U64(1)),
        ("qwen4exp.attention.indexer.key_length", TlKv::U64(32)),
        ("qwen4exp.attention.indexer.top_k", TlKv::U64(4)),
        ("qwen4exp.ssm.state_size", TlKv::U64(8)),
        ("qwen4exp.ssm.group_count", TlKv::U64(2)),
        ("qwen4exp.ssm.time_step_rank", TlKv::U64(4)),
        ("qwen4exp.ssm.conv_kernel", TlKv::U64(4)),
        ("qwen4exp.ssm.inner_size", TlKv::U64(value_dim)),
    ];
    // (name, dims, ggml type) — the tiny fixture's family layout at the tierload dims
    let mut tensors: Vec<(String, Vec<u64>, u32)> = Vec::new();
    for l in 0..3u64 {
        let p = format!("blk.{l}.");
        let mut t = |name: String, dims: Vec<u64>, ty: u32| tensors.push((name, dims, ty));
        t(
            format!("{p}attn_qkv_gate.weight"),
            vec![h, 2 * key_dim + 2 * value_dim],
            GGML_TYPE_Q8_0,
        );
        t(
            format!("{p}ssm_beta_alpha.weight"),
            vec![h, 2 * value_dim],
            GGML_TYPE_Q8_0,
        );
        t(format!("{p}ssm_a"), vec![4], GGML_TYPE_F32);
        t(format!("{p}ssm_dt.bias"), vec![4], GGML_TYPE_F32);
        t(
            format!("{p}ssm_conv1d.weight"),
            vec![4, 2 * key_dim + value_dim],
            GGML_TYPE_F32,
        );
        t(format!("{p}ssm_norm.weight"), vec![8], GGML_TYPE_F32);
        t(
            format!("{p}ssm_out.weight"),
            vec![value_dim, h],
            GGML_TYPE_Q8_0,
        );
        t(
            format!("{p}hc_attn_norm.weight"),
            vec![hc_dim],
            GGML_TYPE_F32,
        );
        t(
            format!("{p}hc_attn_up.weight"),
            vec![32, hc_dim],
            GGML_TYPE_Q8_0,
        );
        t(
            format!("{p}hc_attn_down_inject.weight"),
            vec![hc_dim, 36],
            GGML_TYPE_Q8_0,
        );
        t(
            format!("{p}hc_ffn_norm.weight"),
            vec![hc_dim],
            GGML_TYPE_F32,
        );
        t(
            format!("{p}hc_ffn_up.weight"),
            vec![32, hc_dim],
            GGML_TYPE_Q8_0,
        );
        t(
            format!("{p}hc_ffn_down_inject.weight"),
            vec![hc_dim, 36],
            GGML_TYPE_Q8_0,
        );
        t(
            format!("{p}ffn_gate_inp.weight"),
            vec![h, exp],
            GGML_TYPE_F32,
        );
        t(
            format!("{p}ffn_gate_inp_shexp.weight"),
            vec![h],
            GGML_TYPE_F32,
        );
        t(
            format!("{p}ffn_gate_shexp.weight"),
            vec![h, dff],
            GGML_TYPE_Q8_0,
        );
        t(
            format!("{p}ffn_up_shexp.weight"),
            vec![h, dff],
            GGML_TYPE_Q8_0,
        );
        t(
            format!("{p}ffn_down_shexp.weight"),
            vec![dff, h],
            GGML_TYPE_Q8_0,
        );
        t(
            format!("{p}ffn_gate_exps.weight"),
            vec![h, dff, exp],
            GGML_TYPE_Q4_K,
        );
        t(
            format!("{p}ffn_up_exps.weight"),
            vec![h, dff, exp],
            GGML_TYPE_Q4_K,
        );
        t(
            format!("{p}ffn_down_exps.weight"),
            vec![dff, h, exp],
            GGML_TYPE_Q5_K,
        );
    }
    tensors.push(("output_hc_norm.weight".into(), vec![hc_dim], GGML_TYPE_F32));
    tensors.push((
        "output_hc_up.weight".into(),
        vec![32, hc_dim],
        GGML_TYPE_Q8_0,
    ));
    tensors.push((
        "output_hc_down.weight".into(),
        vec![hc_dim, 32],
        GGML_TYPE_Q8_0,
    ));
    tensors.push(("token_embd.weight".into(), vec![h, 512], GGML_TYPE_IQ4_NL));

    let payloads: Vec<Vec<u8>> = tensors
        .iter()
        .map(|t| {
            let seed = t.0.len() as u32 ^ 0x5EED_0000 ^ (t.0.as_bytes()[0] as u32);
            tierload_payload(t.2, t.1.iter().product::<u64>(), seed)
        })
        .collect();
    let lens: Vec<usize> = payloads.iter().map(|p| p.len()).collect();
    let kv_len = {
        let mut b = Vec::new();
        for (k, v) in &kv {
            put_tl_kv(&mut b, k, v);
        }
        b.len()
    };
    let infos_len = {
        let mut b = Vec::new();
        for (name, dims, _) in &tensors {
            put_gguf_str(&mut b, name);
            b.extend((dims.len() as u32).to_le_bytes());
            for d in dims {
                b.extend(d.to_le_bytes());
            }
            b.extend(0u32.to_le_bytes()); // type, rewritten below
            b.extend(0u64.to_le_bytes()); // offset, rewritten below
        }
        b.len()
    };
    let header_len = 4 + 4 + 8 + 8 + kv_len + infos_len;
    let data0 = header_len.div_ceil(32) * 32;
    let mut b = Vec::with_capacity(data0 + lens.iter().sum::<usize>());
    b.extend_from_slice(b"GGUF");
    b.extend(3u32.to_le_bytes());
    b.extend((tensors.len() as u64).to_le_bytes());
    b.extend((kv.len() as u64).to_le_bytes());
    for (k, v) in &kv {
        put_tl_kv(&mut b, k, v);
    }
    let mut off = 0u64;
    for (i, (name, dims, ty)) in tensors.iter().enumerate() {
        put_gguf_str(&mut b, name);
        b.extend((dims.len() as u32).to_le_bytes());
        for d in dims {
            b.extend(d.to_le_bytes());
        }
        b.extend(ty.to_le_bytes());
        b.extend(off.to_le_bytes());
        off += lens[i] as u64;
    }
    while b.len() < data0 {
        b.push(0);
    }
    for p in &payloads {
        b.extend_from_slice(p);
    }
    let path = dir
        .join("tierload-qwen4.gguf")
        .to_string_lossy()
        .into_owned();
    std::fs::write(&path, &b).expect("write tierload model");
    path
}

/// The load's tier-1 slab read must not leave the file's page-cache copy behind: the charge the
/// cgroup reports for the load is bounded by ONE LAYER's tier file bytes plus the stated
/// constant, and the tier-1 residents are the gate-off residents bit for bit. THE TRANSIENT
/// THIS PIN REFUSES: a 64-experts-a-layer load holding every tier-1 slab's raw bytes cached
/// beside the packed rows — all `TRUNK_LAYERS × one layer's tier bytes` of charge on the
/// server's cgroup, RSS-invisible, which wedged the 14 GB desktop at the real file (the two
/// stopped runs of 8 December). Both numbers print under `SERVEFOLD_MEM=1`.
#[test]
fn gguf_tier_load_page_cache_is_bounded_by_one_layer_s_tier_bytes() {
    use std::os::unix::io::AsRawFd;
    let _env = ENV_LOCK.lock().unwrap();
    let _cnt = COUNTER_LOCK.lock().unwrap();
    std::env::set_var("SERVEFOLD_MEM", "1");
    let dir = std::env::temp_dir().join(format!(
        "peregrine-tierload-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Relaxed)
    ));
    std::fs::create_dir_all(&dir).expect("mkdir");
    let path = write_tierload_model(&dir);
    // writeback + release: the fixture write's own dirty pages must not sit in the load's delta
    {
        let f = std::fs::File::open(&path).expect("reopen the model");
        f.sync_all().expect("fsync the fixture");
        unsafe {
            libc::posix_fadvise(
                f.as_raw_fd(),
                0,
                f.metadata().expect("fixture len").len() as i64,
                libc::POSIX_FADV_DONTNEED,
            );
        }
    }
    // one layer's tier FILE bytes: 64 experts × (Q4_K gate 147456 + Q4_K up 147456 + Q5_K down
    // 180224); the constant covers the non-expert reads (embed, hc/dn smalls) and rounding
    let per_expert_file: usize = 147456 + 147456 + 180224;
    let one_layer: usize = 64 * per_expert_file;
    let constant: usize = 32 * 1024 * 1024;
    let bound: usize = one_layer + constant;

    let bpe = expert_plan_bytes(Carrier::Q4, &q2_keep_set(), 1024, 256);
    let f0 = cgroup_file_cache_bytes().expect("cgroup v2 memory.stat — the pin needs it");
    let t0 = std::time::Instant::now();
    let gated = load_model_qwen4exp_gguf_tiers(
        &path,
        Carrier::Q4,
        false,
        Some(TierOpts {
            device_budget: 0,
            cpu_budget: bpe * 64,
            traffic: None,
        }),
    );
    let load_secs = t0.elapsed().as_secs_f64();
    let f1 = cgroup_file_cache_bytes().expect("cgroup v2 memory.stat — the pin needs it");
    let delta = f1.saturating_sub(f0);
    mem_report(&gated, "tier-load pin, gate on");
    eprintln!(
        "[tier-load-pin] tier 64 experts a layer · page-cache charge {delta} B · bound {bound} B (one layer {one_layer} B + constant {constant} B) · load {load_secs:.2} s"
    );
    for (l, lw) in gated.layers.iter().enumerate() {
        let t = lw.tiers.as_ref().expect("tiered");
        assert_eq!(
            t.tier.iter().filter(|&&x| x == 1).count(),
            64,
            "layer {l}: the tier must hold 64 experts a layer"
        );
    }
    assert!(
        delta <= bound,
        "the tier load's page-cache charge {delta} B exceeds the bound {bound} B \
         (one layer's tier file bytes {one_layer} B + constant {constant} B): raw slab bytes \
         are being kept cached beside the packed rows"
    );
    // THE FORWARD'S BAR: the tier-1 residents are the gate-off residents, face for face
    let base = load_model_qwen4exp_gguf_tiers(&path, Carrier::Q4, false, None);
    let face_eq = |a: &Proj, b: &Proj| {
        a.m == b.m
            && a.k == b.k
            && a.rowq == b.rowq
            && a.dfr == b.dfr
            && a.lofr == b.lofr
            && a.rown == b.rown
            && a.rown_ty == b.rown_ty
            && a.cpu == b.cpu
    };
    let mut checked = 0usize;
    for (l, lw) in gated.layers.iter().enumerate() {
        let tiers = lw.tiers.as_ref().expect("tiered");
        for (e, slot) in lw.experts.iter().enumerate() {
            if tiers.tier[e] != 1 {
                continue;
            }
            let gw = slot.resident().expect("tier-1 expert resident");
            let bw = base.layers[l].experts[e]
                .resident()
                .expect("gate-off resident");
            assert!(
                face_eq(&gw.gateup, &bw.gateup) && face_eq(&gw.down, &bw.down),
                "layer {l} expert {e}: the tier-1 fill's faces differ from the gate-off load"
            );
            checked += 1;
        }
    }
    assert_eq!(checked, 3 * 64, "every tier-1 expert compared");
    eprintln!(
        "[tier-load-pin] {checked} tier-1 experts bit-identical to the gate-off load · RSS now {} B · VmHWM {} B",
        rss_bytes(),
        peak_rss_bytes()
    );
    std::fs::remove_dir_all(&dir).ok();
}
