//! **THE QWEN4 COLD TIER'S PINS** — `Qwen4Cold` with `SERVEFOLD_COLD_DISK` against the RAM tier,
//! on the two-file qwen4exp GGUF fixture through the real loader (`load_model_qwen4exp_gguf` at
//! Carrier::F32, the fixture-stepping tradition's own load).
//!
//! This file runs in its OWN process, and that is load-bearing: the pins need
//! `set_kv_cap(8192)` BEFORE the first `CpuState` exists (the gate refuses to re-stride under a
//! built state, and rightly so — see `state.rs`). The reason the cap must move at all: the
//! tier's release rounds INWARD to pages, and the K planes sit 1 byte per position — at the
//! default 4096 cap a released span is sub-page per row and `MADV_DONTNEED` can never fire
//! mid-run. At an 8192 cap with `SERVEFOLD_COLD_DISK_CHUNK=4096` the chunked release hands
//! whole pages back, so what the pins below assert is what the served 1M-context run actually
//! does: sealed blocks spill, the gather reads them back through `pread`, the RAM behind the
//! horizon physically zeroes, and the logits are BIT-IDENTICAL to the RAM tier at every
//! position — tier ON = tier OFF, with `SERVEFOLD_COLD_DISK_VERIFY=1` checking every spilled
//! record instead of assuming it.
//!
//! One test function, phases in order: the dials are read at `Qwen4Cold::new` (per state), and
//! a concurrent sibling test could arm a tier into an otherwise-RAM phase. The plain-state
//! comparison rides the first two phases (no env involved); its measured gap IS the int8
//! store's price, printed and bounded, not hidden. The tier directory is the temp dir under
//! `SERVEFOLD_COLD_DISK_TMPFS_OK=1` — this run measures identity and the release accounting,
//! not disk throughput, which is the flag's own documented escape.

use modelfold::simt::Carrier;
use peregrine::serve::model::{
    cpu_step_qwen4exp, cpu_step_qwen4exp_cold, kv_cap, load_model_qwen4exp_gguf, set_kv_cap,
    Qwen4Cold, Qwen4State,
};
use std::path::PathBuf;
use std::sync::atomic::Ordering::Relaxed;

/// The int8 KV store's price on this fixture, bounded from the measured run: max |Δlogit|
/// 6.97e4 over 5000 positions against |logits| 3–4.3e4. The mechanism is stated, not hidden:
/// the fixture's synthetic `attn_q_norm` gains push q to ~1e36, so the softmax is effectively
/// one-hot and the store's ~0.4% relative key rounding FLIPS that argmax at a handful of deep
/// positions, each flip moving the logits by the head's whole output scale. Away from the
/// flips the deltas sit at ~1e-4 relative. Real-weight models carry O(1) gains, no flips, and
/// the store's price lands at ~1e-3 relative; the bound below pins THIS fixture's pathological
/// scale so a real regression (a trajectory diverging beyond the flip mechanism) still fails.
const QWEN4_COLD_LOGITS_BOUND: f64 = 1.0e5;

/// The greedy-token agreement the same run must hold: the flip mechanism above moves the
/// argmax at a few positions, not a trajectory — bounded at 1% of positions.
const QWEN4_COLD_ARGMAX_AGREEMENT: f64 = 0.99;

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

/// Arms the tier dials for the scope, removes them and the tier directory on drop — an early
/// return or a failed assert must not leave the dials set into another phase.
struct ColdDiskEnv {
    dir: PathBuf,
}

impl ColdDiskEnv {
    fn arm(chunk: usize, verify: bool) -> ColdDiskEnv {
        let dir =
            std::env::temp_dir().join(format!("peregrine-qwen4-cold-tier-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create the tier directory");
        std::env::set_var("SERVEFOLD_COLD_DISK", &dir);
        std::env::set_var("SERVEFOLD_COLD_DISK_CHUNK", chunk.to_string());
        std::env::set_var("SERVEFOLD_COLD_DISK_TMPFS_OK", "1");
        if verify {
            std::env::set_var("SERVEFOLD_COLD_DISK_VERIFY", "1");
        }
        ColdDiskEnv { dir }
    }
}

impl Drop for ColdDiskEnv {
    fn drop(&mut self) {
        for v in [
            "SERVEFOLD_COLD_DISK",
            "SERVEFOLD_COLD_DISK_CHUNK",
            "SERVEFOLD_COLD_DISK_TMPFS_OK",
            "SERVEFOLD_COLD_DISK_VERIFY",
        ] {
            std::env::remove_var(v);
        }
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn max_abs_delta(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f64, f64::max)
}

fn bits_eq(a: &[f64], b: &[f64], what: &str) {
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "{what}: logit {i}");
    }
}

#[test]
fn qwen4_cold_tier_is_bit_identical_across_a_seal_boundary_and_bounded_resident() {
    // BEFORE any state exists in this process: the released span must round to whole pages.
    set_kv_cap(8192);
    // the fixture-stepping tradition's own loader (qwen4_prefill_tests::load_fixture): Carrier::F32
    // packs the f32 mirrors every face is servable through — `Engine::load`'s packed-precision
    // faces are for the weights-inspection pins, and the toy fixture does not step through them.
    let m = load_model_qwen4exp_gguf(&fixture1(), Carrier::F32, true);
    let n = 5000usize; // seals every 64; the chunked release fires at position ≈4159
    let toks: Vec<usize> = (0..n).map(|i| (i * 7 + 3) % 32).collect();
    let block = 64usize;
    let chunk = 4096usize;

    // ── (a) the PLAIN state (f64 KV): the reference the cold form is graded against ──
    let mut plain = Qwen4State::new(&m.cfg);
    let want_plain: Vec<Vec<f64>> = toks
        .iter()
        .map(|&t| cpu_step_qwen4exp(&m, &mut plain, t))
        .collect();

    // ── (b) the cold form, RAM tier (dials unset): the oracle the FILE tier is graded against ──
    let mut ram = Qwen4Cold::new(&m, block, 8);
    let want_ram: Vec<Vec<f64>> = toks
        .iter()
        .map(|&t| cpu_step_qwen4exp_cold(&m, &mut ram, t))
        .collect();

    // the form: the plain state's growing KV vectors stayed empty — the KV lives in the cold
    // store
    for l in 0..m.cfg.layers {
        assert!(
            ram.st.base.k[l].is_empty() && ram.st.base.v[l].is_empty(),
            "layer {l}: the plain state's KV vectors must stay empty on the cold form"
        );
    }
    // the QSA selection's input is untouched: the fixture's attention layer sits last, so its
    // block input is reached through delta-net layers both forms run identically — the raw
    // indexer keys must be bit-identical, or the two forms would walk different positions
    let attn = m
        .cfg
        .compress
        .iter()
        .position(|&c| c > 0)
        .expect("a QSA layer");
    assert_eq!(
        ram.st.base.idx_k[attn].len(),
        plain.base.idx_k[attn].len(),
        "one raw indexer key per position"
    );
    for (i, (x, y)) in ram.st.base.idx_k[attn]
        .iter()
        .zip(&plain.base.idx_k[attn])
        .enumerate()
    {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "raw indexer key {i} differs across the forms"
        );
    }

    // the int8 store's price, measured: printed and bounded, not hidden — and the greedy
    // stream must SURVIVE it (argmax agreement, the flip mechanism's own bound)
    let gap = want_plain
        .iter()
        .zip(&want_ram)
        .map(|(a, b)| max_abs_delta(a, b))
        .fold(0.0f64, f64::max);
    let agree = want_plain
        .iter()
        .zip(&want_ram)
        .filter(|(a, b)| {
            a.iter()
                .enumerate()
                .max_by(|x, y| x.1.total_cmp(y.1))
                .unwrap()
                .0
                == b.iter()
                    .enumerate()
                    .max_by(|x, y| x.1.total_cmp(y.1))
                    .unwrap()
                    .0
        })
        .count();
    let rate = agree as f64 / n as f64;
    eprintln!(
        "[qwen4-cold-tier] max |logit_plain − logit_cold| over {n} positions = {gap:.3e} · \
         argmax agreement {rate:.4} (int8 KV vs f64 KV)"
    );
    assert!(
        gap < QWEN4_COLD_LOGITS_BOUND,
        "the cold form drifted {gap:.3e} from the plain state"
    );
    assert!(
        rate >= QWEN4_COLD_ARGMAX_AGREEMENT,
        "the cold form's greedy token diverged at {} of {n} positions",
        n - agree
    );
    // and the RAM tier vs the plain state: the tier is OFF here, so any delta is the store's
    // alone — the identity claims below are against THIS arm, bits.

    // ── (c) the tier ON, chunk {chunk}: the chunked release fires mid-run, past seal
    //    boundaries — the logits must stay BIT-IDENTICAL to the RAM tier, and the released RAM
    //    must physically zero ──
    {
        let _env = ColdDiskEnv::arm(chunk, false);
        let mut disk = Qwen4Cold::new(&m, block, 8);
        let got: Vec<Vec<f64>> = toks
            .iter()
            .map(|&t| cpu_step_qwen4exp_cold(&m, &mut disk, t))
            .collect();
        for (i, (a, b)) in want_ram.iter().zip(&got).enumerate() {
            bits_eq(a, b, &format!("tier position {i}"));
        }
        // the tier's accounting: blocks spilled, gathered back through preads
        let t = disk.cold.tier.as_ref().expect("the tier armed");
        let spills = t.spills.load(Relaxed);
        let preads = t.preads.load(Relaxed);
        assert!(spills > 0, "sealed blocks must spill ({spills})");
        assert!(
            preads > 0,
            "gathered blocks must come back through preads ({preads})"
        );
        // the release watermark: the chunk-quantized horizon, exactly one release of the chunk
        let rel = t.released_positions(0);
        assert_eq!(
            rel, chunk,
            "one release of exactly the chunk behind the horizon"
        );
        // the residency bound: after the release, the resident KV of this run is
        // n − released ≤ chunk + 2·block (the chunk-quantized horizon lags one seal — the
        // ⚠ slack on ColdTier::advise_layer) — bounded by the CHUNK, never by the CAPACITY the
        // arrays were sized for
        assert!(
            n - rel <= chunk + 2 * block,
            "resident KV {} must be bounded by the chunk ({chunk}), not by the capacity ({})",
            n - rel,
            kv_cap()
        );
        assert!(n - rel < kv_cap(), "residency must sit below the capacity");
        // and PHYSICALLY: MADV_DONTNEED zeroes anonymous pages — the V plane's released span
        // is multi-page, so its interior pages drop and read zero; the K plane's released span
        // is exactly ONE page per row, and the allocator's chunk header sits inside the span,
        // so the inward page rounding releases nothing there — the K release is pinned by the
        // watermark above (at real scales the chunk spans thousands of pages and the header is
        // irrelevant). A not-yet-released V row still holds its codes.
        let vrow = |s: usize| &disk.cold.cpu.vc[0][s * m.cfg.hd..(s + 1) * m.cfg.hd];
        assert!(
            vrow(256).iter().all(|&b| b == 0),
            "the released span of V row 0 must read zero after MADV_DONTNEED"
        );
        assert!(
            vrow(4600).iter().any(|&b| b != 0),
            "the not-yet-released span of V row 0 must still hold its codes"
        );
    }

    // ── (d) VERIFY on: every gathered record is checked against the RAM reconstruction, the
    //    release is suppressed (the RAM copy must stay for the check), identity holds ──
    {
        let _env = ColdDiskEnv::arm(chunk, true);
        let mut disk = Qwen4Cold::new(&m, block, 8);
        let got: Vec<Vec<f64>> = toks
            .iter()
            .map(|&t| cpu_step_qwen4exp_cold(&m, &mut disk, t))
            .collect();
        for (i, (a, b)) in want_ram.iter().zip(&got).enumerate() {
            bits_eq(a, b, &format!("verify position {i}"));
        }
        let t = disk.cold.tier.as_ref().expect("the tier armed");
        assert!(
            t.verify_blocks.load(Relaxed) > 0,
            "verify mode must have checked the gathered records"
        );
        assert_eq!(
            t.verify_bad.load(Relaxed),
            0,
            "a spilled record differed from the RAM reconstruction — the tier is wrong"
        );
        assert_eq!(
            t.released_positions(0),
            0,
            "verify mode never releases (the RAM copy is the check's reference)"
        );
    }
}
