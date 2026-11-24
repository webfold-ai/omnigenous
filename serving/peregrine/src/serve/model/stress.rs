//! Fast reproducers for the parallel-matvec heap corruption — instant `m`-invariant checks.

use super::*;

/// FAST reproducer + INSTANT corruption detector for the parallel-matvec heap corruption. Hammers ONLY
/// the pool-dispatched matvecs (no attention/KV/MLP/rope — the full forward's other 95%) in a tight loop
/// at the current pool width, and checks every packed weight's `m`-INVARIANT (`dfr.len() == m·(k/32)`)
/// after each iteration. A wild write that inflates some weight's `m` is caught the INSTANT it lands —
/// with the iteration, victim weight, and its address — instead of surfacing as a downstream matvec
/// bounds panic minutes into an 8000-token forward. `HASHTRINITY_POOL_WIDTH=12` reproduces, `=6` doesn't.
pub fn stress_matvecs(m: &Model, iters: u64) {
    let mut s = 0x1234_5678_9abc_def0u64;
    let mut rnd = |n: usize| -> Vec<f64> {
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
            })
            .collect()
    };
    let check = |it: u64| {
        for (l, lw) in m.layers.iter().enumerate() {
            for (nm, w) in [
                ("qkv", &lw.qkv),
                ("o", &lw.o),
                ("gateup", &lw.gateup),
                ("down", &lw.down),
            ] {
                if !w.dfr.is_empty() && w.dfr.len() != w.m * (w.k / 32) {
                    panic!(
                        "CORRUPT iter={it} L{l} {nm}: m={} k={} dfr.len={} expected={} &m={:p}",
                        w.m,
                        w.k,
                        w.dfr.len(),
                        w.dfr.len() / (w.k / 32),
                        &w.m
                    );
                }
            }
        }
    };
    let t0 = std::time::Instant::now();
    let mut dispatches = 0u64;
    for it in 0..iters {
        for lw in &m.layers {
            for w in [&lw.qkv, &lw.o, &lw.gateup, &lw.down] {
                let x = rnd(w.k);
                std::hint::black_box(cpu_matvec(w, &x));
                dispatches += 1;
            }
        }
        check(it);
        if it % 200 == 0 {
            eprintln!(
                "stress iter {it}: {dispatches} dispatches CLEAN ({:.0}k dispatch/s)",
                dispatches as f64 / t0.elapsed().as_secs_f64() / 1e3
            );
        }
    }
    eprintln!("stress: {iters} iters, {dispatches} dispatches, NO corruption");
}

/// FAST reproducer for the FULL-forward path (matvec + ATTENTION over a long KV + MLP). The matvec-only
/// stress is clean at 12M dispatches, so the corruption needs the attention read over ctx≥~6000 — this
/// pre-fills the KV to `fill_pos` with random int8 (bypassing the slow sequential prefill), then loops
/// `cpu_hidden` at that depth, checking the weight `m`-invariant after each call. Reproduces the crash in
/// ~seconds-per-hit with INSTANT detection instead of a 3-min forward. `HASHTRINITY_POOL_WIDTH=12` triggers.
pub fn stress_hidden(m: &Model, fill_pos: usize, iters: u64) {
    set_kv_cap(fill_pos + 64);
    let c = &m.cfg;
    let mut st = CpuState::new(c);
    let mut s = 0xdead_beef_cafe_babeu64;
    let mut rnd = |n: usize| -> Vec<f64> {
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
            })
            .collect()
    };
    // pre-fill the KV 0..fill_pos with random keys/values (fast; skips the sequential forward)
    for l in 0..c.layers {
        for pos in 0..fill_pos {
            for hh in 0..c.nkv {
                let (kh, vh) = (rnd(c.hd), rnd(c.hd));
                st.kv_write(l, pos, hh, c.hd, c.nkv, &kh, &vh);
            }
        }
    }
    let check = |it: u64| {
        for (l, lw) in m.layers.iter().enumerate() {
            for (nm, w) in [
                ("qkv", &lw.qkv),
                ("o", &lw.o),
                ("gateup", &lw.gateup),
                ("down", &lw.down),
            ] {
                if !w.dfr.is_empty() && w.dfr.len() != w.m * (w.k / 32) {
                    panic!(
                        "CORRUPT iter={it} L{l} {nm}: m={} k={} dfr.len={} expected={} &m={:p}",
                        w.m,
                        w.k,
                        w.dfr.len(),
                        w.dfr.len() / (w.k / 32),
                        &w.m
                    );
                }
            }
        }
    };
    let t0 = std::time::Instant::now();
    for it in 0..iters {
        // cpu_step = cpu_hidden + apply_lm (the m=vocab lm-head matvec — the big one the matvec/hidden
        // stresses skipped). This is the exact op cold_kv's FULL pass runs per token.
        std::hint::black_box(cpu_step(m, &mut st, fill_pos - 1, (it as usize) % c.vocab));
        check(it);
        if it % 100 == 0 {
            eprintln!(
                "stress_hidden iter {it} (len {fill_pos}) CLEAN ({:.0} step/s)",
                it as f64 / t0.elapsed().as_secs_f64()
            );
        }
    }
    eprintln!("stress_hidden: {iters} iters at len {fill_pos}, NO corruption");
}

/// The FAITHFUL fast reproducer: a real SEQUENTIAL forward (pos 0..len, growing KV — the exact pattern
/// cold_kv's FULL pass runs) but with the weight `m`-INVARIANT checked after EVERY position. It names the
/// exact `(pass, pos)` where a wild write first lands — the info a raw cold_kv crash never gives. The
/// fixed-position stresses stay clean, so the trigger is the growing-KV / varying-length walk this does.
pub fn stress_seq(m: &Model, len: usize, passes: u64) {
    set_kv_cap(len + 64);
    let c = &m.cfg;
    let check = |pass: u64, pos: usize| {
        for (l, lw) in m.layers.iter().enumerate() {
            for (nm, w) in [
                ("qkv", &lw.qkv),
                ("o", &lw.o),
                ("gateup", &lw.gateup),
                ("down", &lw.down),
            ] {
                if !w.dfr.is_empty() && w.dfr.len() != w.m * (w.k / 32) {
                    panic!("CORRUPT pass={pass} pos={pos} L{l} {nm}: m={} k={} dfr.len={} expected={} &m={:p}", w.m, w.k, w.dfr.len(), w.dfr.len() / (w.k / 32), &w.m);
                }
            }
        }
    };
    for pass in 0..passes {
        let mut st = CpuState::new(c);
        let t0 = std::time::Instant::now();
        for pos in 0..len {
            std::hint::black_box(cpu_step(m, &mut st, pos, pos % c.vocab));
            check(pass, pos);
            if pos % 1000 == 0 {
                eprintln!(
                    "  pass {pass} pos {pos} CLEAN ({:.0} step/s)",
                    pos as f64 / t0.elapsed().as_secs_f64().max(1e-6)
                );
            }
        }
        eprintln!("pass {pass}: full len-{len} forward CLEAN");
    }
    eprintln!("stress_seq: {passes} passes at len {len}, NO corruption");
}
