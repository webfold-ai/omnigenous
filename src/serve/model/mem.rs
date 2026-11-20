//! `SERVEFOLD_MEM=1` — the resident-memory accounting (RSS, VmHWM, one row per weight face).

use super::*;

/// Resident set size of THIS process, in bytes — `/proc/self/statm` field 2 × page size. Zero on a
/// platform without procfs.
pub fn rss_bytes() -> usize {
    std::fs::read_to_string("/proc/self/statm")
        .ok()
        .and_then(|s| {
            s.split(' ')
                .nth(1)
                .and_then(|f| f.trim().parse::<usize>().ok())
        })
        .map_or(0, |pages| pages * 4096)
}

/// Peak RSS ever reached by this process (`VmHWM`), in bytes — the load-peak number, which a sample
/// of `rss_bytes` after the fact cannot see. Zero when unavailable.
pub fn peak_rss_bytes() -> usize {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines().find(|l| l.starts_with("VmHWM:")).and_then(|l| {
                l.split_whitespace()
                    .nth(1)
                    .and_then(|v| v.parse::<usize>().ok())
            })
        })
        .map_or(0, |kb| kb * 1024)
}

/// **`SERVEFOLD_MEM=1` — the resident-memory breakdown that has to ADD UP.** Prints one line per
/// weight FACE (summed over every `Proj` in the model), the KV allocation `kv_cap()` implies, RSS and
/// peak RSS — so "the process is at N GB" becomes an accounting instead of an inference. Read-only:
/// it walks the model and reads procfs, computes nothing the forward uses, and returns `()` — so with
/// the var unset nothing runs at all (D3's standing null by construction).
///
/// The residual (RSS minus the named terms) is printed as its own row rather than hidden: an
/// unexplained residual is the finding, and a breakdown whose rows sum to less than RSS while
/// claiming to be complete is the failure this is built to refuse.
pub fn mem_report(m: &Model, label: &str) {
    if std::env::var_os("SERVEFOLD_MEM").is_none() {
        return;
    }
    // The face totals are a COUNT face, so they are `Table::add`/`count` and not a `Vec` scanned with
    // `.find()` — the longhand form did a linear scan per (Proj, face), i.e. ~2 400 of them at 0.5B
    // (98 projections × 12 faces) and 8× that at 8B. `AGENTS.md` § *The rule*: "counter / accumulate →
    // `Table::add` / `count`". Load-time only, so this is a correctness-of-idiom fix, not a hot path.
    let mut faces: apeiron::map::hashtrinity::Table<&'static str, i64> =
        apeiron::map::hashtrinity::Table::new();
    let mut add = |p: &Proj| {
        for (n, b) in p.face_bytes() {
            faces.add(n, b as i64);
        }
    };
    let mut norms = 0usize;
    for l in &m.layers {
        for p in [
            &l.qkv, &l.o, &l.gateup, &l.down, &l.qa, &l.qb, &l.kva, &l.kvb,
        ] {
            add(p);
        }
        norms += (l.ln1.len() + l.ln2.len() + l.qa_ln.len() + l.kva_ln.len()) * 4;
        norms += l.qkv_bias.as_ref().map_or(0, |b| b.len() * 4);
        norms += l.q_norm.as_ref().map_or(0, |b| b.len() * 4)
            + l.k_norm.as_ref().map_or(0, |b| b.len() * 4);
    }
    add(&m.embed);
    if let Some(lm) = &m.lm {
        add(lm);
    }
    norms += m.final_norm.len() * 4;
    let c = &m.cfg;
    let kv_per_tok = c.layers * (c.nkv * c.hd * 2 + c.nkv * 4 * 2);
    let gb = |b: usize| b as f64 / 1e9;
    // Report in the order [`Proj::face_bytes`] NAMES the faces — a table's iteration order is its
    // probe order, and an accounting whose rows move between runs is one nobody can diff.
    let order = Proj::empty().face_bytes();
    let wtot: usize = order
        .iter()
        .map(|(n, _)| faces.count(n) as usize)
        .sum::<usize>()
        + norms;
    let (rss, hwm) = (rss_bytes(), peak_rss_bytes());
    eprintln!("── SERVEFOLD_MEM [{label}] ─────────────────────────────");
    for (n, _) in order.iter().filter(|(n, _)| faces.count(n) > 0) {
        eprintln!("  {n:<16} {:>9.3} GB", gb(faces.count(n) as usize));
    }
    if norms > 0 {
        eprintln!("  {:<16} {:>9.3} GB", "norms+biases", gb(norms));
    }
    eprintln!(
        "  {:<16} {:>9.3} GB   (weights, resident)",
        "= WEIGHTS",
        gb(wtot)
    );
    eprintln!(
        "  {:<16} {:>9.3} GB   ({} B/tok × kv_cap {})",
        "one CpuState KV",
        gb(kv_per_tok * kv_cap()),
        kv_per_tok,
        kv_cap()
    );
    eprintln!("  {:<16} {:>9.3} GB   RSS now", "RSS", gb(rss));
    eprintln!("  {:<16} {:>9.3} GB   VmHWM (load peak)", "PEAK", gb(hwm));
    eprintln!(
        "  {:<16} {:>9.3} GB   RSS − weights − 1 KV",
        "residual",
        gb(rss
            .saturating_sub(wtot)
            .saturating_sub(kv_per_tok * kv_cap()))
    );
}
