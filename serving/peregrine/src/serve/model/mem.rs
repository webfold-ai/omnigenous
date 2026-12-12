//! `SERVEFOLD_MEM=1` — the resident-memory accounting (RSS, VmHWM, one row per weight face).

use super::*;

use std::sync::atomic::Ordering::Relaxed;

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

/// This process's cgroup page-cache charge (cgroup v2 `memory.stat` `file`): the bytes read
/// into heap that the kernel also holds for the file — the load transient RSS cannot see and
/// `VmHWM` does not move with. `None` off Linux cgroup v2. `pub(crate)`: the tier-load pin
/// test measures the same counter around its load.
pub(crate) fn cgroup_file_cache_bytes() -> Option<usize> {
    let cgroup = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    let path = cgroup
        .lines()
        .find_map(|l| l.strip_prefix("0::"))?
        .trim()
        .to_string();
    let stat = std::fs::read_to_string(format!("/sys/fs/cgroup{path}/memory.stat")).ok()?;
    stat.lines()
        .find(|l| l.starts_with("file "))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|v| v.parse::<usize>().ok())
}

/// **Incremental resident-byte accounting for a load in progress.** The same faces [`mem_report`]
/// totals, bucketed per family as the loader fills them, so a load reports what it holds WHILE it
/// holds it — including one that dies part-way (the 35B Q4_K_XL run reached block 32 of 40 at
/// 18.1 GB RSS and reported no split; this is the instrument that would have). `proj` reads the
/// projection's own [`Proj::face_bytes`] — measured, not estimated; `f32s` prices a norm or small
/// dense vec at 4 B per element; `raw` counts bytes already resident. Always-on: it is a few
/// `usize` adds per packed tensor and prints only on the loader's own progress cadence.
pub struct LoadResidency {
    label: &'static str,
    fam: Vec<(&'static str, usize)>,
}

impl LoadResidency {
    pub fn new(label: &'static str) -> Self {
        Self {
            label,
            fam: Vec::new(),
        }
    }

    fn bucket(&mut self, name: &'static str, b: usize) {
        if let Some(f) = self.fam.iter_mut().find(|(n, _)| *n == name) {
            f.1 += b;
        } else {
            self.fam.push((name, b));
        }
    }

    /// Add every face of one packed projection.
    pub fn proj(&mut self, name: &'static str, p: &Proj) {
        self.bucket(name, p.face_bytes().iter().map(|(_, b)| *b).sum());
    }

    /// Add `n` f32 elements (norms, conv states, small dense vecs).
    pub fn f32s(&mut self, name: &'static str, n: usize) {
        self.bucket(name, n * 4);
    }

    /// Add raw resident bytes (the embedding's checkpoint-row copy).
    pub fn raw(&mut self, name: &'static str, b: usize) {
        self.bucket(name, b);
    }

    /// Bytes bucketed so far.
    pub fn total(&self) -> usize {
        self.fam.iter().map(|(_, b)| *b).sum()
    }

    /// One progress line: `[label] <msg> · <total> B resident`.
    pub fn progress(&self, msg: &str) {
        eprintln!("[{}] {msg} · {} B resident", self.label, self.total());
    }

    /// Finish: one line per family, largest first, then the total.
    pub fn finish(&self) {
        let mut fam = self.fam.clone();
        fam.sort_by_key(|x| std::cmp::Reverse(x.1));
        for (n, b) in &fam {
            eprintln!("[{}] {n:<16} {b:>10} B", self.label);
        }
        eprintln!(
            "[{}] total resident {} B ({:.2} GiB)",
            self.label,
            self.total(),
            self.total() as f64 / (1 << 30) as f64
        );
    }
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
        if let Some(hc) = &l.hc {
            for m in [&hc.attn, &hc.ffn] {
                add(&m.up);
                add(&m.down_inject);
            }
        }
        if let Some(ix) = &l.idx {
            add(&ix.q);
            add(&ix.k);
        }
        if let Some(pl) = &l.ple {
            add(&pl.key);
            add(&pl.value);
        }
        if let Some(d) = &l.dn {
            for p in [&d.qkv, &d.z, &d.beta, &d.alpha, &d.out] {
                add(p);
            }
        }
        norms += (l.ln1.len() + l.ln2.len() + l.qa_ln.len() + l.kva_ln.len()) * 4;
        norms += l.qkv_bias.as_ref().map_or(0, |b| b.len() * 4);
        norms += l.q_norm.as_ref().map_or(0, |b| b.len() * 4)
            + l.k_norm.as_ref().map_or(0, |b| b.len() * 4);
        if let Some(hc) = &l.hc {
            norms += (hc.attn.norm.len() + hc.ffn.norm.len()) * 4;
        }
        if let Some(ix) = &l.idx {
            norms += (ix.q_norm.len() + ix.k_norm.len()) * 4;
        }
        if let Some(pl) = &l.ple {
            norms += (pl.norm_key.len() + pl.norm_query.len() + pl.norm_conv.len()) * 4;
            norms += pl.conv1d.len() * 4;
        }
    }
    add(&m.embed);
    if let Some(lm) = &m.lm {
        add(lm);
    }
    norms += m.final_norm.len() * 4;
    if let Some(h) = &m.head_hc {
        add(&h.up);
        add(&h.down_inject);
        norms += h.norm.len() * 4;
    }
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
    // THE NATIVE ROWS (`SERVEFOLD_ROWS`): one line naming the row family the fetch packed
    // into the native face and the row-dot format the dispatch serves it with, so a receipt
    // can show both. No native face → no line, and the report stays byte-identical to the
    // pre-rows one.
    let mut families: Vec<&'static str> = Vec::new();
    let mut note_native = |p: &Proj| {
        if !p.rown.is_empty() {
            let name = crate::serve::gguf::ggml_type_name(p.rown_ty);
            if !families.contains(&name) {
                families.push(name);
            }
        }
    };
    for l in &m.layers {
        note_native(&l.gateup);
        note_native(&l.down);
        for slot in &l.experts {
            if let Some(w) = slot.resident() {
                note_native(&w.gateup);
                note_native(&w.down);
            }
        }
    }
    if !families.is_empty() {
        eprintln!(
            "  {:<16} {} rows served {}",
            "native rows",
            families.join(", "),
            super::matvec::rows_format_name()
        );
    }
    // THE MOE TIER FACE (`SERVEFOLD_MOE_TIERS`): resident bytes and expert counts per storage
    // tier, then the fetch cost the tier moved. Gate off → no lines, so the report is
    // byte-identical to the pre-tiers one. Resident bytes here are FACE bytes (what is actually
    // held), not the plan bytes the caps are denominated in — see `tiers.rs`'s accountancy note.
    let tiered: Vec<&std::sync::Arc<TierTable>> =
        m.layers.iter().filter_map(|l| l.tiers.as_ref()).collect();
    if !tiered.is_empty() {
        let mut counts = [0usize; 3];
        let mut resident = [0usize; 3];
        for l in &m.layers {
            if let Some(t) = &l.tiers {
                for (e, slot) in l.experts.iter().enumerate() {
                    let tier = usize::from(t.tier[e]);
                    counts[tier] += 1;
                    if let Some(w) = slot.resident() {
                        let face = |p: &Proj| p.face_bytes().iter().map(|(_, b)| *b).sum::<usize>();
                        resident[tier] += face(&w.gateup) + face(&w.down);
                    }
                }
            }
        }
        let cache: u64 = tiered.iter().map(|t| t.cache_bytes()).sum();
        let entries: usize = tiered.iter().map(|t| t.cache_entries()).sum();
        eprintln!(
            "  {:<16} tier0 {} experts {:>9.3} GB · tier1 {} experts {:>9.3} GB · tier2 {} experts {:>9.3} GB ({} of {} layers tiered)",
            "moe-tiers",
            counts[0],
            gb(resident[0]),
            counts[1],
            gb(resident[1]),
            counts[2],
            gb(resident[2]),
            tiered.len(),
            m.layers.len()
        );
        eprintln!(
            "  {:<16} {} uses of non-resident experts ({} disk fetches, {} cache hits, {} evictions), {:.3} GB fetched; LRU {} experts {:.3} GB",
            "moe-fetch",
            TIER_FETCHES.load(Relaxed),
            TIER_FETCH_MISSES.load(Relaxed),
            TIER_CACHE_HITS.load(Relaxed),
            TIER_EVICTIONS.load(Relaxed),
            gb(TIER_FETCH_BYTES.load(Relaxed) as usize),
            entries,
            gb(cache as usize)
        );
        // THE PREFETCH BILL: settle whatever the last token left outstanding (a run's normal
        // end has nothing — every layer settles its own demand pass), then the split the
        // prefetch counts apart from the demand path.
        for t in &tiered {
            t.settle_prefetch_wasted();
        }
        let (demand, reads, hits, wasted, uses, cache_hits) = tier_bill_numbers();
        let rate = if uses > 0 {
            100.0 * cache_hits as f64 / uses as f64
        } else {
            0.0
        };
        eprintln!(
            "  {:<16} demand {demand} · prefetch {reads} · prefetch-hit {hits} · prefetch-wasted {wasted} · demand-cache-hit {rate:.1}%",
            "moe-prefetch",
        );
    }
    // THE JOINT PLACEMENT (`SERVEFOLD_VRAM_POOL` + `SERVEFOLD_VRAM_POOL_PROFILE`): per layer
    // the statically placed count, the dynamic count and the tier-1 count, then the token
    // bill — pool hits, pool misses served from the host-resident tier, pool misses read from
    // the drive, three numbers apart. Nothing prints without a placement: without the profile
    // variable the pool is today's, and this report is today's.
    #[cfg(feature = "gpu")]
    if let Some((layers, hits, tier1, drive)) = crate::serve::gpu_pool::pool_joint_report() {
        if layers.iter().any(|&(s, _)| s > 0) {
            for (l, &(s, d)) in layers.iter().enumerate() {
                let tier1_count = match &m.layers[l].tiers {
                    Some(t) => t.tier.iter().filter(|&&tier| tier == 1).count(),
                    // no tier table: every routed expert is host-resident
                    None => m.layers[l].resident_experts().len(),
                };
                eprintln!(
                    "  {:<16} layer {l}: static {s} · dynamic {d} · tier1 {tier1_count}",
                    "moe-pool",
                );
            }
            eprintln!(
                "  {:<16} pool hits {hits} · misses from tier1 {tier1} · misses from drive {drive}",
                "moe-pool-bill",
            );
        }
    }
    eprintln!("  {:<16} {:>9.3} GB   RSS now", "RSS", gb(rss));
    eprintln!("  {:<16} {:>9.3} GB   VmHWM (load peak)", "PEAK", gb(hwm));
    // THE LOAD'S PAGE-CACHE CHARGE (cgroup v2 `memory.stat` `file`): the raw slab bytes a MoE
    // load preads stay cached in the kernel beside the packed faces — charged to the server's
    // cgroup, invisible to RSS, and the reason a 64-experts-a-layer load wedged a 14 GB
    // desktop (9 Dec: the scope's charge peaked 1.6 GB over a 1.32 GiB resident total on the
    // fixture, and the cache STAYED after exit). The LOAD's reads release (`gguf::read_at`);
    // the serving fetch path keeps the cache by measurement (a warm re-fetch is 1.35 ms
    // against 3.7 ms with a release), so past the load this row grows with fetched experts
    // and the bound is the scope's, not this process's.
    match cgroup_file_cache_bytes() {
        Some(charge) => eprintln!(
            "  {:<16} {:>9.3} GB   (cgroup page cache; raw reads not yet released)",
            "file-cache",
            gb(charge)
        ),
        None => eprintln!(
            "  {:<16} {:>9}   (no cgroup v2 memory.stat found)",
            "file-cache", "n/a"
        ),
    }
    eprintln!(
        "  {:<16} {:>9.3} GB   RSS − weights − 1 KV",
        "residual",
        gb(rss
            .saturating_sub(wtot)
            .saturating_sub(kv_per_tok * kv_cap()))
    );
}
