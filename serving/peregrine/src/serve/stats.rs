//! **THE METERS.** Every attribution counter `bedrock::serve` publishes, in one place: the
//! router's, the vote lane's, the boost lane's, the gather's provenance, the walker's phase
//! profile, the look loop's, the decode clock, the cold-gather accounting and the D1 trigger's.
//!
//! They are collected here because they answer ONE question — *did the mechanism fire?* — and
//! `STATE.md` § DISCIPLINE's first line ("a silent no-op reports a number") is why every lane in
//! this module ships one.

use std::sync::atomic::{AtomicU64, Ordering};

/// The gather provenance record: candidate positions considered and the ranges read.
type GatherLog = (Vec<usize>, Vec<(usize, usize)>);

/// Attribution counters for the routed far-recall vote, so a NULL result can be told apart from a
/// vote that never fired. `[0]` = boundaries the router saw, `[1]` = boundaries where the top1−top2
/// gate opened, `[2]` = votes returned by the substrate, `[3]` = votes actually added to a logit.
/// A suite that scores bit-identically with the tier on and off means something different at
/// `[1] = 0` (the model was always confident) than at `[2] = 0` (nothing to retrieve).
/// Tokens compared at the track junction to confirm a carried session really EXTENDS its history.
pub(crate) const JUNCTION: usize = 64;

pub static RECALL_STATS: [AtomicU64; 4] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

/// Read and reset the router's attribution counters.
pub fn recall_stats() -> [u64; 4] {
    std::array::from_fn(|i| RECALL_STATS[i].load(Ordering::Relaxed))
}

/// Attribution counters for the `κ ≠ id` VOTE lane (`GenParams::vote_lane`), same four slots and same
/// reason as [`RECALL_STATS`]: `[0]` boundaries seen, `[1]` boundaries where the lane returned any
/// vote at all, `[2]` votes clearing the `vote_agree` coverage gate, `[3]` votes actually added to a
/// logit.
///
/// This is not optional bookkeeping. `resonance_fold` opens `let Some(se) = … else { return }` with
/// `spectral` built only from `SERVEFOLD_SPECTRAL`, which the session harness never set — so an arm
/// ran for weeks with NO far read and printed results, and only an argmax gate on a different path
/// ever caught the same class of bug. Without these, "the lane fired and found nothing" and "the lane
/// never fired" are the same output.
pub static RESONANCE_STATS: [AtomicU64; 4] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

/// Read the vote lane's attribution counters.
pub fn resonance_stats() -> [u64; 4] {
    std::array::from_fn(|i| RESONANCE_STATS[i].load(Ordering::Relaxed))
}

/// Attribution counters for **the BOOST lane** — [`Engine::spinor_mix`] on the carried decode path
/// (`SERVEFOLD_SPINOR_BIAS`). `[0]` decode steps where the lane was consulted, `[1]` steps where the
/// carried read was non-empty and the mix actually ran, `[2]` steps where the mix MOVED the argmax
/// off the base model's pick, `[3]` continuations summed over the reads consulted.
///
/// `[2]` is the one that matters and it is why this array exists rather than a boolean: a superposed
/// read mixed at `α` into a peaked base distribution can be arithmetically present and behaviourally
/// absent, and `STATE.md` § DISCIPLINE's first line ("a silent no-op reports a number") has already
/// cost this repo two arms. An A/B whose `[2]` is 0 is not a result about retrieval; it is a result
/// about `α`.
pub static SPINOR_STATS: [AtomicU64; 4] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

/// Read the boost lane's attribution counters.
pub fn spinor_stats() -> [u64; 4] {
    std::array::from_fn(|i| SPINOR_STATS[i].load(Ordering::Relaxed))
}

/// **Gather PROVENANCE — how much of what the walker hands back is the model's own prior output.**
/// `[0]` span tokens returned by a gather, `[1]` of those, self-authored; `[2]` tokens absorbed into
/// the substrate, `[3]` of those, marked self at fold time.
///
/// `[4]` = emitted tokens the queue could NOT locate in the absorbed head and dropped.
///
/// `[5]` = tokens re-folded into the substrate by a PREFILL `route_recall`, `[6]` = of those, the ones
/// the session itself wrote. `[6]` is the MISMARK meter: every one of those positions used to enter
/// the store as read text, because the prefill site passed a constant `mine = false` while the window
/// it was folding is the re-rendered transcript — the model's own replies included, once per turn
/// they survive in it. It keeps counting under the null control (`SERVEFOLD_SELFVOTE=allow`), so both
/// sides of the A/B print the same meter and "the lane is off" is distinguishable from "the marking
/// never fired".
///
/// `[2]`/`[3]`/`[4]` are not decoration: they separate "no self text was gathered" from "the marking
/// never fired", which is `RESONANCE_STATS`' own lesson (a silent no-op still prints a number). In a
/// chat transcript `[3]/[2]` is roughly the assistant's share of the conversation; a collapse toward
/// 0, or a large `[4]`, means the marking is not covering what it claims and `[1]` is optimistic.
pub static GATHER_STATS: [AtomicU64; 7] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

/// Read the gather's provenance counters.
pub fn gather_stats() -> [u64; 7] {
    std::array::from_fn(|i| GATHER_STATS[i].load(Ordering::Relaxed))
}

/// **THE DEVICE KV SEEDS** — every re-upload of already-folded KV to the device, the cost of an
/// owner switch on the shared prefill stack and of the decode bridge's window seed. `[0]` stack
/// `seed_kv` calls · `[1]` Σ pos0 (positions whose KV was re-laid) · `[2]` Σ ns · `[3]` decode
/// `seed_kv` calls · `[4]` Σ n · `[5]` Σ ns. Exists because the stack's seed uploads full-`tmax`
/// buffers whatever `pos0` is, so "the seed is O(context)" was an inference and this makes it a
/// measurement.
pub static SEED_STATS: [AtomicU64; 6] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

/// Snapshot [`SEED_STATS`].
pub fn seed_stats() -> [u64; 6] {
    std::array::from_fn(|i| SEED_STATS[i].load(Ordering::Relaxed))
}

/// **`WALK_PROFILE=1` — WHERE THE WALKER'S SECONDS GO.** Cumulative NANOSECONDS, one slot per phase
/// of a walking turn, so a caller takes DELTAS per request the way `rp` does with [`GATHER_STATS`].
///
/// `[0]` substrate absorb ([`Session::absorb`], the lossless store write) · `[1]` **the ADDRESS
/// absorb** ([`Engine::sem_absorb`] — a forward over the fresh delta on a SECOND [`CpuState`] at
/// absolute position) · `[2]` the constructed columns (`extend_track`/`extend_lane`/`extend_vlane`,
/// all no-ops unless `SERVEFOLD_COLUMNS`/`SERVEFOLD_LANE`/`SERVEFOLD_VOTE` is set) · `[3]` the GATHER
/// (`gather_sem`/`gather_lane`/`gather_track`/`recall_spans_keyed`) · `[4]` [`Engine::walk_prefill`]
/// TOTAL, so `[4] − ([0]+[1]+[2]+[3])` is the residual and the breakdown is checkable rather than
/// asserted · `[5]` the chat prompt's tokenizer encode, which the walker pays on the WHOLE history
/// every turn because the client re-sends it · `[6]` decode ([`Engine::session_generate_stream`]) ·
/// `[7]` walking turns counted, so a per-turn mean needs no second counter.
///
/// The two hot phases are then SPLIT one level down, because the first read put 11% of the turn in
/// the address and 40% in the gather, and a lever has to name the call it removes: `[8]` the gather's
/// [`Engine::window_key`] forwards — one FRESH O(win) model pass per look-loop consult, the term
/// `gather_sem`'s own doc prices · `[9]` the gather's ranking (`SemStore::top_k` and the span reads)
/// · `[10]` the address's `cpu_prefill_batched`, i.e. the hidden states, which ARE the keys ·
/// `[11]` the address's lm head + softmax, which exists ONLY to evaluate the surprise write gate and
/// is the one part of `sem_absorb` that computes no key. `[3] − ([8]+[9])` and `[1] − ([10]+[11])`
/// are residuals for the same reason `[4]` is measured rather than summed.
///
/// The gate is one cached bool ([`walk_profiling`]) and the timers are `Instant`s, so an unarmed
/// process pays a branch per phase and nothing else — the same shape as `COLD_ACCOUNT`. Deltas
/// attribute correctly when requests are SERIAL (which every harness here is); under concurrent
/// requests the slots still sum correctly but a per-request delta mixes threads.
pub static WALK_PROFILE: [AtomicU64; 12] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

/// Snapshot [`WALK_PROFILE`] (nanoseconds).
pub fn walk_profile() -> [u64; 12] {
    std::array::from_fn(|i| WALK_PROFILE[i].load(Ordering::Relaxed))
}

/// Is the walker's phase profile armed (`WALK_PROFILE=1`)? Read once — this is on the per-turn path.
pub fn walk_profiling() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("WALK_PROFILE").as_deref() == Ok("1"))
}

/// Add `t0.elapsed()` to [`WALK_PROFILE`]`[i]`, when armed. Returns the value so a caller can also
/// print it; `0` unarmed.
pub(crate) fn wp_add(i: usize, t0: std::time::Instant) -> u64 {
    if !walk_profiling() {
        return 0;
    }
    let ns = t0.elapsed().as_nanos() as u64;
    WALK_PROFILE[i].fetch_add(ns, Ordering::Relaxed);
    ns
}

/// The ADDRESS lane's meter. A silent no-op still prints numbers (`STATE.md` § DISCIPLINE), so the
/// counters separate "the address found nothing" from "the address never ran":
/// `[0]` positions the encoder saw · `[1]` bindings written · `[2]` look loops run · `[3]` spans
/// read · `[4]` loops that rested BALANCED · `[5]` that rested SILENT (the store had nothing).
pub static LOOK_STATS: [AtomicU64; 6] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

/// Read [`LOOK_STATS`].
pub fn look_stats() -> [u64; 6] {
    std::array::from_fn(|i| LOOK_STATS[i].load(Ordering::Relaxed))
}

/// **The last gather's chosen ADDRESSES and READ RANGES** — the instrument that splits one number
/// into three.
///
/// `rp`'s `mem_yanked` asks only "did the answer text reach the active window", which collapses three
/// independent failures the served path has, and only the first of them is the address:
///
///  1. **ADDRESS** — was the answer's position among the ranked candidates the gather picked?
///  2. **SPAN** — the read is `[p−walk_back, p+walk_ahead)`. A correct address whose answer sits
///     further than `walk_ahead` past it yanks a span that stops short. This is not hypothetical: the
///     recorded case is `…came through as` against `…came through as PD-4471`, **one token short**,
///     after which the model confabulated.
///  3. **TRIM** — `evidence.drain(..evidence.len() - room)` drops from the FRONT, i.e. the OLDEST
///     evidence, which for a long-horizon probe is exactly the far fact.
///
/// Six retrieval mechanisms were measured against the collapsed number before this existed, all of
/// them changing (1) alone. `.0` is the ranked candidate positions the loop considered, `.1` the
/// `(lo, hi)` ranges it actually read.
pub static LAST_GATHER: std::sync::Mutex<GatherLog> =
    std::sync::Mutex::new((Vec::new(), Vec::new()));

/// Snapshot [`LAST_GATHER`] — the candidates considered and the ranges read.
pub fn last_gather() -> GatherLog {
    LAST_GATHER.lock().map(|g| g.clone()).unwrap_or_default()
}

/// **DECODE-ONLY TIME AND TOKENS** — `[0]` nanoseconds spent strictly inside the decode step,
/// `[1]` tokens emitted. Exists because the product table's `tok/s` column is
/// `generated_tokens / TOTAL wall seconds`, which includes prefill, probing and cloze scoring: an
/// arm that prefills more reads as if it decodes slower. That is why (b) CTRL shows 10 tok/s while
/// re-prefilling 2048 tokens a turn, and why (j) moved 69.4 -> 97.5 when its PREFILL was batched
/// and its decode was not touched at all. Same class as `STATE.md` OPEN 3(d): a scheduling
/// difference reported as a design difference. Quote `decode tok/s` for decode.
pub static DECODE_STATS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Snapshot of [`DECODE_STATS`] as `(tokens, seconds)`.
pub fn decode_stats() -> (u64, f64) {
    (
        DECODE_STATS[1].load(Ordering::Relaxed),
        DECODE_STATS[0].load(Ordering::Relaxed) as f64 / 1e9,
    )
}

/// **IS THE COLD BUDGET ACTUALLY BINDING?** `[0]` positions the cold gather SCORED · `[1]` positions
/// it could have scored (the full causal prefix) · `[2]` decode steps counted · `[3]` head-steps
/// (`layers · nh` per step) — all four summed over `DecodeState::Cold` steps only, so PREFILL volume
/// (which `ColdStats` also accumulates) cannot inflate the ratio.
///
/// It exists because the gather's budget is `keep_blocks` BLOCKS, not positions, and the selection
/// (`cold_attn_head_into`) computes its cut as
/// `floor = if nblk > keep_blocks { kth-largest UB } else { -inf }` — so whenever
/// `⌈(pos+1)/block⌉ ≤ keep_blocks` **every** block passes `ub[bi] >= floor` and the "bounded" read
/// gathers 100% of the context. At `block = 64, keep = 128` that is every context up to **8192**
/// tokens. `STATE.md`'s depth sweep already shows the shape at the small end (depth 256: cold keys
/// = dense keys = 87 528, "the budget is not binding"); this counter makes the ratio MEASURED at
/// whatever `(ctx, block, keep)` a run actually used, rather than re-derived by hand afterwards.
///
/// Gated on `COLD_ACCOUNT=1` so the un-instrumented decode pays nothing but one cached bool.
pub static COLD_ACCOUNT: [AtomicU64; 4] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

/// Snapshot of [`COLD_ACCOUNT`].
pub fn cold_account() -> [u64; 4] {
    std::array::from_fn(|i| COLD_ACCOUNT[i].load(Ordering::Relaxed))
}

/// Is the cold-gather accounting armed (`COLD_ACCOUNT=1`)? Read once — this is on the per-step path.
pub fn cold_account_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("COLD_ACCOUNT").as_deref() == Ok("1"))
}

/// **THE TRIGGER'S METER.** `[0]` boundaries the trigger judged · `[1]` fired · `[2]` unused ·
/// `[3]` the rate-null's own counter. A trigger with no counter is the defect `STATE.md` names
/// first: the Newton block reported zero while firing, and `resonance_fold` reported numbers while
/// never running. A firing RATE is also the only way to tell a calibrated gate from an always-on
/// one — the incumbent margin gate reads 90.3% and was called a trigger for months.
pub static D1_STATS: [AtomicU64; 4] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

/// Snapshot of [`D1_STATS`].
pub fn d1_stats() -> [u64; 4] {
    std::array::from_fn(|i| D1_STATS[i].load(Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    use crate::serve::{walk_profile, walk_profiling, wp_add, WALK_PROFILE};

    /// **The phase profile is OFF by default and unarmed it cannot move a counter** — an instrument
    /// that measures a run must not be able to change it (`ROADMAP.md` D3). `wp_add` reads the gate
    /// FIRST and returns before touching the atomic, so this asserts the counter, not the flag.
    #[test]
    fn the_walk_profile_is_off_by_default_and_unarmed_it_writes_nothing() {
        use crate::serve::{walk_profile, walk_profiling, wp_add, WALK_PROFILE};
        assert!(
            !walk_profiling(),
            "default is OFF — `WALK_PROFILE=1` arms it"
        );
        let before = walk_profile();
        let t = std::time::Instant::now();
        for i in 0..WALK_PROFILE.len() {
            assert_eq!(wp_add(i, t), 0, "unarmed `wp_add` reports no time");
        }
        assert_eq!(before, walk_profile(), "unarmed, every slot is untouched");
    }
}
