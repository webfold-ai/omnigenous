//! **The auto-sized prefill chunk** (Orca item 578, experiment E3a) — `SERVEFOLD_CHUNKED_PREFILL=auto`
//! sizes the chunked prefill's width from the memory the box can lend, inside the dial's existing
//! bound, with the rule written down HERE before any measurement (the pre-registration's order).
//!
//! The dial ([`super::hybrid::chunked_prefill_chunk`]) is a number, `1..=CHUNK_MAX`, or `0` for the
//! sequential prefill. `auto` is the third spelling: at the first chunked read after the load the
//! rule below reads the free host and device memory, and the chunk it yields is what every chunk
//! of that process uses. Nothing else about the dial moves: the composed kernel still refuses
//! anything past [`super::deltanet::CHUNK_MAX`], and a refusal stays a refusal.
//!
//! **The rule.** Three numbers come from the model and the pinned arithmetic of the prompt path's
//! transient (Orca item 580, the per-chunk working set test):
//!
//! * `r` — the resident row: the bytes one prompt token leaves in the state. The K and V rows and
//!   the raw indexer key per attention layer at `f64`, plus — where the read returns a row per
//!   token (the qwen3.5 hybrid read) — the one logits row for it. The qwen4exp read runs the head
//!   for the LAST row only, so its resident row is the state alone and its logits row is a
//!   chunk-invariant term of the working set.
//! * `W(CHUNK_MAX)` — the per-chunk working set at a full chunk: item 580's
//!   [`chunk_working_set_bytes`] (every C-wide buffer the chunk holds at once, one layer at a
//!   time), plus, on the qwen4exp stack, the terms that stack adds ([`super::qwen4.rs`]'s
//!   `qwen4_chunk_forward`: the hyper-connection mixes and injects held per row, the FFN's cloned
//!   rows, the one logits row).
//! * `M = CHUNK_MAX + K`, `K = ceil(W(CHUNK_MAX) / r)` — the pinned multiple (item 580: a full
//!   chunk of resident rows plus its transient, 562 resident rows of working set on the fixture,
//!   so `M = 626`).
//!
//! The budget `B` is what the box can lend above its floors: the host's free memory above
//! [`HOST_FLOOR_BYTES`] plus the device's free memory above [`DEV_FLOOR_BYTES`] (a host without a
//! device lends its host side alone; a card with nothing free lends nothing). A full chunk costs
//! `M` resident rows, so the memory lends `B / r · CHUNK_MAX / M` rows of chunk, and
//!
//! ```text
//! C(auto) = clamp(1, CHUNK_MAX, floor( (B / r) · CHUNK_MAX / M ))
//! ```
//!
//! Linear in the budget inside the multiple, clamped at the kernel's bound above and at one row
//! below (the dial is ON under `auto`: a box that cannot lend one row still chunks at `1`, which
//! the composed kernel serves exactly — it never falls back to the sequential loop silently).
//!
//! What the rule is NOT: a speed model. It sizes the chunk to FIT; whether the fitted chunk is
//! faster than the sequential prefill is E3a's measurement, and its adoption gate is the
//! pre-registered threshold with the greedy-token equality pin on every prompt.

use super::types::Model;

/// The dial's third spelling.
pub const CHUNK_AUTO: &str = "auto";

/// The host floor the item-523 bench lease holds every job to (`item523-lease.sh`: a bench job is
/// admitted at 13,500 MiB and stopped under 7,500 MiB of `MemAvailable`). The chunk never asks for
/// the box's reserve.
pub const HOST_FLOOR_BYTES: u64 = 7_500 << 20;

/// The device margin the item-523 bench script keeps free beside the device face (KV, scratch,
/// staging: `ITEM523_GPU_MARGIN_MIB`, default 650).
pub const DEV_FLOOR_BYTES: u64 = 650 << 20;

/// The prompt length item 580's pin evaluates the working set at: eight chunks, so the
/// attention-walk term is the one the measured transient carried. The rule keeps the same
/// evaluation point so its `M` is the pinned `M`.
pub const PIN_PROMPT_CHUNKS: usize = 8;

use super::deltanet::CHUNK_MAX;

/// The resident row from the model: bytes one prompt token leaves in the state. `logits_row_per_token`
/// is the qwen3.5 hybrid read (a logits row per prompt token); the qwen4exp read returns one row
/// for the prompt, so it passes `false` and the row lives in the working set instead.
pub fn resident_row_bytes(m: &Model, logits_row_per_token: bool) -> usize {
    let c = &m.cfg;
    let f8 = std::mem::size_of::<f64>();
    // one attention layer's row: K and V at [nkv · hd] each, the raw indexer key at [idx_dim]
    let per_attn = (2 * c.nkv * c.hd + c.idx_dim) * f8;
    let n_attn = attention_layers(m);
    n_attn * per_attn
        + if logits_row_per_token {
            c.vocab * f8
        } else {
            0
        }
}

/// The attention layers the model carries a KV for: the layers without a delta-net module.
pub fn attention_layers(m: &Model) -> usize {
    let n = m.layers.iter().filter(|lw| lw.dn.is_none()).count();
    n.max(1)
}

/// The per-chunk working set in bytes: every C-wide buffer the chunked prefill holds at once, at
/// `rows` rows and one layer at a time (the peak is one layer's). Item 580's arithmetic, moved here
/// from its test verbatim — **bytes per chunk temporary = rows per chunk × width × element bytes**:
///
/// * rows per chunk = `CHUNK_MAX` = 64, the composed kernel's bound, and the row chunk budget's
///   floor is the same 64 rows (`MIN_ROWS_PER_CHUNK`), so one prompt chunk is one row chunk;
/// * width = a row of the path: the projection widths, the head width `hd` of the kernel's
///   per-token words, or the attention row `2·q_out + 2·kv_out` of the prep panel;
/// * element bytes = 8 for a Q32.32 `i64` word, 8 for the reference's `f64`, 16 for the kernel's
///   `i128` exit accumulator.
///
/// `qwen4exp` adds the terms the hyper-connection stack holds per row (`qwen4_chunk_forward`): the
/// attn module's mixes `[hidden]` and injects `[hc]` for every row of a delta-net layer, the FFN
/// module's mixes and injects, its cloned `mixed` rows and the `fs` rows, and the one logits row
/// the read returns for the prompt's last token.
pub fn chunk_working_set_bytes(
    m: &Model,
    rows: usize,
    prompt: usize,
    attention_layers: usize,
    qwen4exp: bool,
) -> usize {
    let c = &m.cfg;
    let dnc =
        c.dn.expect("the chunk working set needs the delta-net shapes");
    let (hd, hv) = (dnc.head_dim, dnc.n_v_heads);
    let (kd, vd, cd) = (dnc.key_dim(), dnc.value_dim(), dnc.conv_dim());
    let q_out = c.nh * c.hd;
    let kv_out = c.nkv * c.hd;
    let n_attn = attention_layers;
    let f8 = std::mem::size_of::<f64>();
    let words = std::mem::size_of::<i64>();
    let mut w = 0usize;
    // the delta-net quarter
    w += rows * (cd + vd + 2 * hv) * f8; // the four projection rows held for the chunk
    w += rows * (2 * kd + vd + 2 * hv) * f8; // the per-token conv rows
    w += rows * vd * f8; // the composed value output
    w += 2 * rows * c.hidden * (1 + c.hc) * f8; // the residual rows and their normalised copy
    w += 6 * rows * hd * words + rows * words; // one head: q, k, v, out, u, next_o, the gates
    w += hd * hd * (4 * words + 2 * words); // the kernel's state copies and its i128 accumulator

    // the attention quarter
    w += rows * (2 * q_out + 2 * kv_out) * words; // the prep panel [query | key | value | gate]
    w += rows * q_out * words; // the attention output rows
    w += prompt * 3 * words * n_attn; // per position: the score, exp and weight words

    if qwen4exp {
        // the hyper-connection stack's own C-wide rows (qwen4_chunk_forward)
        w += 2 * rows * (c.hidden + c.hc) * f8; // the attn module's mixes [hidden] and injects [hc]
        w += rows * (c.hidden + c.hc) * f8; // the ffn module's mixes and injects
        w += 2 * rows * c.hidden * f8; // its cloned `mixed` rows and the `fs` rows
        w += c.vocab * f8; // the one logits row (the head ran for the last row only)
    }
    w
}

/// The rule's arithmetic, kept so a receipt can state every number it used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AutoChunk {
    /// The chunk the rule yields, `1..=CHUNK_MAX`.
    pub chunk: usize,
    /// `MemAvailable` at the read, bytes.
    pub free_host: u64,
    /// The device's free memory at the read, bytes (0 with no device).
    pub free_dev: u64,
    /// `B`: what the box lends above its floors.
    pub budget: u64,
    /// `r`: the resident row, bytes.
    pub resident_row: usize,
    /// `W(CHUNK_MAX)`: the per-chunk working set, bytes.
    pub working_set: usize,
    /// `K = ceil(W / r)`: the working set in resident rows.
    pub k: usize,
    /// `M = CHUNK_MAX + K`: the pinned multiple.
    pub m: usize,
}

impl std::fmt::Display for AutoChunk {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let gib = |b: u64| format!("{:.2} GiB", b as f64 / (1u64 << 30) as f64);
        write!(
            f,
            "C={} of CHUNK_MAX {}: free_host {} + free_dev {} above floors ({}/{} MiB) -> budget {} \
= {} resident rows of {}; W({}) = {} B; K = ceil(W/r) = {}; M = {} + K = {}; C = clamp(1, {}, \
floor({} * {} / {}))",
            self.chunk,
            CHUNK_MAX,
            gib(self.free_host),
            gib(self.free_dev),
            HOST_FLOOR_BYTES >> 20,
            DEV_FLOOR_BYTES >> 20,
            gib(self.budget),
            self.budget / self.resident_row.max(1) as u64,
            self.resident_row,
            CHUNK_MAX,
            self.working_set,
            self.k,
            CHUNK_MAX,
            self.m,
            CHUNK_MAX,
            self.budget / self.resident_row.max(1) as u64,
            CHUNK_MAX,
            self.m,
        )
    }
}

/// **THE RULE.** The largest chunk in `1..=CHUNK_MAX` whose full-chunk share of the budget fits:
/// `C = clamp(1, CHUNK_MAX, floor((B / r) · CHUNK_MAX / M))` with `M = CHUNK_MAX + ceil(W / r)`.
pub fn auto_chunk(
    free_host: u64,
    free_dev: u64,
    resident_row: usize,
    working_set: usize,
) -> AutoChunk {
    let budget = free_host
        .saturating_sub(HOST_FLOOR_BYTES)
        .saturating_add(free_dev.saturating_sub(DEV_FLOOR_BYTES));
    let r = resident_row.max(1);
    let k = working_set.div_ceil(r);
    let m = CHUNK_MAX + k;
    // u128: the lent rows are a u64 byte count over a small row, and the product by CHUNK_MAX
    // must not wrap on a box that reports tens of gibibytes free
    let lent = (budget / r as u64) as u128;
    let rows = lent * CHUNK_MAX as u128 / m as u128;
    let chunk = u64::try_from(rows)
        .unwrap_or(u64::MAX)
        .clamp(1, CHUNK_MAX as u64) as usize;
    AutoChunk {
        chunk,
        free_host,
        free_dev,
        budget,
        resident_row,
        working_set,
        k,
        m,
    }
}

/// **The DEVICE chain's resident row** (Orca item 578): the bytes one prompt token leaves in the
/// device state — per attention layer the int8 K cache (`kn` bytes), the f32 score scale (`4·nkv`),
/// the f16 V cache (`2·kn`), the QSA indexer's raw key plane (`4·idx_dim`) and its pooled row
/// (`4·idx_dim/kpool`, amortised) — plus nothing on the delta-net layers (their carry is
/// context-independent). The host residual streams are a per-chunk transient, counted in the
/// working set.
pub fn device_resident_row_bytes(m: &Model) -> usize {
    let c = &m.cfg;
    let kn = c.nkv * c.hd;
    let kpool = 4usize; // the QSA pool the chain's device kernels build (`kpool` at the context build)
    let per_attn = kn + 4 * c.nkv + 2 * kn + 4 * c.idx_dim + (4 * c.idx_dim) / kpool;
    attention_layers(m) * per_attn
}

/// **The device chunk's working set** at `rows` rows, one layer at a time (Orca item 578): the
/// batch-strided activation chart the host writes (`hidden/4` words + two `hidden/32` f32 streams
/// per row), the batched projections' outputs (`conv_dim + value_dim + 2·n_v_heads` on a delta-net
/// layer, `2·shared_dff` gate/up and `hidden` down on the shared pair), the two `hidden` readback
/// rows, the down GEMM's chart, and the host side the per-token step also holds per row (the
/// `hidden·hc` residual stream, the two hc mixes with their injects, the routed sums) — bytes per
/// chunk temporary = rows × width × element bytes, item 580's arithmetic.
pub fn device_chunk_working_set_bytes(
    m: &Model,
    rows: usize,
    prompt: usize,
    attention_layers: usize,
) -> usize {
    let c = &m.cfg;
    let dnc =
        c.dn.as_ref()
            .expect("the device chunk needs the delta-net shapes");
    let (hidden, hcn) = (c.hidden, c.hc.max(1));
    let (cd, vd, hv) = (dnc.conv_dim(), dnc.value_dim(), dnc.n_v_heads);
    let sdff = c.shared_dff.max(32);
    let f4 = std::mem::size_of::<f32>();
    let f8 = std::mem::size_of::<f64>();
    let mut w = 0usize;
    w += rows * (hidden / 4) * 4 + 2 * rows * (hidden / 32) * f4; // the activation chart
    w += rows * (cd + vd + 2 * hv) * f4; // the dn projections' batched outputs
    w += rows * (2 * sdff + hidden) * f4; // the shared pair's outputs
    w += rows * (sdff / 4) * 4 + 2 * rows * (sdff / 32) * f4; // the down GEMM's chart
    w += 2 * rows * hidden * f4; // the readbacks (mixer rows, shared rows)
    w += rows * hidden * hcn * f8; // the residual streams
    w += 3 * rows * (hidden + hcn) * f8 + rows * hidden * f8; // mixes, injects, the routed sums
    w += prompt * 3 * std::mem::size_of::<i64>() * attention_layers; // the attention walk (item 580's term)
    w += c.vocab * f8; // the one logits row
    w
}

/// The rule against the DEVICE chain's resident row and working set (Orca item 578): what the
/// dial resolves `auto` to when the qwen4exp device chain asks.
pub fn auto_chunk_now_device(m: &Model) -> AutoChunk {
    let r = device_resident_row_bytes(m);
    let n_attn = attention_layers(m);
    let w = device_chunk_working_set_bytes(m, CHUNK_MAX, PIN_PROMPT_CHUNKS * CHUNK_MAX, n_attn);
    auto_chunk(free_host_bytes(), free_device_bytes(), r, w)
}

/// The chain the dial sizes `auto` for: the CPU read (the default) or the qwen4exp device chain.
static DEVICE_CHAIN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `true` once the device chain asked the dial to size `auto` for it.
pub fn device_chain_owns_auto() -> bool {
    DEVICE_CHAIN.load(std::sync::atomic::Ordering::Relaxed)
}

/// The rule against a model and the box's free memory NOW — what the dial resolves `auto` to and
/// what the E3a bench's auto arm runs.
pub fn auto_chunk_now(m: &Model) -> AutoChunk {
    let qwen4exp = m.cfg.hc > 1;
    let r = resident_row_bytes(m, !qwen4exp);
    let w = chunk_working_set_bytes(
        m,
        CHUNK_MAX,
        PIN_PROMPT_CHUNKS * CHUNK_MAX,
        attention_layers(m),
        qwen4exp,
    );
    auto_chunk(free_host_bytes(), free_device_bytes(), r, w)
}

/// `MemAvailable` of this host, bytes (0 where `/proc/meminfo` is not there).
pub fn free_host_bytes() -> u64 {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("MemAvailable:"))
                .and_then(|l| {
                    l.split_whitespace()
                        .nth(1)
                        .and_then(|v| v.parse::<u64>().ok())
                })
        })
        .map(|kib| kib * 1024)
        .unwrap_or(0)
}

/// The device's free memory, bytes, read the way the item-523 bench scripts read it
/// (`nvidia-smi --query-gpu=memory.free`); 0 with no device or no answer.
pub fn free_device_bytes() -> u64 {
    std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.free", "--format=csv,noheader,nounits"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| {
            String::from_utf8_lossy(&o.stdout)
                .lines()
                .next()
                .and_then(|l| l.trim().parse::<u64>().ok())
        })
        .map(|mib| mib << 20)
        .unwrap_or(0)
}

// ── the dial ────────────────────────────────────────────────────────────────────────────────────

/// The dial, read once per process: `usize::MAX` until the environment (or [`set_resolved`]) fixes
/// it. The equivalence tests set both settings inside one process, so it is a plain atomic, never
/// a `OnceLock`.
static RESOLVED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);

/// Fix the dial at runtime (`super::hybrid::set_chunked_prefill`).
pub(crate) fn set_resolved(n: usize) {
    AUTO_FORCED.store(false, std::sync::atomic::Ordering::Relaxed);
    RESOLVED.store(n, std::sync::atomic::Ordering::Relaxed);
}

/// The dial's `auto` spelling, forced at runtime for the next (and every later) chunked read:
/// what the E3a bench's `auto` arm runs on either chain — the DIAL answers, not the caller.
static AUTO_FORCED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn auto_forced() -> bool {
    AUTO_FORCED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Fix the dial at runtime to `auto` (the third spelling) for the chain named by `device`: the
/// next chunked read with the model in hand sizes it and prints the receipt.
pub fn set_chunked_prefill_auto(device: bool) {
    DEVICE_CHAIN.store(device, std::sync::atomic::Ordering::Relaxed);
    RESOLVED.store(usize::MAX, std::sync::atomic::Ordering::Relaxed);
    AUTO_FORCED.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// The dial as the qwen4exp DEVICE chain reads it (Orca item 578): the resolved width, or — when
/// the spelling is `auto` and the chain has not sized it yet — the rule over the device chain's
/// own resident row and working set.
pub(crate) fn resolve_chunked_prefill_device(m: &Model) -> usize {
    let v = RESOLVED.load(std::sync::atomic::Ordering::Relaxed);
    if v != usize::MAX {
        return v;
    }
    if std::env::var("SERVEFOLD_CHUNKED_PREFILL").is_ok_and(|s| s.trim() == CHUNK_AUTO)
        || auto_forced()
    {
        DEVICE_CHAIN.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    resolve_chunked_prefill(Some(m))
}

/// Resolve `SERVEFOLD_CHUNKED_PREFILL`: a number, `auto`, or unset (`0`). Read once; the value is
/// kept for the process. With the model in hand, `auto` is sized here and now — the free memory
/// at the first chunked read after the load — and its arithmetic is printed as the receipt. Without
/// the model (the session loop's `batches()` gate, asked before any chunk is read) an unresolved
/// `auto` answers `1`: the dial is ON, and the first chunk call with the model sizes it.
pub(crate) fn resolve_chunked_prefill(m: Option<&Model>) -> usize {
    let v = RESOLVED.load(std::sync::atomic::Ordering::Relaxed);
    if v != usize::MAX {
        return v;
    }
    let e = match std::env::var("SERVEFOLD_CHUNKED_PREFILL") {
        Err(_) if !auto_forced() => 0,
        _ if auto_forced()
            || std::env::var("SERVEFOLD_CHUNKED_PREFILL").is_ok_and(|s| s.trim() == CHUNK_AUTO) =>
        {
            let Some(m) = m else {
                return 1;
            };
            let a = if DEVICE_CHAIN.load(std::sync::atomic::Ordering::Relaxed) {
                let a = auto_chunk_now_device(m);
                eprintln!("[auto-chunk] (device chain) {a}");
                a
            } else {
                let a = auto_chunk_now(m);
                eprintln!("[auto-chunk] {a}");
                a
            };
            a.chunk
        }
        Err(_) => 0,
        Ok(s) => match s.trim().parse::<usize>() {
            Ok(n) => n,
            Err(_) => panic!(
                "SERVEFOLD_CHUNKED_PREFILL={s:?} is not a number or `{CHUNK_AUTO}` — refusing \
                 rather than silently running the sequential prefill"
            ),
        },
    };
    assert!(
        e <= CHUNK_MAX,
        "SERVEFOLD_CHUNKED_PREFILL={e} is above CHUNK_MAX ({}) — the kernel composes at most that \
         many steps per call",
        CHUNK_MAX
    );
    RESOLVED.store(e, std::sync::atomic::Ordering::Relaxed);
    e
}

// ── tests ──────────────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// Item 580's fixture numbers: the working set the pin printed (179,712 B) and the resident row
    /// it measured (320 B), so the multiple below is the one PR 90 pinned: 64 + 562 = 626.
    const FIXTURE_W: usize = 179_712;
    const FIXTURE_R: usize = 320;
    const HOST_FLOOR: u64 = HOST_FLOOR_BYTES;

    fn rule(budget: u64) -> usize {
        auto_chunk(HOST_FLOOR + budget, 0, FIXTURE_R, FIXTURE_W).chunk
    }

    // the fixture model lives in a module gated `not(feature = "gpu")` (the CPU chunk tests): the
    // two tests that read it are gated the same way, so the `--features gpu` test build compiles
    #[cfg(not(feature = "gpu"))]
    #[test]
    fn the_rule_reproduces_the_pinned_multiple_on_the_item580_fixture() {
        let fx = super::super::chunk_prefill_tests::fixture_model();
        let r = resident_row_bytes(&fx, true);
        assert_eq!(
            r, FIXTURE_R,
            "the config-derived resident row is the measured one"
        );
        let n_attn = attention_layers(&fx);
        let w =
            chunk_working_set_bytes(&fx, CHUNK_MAX, PIN_PROMPT_CHUNKS * CHUNK_MAX, n_attn, false);
        assert_eq!(
            w, FIXTURE_W,
            "the moved working set is item 580's, byte for byte"
        );
        let a = auto_chunk(u64::MAX / 2, 0, r, w);
        assert_eq!(a.k, 562);
        assert_eq!(a.m, 626, "M = CHUNK_MAX + K, the pinned multiple");
    }

    #[test]
    fn a_box_that_can_lend_the_whole_multiple_gets_chunk_max() {
        // 64 GiB of host memory past the floor, no device: ~214M resident rows against a 626-row
        // multiple — every width up to CHUNK_MAX fits, and the kernel's bound is the answer.
        assert_eq!(rule(64 << 30), CHUNK_MAX);
        // the same with a card lending its share: still the bound
        let a = auto_chunk(HOST_FLOOR + (64 << 30), 8 << 30, FIXTURE_R, FIXTURE_W);
        assert_eq!(a.chunk, CHUNK_MAX);
    }

    #[test]
    fn inside_the_multiple_the_chunk_is_linear_in_the_budget() {
        // the budget lends exactly 313 resident rows: 313 · 64 / 626 = 32
        assert_eq!(rule(313 * FIXTURE_R as u64), 32);
        // half a multiple's worth of rows (156.5): floor(156 · 64 / 626) = 15
        assert_eq!(rule(156 * FIXTURE_R as u64), 15);
        // the full multiple in rows (626) is a whole chunk
        assert_eq!(rule(626 * FIXTURE_R as u64), 64);
        // one row short of it: floor(625 · 64 / 626) = 63
        assert_eq!(rule(625 * FIXTURE_R as u64), 63);
    }

    #[test]
    fn a_box_at_its_floor_still_chunks_at_one_never_zero() {
        // nothing lent (the floor takes it all), or less than one resident row: the dial is ON
        assert_eq!(rule(0), 1);
        assert_eq!(rule(FIXTURE_R as u64 - 1), 1);
        assert_eq!(rule(FIXTURE_R as u64), 1);
        // below the floor the budget is empty, never negative
        let a = auto_chunk(HOST_FLOOR - 1, 0, FIXTURE_R, FIXTURE_W);
        assert_eq!(a.budget, 0);
        assert_eq!(a.chunk, 1);
    }

    #[test]
    fn the_chunk_is_monotone_in_the_budget_and_never_past_chunk_max() {
        let mut last = 0usize;
        for rows in [
            0u64, 1, 50, 100, 200, 313, 400, 500, 626, 700, 1_000, 10_000, 1_000_000,
        ] {
            let c = rule(rows * FIXTURE_R as u64);
            assert!(c >= last, "not monotone at {rows} rows: {c} < {last}");
            assert!((1..=CHUNK_MAX).contains(&c));
            last = c;
        }
        assert_eq!(last, CHUNK_MAX);
    }

    #[test]
    fn the_device_lends_its_share_above_its_margin() {
        // a host at its floor and a card with 650 MiB + 626 resident rows' worth free: the card's
        // share alone sizes a whole chunk
        let dev = DEV_FLOOR_BYTES + 626 * FIXTURE_R as u64;
        let a = auto_chunk(HOST_FLOOR, dev, FIXTURE_R, FIXTURE_W);
        assert_eq!(a.chunk, CHUNK_MAX);
        // the card's margin alone lends nothing
        let b = auto_chunk(HOST_FLOOR, DEV_FLOOR_BYTES, FIXTURE_R, FIXTURE_W);
        assert_eq!(b.budget, 0);
        assert_eq!(b.chunk, 1);
    }

    #[test]
    fn a_working_set_of_zero_still_yields_a_chunk_of_one_or_more() {
        // ceil(0 / r) = 0, M = CHUNK_MAX: every row of budget is a row of chunk, clamped at the bound
        let a = auto_chunk(HOST_FLOOR + (1 << 30), 0, FIXTURE_R, 0);
        assert_eq!(a.k, 0);
        assert_eq!(a.m, CHUNK_MAX);
        assert_eq!(a.chunk, CHUNK_MAX);
    }

    #[test]
    fn the_receipt_states_every_number_the_rule_used() {
        let a = auto_chunk(HOST_FLOOR + 313 * FIXTURE_R as u64, 0, FIXTURE_R, FIXTURE_W);
        let s = a.to_string();
        for needle in [
            "C=32 of CHUNK_MAX 64",
            "budget",
            "resident rows of 320",
            "179712 B",
            "K = ceil(W/r) = 562",
            "M = 64 + K = 626",
        ] {
            assert!(s.contains(needle), "the receipt lacks {needle:?}: {s}");
        }
    }

    #[cfg(not(feature = "gpu"))]
    #[test]
    fn the_qwen4exp_stack_counts_its_own_rows_and_the_last_row_logits() {
        let fx = super::super::chunk_prefill_tests::fixture_model();
        let n_attn = attention_layers(&fx);
        let base = chunk_working_set_bytes(&fx, CHUNK_MAX, 8 * CHUNK_MAX, n_attn, false);
        let with = chunk_working_set_bytes(&fx, CHUNK_MAX, 8 * CHUNK_MAX, n_attn, true);
        // hc = 0 on this fixture: the added terms are 3 · rows · hidden · 8 (mixes/injects) +
        // 2 · rows · hidden · 8 (clones) + vocab · 8 (the one logits row)
        assert_eq!(
            with - base,
            5 * CHUNK_MAX * fx.cfg.hidden * 8 + fx.cfg.vocab * 8
        );
        // the qwen4exp read keeps no logits row per token in its resident row
        assert_eq!(resident_row_bytes(&fx, false), FIXTURE_R - fx.cfg.vocab * 8);
    }
}
