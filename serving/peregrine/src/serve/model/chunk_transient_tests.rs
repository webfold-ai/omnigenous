//! **The chunk transient pin** (Orca item 580) — the prompt path's per-chunk working set,
//! measured exactly and bounded by a multiple of the resident row derived from the chunking
//! constants.
//!
//! The defect class this pins (the 15 Dec take-in, webfold-research PR 97 §2.4): a pairwise
//! reduction that materialises a temporary sized by the SQUARE of a sequence length. The prompt
//! path avoids it by construction, in two constants: apeiron's `engine::mixer::CHUNK_MAX = 64`
//! (the composed delta-net kernel's largest chunk) and the row chunk budget of
//! `engine::ops::par::row_chunk_budget` (a projection splits into at most one chunk per online
//! thread, and never into chunks narrower than its `MIN_ROWS_PER_CHUNK = 64` rows). One prompt
//! chunk is therefore one row chunk: at most `CHUNK_MAX` rows wide, and a chunk of a projection
//! is at least that wide.
//!
//! The measurement is the process's own heap: a counting global allocator records live bytes
//! and their peak for the thread that armed it, so the number is every allocation the prompt
//! path makes, not a list this test keeps in step by hand. The chunked prefill under the
//! fixture is single-threaded (the delta-net composition calls the kernel directly and the
//! attention layer walks its rows on the calling thread), so the thread-local count is the
//! path's complete heap. A prompt is measured at one chunk and at eight chunks: past the rows the
//! prompt itself keeps resident, the transient must stay under the same multiple of one resident
//! row at both, which a temporary sized by the prompt's square cannot do at the longer prompt.

#![cfg(not(feature = "gpu"))]

use super::*;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

// ── the exact heap count ───────────────────────────────────────────────────────────────────────

/// Forwards every allocation to [`System`] and, on a thread that armed it, keeps the live byte
/// total and its peak. The thread-local counters are `const`-initialised `Cell`s: no lazy
/// allocation, no destructor, so counting a byte cannot itself allocate.
struct CountingAlloc;

thread_local! {
    static LIVE: Cell<usize> = const { Cell::new(0) };
    static PEAK: Cell<usize> = const { Cell::new(0) };
    static ARMED: Cell<bool> = const { Cell::new(false) };
}

fn note_alloc(size: usize) {
    if ARMED.with(Cell::get) {
        LIVE.with(|live| {
            let now = live.get().saturating_add(size);
            live.set(now);
            PEAK.with(|peak| {
                if now > peak.get() {
                    peak.set(now);
                }
            });
        });
    }
}

fn note_free(size: usize) {
    if ARMED.with(Cell::get) {
        LIVE.with(|live| live.set(live.get().saturating_sub(size)));
    }
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = System.alloc(layout);
        if !p.is_null() {
            note_alloc(layout.size());
        }
        p
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        note_free(layout.size());
        System.dealloc(ptr, layout);
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let p = System.alloc_zeroed(layout);
        if !p.is_null() {
            note_alloc(layout.size());
        }
        p
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let p = System.realloc(ptr, layout, new_size);
        if !p.is_null() {
            note_free(layout.size());
            note_alloc(new_size);
        }
        p
    }
}

#[global_allocator]
static COUNTING: CountingAlloc = CountingAlloc;

/// Run `f` with the counter armed on this thread and return `(peak live bytes, its result)`.
fn armed<F: FnOnce() -> T, T>(f: F) -> (usize, T) {
    LIVE.with(|l| l.set(0));
    PEAK.with(|p| p.set(0));
    ARMED.with(|a| a.set(true));
    let out = f();
    ARMED.with(|a| a.set(false));
    (PEAK.with(Cell::get), out)
}

// ── the multiple ──────────────────────────────────────────────────────────────────────────────

const WORDS: usize = std::mem::size_of::<i64>();

/// Bytes one prompt token leaves resident in the path: the KV rows and the raw indexer keys the
/// hybrid state keeps for it, plus the one logits row the path returns for it. Measured from the
/// state after the run, not assumed from the geometry.
fn resident_row(c: &Config, st: &HybridState, toks: usize) -> usize {
    let mut kv = 0usize;
    for l in 0..c.layers {
        kv += (st.k[l].len() + st.v[l].len()) * std::mem::size_of::<f64>();
        kv += st.idx_k[l].len() * std::mem::size_of::<f64>();
    }
    (kv + toks * c.vocab * std::mem::size_of::<f64>()) / toks.max(1)
}

/// The attention layers the state actually carries a KV for: one layer's row is `2·nkv·hd` values.
fn attention_layers(st: &HybridState) -> usize {
    st.k.iter().filter(|k| !k.is_empty()).count().max(1)
}

/// The per-chunk working set in bytes: every C-wide buffer the chunked prefill holds at once, at
/// `rows` = [`CHUNK_MAX`] rows and one layer at a time (the peak is one layer's).
///
/// The shape of every term is the item's arithmetic, bytes per chunk temporary =
/// **rows per chunk × width × element bytes**:
///
/// * rows per chunk = `CHUNK_MAX` = 64, the composed kernel's bound, and the row chunk budget's
///   floor is the same 64 rows (`MIN_ROWS_PER_CHUNK`), so one prompt chunk is one row chunk;
/// * width = a row of the path: the projection widths, the head width `hd` of the kernel's
///   per-token words, or the attention row `2·q_out + 2·kv_out` of the prep panel;
/// * element bytes = 8 for a Q32.32 `i64` word, 8 for the reference's `f64`, 16 for the kernel's
///   `i128` exit accumulator.
///
/// Against it, the resident per-token footprint is [`resident_row`]: the same element sizes, but
/// one token's row instead of a chunk of them.
fn chunk_working_set(c: &Config, rows: usize, prompt: usize, attention_layers: usize) -> usize {
    let dnc =
        c.dn.expect("the hybrid fixture carries the delta-net shapes");
    let (hd, hv) = (dnc.head_dim, dnc.n_v_heads);
    let (kd, vd, cd) = (dnc.key_dim(), dnc.value_dim(), dnc.conv_dim());
    let q_out = c.nh * c.hd;
    let kv_out = c.nkv * c.hd;
    let n_attn = attention_layers;
    let f8 = std::mem::size_of::<f64>();
    let mut w = 0usize;
    // the delta-net quarter
    w += rows * (cd + vd + 2 * hv) * f8; // the four projection rows held for the chunk
    w += rows * (2 * kd + vd + 2 * hv) * f8; // the per-token conv rows
    w += rows * vd * f8; // the composed value output
    w += 2 * rows * c.hidden * (1 + c.hc) * f8; // the residual rows and their normalised copy
    w += 6 * rows * hd * WORDS + rows * WORDS; // one head: q, k, v, out, u, next_o, the gates
    w += hd * hd * (4 * WORDS + 2 * WORDS); // the kernel's state copies and its i128 accumulator

    // the attention quarter
    w += rows * (2 * q_out + 2 * kv_out) * WORDS; // the prep panel [query | key | value | gate]
    w += rows * q_out * WORDS; // the attention output rows
    w += prompt * 3 * WORDS * n_attn; // per position: the score, exp and weight words
    w
}

fn tokens(n: usize) -> Vec<usize> {
    (0..n).map(|i| (i * 13 + 5) % 32).collect()
}

#[test]
fn chunk_transient_is_a_bounded_multiple_of_the_resident_row() {
    let fx = super::chunk_prefill_tests::fixture_model();
    let c = &fx.cfg;
    let long = 8 * CHUNK_MAX;
    let mut measured = Vec::new();
    for &n in &[CHUNK_MAX, long] {
        let toks = tokens(n);
        let (peak, (st, rows)) = armed(|| {
            let mut st = HybridState::new(&fx.cfg);
            let rows = cpu_prefill_qwen35_chunked_with(&fx, &mut st, &toks, CHUNK_MAX);
            (st, rows)
        });
        assert_eq!(rows.len(), n, "every prompt token returns its row");
        measured.push((n, peak, resident_row(c, &st, n), attention_layers(&st)));
    }
    let n_attn = measured.iter().map(|r| r.3).max().unwrap_or(1);
    let working = chunk_working_set(c, CHUNK_MAX, long, n_attn);
    let resident = measured[0].2;
    // THE MULTIPLE: the chunk working set over the resident row (K), and the same relative to a
    // full chunk of resident rows (M = CHUNK_MAX + K) — the number the item states.
    let k = working.div_ceil(resident);
    let multiple = CHUNK_MAX + k;
    eprintln!(
        "[transient] multiple M = {multiple} = rows per chunk {} + working set {working} B / \
         resident row {resident} B = {k}",
        CHUNK_MAX
    );
    for &(n, peak, resident, _) in &measured {
        let transient = peak.saturating_sub(n * resident);
        eprintln!(
            "[transient] n = {n:>4} · peak live {peak:>8} B · resident row {resident:>3} B · \
             transient {transient:>7} B = {:.1} × resident row",
            transient as f64 / resident as f64
        );
        assert!(
            transient <= k * resident,
            "n = {n}: the transient {transient} B is above {k} × {resident} B = {} B resident \
             rows (the chunk's stated working set {working} B) — a per-chunk temporary grew past \
             the multiple",
            k * resident
        );
    }
}
