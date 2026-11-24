//! Read-only instruments over the forward: the per-layer residual trace and the
//! (layer, kv-head) SUPPORT UNION bitset.

/// One teacher-forced step returning the final HIDDEN state (post-final-norm, pre-lm) — the
/// model's feature vector for `tok` at `pos`. `cpu_step` is this then the lm projection. This is the
/// generic feature-extraction hook: run ANY loaded model's forward, read its representation.
/// Gate for the per-layer residual-stream capture below. A relaxed load per layer when OFF, which is
/// the serving path — the trace itself is never touched unless a probe turned it on.
pub static LAYER_TRACE_ON: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

thread_local! {
    /// Per-layer residual stream `x`, captured after each layer when [`LAYER_TRACE_ON`]. This is the
    /// instrument for `RecomputeThesis` §6: the truncation discrepancy `e(ℓ)` is a per-LAYER quantity
    /// obeying an affine recursion down the depth axis, so measuring the constants `δ` (the fresh
    /// per-layer error) and `L` (the per-layer Lipschitz on the perturbation) needs `x` at every depth,
    /// not just the final feature `cpu_hidden` returns.
    pub static LAYER_TRACE: std::cell::RefCell<Vec<Vec<f64>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

// ── the (layer, kv-head) SUPPORT UNION instrument ──────────────────────────────────────────────
// `RecomputeThesis` §4: recompute cost is driven by the UNION of every (layer, kv-head) support, not
// by any single head's, because layer ℓ's K,V for a span cannot be produced without running layers
// 0..ℓ-1 on that span — gathering cannot be lazy per layer. This records that union per decode step
// so its size and its CHURN can be measured against the free recompute budget.
//
// The heavy cut is NOT chosen. `SparseAttentionBudget.heavy_count_le_PR` proves that for weights `p`
// with `S = Σpᵢ²`, the set `{s : p_s ≥ S}` has cardinality at most `PR = 1/S` — so the heavy support
// is read off the geometry. Query heads in a GQA group OR into their shared kv-head's bitset, which
// is exactly the granularity `simt_decode`'s per-(kv-head, block) gather works at.

pub static UNION_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Capture the per-(layer, kv-head) softmax WEIGHTS at the current step. `CoordinateMerge`'s error is
/// the per-cell weight DISPERSION, so the weights are the quantity that decides whether a merge is
/// free — not the keys, which only decide the partition.
pub static WCAP_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub static WCAP: std::sync::Mutex<Vec<(usize, usize, Vec<f32>)>> =
    std::sync::Mutex::new(Vec::new());
/// Mass to DROP for the mass-based cut (`bounded_support_gap`'s `δ`). `0` ⇒ the sound PR cut instead.
pub static UNION_DROP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Fixed block budget per (layer, kv-head) — the `keep_blocks` cut `[ATTN-PARITY]` validated as
/// quality-neutral at 4x compression. `0` ⇒ use `UNION_DROP`/PR instead.
pub static UNION_TOPK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// **The QUALITY cut on the READ path.** `δ` (f64 bits) — attend only to the minimal set of positions
/// covering `1 − δ` of the softmax mass, plus the sink/recent anchors. `0` ⇒ full softmax.
///
/// This is `bounded_support_gap`'s own parameterization applied to the read rather than to the union
/// bitset: dropping mass `δ` costs a bounded output error, so `δ` is the dial the corpus already names.
/// It exists so the support can be sized by MEASURED quality (bits/token) instead of by the sound
/// `heavy_count_le_PR` cut, which is provably sufficient and therefore provably over-provisioned.
pub static READ_DROP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Total positions kept / total positions available, accumulated over every (query-head, step) that
/// ran under [`READ_DROP`]. The support FRACTION the quality cut actually costs.
pub static READ_KEPT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static READ_SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// `PR = 1/Σp²` and `PPL = exp H(p)` summed over (head, step), ×1000 to keep integer atomics, with
/// `READ_N` the count. Their RATIO is the shape quantity that sets the budget without anyone choosing
/// it — `PR_le_perplexity` says it is ≥ 1, and how much bigger is the model's own tail spread.
pub static READ_PR: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static READ_PPL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static READ_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[inline]
pub(crate) fn nblk_for(len: usize, blk: usize) -> usize {
    len.div_ceil(blk)
}
// LOOP-EXEMPT: a BITSET, not a membership table. `Table::mark`/`has` is hashtrinity's membership face
// and it takes `&mut self`; `union_mark` is called from inside `Pool::dispatch`'s attention closure
// through a shared `&`, so the table face would need a lock in the parallel section — the exact cost
// `dec_measure_pr` was hoisted to remove. The key is a dense `(layer, kv-head, block)` triple that
// packs to a contiguous bit index with no probe, and `union_reset` has to clear the whole space
// between decode steps, which a table would do by rebuilding it. Read-only instrument: `UNION_ON` off
// ⇒ nothing here is touched.
pub(crate) static UNION_WORDS: std::sync::OnceLock<Vec<std::sync::atomic::AtomicU64>> =
    std::sync::OnceLock::new();
pub(crate) static UNION_DIMS: std::sync::OnceLock<(usize, usize, usize)> =
    std::sync::OnceLock::new();

/// Size the union bitset: `layers × nkv` slots, each a bitmap over `nblk` blocks.
pub fn union_init(layers: usize, nkv: usize, nblk: usize, block: usize) {
    let bits = layers * nkv * nblk;
    let _ = UNION_WORDS.set(
        (0..bits.div_ceil(64))
            .map(|_| std::sync::atomic::AtomicU64::new(0))
            .collect(),
    );
    let _ = UNION_DIMS.set((nkv, nblk, block));
}

pub fn union_reset() {
    if let Some(w) = UNION_WORDS.get() {
        for x in w {
            x.store(0, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

#[inline]
pub(crate) fn union_mark(l: usize, kvh: usize, blk: usize) {
    if let (Some(w), Some(&(nkv, nblk, _))) = (UNION_WORDS.get(), UNION_DIMS.get()) {
        if blk >= nblk {
            return;
        }
        let b = (l * nkv + kvh) * nblk + blk;
        w[b / 64].fetch_or(1u64 << (b % 64), std::sync::atomic::Ordering::Relaxed);
    }
}

/// Per-`(layer, kv-head)` heavy block lists for the step just run.
pub fn union_snapshot(layers: usize) -> Vec<Vec<u32>> {
    let (Some(w), Some(&(nkv, nblk, _))) = (UNION_WORDS.get(), UNION_DIMS.get()) else {
        return Vec::new();
    };
    (0..layers * nkv)
        .map(|slot| {
            (0..nblk)
                .filter(|&blk| {
                    let b = slot * nblk + blk;
                    w[b / 64].load(std::sync::atomic::Ordering::Relaxed) >> (b % 64) & 1 == 1
                })
                .map(|blk| blk as u32)
                .collect()
        })
        .collect()
}

/// Clear the trace and arm it. Returns nothing; read with [`layer_trace_take`].
pub fn layer_trace_arm() {
    LAYER_TRACE.with(|t| t.borrow_mut().clear());
    LAYER_TRACE_ON.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Disarm and take the captured per-layer residual streams.
pub fn layer_trace_take() -> Vec<Vec<f64>> {
    LAYER_TRACE_ON.store(false, std::sync::atomic::Ordering::Relaxed);
    LAYER_TRACE.with(|t| std::mem::take(&mut *t.borrow_mut()))
}
