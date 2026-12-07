//! The int8 KV cache (`CpuState`) and its capacity cell.

use super::*;

// ── the CPU f64 reference (SeedForward semantics over the SAME f16-dequant weights) ─────────────

/// KV-cache capacity (max context tokens). The cache is INT8-quantized (per-(kv-head, pos) scale) — 8×
/// less memory than f64, keeping EVERY key so retrieval (NIAH) holds. Raise for longer context (the GPU
/// path carries this to 1M at a few GB); the CPU reference is O(n²) so it stays bounded here.
/// The KV slot capacity — the fixed stride of the int8 KV arrays. RUNTIME, not a giant const: a fixed
/// 65536 forced every `CpuState` to allocate ~O(layers·nkv·hd·65536) bytes regardless of the actual
/// context (800 MB for qwen-0.5b, the memory-pressure trigger for the decode core-dump under load). Set
/// it to `ctx + slack` before creating states so resident KV scales with the context you actually run.
/// Default 4096 (the historical cap); `set_kv_cap` raises it. Global process config, like the pool width.
static KV_CAP_CELL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(4096);
#[inline]
pub fn kv_cap() -> usize {
    KV_CAP_CELL.load(std::sync::atomic::Ordering::Relaxed)
}
/// Size the KV slot capacity to the context about to be run (call BEFORE any `CpuState::new`). Rounds
/// up a little so the recent-window/generation tail never overruns. Idempotent; only grows.
///
/// ⚠⚠ **"BEFORE any `CpuState::new`" WAS A COMMENT, AND A COMMENT IS NOT A GATE. IT IS ENFORCED NOW,
/// AND THE FAILURE IT PREVENTS IS SILENT KV ALIASING.** [`CpuState::new`] allocates
/// `nkv·hd·kv_cap()` per layer at CONSTRUCTION, while [`CpuState::kv_write`] and every attention read
/// index with `kv_cap()` as the STRIDE at USE. Grow the global between those two moments and every
/// index is computed against a stride the buffer was not laid out for.
///
/// Found 2026-08-08 by a walking `rp` run at 8B that panicked `index out of bounds: the len is 32768
/// but the index is 32768`. **The panic is the LUCKY case.** When the undersized buffer happens to be
/// long enough for the mis-strided index — which depends only on `nkv·hd` and how far the cap moved —
/// there is no panic and the read lands on ANOTHER POSITION'S key. That is a wrong-answer mode with
/// no symptom, the same shape as `apeiron::map::hashtrinity::par`'s stale-snapshot TOCTOU: **a run that COMPLETES
/// is not evidence it was clean.**
///
/// So a grow after the first state exists is a hard error naming the consequence, not a silent
/// re-stride. Growing before any state is built — the documented and overwhelmingly common path —
/// is unaffected.
pub fn set_kv_cap(n: usize) {
    let cur = KV_CAP_CELL.load(std::sync::atomic::Ordering::Relaxed);
    if n > cur {
        assert!(
            !STATE_BUILT.load(std::sync::atomic::Ordering::Relaxed),
            "set_kv_cap({n}) after a CpuState was already built at cap {cur}: every existing state's \
             KV buffers are laid out for {cur} and would be indexed at stride {n}. That silently reads \
             another position's key when the buffer is long enough to absorb it. Size the cap before \
             the first state (see this function's doc)."
        );
        KV_CAP_CELL.store(n, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Set the first time a [`CpuState`] is built, so [`set_kv_cap`] can refuse to re-stride under it.
static STATE_BUILT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub struct CpuState {
    pub kc: Vec<Vec<i8>>,  // [layer] → nkv·hd·kv_cap()  int8 key codes
    pub vc: Vec<Vec<i8>>,  // [layer] → nkv·hd·kv_cap()  int8 value codes
    pub ks: Vec<Vec<f32>>, // [layer] → nkv·kv_cap()     per-(kv-head, pos) key scale
    pub vs: Vec<Vec<f32>>, // [layer] → nkv·kv_cap()     per-(kv-head, pos) value scale
    /// MLA latent KV cache: `[layer][pos * kv_lora + i]`. Zero-length unless the model is MLA
    /// (`kv_lora == 0` off that path), so this costs nothing for the models served today.
    pub lc_cache: Vec<Vec<f64>>,
    /// MLA rope cache: `[layer][pos * qk_rope + i]`. Zero-length unless the model is MLA.
    pub rc_cache: Vec<Vec<f64>>,
}

impl CpuState {
    pub fn new(c: &Config) -> CpuState {
        STATE_BUILT.store(true, std::sync::atomic::Ordering::Relaxed);
        // ── PER-LAYER `map`, NOT `vec![inner; layers]`, AND THE DIFFERENCE IS 34 GB ──────────────
        // `vec![expr; n]` builds ONE element and CLONES it `n-1` times. Cloning a `Vec` allocates
        // and memcpys, so every clone TOUCHES every page it owns — turning what should be a lazy
        // zero mapping into fully committed memory at construction.
        //
        // A zeroed `Vec` of primitives goes through `alloc_zeroed`, which for these sizes is an
        // anonymous mmap the kernel backs with the shared zero page until each page is WRITTEN. So
        // built this way the cache costs what the context actually reaches, not what the cap allows
        // — which is the entire premise of a large `kv_cap` with a cold tier underneath, since
        // `ColdTier` reclaims written pages with `MADV_DONTNEED` after sealing and cannot reclaim
        // what a clone touched before a single token existed.
        //
        // Measured on Qwen3.8-27B at a 1M cap (16 attention layers, nkv 4, hd 256): the clone form
        // committed ~34 GB inside `CpuState::new` and was SIGKILLed under a 44 GB cap with the model
        // already resident; this form allocates the same address space and returns at +0.00 GB RSS.
        let per_layer =
            |n: usize| -> Vec<Vec<i8>> { (0..c.layers).map(|_| vec![0i8; n]).collect() };
        let per_layer_f32 =
            |n: usize| -> Vec<Vec<f32>> { (0..c.layers).map(|_| vec![0f32; n]).collect() };
        let per_layer_f64 =
            |n: usize| -> Vec<Vec<f64>> { (0..c.layers).map(|_| vec![0f64; n]).collect() };
        CpuState {
            kc: per_layer(c.nkv * c.hd * kv_cap()),
            vc: per_layer(c.nkv * c.hd * kv_cap()),
            ks: per_layer_f32(c.nkv * kv_cap()),
            vs: per_layer_f32(c.nkv * kv_cap()),
            lc_cache: per_layer_f64(c.kv_lora * kv_cap()),
            rc_cache: per_layer_f64(c.qk_rope * kv_cap()),
        }
    }

    /// **The same shape with NOTHING allocated** — the mirror a GPU decode state needs when the
    /// device owns the KV and the batched-prefill bridge is off.
    ///
    /// `CpuState::new` sizes `kc`/`vc` at `nkv·hd·kv_cap()` for **`c.layers`**, i.e. EVERY layer,
    /// and on the device path that is a second copy of a KV the GPU already holds — read by nothing
    /// but `seed_kv`, which only runs under `SERVEFOLD_GPU_PREFILL`.
    ///
    /// MEASURED 2026-08-18 on Qwen3.5-0.8B, sweeping `kv_cap`: resident set grew **24.3 KB/token**
    /// against a priced device KV of 6.24 — 3.9x — and 24 960 B/token is exactly what this
    /// allocation predicts (24 layers × 2 × 256 × 2 planes + scales). The Vulkan host KV is lazily
    /// committed; the MIRROR was the whole slope. At a 1M cap that is **27.0 GiB resident for a
    /// 6.09 GiB KV**, and on the 27B (65 layers, nkv 4, hd 256) it is 133 KB/token — **34.9 GB at
    /// 256K**, which is what OOM-killed that run rather than the 8.72 GB KV it had just priced.
    ///
    /// Two wastes, and this closes both: a second copy of the KV, and a KV row for the three
    /// quarters of a hybrid's layers that carry a recurrent state and attend to nothing.
    pub fn empty(c: &Config) -> CpuState {
        CpuState {
            kc: (0..c.layers).map(|_| Vec::new()).collect(),
            vc: (0..c.layers).map(|_| Vec::new()).collect(),
            ks: (0..c.layers).map(|_| Vec::new()).collect(),
            vs: (0..c.layers).map(|_| Vec::new()).collect(),
            lc_cache: (0..c.layers).map(|_| Vec::new()).collect(),
            rc_cache: (0..c.layers).map(|_| Vec::new()).collect(),
        }
    }

    /// Quantize + store one kv-head's key & value at `pos`: int8 codes + a per-head scale (maxabs/127).
    /// 8× less memory than f64, and int8 keeps the key distinguishable — the needle stays retrievable.
    #[allow(clippy::too_many_arguments)] // mirrors the serving call's (layer, pos, head, hd, nkv,
                                         // key-row, value-row) tuple — the call sites already hold exactly these.
    pub fn kv_write(
        &mut self,
        l: usize,
        pos: usize,
        hh: usize,
        hd: usize,
        nkv: usize,
        kh: &[f64],
        vh: &[f64],
    ) {
        let ksc = kh.iter().fold(0f64, |m, &x| m.max(x.abs())) / 127.0;
        let vsc = vh.iter().fold(0f64, |m, &x| m.max(x.abs())) / 127.0;
        let (ksc, vsc) = (
            if ksc > 0.0 { ksc } else { 1.0 },
            if vsc > 0.0 { vsc } else { 1.0 },
        );
        self.ks[l][pos * nkv + hh] = ksc as f32;
        self.vs[l][pos * nkv + hh] = vsc as f32;
        for i in 0..hd {
            self.kc[l][(hh * hd + i) * kv_cap() + pos] =
                (kh[i] / ksc).round().clamp(-127.0, 127.0) as i8;
            self.vc[l][(hh * kv_cap() + pos) * hd + i] =
                (vh[i] / vsc).round().clamp(-127.0, 127.0) as i8;
        }
    }

    /// A fresh state carrying THIS state's first `n` positions — the codes and scales copied
    /// verbatim, everything past `n` zero. `CpuState` is deliberately not `Clone` (a full-capacity
    /// copy per cloze option would dominate a run); this copies only the occupied prefix, which at
    /// a 640-token window is ~50 MB against the ~620 MB a whole-capacity clone moves.
    ///
    /// Exists for the mirror-reuse cloze (`Engine::rank_conts_mirror`): the prefix KV was already
    /// folded by the same stack kernels the fresh-state path would run, so re-deriving it per probe
    /// is recomputation of bytes this state already holds. The caller re-seeds the device from the
    /// copy, so the SESSION's mirror is never mutated by a probe.
    pub fn clone_prefix(&self, c: &Config, n: usize) -> CpuState {
        let mut s = CpuState::new(c);
        let cap = kv_cap();
        let n = n.min(cap);
        for l in 0..c.layers {
            // kc: position innermost (`(hh·hd + i)·cap + pos`) — one strided run per (head, dim)
            for r in 0..c.nkv * c.hd {
                s.kc[l][r * cap..r * cap + n].copy_from_slice(&self.kc[l][r * cap..r * cap + n]);
            }
            // vc: `(hh·cap + pos)·hd + i` — positions contiguous per head
            for hh in 0..c.nkv {
                let b = hh * cap * c.hd;
                s.vc[l][b..b + n * c.hd].copy_from_slice(&self.vc[l][b..b + n * c.hd]);
            }
            // scales: pos-major
            s.ks[l][..n * c.nkv].copy_from_slice(&self.ks[l][..n * c.nkv]);
            s.vs[l][..n * c.nkv].copy_from_slice(&self.vs[l][..n * c.nkv]);
            if c.kv_lora > 0 {
                s.lc_cache[l][..n * c.kv_lora].copy_from_slice(&self.lc_cache[l][..n * c.kv_lora]);
                s.rc_cache[l][..n * c.qk_rope].copy_from_slice(&self.rc_cache[l][..n * c.qk_rope]);
            }
        }
        s
    }
}
