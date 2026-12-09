//! **THE VRAM HOT-EXPERT POOL — policy and accounting, no GPU types.**
//!
//! The thesis this serves (the measured result in [`super::expert_cache`]): the hot-expert set is
//! skewed and it shifts with the prompt, so the residents a recency + frequency cache keeps are
//! the experts worth a second, faster home. This module is that home's BOOKKEEPING: which
//! `(layer, expert)` pairs are resident in VRAM, how many bytes they occupy against a budget, and
//! whom to evict when an upload no longer fits. The device side — the buffers and the kernels —
//! lives behind `feature = "gpu"` in [`crate::serve::gpu_pool`]; nothing here names it.
//!
//! The resident set IS the hot set the policy already computes: admission and eviction run
//! through the existing [`ExpertCache`] (`SERVEFOLD_TIER_POLICY`'s pure component, denominated in
//! slots — this pool maps one expert to one slot and enforces the byte budget with a second loop
//! over [`ExpertCache::next_victim`], the same shape [`TierCache::insert`] uses). One cache over
//! the WHOLE model, keyed by the packed `(layer, expert)` — the ghost streams and the half-life
//! then follow experts across layers exactly as the measured policy assumed.
//!
//! THE DESIGN (the owner's baseline distilled): ONE pool across all layers — not fixed
//! per-layer budgets — whose residents are the hot set the policy computes; a per-layer FLOOR
//! (`SERVEFOLD_VRAM_POOL_FLOOR`, default 8 slots) that an eviction may not take a layer below
//! while admitting ANOTHER layer's expert (per-layer skew varies: the hottest expert fires
//! 20.9% of a median layer's activations and 45.7% in the worst, so an unguarded global order
//! would corner a layer); and a small configurable SHARE of misses that carry an upload
//! (`SERVEFOLD_VRAM_POOL_UPLOAD_SHARE`, default 0.01 — the baseline's value) so the resident
//! set follows a shift in routing without making every miss an upload: every miss feeds the
//! policy stream and computes on the CPU, the sampled few upload, and both counts are kept.
//! The floor and the share join the budget as the pool's three dials.
//!
//! Every resident entry carries a GENERATION: a handle taken before an eviction names a
//! generation that no longer matches (or an entry that is gone), so using it is detectably
//! stale and harmless — the device side re-checks the generation before it binds a buffer.
//!
//! Counters: hits, misses, evictions, uploaded bytes, admissions and deferred admissions, per
//! layer and in total, read by the tests and the `SERVEFOLD_VRAM_POOL_REPORT` line.

use std::collections::HashMap;

use super::expert_cache::{ExpertCache, DEFAULT_HALF_LIFE_TOKENS};

/// The default VRAM budget (`SERVEFOLD_VRAM_POOL_BYTES` unset): sized for the desktop GPU's
/// 12 GB (RTX 3060) — two thirds of the card for the hot experts; the dense projections, the
/// activations and about 1.5 GB of headroom share the rest.
pub const DEFAULT_VRAM_POOL_BYTES: u64 = 8 * 1024 * 1024 * 1024;

/// The gate: `SERVEFOLD_VRAM_POOL=1` arms the pool, `0`/`false` (or unset/empty) keeps today's
/// byte-identical path. Anything else refuses loudly — a mistyped gate is a typo, not a request
/// for the default. Read once per process.
pub fn vram_pool_enabled_from_env() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| match std::env::var("SERVEFOLD_VRAM_POOL") {
            Err(_) => false,
            Ok(v) if v.trim().is_empty() => false,
            Ok(v) => match v.trim() {
                "0" | "false" => false,
                "1" | "true" => true,
                other => panic!(
                    "SERVEFOLD_VRAM_POOL={other:?} is not a flag (expected 1 or 0) — refusing \
                     rather than silently serving a different path"
                ),
            },
        });
    *ON
}

/// The budget: `SERVEFOLD_VRAM_POOL_BYTES=<bytes>`, defaulting to [`DEFAULT_VRAM_POOL_BYTES`].
/// An empty value is the unset gate; anything unparsable refuses loudly, and zero is refused —
/// a zero-byte pool can only ever miss, which is what leaving the gate off is for. Read once
/// per process.
pub fn vram_pool_budget_from_env() -> u64 {
    static BUDGET: std::sync::LazyLock<u64> =
        std::sync::LazyLock::new(|| match std::env::var("SERVEFOLD_VRAM_POOL_BYTES") {
            Err(_) => DEFAULT_VRAM_POOL_BYTES,
            Ok(v) if v.trim().is_empty() => DEFAULT_VRAM_POOL_BYTES,
            Ok(v) => {
                let b: u64 = v
                    .trim()
                    .parse()
                    .unwrap_or_else(|_| panic!("SERVEFOLD_VRAM_POOL_BYTES={v}: not a byte count"));
                assert!(
                    b > 0,
                    "SERVEFOLD_VRAM_POOL_BYTES={v}: the budget must be above zero"
                );
                b
            }
        });
    *BUDGET
}

/// The pool's three dials: the byte budget, the per-layer slot floor, and the share of misses
/// that carry an upload. All three read from the environment once ([`vram_pool_opts_from_env`]).
#[derive(Clone, Copy, Debug)]
pub struct VramPoolOpts {
    /// `SERVEFOLD_VRAM_POOL_BYTES` — the device budget
    pub budget: u64,
    /// `SERVEFOLD_VRAM_POOL_FLOOR` — the slots an eviction may not take a layer below while
    /// admitting another layer's expert
    pub floor_slots: usize,
    /// `SERVEFOLD_VRAM_POOL_UPLOAD_SHARE` — the share of misses sampled to carry an upload
    pub upload_share: f64,
}

/// The dial values, defaults first: the baseline's own 2 GB cache, its floor of 8 slots a
/// layer, its 1-in-100 miss upload trickle. Each reads once per process; anything unparsable
/// refuses loudly.
pub fn vram_pool_opts_from_env() -> VramPoolOpts {
    static OPTS: std::sync::LazyLock<VramPoolOpts> = std::sync::LazyLock::new(|| {
        let floor_slots = match std::env::var("SERVEFOLD_VRAM_POOL_FLOOR") {
            Err(_) => 8,
            Ok(v) if v.trim().is_empty() => 8,
            Ok(v) => v
                .trim()
                .parse()
                .unwrap_or_else(|_| panic!("SERVEFOLD_VRAM_POOL_FLOOR={v}: not a slot count")),
        };
        let upload_share = match std::env::var("SERVEFOLD_VRAM_POOL_UPLOAD_SHARE") {
            Err(_) => 0.01,
            Ok(v) if v.trim().is_empty() => 0.01,
            Ok(v) => {
                let s: f64 = v.trim().parse().unwrap_or_else(|_| {
                    panic!("SERVEFOLD_VRAM_POOL_UPLOAD_SHARE={v}: not a share (0.0..=1.0)")
                });
                assert!(
                    (0.0..=1.0).contains(&s),
                    "SERVEFOLD_VRAM_POOL_UPLOAD_SHARE={v}: a share is 0.0..=1.0"
                );
                s
            }
        };
        VramPoolOpts {
            budget: vram_pool_budget_from_env(),
            floor_slots,
            upload_share,
        }
    });
    *OPTS
}

/// A residency handle: the `(layer, expert)` it was taken for and the generation current at the
/// take. A handle whose generation no longer matches the pool (the entry was evicted, or evicted
/// and re-admitted since) is STALE — [`VramPool::lookup`] answers `None` for it and the device
/// side must not bind by it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PoolHandle {
    pub layer: usize,
    pub expert: usize,
    pub gen: u64,
}

/// What [`VramPool::admit`] answered.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AdmitOutcome {
    /// Already resident — nothing to do.
    Resident,
    /// Uploaded-scope admission: `evicted` names the `(layer, expert)` pairs whose residency the
    /// pool dropped to make the bytes fit. The caller owes each one's payload drop (the device
    /// buffers), exactly as [`ExpertCache::insert`]'s victim is the caller's to drop.
    Admitted {
        /// the residencies dropped before the upload fits, in drop order
        evicted: Vec<(usize, usize)>,
    },
    /// The upload can never fit (an expert wider than the whole budget): the policy stream was
    /// kept consistent and the caller must NOT upload.
    Refused,
}

/// Per-layer counters, and the pool-wide totals' shape.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolCounters {
    /// routed uses that found the expert resident
    pub hits: u64,
    /// routed uses that did not (the CPU path served them)
    pub misses: u64,
    /// residencies this layer dropped (its own experts evicted)
    pub evictions: u64,
    /// bytes moved INTO the pool for this layer's experts
    pub bytes_uploaded: u64,
    /// misses sampled to carry an upload (the [`VramPoolOpts::upload_share`] trickle)
    pub admissions: u64,
    /// misses that computed on the CPU and were NOT sampled to upload
    pub admissions_deferred: u64,
}

impl PoolCounters {
    fn bump_hit(&mut self) {
        self.hits += 1;
    }
    fn bump_miss(&mut self) {
        self.misses += 1;
    }
    fn bump_evict(&mut self) {
        self.evictions += 1;
    }
    fn bump_bytes(&mut self, n: u64) {
        self.bytes_uploaded = self.bytes_uploaded.saturating_add(n);
    }
    fn bump_admit(&mut self) {
        self.admissions += 1;
    }
    fn bump_defer(&mut self) {
        self.admissions_deferred += 1;
    }
    /// Sums two counters' fields (the totals' accumulate).
    fn add(&mut self, o: &PoolCounters) {
        self.hits += o.hits;
        self.misses += o.misses;
        self.evictions += o.evictions;
        self.bytes_uploaded += o.bytes_uploaded;
        self.admissions += o.admissions;
        self.admissions_deferred += o.admissions_deferred;
    }
}

/// One resident entry.
#[derive(Clone, Copy, Debug)]
struct Entry {
    gen: u64,
    bytes: u64,
}

/// The pool: policy (an [`ExpertCache`] over packed `(layer, expert)` keys), byte accounting,
/// and the generation counter. Pure — no locks, no I/O, no GPU types; the device side owns its
/// own state and asks this side whom to hold.
pub struct VramPool {
    budget: u64,
    n_experts: usize,
    /// the slot capacity the policy cache was built with: the budget over one expert's bytes
    /// (floored at 1 while the budget can hold at least one expert, else 0 — a pool that can
    /// never admit).
    slots: usize,
    /// the per-layer floor: an eviction may not take a layer below this many residents while
    /// admitting ANOTHER layer's expert. `0` disables the guard.
    floor: usize,
    /// the share of misses sampled to carry an upload
    share: f64,
    cache: ExpertCache,
    /// resident entries by packed key. The invariant the whole module leans on: an expert the
    /// policy cache holds resident is in here, and nothing else is.
    entries: HashMap<u64, Entry>,
    /// residents per layer — the floor guard's bookkeeping, kept in step with `entries`
    resident_per_layer: Vec<usize>,
    resident_bytes: u64,
    /// the generation counter, monotone for the pool's lifetime: every admission takes the next
    /// value, so a stale handle is distinguishable even after the same expert re-enters.
    next_gen: u64,
    /// the call clock: one step per routed MoE call ([`VramPool::advance_token`], run by the
    /// `cpu_ffn` seam at the head of every routed call)
    token: u64,
    miss_clock: u64,
    per_layer: Vec<PoolCounters>,
    total: PoolCounters,
}

impl VramPool {
    /// A pool of `opts.budget` bytes over a model of `n_layers` layers and `n_experts` experts
    /// per MoE layer, whose experts occupy `expert_bytes` device bytes each. The policy cache's
    /// slot capacity is the budget over that byte price; a pool whose budget cannot hold one
    /// expert is built with ZERO slots — it routes (feeding the use streams) and refuses every
    /// admission. The floor clamps to the slot capacity (a guarantee of more than exists is no
    /// guarantee at all).
    pub fn new(
        n_layers: usize,
        n_experts: usize,
        expert_bytes: u64,
        opts: VramPoolOpts,
    ) -> VramPool {
        assert!(n_experts > 0, "vram pool: n_experts must be above zero");
        let slots = if expert_bytes > 0 && expert_bytes <= opts.budget {
            ((opts.budget / expert_bytes) as usize).max(1)
        } else {
            0
        };
        VramPool {
            budget: opts.budget,
            n_experts,
            slots,
            floor: opts.floor_slots.min(slots),
            share: opts.upload_share,
            // the half-life is denominated in ROUTED LAYER-CALLS — this global pool sees
            // `n_layers` calls per decode token, so scaling the measured policy's 128-token
            // half-life by the layer count keeps it 128 REAL tokens (the tier path gets the
            // same 128 per layer from its own per-layer clocks). A model whose trailing
            // layers are dense decays slightly slower than 128 tokens; stated, not hidden.
            cache: ExpertCache::with_half_life(slots, DEFAULT_HALF_LIFE_TOKENS * n_layers as f64),
            entries: HashMap::new(),
            resident_per_layer: vec![0; n_layers],
            resident_bytes: 0,
            next_gen: 1,
            // the call clock: one `advance_token` per routed MoE call (`cpu_ffn` invocation)
            token: 0,
            miss_clock: 0,
            per_layer: vec![PoolCounters::default(); n_layers],
            total: PoolCounters::default(),
        }
    }

    /// The gate-configured pool: `None` when `SERVEFOLD_VRAM_POOL` does not arm it.
    pub fn from_env(n_layers: usize, n_experts: usize, expert_bytes: u64) -> Option<VramPool> {
        if !vram_pool_enabled_from_env() {
            return None;
        }
        Some(VramPool::new(
            n_layers,
            n_experts,
            expert_bytes,
            vram_pool_opts_from_env(),
        ))
    }

    /// The packed policy key for `(layer, expert)` — the one u32 id the [`ExpertCache`] sees.
    fn key_u32(layer: usize, expert: usize, n_experts: usize) -> u32 {
        u32::try_from(layer * n_experts + expert).expect("packed pool key fits u32")
    }

    /// The packed map key, u64 so the map never overflows on exotic shapes.
    fn key(layer: usize, expert: usize, n_experts: usize) -> u64 {
        (layer * n_experts + expert) as u64
    }

    /// Steps the call clock once — ONE routed MoE call (`cpu_ffn` invocation) passed. The
    /// caller (`cpu_ffn`'s pool seam) runs this at the head of every routed call; nothing
    /// inside the pool infers token boundaries from layer indices, which cannot be done
    /// reliably (same-layer consecutive routes are the normal case — one call's whole top-k).
    pub fn advance_token(&mut self) {
        self.token += 1;
    }

    /// Routes one use of `expert` at `layer`: feeds the policy's use stream, counts the
    /// hit or miss, and on a hit returns the current [`PoolHandle`]. Called for EVERY routed
    /// expert — the stream the hot set is computed from only sees what is routed here.
    pub fn route(&mut self, layer: usize, expert: usize) -> Option<PoolHandle> {
        let key = Self::key(layer, expert, self.n_experts);
        let decision = self
            .cache
            .touch(Self::key_u32(layer, expert, self.n_experts), self.token);
        match decision {
            super::expert_cache::CacheDecision::Hit => {
                self.counters_mut(layer).bump_hit();
                self.total.bump_hit();
                // invariant: a policy hit means the entry exists
                let en = self
                    .entries
                    .get(&key)
                    .unwrap_or_else(|| panic!("vram pool: policy hit at layer {layer} expert {expert} with no entry — policy and accounting disagree"));
                Some(PoolHandle {
                    layer,
                    expert,
                    gen: en.gen,
                })
            }
            super::expert_cache::CacheDecision::MissInsert { .. }
            | super::expert_cache::CacheDecision::MissNoInsert => {
                self.counters_mut(layer).bump_miss();
                self.total.bump_miss();
                None
            }
        }
    }

    /// Admits `expert` at `layer` at `bytes` device bytes: the policy inserts (naming its slot
    /// victim, floor-guarded), then the byte loop evicts further victims until the upload fits
    /// — never the newcomer, never a layer the floor protects against this admission — and the
    /// budget is never passed. A resident expert re-admits as [`AdmitOutcome::Resident`]; an
    /// expert wider than the whole budget refuses.
    pub fn admit(&mut self, layer: usize, expert: usize, bytes: u64) -> AdmitOutcome {
        let key = Self::key(layer, expert, self.n_experts);
        if self.entries.contains_key(&key) {
            return AdmitOutcome::Resident;
        }
        if bytes == 0 || bytes > self.budget {
            return AdmitOutcome::Refused;
        }
        let me = Self::key_u32(layer, expert, self.n_experts);
        let mut evicted: Vec<(usize, usize)> = Vec::new();
        if let Some(v) = self
            .cache
            .insert_except(me, self.token, &self.floor_guard(layer))
        {
            if let Some(kv) = self.drop_entry(v as u64) {
                evicted.push(kv);
            }
        }
        // the byte loop: the policy's one victim prices the slot shape; the budget is bytes, so
        // evict further policy victims until the upload fits. The newcomer is never its own
        // victim — if it is the coldest resident there is no fitting admission at all.
        while self.resident_bytes + bytes > self.budget {
            match self
                .cache
                .next_victim_except(self.token, &self.floor_guard(layer))
            {
                Some(v) if v != me => {
                    // next_victim_only NAMES the victim — the eviction itself, policy side
                    // included, is ours: drop the entry AND the cache's residency (a no-op
                    // when the id was already non-resident)
                    if let Some(kv) = self.drop_entry(v as u64) {
                        evicted.push(kv);
                    }
                    self.cache.evict(v);
                }
                _ => break,
            }
        }
        if self.resident_bytes + bytes > self.budget {
            // still no room (only reachable when every victim is floor-guarded and freeing the
            // newcomer's own layer cannot close the gap) — roll the insertion back
            self.cache.evict(me);
            return AdmitOutcome::Refused;
        }
        let gen = self.next_gen;
        self.next_gen += 1;
        self.entries.insert(key, Entry { gen, bytes });
        self.resident_bytes += bytes;
        self.resident_per_layer[layer] += 1;
        self.counters_mut(layer).bump_bytes(bytes);
        self.total.bump_bytes(bytes);
        AdmitOutcome::Admitted { evicted }
    }

    /// The packed ids an eviction for `incoming`'s admission must SKIP: every OTHER layer
    /// holding no more than the floor's residents. The incoming layer's own residents are never
    /// guarded — a layer replacing its own hot set is the cache working, not a cornering.
    fn floor_guard(&self, incoming: usize) -> Vec<u32> {
        if self.floor == 0 {
            return Vec::new();
        }
        let mut v = Vec::new();
        for &k in self.entries.keys() {
            let l = (k / self.n_experts as u64) as usize;
            if l != incoming && self.resident_per_layer[l] <= self.floor {
                v.push(k as u32);
            }
        }
        v
    }

    /// Whether THIS miss carries an upload — the baseline's shift-following trickle: every miss
    /// feeds the policy stream and computes on the CPU, a configurable share ([`VramPoolOpts::
    /// upload_share`]) of them also admit. The pick is a hash of (miss clock, packed key) mod
    /// `1/share` — deterministic, so runs replay, and decorrelated per expert, so a regular
    /// routing pattern cannot starve a hot expert the way a fixed every-Nth counter can. Both
    /// sides of the sample are counted.
    pub fn miss_upload_sampled(&mut self, layer: usize, expert: usize) -> bool {
        let key = Self::key(layer, expert, self.n_experts);
        self.miss_clock = self.miss_clock.wrapping_add(1);
        let n = if self.share >= 1.0 {
            1
        } else if self.share <= 0.0 {
            u64::MAX
        } else {
            ((1.0 / self.share) as u64).max(1)
        };
        let picked = if n == 1 {
            true
        } else {
            // splitmix64's finalizer: the wrapped multiply-mod the naive form used is NOT
            // uniform (measured 0 hits in 10k at a 1% share); the mixed word is
            let mut z = self
                .miss_clock
                .wrapping_add(key)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15);
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            (z ^ (z >> 31)).is_multiple_of(n)
        };
        if picked {
            self.counters_mut(layer).bump_admit();
            self.total.bump_admit();
        } else {
            self.counters_mut(layer).bump_defer();
            self.total.bump_defer();
        }
        picked
    }

    /// Drops one entry's residency and byte accounting, returning the `(layer, expert)` it
    /// belonged to — `None` when the id is not resident (the caller then owes the policy a
    /// matching [`ExpertCache::evict`]). The eviction counters move here, once per dropped
    /// residency.
    fn drop_entry(&mut self, key: u64) -> Option<(usize, usize)> {
        let en = self.entries.remove(&key)?;
        self.resident_bytes -= en.bytes;
        let layer = (key / self.n_experts as u64) as usize;
        self.resident_per_layer[layer] -= 1;
        self.counters_mut(layer).bump_evict();
        self.total.bump_evict();
        Some((layer, (key % self.n_experts as u64) as usize))
    }

    /// Releases `expert` at `layer` outright (an explicit eviction — the device side's upload
    /// failed, or a serving reset). Keeps the policy's use stream as a ghost. Returns whether
    /// there was a residency to drop.
    pub fn release(&mut self, layer: usize, expert: usize) -> bool {
        let key = Self::key(layer, expert, self.n_experts);
        let dropped = self.drop_entry(key).is_some();
        if dropped {
            self.cache
                .evict(Self::key_u32(layer, expert, self.n_experts));
        }
        dropped
    }

    /// The current handle for a resident expert, `None` for a non-resident one (and for a stale
    /// caller-held handle — residency is answered from the pool's own state, never from the
    /// handle).
    pub fn lookup(&self, layer: usize, expert: usize) -> Option<PoolHandle> {
        let en = self
            .entries
            .get(&Self::key(layer, expert, self.n_experts))?;
        Some(PoolHandle {
            layer,
            expert,
            gen: en.gen,
        })
    }

    fn counters_mut(&mut self, layer: usize) -> &mut PoolCounters {
        &mut self.per_layer[layer]
    }

    /// This layer's counters.
    pub fn counters_of(&self, layer: usize) -> PoolCounters {
        self.per_layer[layer]
    }

    /// The pool-wide totals.
    pub fn totals(&self) -> PoolCounters {
        self.total
    }

    /// Bytes currently held resident — never above [`VramPool::budget`].
    pub fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    /// How many experts are resident.
    pub fn resident_entries(&self) -> usize {
        self.entries.len()
    }

    /// The byte budget.
    pub fn budget(&self) -> u64 {
        self.budget
    }

    /// The policy cache's slot capacity.
    pub fn slots(&self) -> usize {
        self.slots
    }

    /// The call clock's current value — routed MoE calls ([`VramPool::advance_token`] steps);
    /// the half-life is `DEFAULT_HALF_LIFE_TOKENS × n_layers` in these units, i.e. 128 real
    /// tokens on an all-MoE stack.
    pub fn token(&self) -> u64 {
        self.token
    }

    /// The half-life the policy cache runs, in tokens — [`DEFAULT_HALF_LIFE_TOKENS`], surfaced
    /// so the report and the tests can name what they measured against.
    pub fn half_life_tokens(&self) -> f64 {
        DEFAULT_HALF_LIFE_TOKENS
    }

    /// The pool-wide hit rate over routed uses; 0.0 before any use.
    pub fn hit_rate(&self) -> f64 {
        let t = self.total.hits + self.total.misses;
        if t == 0 {
            0.0
        } else {
            self.total.hits as f64 / t as f64
        }
    }
}

#[cfg(test)]
mod vram_pool_tests {
    use super::super::expert_cache::CacheDecision;
    use super::*;

    /// The dials the behaviour tests run under: budget only — floor off, every miss admitted —
    /// so the policy comparison below is exact.
    fn opts(budget: u64) -> VramPoolOpts {
        VramPoolOpts {
            budget,
            floor_slots: 0,
            upload_share: 1.0,
        }
    }

    /// The policy's own decisions, replayed THE WAY THE POOL RUNS: every selection of a token
    /// is touched FIRST (the pool routes the whole shortlist before it admits anything), then
    /// the misses insert in order — the eviction sequence the pool must reproduce.
    fn policy_evictions(trace: &[Vec<u32>], slots: usize) -> Vec<u32> {
        // the pool's own half-life: DEFAULT per real token, and this trace's token is TWO
        // routed layer-calls (two layers, one cpu_ffn call each) — so the replay runs the
        // same per-call decay the pool runs, one step per row instead of two
        let mut cache = ExpertCache::with_half_life(slots, DEFAULT_HALF_LIFE_TOKENS * 2.0);
        let mut out = Vec::new();
        for (t, picks) in trace.iter().enumerate() {
            let token = t as u64;
            let mut misses = Vec::new();
            for &e in picks {
                if let CacheDecision::MissInsert { .. } = cache.touch(e, token) {
                    misses.push(e);
                }
            }
            for e in misses {
                if let Some(v) = cache.insert(e, token) {
                    out.push(v);
                }
            }
        }
        out
    }

    fn packed(trace: &[Vec<(usize, usize)>], n_experts: usize) -> Vec<Vec<u32>> {
        trace
            .iter()
            .map(|picks| {
                picks
                    .iter()
                    .map(|&(l, e)| (l * n_experts + e) as u32)
                    .collect()
            })
            .collect()
    }

    /// **Admission and eviction order EQUAL the policy's decisions** — the resident set is the
    /// hot set `ExpertCache` computes, not a second policy. Uniform expert bytes and the floor
    /// off, so the byte loop never fires past the slot victim and the sequences compare one to
    /// one.
    #[test]
    fn vram_pool_eviction_order_is_the_policy_order() {
        let n_experts = 8;
        // ONE token = two routed layer-calls (one cpu_ffn call per layer), the shape decode
        // runs; the clock advances per call in the loop below, and the replay runs the same
        // per-call decay one row at a time.
        let trace: Vec<Vec<(usize, usize)>> = (0..40)
            .map(|t| {
                let hot = (t / 8) % 2 == 0;
                let (l0, l1) = if hot { (0, 1) } else { (4, 5) };
                vec![
                    (0, (l0 + t) % n_experts),
                    (0, (l0 + t + 1) % n_experts),
                    (1, (l1 + t) % n_experts),
                    (1, (l1 + t + 1) % n_experts),
                ]
            })
            .collect();
        let slots = 5;
        let bytes_per = 100u64;
        let mut pool = VramPool::new(2, n_experts, bytes_per, opts(slots as u64 * bytes_per));
        let mut got: Vec<(usize, usize)> = Vec::new();
        for (t, picks) in trace.iter().enumerate() {
            // THE POOL'S OWN PHASE ORDER: route the whole shortlist first, then admit the
            // misses in pick order — what `routed_ffn` runs. One advance per LAYER-CALL (the
            // trace's two layers are two cpu_ffn calls), the clock the pool is denominated
            // in.
            let mut misses = Vec::new();
            let mut last_layer = None;
            for &(l, e) in picks {
                if last_layer != Some(l) {
                    pool.advance_token();
                    last_layer = Some(l);
                }
                if pool.route(l, e).is_none() {
                    misses.push((l, e));
                }
            }
            for &(l, e) in &misses {
                match pool.admit(l, e, bytes_per) {
                    AdmitOutcome::Admitted { evicted } => got.extend(evicted),
                    AdmitOutcome::Resident => {}
                    AdmitOutcome::Refused => panic!("admission refused inside the budget"),
                }
            }
            assert!(
                pool.resident_bytes() <= pool.budget(),
                "budget passed at token {t}"
            );
            assert_eq!(
                pool.resident_entries() as u64,
                pool.resident_bytes() / bytes_per
            );
        }
        let want: Vec<(usize, usize)> = policy_evictions(&packed(&trace, n_experts), slots)
            .into_iter()
            .map(|k| ((k as usize) / n_experts, (k as usize) % n_experts))
            .collect();
        assert_eq!(got, want, "pool evictions diverge from ExpertCache's");
    }

    /// **The budget is never passed, with mixed expert sizes and refusals.** An expert wider
    /// than the budget refuses; smaller ones evict until they fit.
    #[test]
    fn vram_pool_budget_is_never_passed() {
        let n_experts = 16;
        let mut pool = VramPool::new(2, n_experts, 250, opts(1000));
        // bytes vary by expert id: 40..=400 in steps, some wider than others
        let bytes_of = |e: usize| 40 + 24 * e;
        for t in 0..200u64 {
            let l = (t % 2) as usize;
            let e = ((t * 7 + 3) % n_experts as u64) as usize;
            if pool.route(l, e).is_none() {
                match pool.admit(l, e, bytes_of(e) as u64) {
                    AdmitOutcome::Admitted { .. } => {
                        assert!(pool.lookup(l, e).is_some(), "admitted but not resident");
                    }
                    AdmitOutcome::Resident => panic!("re-admit answered Resident after a miss"),
                    AdmitOutcome::Refused => {
                        assert!(
                            bytes_of(e) > 1000 || pool.resident_bytes() + bytes_of(e) as u64 > 1000
                        );
                    }
                }
            }
            assert!(pool.resident_bytes() <= 1000, "budget passed at token {t}");
        }
    }

    /// **Re-admission after eviction works, and the generation counter makes the old handle
    /// detectably stale.**
    #[test]
    fn vram_pool_readmission_bumps_the_generation() {
        let mut pool = VramPool::new(2, 4, 100, opts(500));
        // fill the pool: experts 0..5 at layer 0
        for e in 0..5usize {
            pool.route(0, e);
            assert!(matches!(
                pool.admit(0, e, 100),
                AdmitOutcome::Admitted { .. }
            ));
        }
        let h0 = pool.lookup(0, 0).expect("resident");
        // evict 0 by admitting 5 (the coldest resident goes)
        pool.route(0, 5);
        assert!(matches!(
            pool.admit(0, 5, 100),
            AdmitOutcome::Admitted { .. }
        ));
        assert!(pool.lookup(0, 0).is_none(), "evicted expert still resident");
        // re-admit 0: the newcomer evicts the next coldest, and 0's new generation differs
        pool.route(0, 0);
        assert!(matches!(
            pool.admit(0, 0, 100),
            AdmitOutcome::Admitted { .. }
        ));
        let h1 = pool.lookup(0, 0).expect("re-admitted");
        assert_ne!(h0.gen, h1.gen, "re-admission reused the old generation");
        assert_eq!(pool.resident_bytes(), 500);
        // releasing outright also works and keeps the ghost stream
        assert!(pool.release(0, 0));
        assert!(!pool.release(0, 0), "double release reported a drop");
        assert!(pool.lookup(0, 0).is_none());
    }

    /// **A wider-than-budget expert refuses and leaves the accounting untouched; a zero-byte
    /// price refuses too.**
    #[test]
    fn vram_pool_refuses_what_can_never_fit() {
        let mut pool = VramPool::new(1, 4, 100, opts(300));
        pool.route(0, 0);
        // 400 bytes against a 300 budget: no admission can ever make it fit
        assert_eq!(pool.admit(0, 0, 400), AdmitOutcome::Refused);
        assert_eq!(pool.resident_bytes(), 0);
        pool.route(0, 1);
        assert_eq!(pool.admit(0, 1, 0), AdmitOutcome::Refused);
        // and a fit still admits afterwards
        pool.route(0, 2);
        assert!(matches!(
            pool.admit(0, 2, 100),
            AdmitOutcome::Admitted { .. }
        ));
        assert_eq!(pool.resident_bytes(), 100);
    }

    /// **The floor holds: an admission for one layer may not take another layer below the
    /// floor**, even when the global order would. Once layer 0 is at its floor, layer 1's
    /// admissions replace layer 1's own residents instead.
    #[test]
    fn vram_pool_floor_guards_a_layer_from_other_layers() {
        let bytes_per = 100u64;
        // six slots total, floor of two: layer 0 fills the pool, layer 1 drains it to the floor
        // and then recycles its own residents
        let mut pool = VramPool::new(
            2,
            8,
            bytes_per,
            VramPoolOpts {
                budget: 6 * bytes_per,
                floor_slots: 2,
                upload_share: 1.0,
            },
        );
        for e in 0..6usize {
            pool.route(0, e);
            assert!(matches!(
                pool.admit(0, e, bytes_per),
                AdmitOutcome::Admitted { .. }
            ));
        }
        assert_eq!(pool.resident_entries(), 6);
        for e in 0..6usize {
            pool.route(1, e);
            let outcome = pool.admit(1, e, bytes_per);
            assert!(
                matches!(outcome, AdmitOutcome::Admitted { .. }),
                "layer 1 expert {e}: {outcome:?}"
            );
            let l0 = pool.resident_per_layer[0];
            assert!(l0 >= 2, "layer 0 fell below the floor at expert {e}: {l0}");
            assert!(pool.resident_bytes() <= 6 * bytes_per);
        }
        // layer 1 reached six residents ONLY by replacing its own: layer 0 keeps its two
        assert_eq!(pool.resident_per_layer[0], 2);
        assert_eq!(pool.resident_per_layer[1], 4);
    }

    /// **The upload share samples misses, deterministically**: share 1.0 admits every miss,
    /// share 0.0 none, and 0.01 admits roughly one in a hundred — enough to follow a shift,
    /// never every miss. Both sides of the sample are counted.
    #[test]
    fn vram_pool_upload_share_samples_misses() {
        let mut all = VramPool::new(
            2,
            4,
            100,
            VramPoolOpts {
                budget: 1000,
                floor_slots: 0,
                upload_share: 1.0,
            },
        );
        let picked = (0..1000u64)
            .filter(|i| all.miss_upload_sampled((i % 2) as usize, (i * 7 % 4) as usize))
            .count();
        assert_eq!(picked, 1000, "share 1.0 must admit every miss");

        let mut none = VramPool::new(
            2,
            4,
            100,
            VramPoolOpts {
                budget: 1000,
                floor_slots: 0,
                upload_share: 0.0,
            },
        );
        let picked = (0..1000u64)
            .filter(|i| none.miss_upload_sampled((i % 2) as usize, (i * 7 % 4) as usize))
            .count();
        assert_eq!(picked, 0, "share 0.0 must defer every miss");
        let c = none.counters_of(0);
        assert!(c.admissions_deferred > 0, "deferred misses are counted");

        let mut trickle = VramPool::new(
            2,
            4,
            100,
            VramPoolOpts {
                budget: 1000,
                floor_slots: 0,
                upload_share: 0.01,
            },
        );
        let picked = (0..10_000u64)
            .filter(|i| trickle.miss_upload_sampled((i % 2) as usize, (i * 7 % 4) as usize))
            .count();
        assert!(
            (25..=200).contains(&picked),
            "share 0.01 over 10k misses picked {picked} — not a 1% trickle"
        );
        let t = trickle.totals();
        assert_eq!(
            (t.admissions + t.admissions_deferred) as usize,
            10_000,
            "every miss is counted on one side of the sample"
        );
    }

    /// **The call clock advances once per routed MoE call** — nothing infers token boundaries
    /// from layer indices: same-layer consecutive routes are the normal case (one call's whole
    /// top-k), so a wraparound detector would misfire constantly.
    #[test]
    fn vram_pool_token_clock_advances_once_per_call() {
        let mut pool = VramPool::new(2, 4, 10, opts(1000));
        assert_eq!(pool.token(), 0);
        // one decode token = one cpu_ffn call per MoE layer; the caller advances at each call
        pool.advance_token();
        assert_eq!(pool.token(), 1);
        // same layer again (another call, another token for that layer): still +1, no
        // layer-index arithmetic
        pool.advance_token();
        assert_eq!(pool.token(), 2);
    }

    /// **The counters land on the right layers, and the totals agree with them.**
    #[test]
    fn vram_pool_counters_are_per_layer() {
        let mut pool = VramPool::new(2, 4, 100, opts(400));
        pool.route(0, 0);
        assert!(matches!(
            pool.admit(0, 0, 100),
            AdmitOutcome::Admitted { .. }
        ));
        pool.route(0, 0); // hit
        pool.route(1, 0);
        assert!(matches!(
            pool.admit(1, 0, 100),
            AdmitOutcome::Admitted { .. }
        ));
        let c0 = pool.counters_of(0);
        assert_eq!((c0.hits, c0.misses, c0.bytes_uploaded), (1, 1, 100));
        let c1 = pool.counters_of(1);
        assert_eq!((c1.hits, c1.misses, c1.bytes_uploaded), (0, 1, 100));
        let t = pool.totals();
        assert_eq!((t.hits, t.misses, t.bytes_uploaded), (1, 2, 200));
        assert!((pool.hit_rate() - 1.0 / 3.0).abs() < 1e-12);
    }

    /// **`from_env` is gate-true only behind the flag** — the off path is what every existing
    /// test exercises (the gate is unset there), and the on path builds at the env budget.
    #[test]
    fn vram_pool_from_env_follows_the_gate() {
        // the gate is UNSET in the test process: the answer must be None, never an env panic
        if std::env::var_os("SERVEFOLD_VRAM_POOL").is_none() {
            assert!(VramPool::from_env(2, 4, 100).is_none());
        }
    }

    /// The minimal SFHEAD01 heads file: `pairs` pair records of `n` experts, every mean 0,
    /// every scale 1, every weight 0, every bias 0 — the scores are then all equal, the
    /// shortlist is the whole expert set in the sort's order, and the mechanics (issue, read,
    /// land, demand hit) is all the test needs from the head.
    #[cfg(feature = "gpu")]
    fn heads_bytes(pairs: usize, n: usize) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"SFHEAD01");
        b.extend_from_slice(&(pairs as u32).to_le_bytes());
        b.extend_from_slice(&(n as u32).to_le_bytes());
        for i in 0..pairs as u32 {
            b.extend_from_slice(&i.to_le_bytes()); // the pair's layer, == its index
            for _ in 0..n {
                b.extend_from_slice(&0f32.to_le_bytes()); // mean
            }
            for _ in 0..n {
                b.extend_from_slice(&1f32.to_le_bytes()); // scale
            }
            for _ in 0..n {
                b.extend_from_slice(&0f32.to_le_bytes()); // bias
            }
            for _ in 0..n * n {
                b.extend_from_slice(&0f32.to_le_bytes()); // w, row-major
            }
        }
        b
    }

    /// **THE SEAM'S LAYER-AHEAD PREFETCH: THE COUNTERS MOVE, THE LOGITS DO NOT.** The fixture
    /// loads tiered (`SERVEFOLD_MOE_TIERS` = one expert's bytes + 1: ONE tier-1 resident per
    /// layer, the rest on disk, the fetch cache ~one entry) with the pool FORCED TO MISS
    /// (`SERVEFOLD_VRAM_POOL=1`, a 1-byte budget: nothing ever admits, so every routed expert
    /// takes the host miss path through the tier fetch). With a heads file written here, a
    /// step of the device chain issues layer L+1's reads through `route_prefetch_issue` —
    /// `TIER_PREFETCH_READS` above zero — and its demand use of the predicted disk expert
    /// consumes the pending record: `TIER_PREFETCH_HITS` above zero. The SAME steps on the
    /// SAME fixture loaded WITHOUT heads produce the same logits BIT FOR BIT: a prefetch
    /// moves reads, never arithmetic. (The fixture routes BOTH of its two experts every
    /// token, and one of the two sits on disk in every layer, so the hit needs no quality
    /// from the head.) Skips without a Vulkan device or the fixture. Sorted LAST on purpose:
    /// the test arms the pool gate's read-once LazyLocks and sets process env (cleaned at
    /// the end), so every other pool test's premise — the gate unset, `from_env` answering
    /// None — must already have been exercised before this one runs. Needs the `gpu`
    /// feature: the seam and the device chain live behind it.
    #[cfg(all(test, feature = "gpu"))]
    #[test]
    fn vram_pool_z_seam_prefetch_hits_and_leaves_the_logits_untouched() {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _gate = LOCK.lock().unwrap();
        if unsafe { modelfold::gpu::Vk::load() }.is_err() {
            eprintln!("vram-pool seam test: no Vulkan device — skipping");
            return;
        }
        let dir = std::env::var("PEREGRINE_GGUF_FIXTURES")
            .unwrap_or_else(|_| "/home/ctown-admin/factory/peewee-models/fixtures".into());
        let path = std::path::PathBuf::from(dir).join("tiny-qwen4-00001-of-00002.gguf");
        if !path.exists() {
            eprintln!("vram-pool seam test: fixture absent — skipping");
            return;
        }
        use modelfold::simt::Carrier;
        std::env::set_var("SERVEFOLD_MOE_TIERS", "1");
        std::env::set_var("SERVEFOLD_MOE_TIER0_BYTES", "0");
        let m0 = crate::serve::model::load_model_qwen4exp_gguf(
            path.to_str().unwrap(),
            Carrier::Q4,
            false,
        );
        let ebytes = m0.layers[0]
            .tiers
            .as_ref()
            .expect("the tier gate builds tables")
            .bytes[0];
        let per_layer = ebytes + 1;
        let heads_path = std::env::temp_dir().join("vram-pool-seam-prefetch-heads.f32");
        std::fs::write(
            &heads_path,
            heads_bytes(m0.cfg.layers - 1, m0.cfg.n_experts),
        )
        .expect("the heads fixture writes");
        std::env::set_var("SERVEFOLD_MOE_TIERS", per_layer.to_string());
        std::env::set_var("SERVEFOLD_ROUTE_HEADS", &heads_path);
        std::env::set_var("SERVEFOLD_VRAM_POOL", "1");
        std::env::set_var("SERVEFOLD_VRAM_POOL_BYTES", "1");
        crate::serve::model::tier_counters_reset();
        let dev_logits = {
            let m = crate::serve::model::load_model_qwen4exp_gguf(
                path.to_str().unwrap(),
                Carrier::Q4,
                false,
            );
            assert!(
                m.layers[0].tiers.as_ref().expect("tiered").heads.is_some(),
                "the heads file must arm the seam's issue for this test to mean anything"
            );
            let Some(mut g) = crate::serve::gpu::GpuDecode::new(&m, 64) else {
                eprintln!("vram-pool seam test: no Vulkan device — skipping");
                return;
            };
            let mut host = crate::serve::gpu::Qwen4Host::new(&m.cfg);
            let vocab = m.cfg.vocab.max(1);
            let mut last = Vec::new();
            for i in 0..3 {
                last = g.step_qwen4(&m, &mut host, (i * 7 + 3) % vocab).to_vec();
            }
            last
        };
        let reads =
            super::super::tiers::TIER_PREFETCH_READS.load(std::sync::atomic::Ordering::Relaxed);
        let hits =
            super::super::tiers::TIER_PREFETCH_HITS.load(std::sync::atomic::Ordering::Relaxed);
        crate::serve::model::tier_counters_reset();
        std::env::remove_var("SERVEFOLD_ROUTE_HEADS");
        let no_heads_logits = {
            let m = crate::serve::model::load_model_qwen4exp_gguf(
                path.to_str().unwrap(),
                Carrier::Q4,
                false,
            );
            assert!(
                m.layers[0]
                    .tiers
                    .as_ref()
                    .map(|t| t.heads.is_none())
                    .unwrap_or(true),
                "heads must be off on this load"
            );
            let Some(mut g) = crate::serve::gpu::GpuDecode::new(&m, 64) else {
                eprintln!("vram-pool seam test: no Vulkan device on the second context — skipping");
                return;
            };
            let mut host = crate::serve::gpu::Qwen4Host::new(&m.cfg);
            let vocab = m.cfg.vocab.max(1);
            let mut last = Vec::new();
            for i in 0..3 {
                last = g.step_qwen4(&m, &mut host, (i * 7 + 3) % vocab).to_vec();
            }
            last
        };
        std::env::remove_var("SERVEFOLD_VRAM_POOL");
        std::env::remove_var("SERVEFOLD_VRAM_POOL_BYTES");
        std::env::remove_var("SERVEFOLD_MOE_TIERS");
        std::env::remove_var("SERVEFOLD_MOE_TIER0_BYTES");
        let _ = std::fs::remove_file(&heads_path);
        assert!(
            reads > 0,
            "the issue must count prefetch reads (got {reads})"
        );
        assert!(
            hits > 0,
            "the demand use must consume a pending prefetch as a hit (got {hits})"
        );
        assert_eq!(
            dev_logits, no_heads_logits,
            "the layer-ahead prefetch must leave the logits bit for bit"
        );
    }
}
