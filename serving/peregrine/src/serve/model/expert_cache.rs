//! **THE EXPERT CACHE POLICY** — recency + frequency residency for experts, as a pure component.
//!
//! The measured result this serves (llama.cpp, Qwen4-35B-A3B): the hot-expert set is skewed AND
//! it shifts with the prompt — top 10% of experts take 37% of the activations, and a static set
//! learned on 8 prompts hit 30.6% where a recency + frequency cache hit 52–60% on the same
//! trace. The policy that produced those numbers is frequency classes with a half-life and LRU
//! inside a class; this module builds exactly that as a component with **no dependency on model
//! types**: it takes expert ids and a capacity in slots and answers hit or miss and whom to
//! evict. No locks, no I/O — [`TierCache`](super::tiers::TierCache) holds the payloads and the
//! byte budget; this holds the order. Denominated in SLOTS, a later VRAM pool maps its objects
//! to slot counts and reuses the component unchanged.
//!
//! Bookkeeping per expert: a frequency counter with exponential decay — on every routed use the
//! counter is aged to the current token (`freq ← freq·2^(−Δtoken/half-life)`, then `+1`) — and a
//! last-use stamp. The eviction order is by frequency class (⌊log2 freq⌋, hottest class first)
//! with least-recently-used inside a class. The decay is applied LAZILY: a stored counter is
//! aged to `now` when a victim is picked (or the expert used), so an expert that fired hard and
//! then went idle sinks into the bottom class as tokens pass and loses its slot to fresher
//! experts — the property that lets the cache follow a prompt switch. A ghost keeps its use
//! stream after eviction: the uses an expert receives while NOT resident still accumulate, so a
//! re-fetched expert re-enters with the frequency it just earned.

use std::collections::HashMap;

/// The frequency half-life of the measured policy, in tokens: a counter halves every 128 tokens
/// without use.
pub const DEFAULT_HALF_LIFE_TOKENS: f64 = 128.0;

/// The frequency classes cap at ⌊log2 freq⌋ = 15; nothing in this workload reaches it (the
/// steady-state counter of an expert used on every token at the default half-life is ≈184, class 7).
const MAX_CLASS: u8 = 15;

/// What [`ExpertCache::touch`] answers for one routed use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheDecision {
    /// The expert was resident — the caller uses its cached payload.
    Hit,
    /// The expert was not resident; the caller may fetch it and complete with
    /// [`ExpertCache::insert`]. `evict` names the expert whose slot to take first — `None` when
    /// a slot is free. The advice is advisory: [`ExpertCache::insert`] self-heals and evicts the
    /// policy's own victim if the slot situation changed in between.
    MissInsert {
        /// The eviction the policy names, when the cache is at capacity.
        evict: Option<u32>,
    },
    /// A zero-slot cache can never admit; the caller should not insert.
    MissNoInsert,
}

/// The eviction policy a [`super::tiers::TierCache`] runs: today's plain LRU or the new
/// recency + frequency policy. `SERVEFOLD_TIER_POLICY` names one; `lru` stays the default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PolicyKind {
    /// Least-recently-used over the fetched experts — the committed behaviour.
    #[default]
    Lru,
    /// Frequency classes with a half-life ([`DEFAULT_HALF_LIFE_TOKENS`]), LRU inside a class.
    Freq,
}

impl PolicyKind {
    /// Parses the gate's value: `lru` or `freq`, nothing else. Pure — the env read lives in
    /// `tiers.rs` next to the other gates.
    ///
    /// # Errors
    ///
    /// Anything but `lru`/`freq`, verbatim — a mistyped gate must refuse loudly, the way
    /// `SERVEFOLD_MOE_TIERS` does.
    pub fn parse(s: &str) -> Result<PolicyKind, String> {
        match s {
            "lru" => Ok(PolicyKind::Lru),
            "freq" => Ok(PolicyKind::Freq),
            other => Err(format!(
                "not a tier policy: {other:?} (expected lru or freq)"
            )),
        }
    }

    /// The gate value that selects this policy.
    pub fn as_str(self) -> &'static str {
        match self {
            PolicyKind::Lru => "lru",
            PolicyKind::Freq => "freq",
        }
    }
}

/// One expert's use stream: the decayed use counter, its last-use token, the token the counter
/// is aged to, and residency.
#[derive(Clone, Copy, Debug)]
struct UseStats {
    freq: f64,
    last: u64,
    asof: u64,
    resident: bool,
}

/// The recency + frequency expert cache: `capacity_slots` slots keyed by expert id, answering
/// [`CacheDecision`] per routed use. Pure — no locks, no I/O, no model types. The same component
/// manages a VRAM pool later: slots are slots.
pub struct ExpertCache {
    capacity: usize,
    half_life: f64,
    /// every expert ever routed here — residents AND ghosts (evicted experts keep their use
    /// stream, so a re-fetch re-enters with earned frequency). Bounded by the layer's expert
    /// count when the ids are layer-local; [`Self::prune_ghosts`] bounds it when they are not.
    uses: HashMap<u32, UseStats>,
    /// how many entries of `uses` are resident
    resident_count: usize,
    touches: u64,
    hits: u64,
    inserts: u64,
    evictions: u64,
}

impl ExpertCache {
    /// A cache of `capacity_slots` slots at the default half-life ([`DEFAULT_HALF_LIFE_TOKENS`]).
    pub fn new(capacity_slots: usize) -> ExpertCache {
        ExpertCache::with_half_life(capacity_slots, DEFAULT_HALF_LIFE_TOKENS)
    }

    /// A cache of `capacity_slots` slots whose frequency counters halve every `half_life_tokens`
    /// tokens without use.
    ///
    /// # Panics
    ///
    /// A half-life that is not finite and above zero: the decay is `2^(−Δ/half_life)`.
    pub fn with_half_life(capacity_slots: usize, half_life_tokens: f64) -> ExpertCache {
        assert!(
            half_life_tokens.is_finite() && half_life_tokens > 0.0,
            "expert cache: the half-life must be finite and above zero, got {half_life_tokens}"
        );
        ExpertCache {
            capacity: capacity_slots,
            half_life: half_life_tokens,
            uses: HashMap::new(),
            resident_count: 0,
            touches: 0,
            hits: 0,
            inserts: 0,
            evictions: 0,
        }
    }

    /// The decay factor over `dt` tokens.
    fn decay(dt: u64, half_life: f64) -> f64 {
        f64::exp2(-(dt as f64) / half_life)
    }

    /// The frequency class of a counter: ⌊log2 freq⌋, floored at 0 (a counter below 2 — one use,
    /// or decayed remains of one — is class 0) and capped at [`MAX_CLASS`].
    fn class_of(freq: f64) -> u8 {
        if freq < 2.0 {
            0
        } else {
            let c = freq.log2().floor();
            if c >= f64::from(MAX_CLASS) {
                MAX_CLASS
            } else {
                c as u8
            }
        }
    }

    /// Ages EVERY use stream to `now` — the lazy half of the decay: a stored counter is only
    /// brought current when something reads it (a victim pick or a use of its own expert), so
    /// an idle expert's class falls as tokens pass without anyone paying per token.
    fn sweep(&mut self, now: u64) {
        for st in self.uses.values_mut() {
            let dt = now.saturating_sub(st.asof);
            if dt > 0 {
                st.freq *= Self::decay(dt, self.half_life);
                st.asof = now;
            }
        }
    }

    /// The eviction order's head: the resident expert of the LOWEST frequency class, least
    /// recently used inside the class (ties on the token break by expert id, so the pick is
    /// deterministic). Ages the counters to `now` first — see [`Self::sweep`].
    fn victim_inner(&mut self, now: u64, except: Option<u32>) -> Option<u32> {
        match except {
            Some(e) => self.victim_inner_excluding(now, &[e]),
            None => self.victim_inner_excluding(now, &[]),
        }
    }

    /// [`Self::victim_inner`] over an exclusion LIST — the floor guard a VRAM pool needs: a
    /// layer holding its guaranteed minimum of residents is not a victim for another layer's
    /// admission, so the pool names those ids here and the order walks past them.
    fn victim_inner_excluding(&mut self, now: u64, except: &[u32]) -> Option<u32> {
        self.sweep(now);
        let mut best: Option<(u8, u64, u32)> = None;
        for (&e, st) in &self.uses {
            if !st.resident || except.contains(&e) {
                continue;
            }
            let key = (Self::class_of(st.freq), st.last, e);
            if best.is_none_or(|b| key < b) {
                best = Some(key);
            }
        }
        best.map(|(_, _, e)| e)
    }

    /// Routes one use of `expert` at `token`: ages and bumps the expert's frequency counter,
    /// stamps the recency, and answers whether the payload is resident — and on a miss, whom to
    /// evict to make the insert fit. A use of a NON-resident expert still feeds its use stream:
    /// that is the ghost half of the policy.
    pub fn touch(&mut self, expert: u32, token: u64) -> CacheDecision {
        self.touches += 1;
        let was_resident = {
            let st = self.uses.entry(expert).or_insert(UseStats {
                freq: 0.0,
                last: token,
                asof: token,
                resident: false,
            });
            let dt = token.saturating_sub(st.asof);
            if dt > 0 {
                st.freq *= Self::decay(dt, self.half_life);
                st.asof = token;
            }
            st.freq += 1.0;
            st.last = token;
            st.resident
        };
        if was_resident {
            self.hits += 1;
            return CacheDecision::Hit;
        }
        if self.capacity == 0 {
            return CacheDecision::MissNoInsert;
        }
        if self.resident_count < self.capacity {
            return CacheDecision::MissInsert { evict: None };
        }
        CacheDecision::MissInsert {
            evict: self.victim_inner(token, Some(expert)),
        }
    }

    /// Completes a miss: makes `expert` resident at `token`, evicting the policy's victim when
    /// the cache is at capacity. Returns the expert evicted, if any — the caller owes that
    /// expert's payload drop. Self-healing: if the advice from [`Self::touch`] went stale (a
    /// racing insert took the slot), the victim is re-picked here, so the slot bound holds
    /// without the caller replaying the advice. Re-inserting a resident expert is a refresh.
    /// Returns `None` without effect on a zero-slot cache.
    pub fn insert(&mut self, expert: u32, token: u64) -> Option<u32> {
        self.insert_inner(expert, token, &[])
    }

    /// [`Self::insert`] whose victim pick SKIPS every id in `except` — the floor guard's twin
    /// at insert time: the policy's one slot victim must not come from a layer the admitting
    /// caller may not corner. Every other property of [`Self::insert`] is unchanged.
    pub fn insert_except(&mut self, expert: u32, token: u64, except: &[u32]) -> Option<u32> {
        self.insert_inner(expert, token, except)
    }

    fn insert_inner(&mut self, expert: u32, token: u64, except: &[u32]) -> Option<u32> {
        if self.capacity == 0 {
            return None;
        }
        let already = {
            let st = self.uses.entry(expert).or_insert(UseStats {
                freq: 0.0,
                last: token,
                asof: token,
                resident: false,
            });
            let dt = token.saturating_sub(st.asof);
            if dt > 0 {
                st.freq *= Self::decay(dt, self.half_life);
                st.asof = token;
            }
            st.resident
        };
        if already {
            return None;
        }
        let victim = if self.resident_count >= self.capacity {
            self.victim_inner_excluding(token, except)
        } else {
            None
        };
        if let Some(v) = victim {
            self.evict(v);
        }
        let st = self.uses.get_mut(&expert).expect("touched above");
        st.resident = true;
        self.resident_count += 1;
        self.inserts += 1;
        self.prune_ghosts();
        victim
    }

    /// Drops `expert`'s residency, keeping its use stream (the ghost). A no-op on an expert the
    /// cache does not hold resident. Returns whether residency was dropped.
    pub fn evict(&mut self, expert: u32) -> bool {
        let Some(st) = self.uses.get_mut(&expert) else {
            return false;
        };
        if !st.resident {
            return false;
        }
        st.resident = false;
        self.resident_count -= 1;
        self.evictions += 1;
        true
    }

    /// The eviction order's head over the whole cache — the victim a byte-budget caller evicts
    /// when one policy victim was not enough (a payload wider than one slot). Ages the counters
    /// to `now`.
    pub fn next_victim(&mut self, now: u64) -> Option<u32> {
        self.victim_inner(now, None)
    }

    /// [`Self::next_victim`] skipping every id in `except` — the byte-loop twin of
    /// [`Self::insert_except`]: an eviction that may not take a layer below its floor walks
    /// past that layer's residents and names the next coldest it may take. `None` means every
    /// resident is excluded.
    pub fn next_victim_except(&mut self, now: u64, except: &[u32]) -> Option<u32> {
        self.victim_inner_excluding(now, except)
    }

    /// Forgets everything — counters included — keeping the capacity and the half-life. The
    /// seam a serving window reset goes through.
    pub fn reset(&mut self) {
        *self = ExpertCache::with_half_life(self.capacity, self.half_life);
    }

    /// The slot capacity the cache was built with.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// How many experts are resident right now.
    pub fn resident(&self) -> usize {
        self.resident_count
    }

    /// Whether `expert` is resident.
    pub fn holds(&self, expert: u32) -> bool {
        self.uses.get(&expert).is_some_and(|st| st.resident)
    }

    /// Test-only view of one expert's use stats — `(freq, last, asof, resident)`, the four
    /// numbers the eviction order reads. Compiled only under `cargo test`.
    #[cfg(test)]
    #[allow(
        dead_code,
        reason = "diagnostic for the pool equivalence tests; kept compiled \
                                so a failing run can print it without a rebuild"
    )]
    pub(crate) fn debug_use(&self, expert: u32) -> Option<(f64, u64, u64, bool)> {
        self.uses
            .get(&expert)
            .map(|st| (st.freq, st.last, st.asof, st.resident))
    }

    /// Hits over routed uses since construction or [`Self::reset`]; 0.0 before any use.
    pub fn hit_rate(&self) -> f64 {
        if self.touches == 0 {
            0.0
        } else {
            self.hits as f64 / self.touches as f64
        }
    }

    /// Routed uses seen since construction or [`Self::reset`].
    pub fn touches(&self) -> u64 {
        self.touches
    }

    /// Of those, the uses that hit.
    pub fn hits(&self) -> u64 {
        self.hits
    }

    /// Inserts performed (misses the caller chose to admit).
    pub fn inserts(&self) -> u64 {
        self.inserts
    }

    /// Residencies dropped, advisory victims included.
    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    /// Caps the ghost table: the use streams of non-resident experts, when the ids are NOT
    /// layer-local (a pooled VRAM cache over the whole model), can outgrow the resident set.
    /// Once `uses` passes `5·capacity` (floored at 1024), the coldest half of the ghosts goes —
    /// a ghost that kept receiving uses stays; the id order breaks cold ties, so the prune is
    /// deterministic. Residents are never touched.
    fn prune_ghosts(&mut self) {
        let keep = self.capacity.saturating_mul(4).max(1024) + self.capacity;
        if self.uses.len() <= keep {
            return;
        }
        let mut ghosts: Vec<(u32, f64)> = self
            .uses
            .iter()
            .filter(|(_, st)| !st.resident)
            .map(|(&e, st)| (e, st.freq))
            .collect();
        let floor = keep / 2;
        if ghosts.len() <= floor {
            return;
        }
        ghosts.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        let drop = ghosts.len() - floor;
        for (e, _) in ghosts.into_iter().take(drop) {
            self.uses.remove(&e);
        }
    }
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
// THE TRACE MODELS AND THE SIMULATION HARNESS — the hit-rate comparison the slice reports, pure
// and reusable from the test and from `examples/expert_cache_sim.rs` (which adds the file I/O
// for a real trace). The published table (llama.cpp, Qwen4-35B-A3B, pooled over the model's
// 256-expert layers at top-8): top 5% of experts take 22.2% of a layer's activations, top 10%
// 36.7%, top 20% 56.9%, top 30% 71.5%, top 50% 89.1% — uniform would give each expert 3.125%.
// The synthetic traces chase that table with a two-parameter model over RANKS (the hotness
// position, mapped to expert ids by a seeded shuffle): weight of rank i is
// `TRACE_GEOMETRIC^i + TRACE_FLOOR` — a geometric head plus a flat floor, the closest fit of the
// three families tried (Zipf, power-law mixture, geometric+floor; rms error ≈ 1.5 percentage
// points, max 2.1). A token's picks are its top-8 DISTINCT experts sampled by those weights —
// the same shape the router emits.
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// The activation-share breakpoints the published table reports, in experts of the layer's 256.
pub const PUBLISHED_BREAKPOINTS: [f64; 5] = [12.8, 25.6, 51.2, 76.8, 128.0];
/// The published activation shares at [`PUBLISHED_BREAKPOINTS`] (fractions of a layer's uses).
pub const PUBLISHED_SHARES: [f64; 5] = [0.222, 0.367, 0.569, 0.715, 0.891];
/// The trace model's geometric decay per rank.
pub const TRACE_GEOMETRIC: f64 = 0.981;
/// The trace model's flat floor every rank carries.
pub const TRACE_FLOOR: f64 = 0.0243;
/// The trace model's expert count per layer — the published model's own.
pub const TRACE_N_EXPERTS: u32 = 256;
/// The trace model's routed experts per token.
pub const TRACE_TOPK: usize = 8;

/// One routed token stream: per token, the experts its router picked (distinct, top-k).
pub type Trace = Vec<Vec<u32>>;

/// splitmix64 — the trace generators' PRNG. No `rand` dependency for a fixture.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f01(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// The cumulative rank weights of the trace model over `n_experts` ranks: prefix sums of the
/// normalized `TRACE_GEOMETRIC^i + TRACE_FLOOR`, ending at 1.0 — a CDF to sample by binary search.
fn rank_weights(n_experts: u32) -> Vec<f64> {
    let mut w: Vec<f64> = (0..n_experts)
        .map(|i| TRACE_GEOMETRIC.powi(i as i32) + TRACE_FLOOR)
        .collect();
    let tot: f64 = w.iter().sum();
    let mut acc = 0.0;
    for x in w.iter_mut() {
        acc += *x / tot;
        *x = acc;
    }
    let last = w.len() - 1;
    w[last] = 1.0;
    w
}

/// A rank → expert permutation, Fisher–Yates under the PRNG.
fn permutation(n_experts: u32, rng: &mut SplitMix64) -> Vec<u32> {
    let mut p: Vec<u32> = (0..n_experts).collect();
    for i in (1..p.len()).rev() {
        let j = (rng.next_u64() % (i as u64 + 1)) as usize;
        p.swap(i, j);
    }
    p
}

/// One token's `topk` DISTINCT experts: topk samples of the rank CDF, mapped through the
/// permutation, retried on a repeat (the router never picks an expert twice for one token).
fn pick_token(cdf: &[f64], perm: &[u32], topk: usize, rng: &mut SplitMix64) -> Vec<u32> {
    let mut picks: Vec<u32> = Vec::with_capacity(topk);
    for _ in 0..256 {
        let r = rng.next_f01();
        let at = cdf.partition_point(|&p| p < r).min(cdf.len() - 1);
        let e = perm[at];
        if !picks.contains(&e) {
            picks.push(e);
            if picks.len() == topk {
                return picks;
            }
        }
    }
    // unreachable for sane weights (the head probability is ~2%); fill by scan so the generator
    // can never loop forever on a degenerate distribution
    for &e in perm {
        if picks.len() == topk {
            break;
        }
        if !picks.contains(&e) {
            picks.push(e);
        }
    }
    picks
}

fn token_at(
    cdf: &[f64],
    perms: &[Vec<u32>],
    regime: usize,
    topk: usize,
    rng: &mut SplitMix64,
) -> Vec<u32> {
    pick_token(cdf, &perms[regime % perms.len()], topk, rng)
}

/// The STATIONARY skewed trace: one hot set for the whole stream, activation shares matching the
/// published table (see the module header for the model and its fit).
pub fn stationary_trace(tokens: usize, n_experts: u32, topk: usize, seed: u64) -> Trace {
    let cdf = rank_weights(n_experts);
    let perm = permutation(n_experts, &mut SplitMix64(seed));
    let mut rng = SplitMix64(seed ^ 0x5EED_0001);
    (0..tokens)
        .map(|_| pick_token(&cdf, &perm, topk, &mut rng))
        .collect()
}

/// The DRIFTING trace: two prompt regimes with different hot sets (two independent rank → expert
/// permutations, so their heads share only the flat floor), alternating every `regime_tokens`
/// tokens — the published result's "hot set shifts with the prompt".
pub fn drifting_trace(
    tokens: usize,
    n_experts: u32,
    topk: usize,
    regime_tokens: usize,
    seed: u64,
) -> Trace {
    let cdf = rank_weights(n_experts);
    let perms = vec![
        permutation(n_experts, &mut SplitMix64(seed)),
        permutation(n_experts, &mut SplitMix64(seed ^ 0xD21F_49A5_C0FF_EE01)),
    ];
    let mut rng = SplitMix64(seed ^ 0x5EED_0002);
    (0..tokens)
        .map(|t| token_at(&cdf, &perms, t / regime_tokens.max(1), topk, &mut rng))
        .collect()
}

/// The BURSTY trace: a fresh hot set every `burst_tokens` tokens (a new permutation per burst) —
/// the working set turns over faster than any static set can follow.
pub fn bursty_trace(
    tokens: usize,
    n_experts: u32,
    topk: usize,
    burst_tokens: usize,
    seed: u64,
) -> Trace {
    let cdf = rank_weights(n_experts);
    let mut rng = SplitMix64(seed ^ 0x5EED_0003);
    let mut perm = permutation(n_experts, &mut SplitMix64(seed));
    let mut out: Trace = Vec::with_capacity(tokens);
    for t in 0..tokens {
        if t % burst_tokens.max(1) == 0 {
            perm = permutation(n_experts, &mut SplitMix64(rng.next_u64()));
        }
        let picks = pick_token(&cdf, &perm, topk, &mut rng);
        out.push(picks);
    }
    out
}

/// The trace's empirical activation shares at [`PUBLISHED_BREAKPOINTS`]: uses per expert, hottest
/// first, cumulative with the same fractional convention the fit used (the 0.8 expert at the
/// 12.8 breakpoint contributes 0.8 of its count).
pub fn trace_shares(trace: &Trace, n_experts: u32) -> [f64; 5] {
    let mut counts = vec![0u64; n_experts as usize];
    let mut total = 0u64;
    for picks in trace {
        for &e in picks {
            counts[e as usize] += 1;
            total += 1;
        }
    }
    counts.sort_unstable_by(|a, b| b.cmp(a));
    let f_total = total as f64;
    let mut out = [0.0; 5];
    for (slot, &m) in PUBLISHED_BREAKPOINTS.iter().enumerate() {
        let k = (m as usize).min(counts.len() - 1);
        let frac = m - k as f64;
        let c: f64 = counts[..k].iter().sum::<u64>() as f64 + frac * counts[k] as f64;
        out[slot] = c / f_total;
    }
    out
}

/// Hit rate of PLAIN LRU over `trace` with `capacity` slots — the baseline the policy must beat.
/// Vec order as LRU order (back = hottest), exactly the shape the committed `TierCache` runs.
pub fn simulate_lru(trace: &Trace, capacity: usize) -> f64 {
    let mut lru: Vec<u32> = Vec::with_capacity(capacity);
    let (mut hits, mut uses) = (0u64, 0u64);
    for picks in trace {
        for &e in picks {
            uses += 1;
            if let Some(at) = lru.iter().position(|&x| x == e) {
                hits += 1;
                let v = lru.remove(at);
                lru.push(v);
            } else if capacity > 0 {
                if lru.len() >= capacity {
                    lru.remove(0);
                }
                lru.push(e);
            }
        }
    }
    if uses == 0 {
        0.0
    } else {
        hits as f64 / uses as f64
    }
}

/// Hit rate of STATIC PINNING: the `capacity` hottest experts of the trace's first
/// `learn_tokens` tokens, resident from the start and never changing — every use of an expert
/// outside the set is a miss, including during the learn window itself (the set is read back
/// over the whole trace, so its own learning tokens are scored too, without self-fulfilling).
pub fn simulate_pinned(trace: &Trace, capacity: usize, learn_tokens: usize) -> f64 {
    let mut counts: HashMap<u32, u64> = HashMap::new();
    for picks in trace.iter().take(learn_tokens) {
        for &e in picks {
            *counts.entry(e).or_insert(0) += 1;
        }
    }
    let mut pinned: Vec<(u64, u32)> = counts.into_iter().map(|(e, c)| (c, e)).collect();
    pinned.sort_unstable_by(|a, b| b.cmp(a));
    let pinned: std::collections::HashSet<u32> =
        pinned.into_iter().take(capacity).map(|(_, e)| e).collect();
    let (mut hits, mut uses) = (0u64, 0u64);
    for picks in trace {
        for &e in picks {
            uses += 1;
            if pinned.contains(&e) {
                hits += 1;
            }
        }
    }
    if uses == 0 {
        0.0
    } else {
        hits as f64 / uses as f64
    }
}

/// Hit rate of the recency + frequency policy ([`ExpertCache`]) at `half_life` tokens.
pub fn simulate_freq(trace: &Trace, capacity: usize, half_life: f64) -> f64 {
    let mut cache = ExpertCache::with_half_life(capacity, half_life);
    for (t, picks) in trace.iter().enumerate() {
        let token = t as u64;
        for &e in picks {
            if let CacheDecision::MissInsert { .. } = cache.touch(e, token) {
                cache.insert(e, token);
            }
        }
    }
    cache.hit_rate()
}

/// The capacities the comparison reports, as fractions of the expert count: 5%, the published
/// run's 1082-of-10240 ≈ 10.6%, and 30%.
pub const CAPACITY_PCTS: [f64; 3] = [0.05, 0.106, 0.30];
/// The half-lives the comparison sweeps: fast, the default, slow.
pub const FREQ_HALF_LIVES: [f64; 3] = [32.0, 128.0, 512.0];
/// The learn window of the static-pinning baseline, in tokens.
pub const PIN_LEARN_TOKENS: usize = 256;

/// One table row: a trace at one capacity, all five policies' hit rates.
#[derive(Debug)]
pub struct SimRow {
    /// the trace's name
    pub trace: String,
    /// the capacity in slots (a `CAPACITY_PCTS` fraction of the expert count, floored)
    pub slots: usize,
    /// the capacity as a fraction of the expert count
    pub pct: f64,
    /// plain LRU
    pub lru: f64,
    /// static pinning on the first [`PIN_LEARN_TOKENS`] tokens
    pub pinned: f64,
    /// the new policy at [`FREQ_HALF_LIVES`], in order
    pub freq: [f64; 3],
}

/// Runs the full comparison of one trace over [`CAPACITY_PCTS`].
pub fn run_comparison(trace_name: &str, trace: &Trace, n_experts: usize) -> Vec<SimRow> {
    CAPACITY_PCTS
        .iter()
        .map(|&pct| {
            let slots = ((pct * n_experts as f64) as usize).max(1);
            SimRow {
                trace: trace_name.to_string(),
                slots,
                pct,
                lru: simulate_lru(trace, slots),
                pinned: simulate_pinned(trace, slots, PIN_LEARN_TOKENS),
                freq: FREQ_HALF_LIVES.map(|hl| simulate_freq(trace, slots, hl)),
            }
        })
        .collect()
}

/// The comparison table as aligned text — what the test prints and the report quotes. Rates are
/// percentages, one decimal.
pub fn format_table(rows: &[SimRow]) -> String {
    let mut out = String::from(
        "trace          slots  cap    |   lru     pin   freq32  freq128  freq512\n\
         -------------- -----  -------|-------------------------------------\n",
    );
    for r in rows {
        out.push_str(&format!(
            "{:<14} {:>5}  {:>5.1}%  | {:>6.1}  {:>6.1}  {:>6.1}  {:>6.1}  {:>6.1}\n",
            r.trace,
            r.slots,
            r.pct * 100.0,
            r.lru * 100.0,
            r.pinned * 100.0,
            r.freq[0] * 100.0,
            r.freq[1] * 100.0,
            r.freq[2] * 100.0,
        ));
    }
    out
}
