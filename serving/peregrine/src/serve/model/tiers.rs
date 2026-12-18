//! **THE EXPERT TIER TABLE** (`SERVEFOLD_MOE_TIERS=<bytes>`) — which experts live where, and how
//! a non-resident one is fetched.
//!
//! The thesis this serves: a 36 GB-class MoE runs on an 8 GB device plus 15 GB of RAM because a
//! PLANNER decides, per expert, whether it is packed resident or left as a file location fetched
//! on demand. The decision is `apeiron::engine::plan_tiers` (laws P1–P4) over three tiers,
//! hottest first:
//!
//! * **tier 0 — device** — capped at [`DEVICE_TIER0_BYTES`], overridable per layer with
//!   `SERVEFOLD_MOE_TIER0_BYTES=<bytes>` (`0` disables the tier, so every expert lands in tier 1
//!   or on disk — how a host whose RAM is below the resident load runs the gate). No budget is
//!   readable from the GPU upload path without the `gpu` feature, so the default is the named
//!   constant here (the thesis' 8 GB card). In THIS slice tier-0 experts are packed resident
//!   beside tier 1's on the host; uploading them is the device lane's half.
//! * **tier 1 — CPU** — capped by `SERVEFOLD_MOE_TIERS=<bytes>`, PER LAYER: the caps are per
//!   tier and the plan runs per layer over that layer's experts.
//! * **tier 2 — disk** — unbounded. A tier-2 slot keeps its [`ExpertLoc`](super::ExpertLoc) and
//!   costs zero resident bytes at load.
//!
//! Inputs at load: `traffic` from the process route tally (`moe::stored_traffic`) when a prior
//! pass completed a window, else uniform; `bytes` per expert from `chart_bytes` on the carriers
//! the load loop packs with; `caps` from the two budgets and the unbounded disk tier. A planner
//! refusal falls back to all-resident and is logged, never swallowed — which is why the refusal
//! can only be exercised through [`plan_expert_tiers`] directly: with tier 2 unbounded, every
//! expert takes some tier.
//!
//! Serving: `cpu_ffn` reads the slot; a non-resident expert is fetched through the loader's own
//! expert body (the same read and the same `pack_proj_codebook` call, at the same carriers) into
//! a small per-layer fetch cache bounded by the tier-1 budget, the fetched evicting whichever
//! cached expert the cache's policy names. The policy is selectable inside the tier path:
//! `SERVEFOLD_TIER_POLICY=lru` (the default, least-recently-used) or `freq` — frequency classes
//! with a half-life in tokens and LRU inside a class, the pure component in
//! [`super::expert_cache`]. The same gate also carries the PLACEMENT policy `profile:<file>`:
//! the tier PLAN's traffic then comes from the route tally the file holds
//! ([`super::moe::route_tally_dump_if_armed`]'s format — a prior run's routing), the fetch
//! cache keeping its LRU under it. [`TIER_FETCHES`] counts every routed USE of a non-resident
//! expert — the quantity the planner's traffic prices (law T), and what `SERVEFOLD_MEM`
//! reports; [`TIER_FETCH_MISSES`] counts the subset that actually re-packed from disk,
//! [`TIER_CACHE_HITS`] the rest, and [`TIER_FETCH_BYTES`] prices every use at the expert's plan
//! bytes. Load-time tier-1 residents stay pinned; the LRU bounds the FETCHED working set.
//!
//! The GPU concatenation is NOT tiered in this slice: a model with on-disk experts is refused by
//! `GpuDecode` rather than silently uploading a partial expert set (the routed gemv's
//! `words_per_expert` stride assumes all of them).
//!
//! Accountancy note: the tier caps and the LRU are denominated in the PLANNER's bytes
//! (`chart_bytes` on the chosen carrier — the device-chart face), not in `face_bytes()`. On a
//! CPU run the shed pass drops that face, so the plan's bytes are a placement measure and
//! `mem.rs` reports the face bytes that are actually resident per tier.

use super::*;
use apeiron::engine::{plan_tiers, PlannerError};
use apeiron::gpu::simt::Carrier;
use apeiron::map::hashtrinity::Table;
use std::collections::HashMap;
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard};

/// Tier 0's cap: the device budget. A named constant because no GPU-upload budget is readable
/// without the `gpu` feature; the value is the thesis' 8 GB card.
pub const DEVICE_TIER0_BYTES: u64 = 8 * 1024 * 1024 * 1024;

/// Routed uses of non-resident experts (cache hits included) — the planner-consistent fetch cost.
pub static TIER_FETCHES: AtomicU64 = AtomicU64::new(0);
/// Uses that missed the per-layer LRU and re-packed from disk.
pub static TIER_FETCH_MISSES: AtomicU64 = AtomicU64::new(0);
/// Uses that hit the per-layer LRU.
pub static TIER_CACHE_HITS: AtomicU64 = AtomicU64::new(0);
/// Bytes moved to serve those uses, at the experts' plan bytes.
pub static TIER_FETCH_BYTES: AtomicU64 = AtomicU64::new(0);
/// Cached experts evicted by the LRU.
pub static TIER_EVICTIONS: AtomicU64 = AtomicU64::new(0);
/// **The prefetch bill** (`SERVEFOLD_ROUTE_HEADS`), counted apart from the demand path: reads
/// issued for predicted candidates that were not cached at issue time, prefetched experts a
/// later route used, and prefetched experts evicted or unused by the time the next token
/// passed. Every read settles into exactly one of the two outcomes, so reads = hits + wasted
/// once a run is done — the invariant the prefetch test pins.
pub static TIER_PREFETCH_READS: AtomicU64 = AtomicU64::new(0);
/// Prefetched experts a later route used.
pub static TIER_PREFETCH_HITS: AtomicU64 = AtomicU64::new(0);
/// Prefetched experts evicted or unused by the time the next token passed.
pub static TIER_PREFETCH_WASTED: AtomicU64 = AtomicU64::new(0);

/// The tier plan's inputs, as the loader takes them. `None` (`SERVEFOLD_MOE_TIERS` unset) is the
/// gate-off path; tests build one explicitly to pin budgets and traffic without touching the
/// environment.
#[derive(Clone, Debug)]
pub struct TierOpts {
    pub device_budget: u64,
    pub cpu_budget: u64,
    /// Per-layer traffic, when the process tally has data. `None` plans uniform traffic.
    pub traffic: Option<Vec<Vec<u64>>>,
}

/// The tier-0 (device resident) budget per layer: `SERVEFOLD_MOE_TIER0_BYTES=<bytes>`, defaulting
/// to [`DEVICE_TIER0_BYTES`] (the thesis' 8 GB card) when unset or empty. `0` disables the tier,
/// so every expert lands in tier 1 or on disk. Read only when the tier gate itself is on
/// ([`tier_opts_from_env`]); anything unparsable refuses loudly, the way a mistyped gate must.
fn tier0_budget_from_env() -> u64 {
    match std::env::var("SERVEFOLD_MOE_TIER0_BYTES") {
        Err(_) => DEVICE_TIER0_BYTES,
        Ok(v) if v.trim().is_empty() => DEVICE_TIER0_BYTES,
        Ok(v) => v
            .trim()
            .parse()
            .unwrap_or_else(|_| panic!("SERVEFOLD_MOE_TIER0_BYTES={v}: not a byte count")),
    }
}

/// The gate: `SERVEFOLD_MOE_TIERS=<bytes>` — the tier-1 (CPU resident) budget per layer. An
/// empty value is the unset gate; anything unparsable refuses loudly, the way a mistyped gate
/// must. The tier-0 budget beside it comes from `SERVEFOLD_MOE_TIER0_BYTES=<bytes>` (default
/// [`DEVICE_TIER0_BYTES`]).
///
/// Traffic: `SERVEFOLD_TIER_POLICY=profile:<file>` names the PLACEMENT's counts — the route
/// tally file a prior run wrote ([`profile_traffic_from_file`]), the profiled static placement
/// the desktop measures. Without it the traffic comes from the process route tally when a prior
/// serving pass completed a window (the first-pass/stored-table seam), else the loader plans
/// uniform traffic.
pub fn tier_opts_from_env() -> Option<TierOpts> {
    let v = std::env::var("SERVEFOLD_MOE_TIERS").ok()?;
    if v.trim().is_empty() {
        return None;
    }
    let cpu_budget: u64 = v
        .trim()
        .parse()
        .unwrap_or_else(|_| panic!("SERVEFOLD_MOE_TIERS={v}: not a byte count"));
    assert!(
        cpu_budget > 0,
        "SERVEFOLD_MOE_TIERS={v}: the tier-1 budget must be above zero"
    );
    let traffic = match profile_path_from_env() {
        Some(path) => Some(profile_traffic_from_file(&path)),
        None => super::moe::stored_traffic(),
    };
    Some(TierOpts {
        device_budget: tier0_budget_from_env(),
        cpu_budget,
        traffic,
    })
}

/// The `profile:<file>` form of `SERVEFOLD_TIER_POLICY`: the file path when the gate names the
/// profile form, `None` for every other value (`lru`, `freq`, unset, empty — the caller's own
/// process-tally traffic then). `profile:` with no path refuses: a profile without a tally is
/// a mistyped gate. The path is everything after the prefix, trimmed; a file that is missing,
/// unparseable, or carries a layer with no uses refuses in [`profile_traffic_from_file`].
fn profile_path_from_env() -> Option<String> {
    let Ok(v) = std::env::var("SERVEFOLD_TIER_POLICY") else {
        return None;
    };
    let t = v.trim();
    let path = t.strip_prefix("profile:")?;
    let path = path.trim();
    assert!(
        !path.is_empty(),
        "SERVEFOLD_TIER_POLICY={v}: profile: needs a tally file path"
    );
    Some(path.to_string())
}

/// **THE PROFILE'S TALLY** (`SERVEFOLD_TIER_POLICY=profile:<file>`): the per-layer, per-expert
/// selection counts one serving run wrote ([`super::moe::route_tally_dump_if_armed`]) — a
/// `<layers> <experts>` header, then `<layer> <expert> <count>` lines. The parse is the
/// oracle's (`examples/route_oracle.rs` reads the same shape) with one stricter rule: a layer
/// whose counts sum to zero refuses, because a layer the run never routed has no hot order to
/// place by and an index-order placement would silently pretend otherwise. The loader warns and
/// plans uniform for layers the file does not name ([`tier_traffic_row`]).
///
/// Refuses loudly — a panic naming the file and the fault — on a missing or unreadable file, a
/// bad header or line, an index outside the shape the header names, an empty tally, and the
/// no-use layer. Counts accumulate across duplicate lines, as the oracle's do.
pub(crate) fn profile_traffic_from_file(path: &str) -> Vec<Vec<u64>> {
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("SERVEFOLD_TIER_POLICY=profile:{path}: {e}"));
    let mut lines = text.lines();
    let header = lines
        .next()
        .unwrap_or_else(|| panic!("SERVEFOLD_TIER_POLICY=profile:{path}: empty"));
    let mut h = header.split_whitespace();
    let (n_layers, n_experts) = match (h.next(), h.next()) {
        (Some(l), Some(e)) => (
            l.parse::<usize>().unwrap_or_else(|_| {
                panic!(
                    "SERVEFOLD_TIER_POLICY=profile:{path}: header layers is not a count: \
                     {header:?}"
                )
            }),
            e.parse::<usize>().unwrap_or_else(|_| {
                panic!(
                    "SERVEFOLD_TIER_POLICY=profile:{path}: header experts is not a count: \
                     {header:?}"
                )
            }),
        ),
        _ => panic!(
            "SERVEFOLD_TIER_POLICY=profile:{path}: header is `<layers> <experts>`, got {header:?}"
        ),
    };
    assert!(
        n_layers > 0 && n_experts > 0,
        "SERVEFOLD_TIER_POLICY=profile:{path}: the header names {n_layers} layers of \
         {n_experts} experts — nothing to place by"
    );
    let mut counts = vec![vec![0u64; n_experts]; n_layers];
    for line in lines {
        let mut f = line.split_whitespace();
        let (l, e, c) = match (f.next(), f.next(), f.next()) {
            (Some(l), Some(e), Some(c)) => (l, e, c),
            _ => panic!(
                "SERVEFOLD_TIER_POLICY=profile:{path}: a line is `<layer> <expert> <count>`, \
                 got {line:?}"
            ),
        };
        let l: usize = l.parse().unwrap_or_else(|_| {
            panic!("SERVEFOLD_TIER_POLICY=profile:{path}: layer {l:?}: not a number")
        });
        let e: usize = e.parse().unwrap_or_else(|_| {
            panic!("SERVEFOLD_TIER_POLICY=profile:{path}: expert {e:?}: not a number")
        });
        let c: u64 = c.parse().unwrap_or_else(|_| {
            panic!("SERVEFOLD_TIER_POLICY=profile:{path}: count {c:?}: not a number")
        });
        assert!(
            l < n_layers && e < n_experts,
            "SERVEFOLD_TIER_POLICY=profile:{path}: line {line:?} outside the {n_layers}x\
             {n_experts} the header names"
        );
        counts[l][e] += c;
    }
    for (l, row) in counts.iter().enumerate() {
        assert!(
            row.iter().any(|&c| c > 0),
            "SERVEFOLD_TIER_POLICY=profile:{path}: layer {l} has no uses — a profile must name \
             every layer it places"
        );
    }
    counts
}

static TRAFFIC_SHAPE_WARNED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// The tally-vs-model shape warning, once per process: a profile that does not span the model.
fn warn_traffic_shape(have: usize, want: usize) {
    if TRAFFIC_SHAPE_WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    if have < want {
        eprintln!(
            "[moe-tiers] the profile's tally names {have} layers, the model has {want}: layers \
             {have}..{want} have no profiled order and plan uniform traffic"
        );
    } else {
        eprintln!(
            "[moe-tiers] the profile's tally names {have} layers, the model has {want}: its \
             rows past {want} are unused"
        );
    }
}

/// One layer's planner traffic: the caller's table — the process tally, or a `profile:<file>`
/// tally through [`tier_opts_from_env`] — when it names this layer, else the uniform row, which
/// is the loader's no-data plan. A table shorter than the model is the profile case that is
/// warned once ([`warn_traffic_shape`]) and planned uniform past its end; a table longer than
/// the model warns once too and the extra rows go unread. A row that disagrees with the model's
/// expert count refuses loudly, as it always has.
///
/// THE POOL'S STATIC EXCLUSION — one rule: when the VRAM pool's profiled static placement is
/// armed (`SERVEFOLD_VRAM_POOL_PROFILE` over an armed `SERVEFOLD_VRAM_POOL`), this layer's
/// statically placed experts (the tally's top ranks under the pool's per-layer static share,
/// [`super::vram_pool::pool_static_row`]) have their traffic ZEROED here, so the hottest-first plan gives
/// tier 1 the NEXT ranks — the device pool holds the static set, and a pool miss can never
/// find its expert resident in both the pool and tier 1. `expert_bytes` is the plan's per-expert
/// byte price, the fit measure the placement row shares.
pub(crate) fn tier_traffic_row(
    traffic: Option<&Vec<Vec<u64>>>,
    layer: usize,
    n_layers: usize,
    n_experts: usize,
    expert_bytes: u64,
) -> Vec<u64> {
    let Some(per_layer) = traffic else {
        // no traffic at all is also the no-profile case's shape: the placement ranks nothing
        // without a profile table, so the uniform row carries no exclusion
        return vec![1u64; n_experts];
    };
    if per_layer.len() != n_layers {
        warn_traffic_shape(per_layer.len(), n_layers);
    }
    match per_layer.get(layer) {
        Some(row) => {
            assert!(
                row.len() == n_experts,
                "tier traffic row {layer} has {} entries, want {n_experts}",
                row.len()
            );
            let mut row = row.clone();
            if let Some(static_set) =
                super::vram_pool::pool_static_row(layer, n_layers, expert_bytes)
            {
                for &e in &static_set {
                    row[e] = 0;
                }
            }
            row
        }
        None => vec![1u64; n_experts],
    }
}

/// The tier caches' eviction policy: `SERVEFOLD_TIER_POLICY=lru` (today's behaviour, the
/// default) or `freq` — the recency + frequency policy of [`super::expert_cache`]. The
/// `profile:<file>` form is NOT a cache policy: it names the PLACEMENT's traffic
/// ([`profile_path_from_env`], which [`tier_opts_from_env`] reads and refuses on) and the fetch
/// cache keeps its LRU under it. Meaningful only inside the tier path (`SERVEFOLD_MOE_TIERS`
/// set builds the caches; unset builds none). An empty value is the unset gate; anything
/// unparsable refuses loudly, the way a mistyped gate must. Read when a tier cache is BUILT —
/// [`TierCache::default`] — once per cache, no ambient state afterwards.
pub fn tier_policy_from_env() -> PolicyKind {
    let Ok(v) = std::env::var("SERVEFOLD_TIER_POLICY") else {
        return PolicyKind::Lru;
    };
    let t = v.trim();
    if t.is_empty() || t.starts_with("profile:") {
        return PolicyKind::Lru;
    }
    PolicyKind::parse(t).unwrap_or_else(|e| panic!("SERVEFOLD_TIER_POLICY={v}: {e}"))
}

/// The tier table's caps, hottest first: device, CPU, unbounded disk.
pub fn tier_caps(device_budget: u64, cpu_budget: u64) -> [u64; 3] {
    [device_budget, cpu_budget, u64::MAX]
}

/// The plan: one tier per expert, hottest first by routed traffic per byte (law P). The loader
/// calls this per layer with that layer's traffic; a refusal comes back verbatim for the caller
/// to log and fall back from.
///
/// # Errors
///
/// `plan_tiers`' own refusals: [`PlannerError::LengthMismatch`],
/// [`PlannerError::Overflow`], and [`PlannerError::Unplaceable`] naming the first expert in
/// storage order that no tier had room for.
pub fn plan_expert_tiers(
    traffic: &[u64],
    bytes: &[u64],
    caps: &[u64],
) -> Result<Vec<u32>, PlannerError> {
    plan_tiers(traffic, bytes, caps)
}

/// The planner bytes of ONE expert: `chart_bytes` on the gateup chart (`2·moe_dff × hidden`) plus
/// the down chart (`hidden × moe_dff`), at the carriers the load loop packs with — the same
/// `carrier_of` resolutions, so the plan and the pack cannot disagree about a size.
pub fn expert_plan_bytes(carrier: Carrier, keep: &[String], hidden: usize, moe_dff: usize) -> u64 {
    let gu = carrier_of(carrier, "gateup", keep);
    let dn = carrier_of(carrier, "down", keep);
    let hidden = u32::try_from(hidden).expect("hidden fits u32");
    let dff = u32::try_from(moe_dff).expect("moe_dff fits u32");
    chart_bytes(2 * dff, hidden, gu) + chart_bytes(hidden, dff, dn)
}

/// A shared-lock read of a tier table's mutexes, poisoned only by a panicking fetch.
fn tier_lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The per-layer state one MoE layer carries beside its slots when the gate is on: the plan, the
/// prices it was computed from, and the fetch path (checkpoint reader + LRU).
pub struct TierTable {
    /// tier id per expert, parallel to [`LayerW::experts`](super::LayerW) (0 device, 1 CPU, 2 disk).
    pub tier: Vec<u8>,
    /// the planner bytes per expert — the measure the caps and the LRU are denominated in.
    pub bytes: Vec<u64>,
    pub device_budget: u64,
    pub cpu_budget: u64,
    /// the carriers the load loop packed with — the fetch repacks identically.
    pub gateup_carrier: Carrier,
    pub down_carrier: Carrier,
    pub mirror: bool,
    pub hidden: usize,
    pub moe_dff: usize,
    /// the checkpoint reader (safetensors or GGUF): opens nothing until the first fetch.
    pub src: Mutex<TierSource>,
    /// the per-layer fetch cache of experts that were not resident at load, bounded by
    /// `cpu_budget`, run by the policy `SERVEFOLD_TIER_POLICY` selected at load.
    pub cache: Mutex<TierCache>,
    /// **The layer-ahead heads** (`SERVEFOLD_ROUTE_HEADS=<file>`): one ridge head per layer
    /// pair over the router logits ([`super::moe::RouteHeads`], exported by
    /// `tools/route-sim/predict.py --export-heads`), read once per model load. Layer `l`'s
    /// table carries them and scores layer `l + 1`'s experts from `l`'s logits;
    /// `None` — the variable unset, a refused file, a shape that disagrees with the model —
    /// arms nothing and the prefetch never runs.
    pub heads: Option<Arc<super::moe::RouteHeads>>,
    /// Per-layer profile summary (`reap`, `coact_top8`) loaded from `<model>.wfprof`, used by
    /// the post-prefill decode re-planner (`SERVEFOLD_REPLAN=1`).
    pub profile: Option<Arc<super::fold_profile::LayerProfileState>>,
    /// Post-prefill decode priority vector `[n_experts]` updated by [`Self::apply_decode_replan`].
    pub decode_priority: Mutex<Option<Vec<u64>>>,
}

impl TierTable {
    /// Bytes the fetch cache currently holds (the plan-byte measure, like the budget).
    pub fn cache_bytes(&self) -> u64 {
        tier_lock(&self.cache).resident_bytes()
    }
    /// How many fetched experts the fetch cache currently holds.
    pub fn cache_entries(&self) -> usize {
        tier_lock(&self.cache).entries_len()
    }
    /// The eviction policy the fetch cache runs — `SERVEFOLD_TIER_POLICY` at load time.
    pub fn cache_policy(&self) -> PolicyKind {
        tier_lock(&self.cache).policy()
    }
    /// Steps the fetch cache's token clock: ONE routed token passed through this layer.
    /// `cpu_ffn` calls this per token, so the frequency policy's half-life is denominated in
    /// tokens, not in routed uses — an expert picked at most once per token ages on the same
    /// scale the measured policy's 128-token half-life assumes.
    pub fn advance_token(&self) {
        tier_lock(&self.cache).advance();
    }

    /// **THE PREFETCH ISSUE'S RESIDENCY PASS** — over the head's candidates, in predicted-score
    /// order: a cached candidate is only refreshed (an LRU touch — the simulator's
    /// move-to-end; no frequency signal, no counters), a missing one gets the pending record
    /// and ONE prefetch read counted at issue ([`TIER_PREFETCH_READS`]) and is returned for
    /// the caller to fetch on the background threads. A candidate already pending — a read
    /// still in flight from an earlier issue — is not issued twice.
    pub fn prefetch_candidates(&self, candidates: &[usize]) -> Vec<usize> {
        let mut cache = tier_lock(&self.cache);
        let mut missing = Vec::new();
        for &e in candidates {
            if cache.peek(e).is_some() {
                if cache.policy == PolicyKind::Lru {
                    cache.refresh(e);
                }
            } else if !cache.pending.contains(&e) {
                cache.pending.push(e);
                TIER_PREFETCH_READS.fetch_add(1, Relaxed);
                missing.push(e);
            }
        }
        missing
    }

    /// **THE PREFETCH SETTLE** — whatever this layer's cache still holds pending was issued
    /// for the token whose demand pass just ran ([`crate::serve::model::moe::cpu_ffn`] calls
    /// this after the experts are applied) and went unused: one wasted prefetch each
    /// ([`TIER_PREFETCH_WASTED`]). Evictions settle their victims' pending as wasted
    /// immediately, so a pending record here was never evicted — it simply sat unused.
    pub fn settle_prefetch_wasted(&self) {
        let mut cache = tier_lock(&self.cache);
        TIER_PREFETCH_WASTED.fetch_add(cache.pending.len() as u64, Relaxed);
        cache.pending.clear();
    }

    /// Apply a post-prefill decode re-plan: protect promoted prompt-hot experts at the MRU end
    /// of the fetch cache, demote cold prefill stragglers toward eviction, and publish `priority`
    /// for layer-ahead prefetch scoring.
    pub fn apply_decode_replan(&self, new_tier: &[u32], priority: &[u64]) {
        {
            let mut cache = tier_lock(&self.cache);
            cache.reorder_by_priority(new_tier, priority);
        }
        let mut prio = tier_lock(&self.decode_priority);
        *prio = Some(priority.to_vec());
    }
}

/// The checkpoint reader a fetch goes through: the safetensors one or the GGUF one. Both open
/// nothing until the first fetch and keep their handles afterwards.
pub enum TierSource {
    /// The safetensors reader the `load_model_moe*` family builds: the loader's own tensor read
    /// (`Shards::get`'s semantics — a record lookup, a BF16 assert, little-endian `u16` words)
    /// but through a HEADER-ONLY parse and a `pread` of the tensor's own byte range, so a fetch
    /// never holds a whole shard the way a serving-time [`Shards`] would. Headers and file
    /// handles are cached per shard file.
    Safetensors(SafetensorsSource),
    /// The GGUF reader `load_model_qwen4exp_gguf_tiers` builds
    /// ([`GgufTierSource`]): the reader's own tensor table for the layer's three fused expert
    /// tensors, a per-expert slab `pread` from the split file that owns the tensor, and the same
    /// block decoders the resident load dequantized the slab with.
    Gguf(GgufTierSource),
}

/// The safetensors half of [`TierSource`].
pub struct SafetensorsSource {
    dir: String,
    /// single-file checkpoint (no `model.safetensors.index.json`)
    single: bool,
    /// sharded checkpoints: tensor name → shard file, from the index
    map: HashMap<String, String>,
    /// per shard file: the parsed header (tensor records + data blob offset)
    headers: HashMap<String, (Table<String, TRec>, usize)>,
    files: HashMap<String, std::fs::File>,
}

impl SafetensorsSource {
    /// Reads NO weight bytes: a single-file checkpoint is not opened here, and a sharded one
    /// parses only its index ( [`Shards::open`] loads a shard on the first `get`, which this
    /// reader never performs).
    pub fn open(dir: &str) -> SafetensorsSource {
        let single = std::path::Path::new(&format!("{dir}/model.safetensors")).exists();
        let map = if single {
            HashMap::new()
        } else {
            let sh = Shards::open(dir);
            let (sharded, map) = (sh.sharded, sh.map);
            assert!(
                sharded,
                "tiers: {dir} has neither model.safetensors nor a shard index"
            );
            map.iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect::<HashMap<_, _>>()
        };
        SafetensorsSource {
            dir: dir.to_string(),
            single,
            map,
            headers: HashMap::new(),
            files: HashMap::new(),
        }
    }

    fn file(&mut self, file: &str) -> &mut std::fs::File {
        self.files.entry(file.to_string()).or_insert_with(|| {
            std::fs::File::open(format!("{}/{}", self.dir, file))
                .unwrap_or_else(|e| panic!("tiers: open {file}: {e}"))
        })
    }

    /// One tensor as bf16 words, read from its own byte range.
    pub fn get(&mut self, name: &str) -> Vec<u16> {
        let file = if self.single {
            "model.safetensors".to_string()
        } else {
            self.map
                .get(name)
                .cloned()
                .unwrap_or_else(|| panic!("tiers: no shard carries {name}"))
        };
        if !self.headers.contains_key(&file) {
            let f = self.file(&file);
            let mut lenb = [0u8; 8];
            f.read_exact_at(&mut lenb, 0)
                .unwrap_or_else(|e| panic!("tiers: header of {file}: {e}"));
            let hlen = u64::from_le_bytes(lenb) as usize;
            let mut hb = vec![0u8; 8 + hlen];
            f.read_exact_at(&mut hb, 0)
                .unwrap_or_else(|e| panic!("tiers: header of {file}: {e}"));
            let (recs, data0) = parse_safetensors(&hb);
            self.headers.insert(file.clone(), (recs, data0));
        }
        let (recs, data0) = &self.headers[&file];
        let rec = recs
            .get(&name.to_string())
            .unwrap_or_else(|| panic!("tiers: {name} not in {file}"));
        assert!(
            rec.dtype == "BF16",
            "tiers: expected BF16 for {name}, got {}",
            rec.dtype
        );
        let n: usize = rec.shape.iter().product();
        let mut raw = vec![0u8; n * 2];
        let off = (data0 + rec.off.0) as u64;
        // the fetch path keeps the page-cache copy (warm re-fetch measured 1.35 ms against
        // 3.7 ms with a release — see gguf::read_at for where the release belongs)
        self.file(&file)
            .read_exact_at(&mut raw, off)
            .unwrap_or_else(|e| panic!("tiers: read {name}: {e}"));
        raw.chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect()
    }
}

/// The per-layer cache of FETCHED experts: `(expert, weights, plan bytes)`, vec order as LRU
/// order under the `lru` policy (back = hottest). Bounded by the tier-1 budget; an expert wider
/// than the whole budget still caches alone, because evicting it would make every use a refetch.
/// Under `SERVEFOLD_TIER_POLICY=freq` the vec is only a payload store and the eviction order is
/// [`ExpertCache`]'s — frequency classes with a half-life in tokens, LRU inside a class.
///
/// The `Default` impl is the seam the loader builds through (`TierCache::default()` in
/// `loaders.rs`), which is why the policy gate is read HERE, at construction: one env read per
/// built cache, no ambient state afterwards.
pub struct TierCache {
    policy: PolicyKind,
    /// the token clock: [`TierTable::advance_token`] steps it once per routed token per layer,
    /// and `touch`/`insert` read it as the frequency policy's notion of now.
    token: u64,
    entries: Vec<(usize, Arc<ExpertW>, u64)>,
    bytes: u64,
    /// the frequency policy, built lazily on the first insert — the slot capacity is the byte
    /// budget over the inserted expert's plan bytes. Per-layer experts share shapes, so the
    /// estimate is exact in practice; the byte loop in `insert` is the hard bound regardless.
    freq: Option<ExpertCache>,
    /// **The outstanding prefetches**: expert ids a layer-ahead issue counted a read for, in
    /// issue order, not yet used by a route. A demand use consumes the record as a prefetch
    /// hit, an eviction of the expert settles it as wasted, and
    /// [`TierTable::settle_prefetch_wasted`] settles whatever survives the token's demand
    /// pass as wasted — so every read counted at issue is a hit or a wasted, never both,
    /// never neither. Empty whenever `SERVEFOLD_ROUTE_HEADS` is unset.
    pending: Vec<usize>,
}

impl Default for TierCache {
    /// The loader's constructor: the policy comes from `SERVEFOLD_TIER_POLICY`.
    fn default() -> TierCache {
        TierCache {
            policy: tier_policy_from_env(),
            token: 0,
            entries: Vec::new(),
            bytes: 0,
            freq: None,
            pending: Vec::new(),
        }
    }
}

/// Drops one expert's payload from the vec store, returning whether it was there. A free
/// function over the fields so the freq path can call it while holding `&mut` into `self.freq`.
fn take_payload(
    entries: &mut Vec<(usize, Arc<ExpertW>, u64)>,
    bytes: &mut u64,
    expert: usize,
) -> bool {
    let Some(at) = entries.iter().position(|&(e, _, _)| e == expert) else {
        return false;
    };
    let old = entries.remove(at);
    *bytes -= old.2;
    true
}

/// Drops one expert's pending prefetch record as wasted — the expert was just evicted and can
/// never be used. A free function over the field, so the freq path can call it while holding
/// `&mut` into `self.freq`.
fn settle_evicted_wasted(pending: &mut Vec<usize>, expert: usize) {
    if let Some(at) = pending.iter().position(|&e| e == expert) {
        pending.remove(at);
        TIER_PREFETCH_WASTED.fetch_add(1, Relaxed);
    }
}

impl TierCache {
    /// The policy the cache was built with.
    pub fn policy(&self) -> PolicyKind {
        self.policy
    }

    /// Steps the token clock one routed token.
    fn advance(&mut self) {
        self.token = self.token.wrapping_add(1);
    }

    /// Bumps `expert` to hottest and returns its weights, when cached. Under `freq` the hit
    /// itself is a frequency signal — this is where the use stream is fed.
    /// A read-only classification for the parallel fetch's pass: the cached expert WITHOUT
    /// the LRU refresh and without the counters — the use-time touch stays in the caller's
    /// routed order, so the cache's trajectory is the serial path's exactly.
    pub fn peek(&self, expert: usize) -> Option<Arc<ExpertW>> {
        self.entries
            .iter()
            .find(|&&(e, _, _)| e == expert)
            .map(|(_, w, _)| w.clone())
    }

    /// A DEMAND use's touch: the cache refresh, and — when a prefetch was issued for this
    /// expert and no use consumed the record yet — the prefetch hit this use just paid off.
    fn touch(&mut self, expert: usize) -> Option<Arc<ExpertW>> {
        let hit = self.touch_entry(expert)?;
        self.consume_pending_hit(expert);
        Some(hit)
    }

    /// The touch proper, without the prefetch accounting.
    fn touch_entry(&mut self, expert: usize) -> Option<Arc<ExpertW>> {
        match self.policy {
            PolicyKind::Lru => {
                let at = self.entries.iter().position(|&(e, _, _)| e == expert)?;
                let entry = self.entries.remove(at);
                let weights = entry.1.clone();
                self.entries.push(entry);
                Some(weights)
            }
            PolicyKind::Freq => {
                let e = u32::try_from(expert).expect("expert id fits u32");
                let token = self.token;
                // no policy cache yet ⟺ nothing was ever inserted ⟹ a miss, slot free
                let decision = match &mut self.freq {
                    Some(cache) => cache.touch(e, token),
                    None => CacheDecision::MissInsert { evict: None },
                };
                if decision != CacheDecision::Hit {
                    return None;
                }
                let at = self.entries.iter().position(|&(x, _, _)| x == expert)?;
                Some(self.entries[at].1.clone())
            }
        }
    }

    /// Consumes a pending prefetch record as a hit, when one is outstanding for `expert`.
    fn consume_pending_hit(&mut self, expert: usize) {
        if let Some(at) = self.pending.iter().position(|&e| e == expert) {
            self.pending.remove(at);
            TIER_PREFETCH_HITS.fetch_add(1, Relaxed);
        }
    }

    /// The prefetch path's refresh of an already-cached candidate: recency only, no frequency
    /// signal, no counters, no pending consumption — the simulator's move-to-end.
    fn refresh(&mut self, expert: usize) {
        if let Some(at) = self.entries.iter().position(|&(e, _, _)| e == expert) {
            let entry = self.entries.remove(at);
            self.entries.push(entry);
        }
    }

    /// The victim of an eviction can never be used: a prefetch still pending for it is wasted.
    fn settle_evicted(&mut self, expert: usize) {
        if let Some(at) = self.pending.iter().position(|&e| e == expert) {
            self.pending.remove(at);
            TIER_PREFETCH_WASTED.fetch_add(1, Relaxed);
        }
    }

    /// A DEMAND miss's insert: the payload a route just fetched. A prefetch still pending for
    /// this expert is consumed as a hit — the route predicted it, whether the route found the
    /// prefetch's payload or fetched its own identical one (the double read is that demand
    /// miss above). `pub(crate)` so the prefetch tests can drive the demand commits directly.
    pub(crate) fn insert_demand(
        &mut self,
        expert: usize,
        weights: Arc<ExpertW>,
        bytes: u64,
        budget: u64,
    ) {
        self.consume_pending_hit(expert);
        self.insert(expert, weights, bytes, budget);
    }

    /// THE PREFETCH COMMIT: the background fetch's payload lands as cache content. An entry
    /// that appeared in the meantime — a demand fetch, an earlier prefetch — is left exactly
    /// as it is; this payload was counted at issue and settles through the entry that stands.
    /// `pub(crate)` so the prefetch tests can drive the commits directly.
    pub(crate) fn insert_prefetch(
        &mut self,
        expert: usize,
        weights: Arc<ExpertW>,
        bytes: u64,
        budget: u64,
    ) {
        if self.peek(expert).is_some() {
            return;
        }
        self.insert(expert, weights, bytes, budget);
    }

    /// Inserts at hottest, evicting until the budget holds again — under `lru` the least
    /// recently used entries, under `freq` whichever experts the policy names (lowest frequency
    /// class, least recently used inside the class). Every evicted expert settles its own
    /// pending prefetch as wasted.
    fn insert(&mut self, expert: usize, weights: Arc<ExpertW>, bytes: u64, budget: u64) {
        match self.policy {
            PolicyKind::Lru => {
                if let Some(at) = self.entries.iter().position(|&(e, _, _)| e == expert) {
                    let old = self.entries.remove(at);
                    self.bytes -= old.2;
                }
                self.bytes += bytes;
                self.entries.push((expert, weights, bytes));
                while self.bytes > budget && self.entries.len() > 1 {
                    let evicted = self.entries.remove(0);
                    self.bytes -= evicted.2;
                    self.settle_evicted(evicted.0);
                    TIER_EVICTIONS.fetch_add(1, Relaxed);
                }
            }
            PolicyKind::Freq => {
                let slots = ((budget / bytes.max(1)) as usize).max(1);
                let cache = self.freq.get_or_insert_with(|| ExpertCache::new(slots));
                let token = self.token;
                let e = u32::try_from(expert).expect("expert id fits u32");
                if let Some(at) = self.entries.iter().position(|&(x, _, _)| x == expert) {
                    let old = self.entries.remove(at);
                    self.bytes -= old.2;
                }
                let victim = cache.insert(e, token);
                if let Some(v) = victim {
                    take_payload(&mut self.entries, &mut self.bytes, v as usize);
                    settle_evicted_wasted(&mut self.pending, v as usize);
                    TIER_EVICTIONS.fetch_add(1, Relaxed);
                }
                self.bytes += bytes;
                self.entries.push((expert, weights, bytes));
                while self.bytes > budget && self.entries.len() > 1 {
                    let Some(v) = cache.next_victim(token) else {
                        break;
                    };
                    if take_payload(&mut self.entries, &mut self.bytes, v as usize) {
                        settle_evicted_wasted(&mut self.pending, v as usize);
                        TIER_EVICTIONS.fetch_add(1, Relaxed);
                    } else {
                        // the policy holds a resident id whose payload is already gone — drop
                        // the reservation so the policy and the vec agree again
                        cache.evict(v);
                    }
                }
            }
        }
    }

    fn resident_bytes(&self) -> u64 {
        self.bytes
    }

    fn entries_len(&self) -> usize {
        self.entries.len()
    }

    fn reorder_by_priority(&mut self, new_tier: &[u32], priority: &[u64]) {
        if self.policy != PolicyKind::Lru || self.entries.len() <= 1 {
            return;
        }
        // Index 0 = LRU (evicted first), back = MRU (protected). Place promoted experts
        // (`new_tier <= 1`) and higher blended priority at the back: sort the positions, then
        // permute the entries by them (each position is taken exactly once).
        let mut entries: Vec<Option<(usize, Arc<ExpertW>, u64)>> =
            self.entries.drain(..).map(Some).collect();
        let mut order: Vec<usize> = (0..entries.len()).collect();
        order.sort_by(|&pos_a, &pos_b| {
            let ea = entries[pos_a].as_ref().expect("untaken").0;
            let eb = entries[pos_b].as_ref().expect("untaken").0;
            let ta = u8::from(new_tier.get(ea).copied().unwrap_or(2) <= 1);
            let tb = u8::from(new_tier.get(eb).copied().unwrap_or(2) <= 1);
            let pa = priority.get(ea).copied().unwrap_or(0);
            let pb = priority.get(eb).copied().unwrap_or(0);
            ta.cmp(&tb)
                .then_with(|| pa.cmp(&pb))
                .then_with(|| pos_a.cmp(&pos_b))
        });
        self.entries = order
            .into_iter()
            .map(|pos| entries[pos].take().expect("each position once"))
            .collect();
    }
}

/// The tier fetch's refusal: an expert whose weights the CPU dispatcher cannot serve, named at
/// the fetch boundary instead of surfacing as an index panic inside a matvec worker. `face` is
/// the face kind ([`Proj::cpu_face`]'s name; `empty-slab` when the fetch's own read came back
/// empty) and `detail` carries what makes it unservable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TierError {
    /// the layer and expert the refused fetch was for
    pub layer: usize,
    pub expert: usize,
    /// which half refused: `gateup`/`down` for a face refusal, the GGUF slab name
    /// (`gate`/`up`/`down`) for an empty slab
    pub tensor: &'static str,
    /// the face kind, per [`Proj::cpu_face`]
    pub face: &'static str,
    /// what makes the face unservable
    pub detail: String,
}

impl std::fmt::Display for TierError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "tiers: layer {} expert {}: refusing `{}` — face `{}` cannot be served ({})",
            self.layer, self.expert, self.tensor, self.face, self.detail
        )
    }
}

impl std::error::Error for TierError {}

/// Fetch one non-resident expert through the loader's own expert body: the same read and the
/// same pack call (`pack_proj_codebook` for safetensors, `pack_proj_f32` for GGUF) at the same
/// carriers the load loop used, shed the same way, behind the layer's fetch cache and its
/// policy. A hit never touches the checkpoint; a miss packs from disk and then evicts, so the
/// cache holds at most the tier-1 budget.
///
/// **Refusals.** An expert whose faces the CPU dispatcher cannot serve — or whose GGUF slab
/// read came back empty — is refused HERE with a [`TierError`] naming the face kind, before
/// the cache and the counters see it: the failure is visible at fetch and never inside a
/// worker.
pub fn fetch_expert(
    table: &TierTable,
    layer: usize,
    expert: usize,
    loc: &ExpertLoc,
) -> Result<Arc<ExpertW>, TierError> {
    {
        let mut cache = tier_lock(&table.cache);
        if let Some(hit) = cache.touch(expert) {
            TIER_FETCHES.fetch_add(1, Relaxed);
            TIER_CACHE_HITS.fetch_add(1, Relaxed);
            TIER_FETCH_BYTES.fetch_add(table.bytes[expert], Relaxed);
            return Ok(hit);
        }
    }
    let t0 = std::time::Instant::now();
    let weights = fetch_expert_weights(table, layer, expert, loc)?;
    for (tensor, p) in [("gateup", &weights.gateup), ("down", &weights.down)] {
        if p.served_cpu_face().is_none() {
            return Err(TierError {
                layer,
                expert,
                tensor,
                face: p.cpu_face(),
                detail: "every stream the CPU dispatch reads is empty (a GPU-only or \
                         dead-face-shed pack)"
                    .to_string(),
            });
        }
    }
    let bytes = table.bytes[expert];
    {
        let mut cache = tier_lock(&table.cache);
        cache.insert_demand(expert, weights.clone(), bytes, table.cpu_budget);
        eprintln!(
            "[moe-tiers] layer {layer} expert {expert}: fetched {bytes} B in {:.1} ms (cache {} experts, {} B / budget {} B)",
            t0.elapsed().as_secs_f64() * 1e3,
            cache.entries_len(),
            cache.resident_bytes(),
            table.cpu_budget
        );
    }
    TIER_FETCHES.fetch_add(1, Relaxed);
    TIER_FETCH_MISSES.fetch_add(1, Relaxed);
    TIER_FETCH_BYTES.fetch_add(bytes, Relaxed);
    Ok(weights)
}

/// THE PACK BODY, NO COMMIT — the source read and the pack (safetensors' three tensors
/// under the source lock; GGUF's three slabs through the one body both paths run), and
/// NOTHING else: no cache operation, no counter. [`fetch_expert`] wraps this with the
/// touch/insert commit and the counters; the parallel driver's fallback arm — the source
/// its concurrent reads cannot serve ([`fetch_experts_parallel`]) — calls THIS, so a
/// fallback miss commits ONCE, at the use, through [`fetch_expert_use`], exactly where
/// the serial path's commit sat. (Falling back to [`fetch_expert`] itself double-committed:
/// its insert and counters ran here AND again in the caller's use-commit — the +2 fetches
/// and the relabeled hits the serving fixtures caught.)
pub(crate) fn fetch_expert_weights(
    table: &TierTable,
    layer: usize,
    expert: usize,
    loc: &ExpertLoc,
) -> Result<Arc<ExpertW>, TierError> {
    fetch_expert_weights_cached(table, layer, expert, loc, false)
}

/// [`fetch_expert_weights`] for THE POOL'S STATIC PLACEMENT: the identical pack body, with
/// the GGUF slabs' page cache released after the read (`gguf::read_at`'s fadvise DONTNEED).
/// The placement reads each slab ONCE — the expert then lives in VRAM — so the kernel's
/// cached copy is pure load transient, the load-time rule the tier fill already runs. The
/// demand fetch path KEEPS its cache (a warm re-fetch is 1.35 ms against 3.7 ms released —
/// the measured reason this is an arm and not the one body).
pub(crate) fn fetch_expert_weights_static(
    table: &TierTable,
    layer: usize,
    expert: usize,
    loc: &ExpertLoc,
) -> Result<Arc<ExpertW>, TierError> {
    fetch_expert_weights_cached(table, layer, expert, loc, true)
}

/// The body both arms run; `release_cache` picks the GGUF slab read.
fn fetch_expert_weights_cached(
    table: &TierTable,
    layer: usize,
    expert: usize,
    loc: &ExpertLoc,
    release_cache: bool,
) -> Result<Arc<ExpertW>, TierError> {
    let weights = {
        let mut src = tier_lock(&table.src);
        match &mut *src {
            TierSource::Safetensors(s) => {
                let gw = s.get(&loc.gate);
                let uw = s.get(&loc.up);
                let dw = s.get(&loc.down);
                let mut gateup = pack_proj_codebook(
                    table.gateup_carrier,
                    &[&gw, &uw],
                    table.hidden,
                    table.mirror,
                );
                let mut down =
                    pack_proj_codebook(table.down_carrier, &[&dw], table.moe_dff, table.mirror);
                shed_dead_faces(&mut gateup, table.mirror);
                shed_dead_faces(&mut down, table.mirror);
                Arc::new(ExpertW { gateup, down })
            }
            TierSource::Gguf(s) => {
                // the resident GGUF loader's expert body, slab for slab: the same
                // `dequant_range`-shaped read (the tensor table's offset, the reader's block
                // decoders) and the same pack call at the same carriers, one expert's
                // f32 transient at a time, so a fetched expert is bit-identical to the resident
                // one. FILE-PRECISION SERVING: the same type dispatch the resident loop makes —
                // Q4_K gate/up 1:1 through the passthrough chart, Q5_K/Q6_K/Q8_0 slabs on their
                // OWN block bytes through the native face, anything else the role chart.
                let slab = loc.slab.as_ref().unwrap_or_else(|| {
                    panic!(
                        "tiers: GGUF fetch of {} without its slab offsets — only the GGUF loader \
                         builds a GGUF tier source",
                        loc.gate
                    )
                });
                // An EMPTY SLAB is the fetch's own read coming back with nothing (the real-pair
                // defect the SERVEFOLD_TIER_DEBUG diagnostic named): packing it would emit a
                // zero-byte face and panic a matvec worker. Refuse here, naming the slab and
                // its offsets - the diagnostic's fields, made unconditional by being an error
                // instead of a debug print.
                if slab.gate_len == 0 || slab.up_len == 0 || slab.down_len == 0 {
                    let tensor = if slab.gate_len == 0 {
                        "gate"
                    } else if slab.up_len == 0 {
                        "up"
                    } else {
                        "down"
                    };
                    return Err(TierError {
                        layer,
                        expert,
                        tensor,
                        face: "empty-slab",
                        detail: format!(
                            "slab of {} in {} is empty: gate {}/{} up {}/{} down {}/{}",
                            loc.gate,
                            loc.dir,
                            slab.gate_off,
                            slab.gate_len,
                            slab.up_off,
                            slab.up_len,
                            slab.down_off,
                            slab.down_len
                        ),
                    });
                }
                // THE READS, once: the three slabs pread as raw block bytes — every pack arm
                // below consumes exactly these bytes, so the parallel fetch
                // ([`fetch_experts_parallel`]) can take them concurrently and pack through
                // the identical body ([`fetch_expert_gguf_body`]): bit-identical by
                // construction, not by duplicated code. The placement's arm releases the
                // page cache as the tier fill does (`gguf::read_at`'s fadvise): each slab is
                // read once and the expert then lives in VRAM.
                let (gate, up, down) = if release_cache {
                    let rd = |name: &str, off: u64, n: u64| -> (u32, Vec<u8>) {
                        let (path, at, bytes, ty) = s.slab_plan(name, off, n);
                        let raw = crate::serve::gguf::read_at(&path, at, bytes as u64)
                            .unwrap_or_else(|e| panic!("tiers: read {name} at {at}: {e}"));
                        (ty, raw)
                    };
                    (
                        rd(&loc.gate, slab.gate_off, slab.gate_len),
                        rd(&loc.up, slab.up_off, slab.up_len),
                        rd(&loc.down, slab.down_off, slab.down_len),
                    )
                } else {
                    (
                        s.slab_raw(&loc.gate, slab.gate_off, slab.gate_len),
                        s.slab_raw(&loc.up, slab.up_off, slab.up_len),
                        s.slab_raw(&loc.down, slab.down_off, slab.down_len),
                    )
                };
                fetch_expert_gguf_body(table, layer, expert, loc, gate, up, down)?
            }
        }
    };
    Ok(weights)
}

/// **THE USE-TIME COMMIT** — one routed use of a fetched expert, in the caller's routed
/// order: the LRU touch (hit) or insert (miss, which may evict), and the fetch counters.
/// The parallel driver preads and packs concurrently but leaves THESE operations to this
/// function, so the cache's trajectory is the serial path's exactly.
pub(crate) fn fetch_expert_use(
    table: &TierTable,
    layer: usize,
    expert: usize,
    weights: Arc<ExpertW>,
    hit: bool,
    bytes_moved: u64,
    t0: std::time::Instant,
) -> Arc<ExpertW> {
    let bytes = table.bytes[expert];
    {
        let mut cache = tier_lock(&table.cache);
        if hit {
            cache.touch(expert);
        } else {
            cache.insert_demand(expert, weights.clone(), bytes, table.cpu_budget);
        }
        eprintln!(
            "[moe-tiers] layer {layer} expert {expert}: {} in {:.1} ms (cache {} experts, {} B / budget {} B)",
            if hit {
                "cache hit".to_string()
            } else {
                format!("fetched {bytes} B")
            },
            t0.elapsed().as_secs_f64() * 1e3,
            cache.entries_len(),
            cache.resident_bytes(),
            table.cpu_budget
        );
    }
    TIER_FETCHES.fetch_add(1, Relaxed);
    if hit {
        TIER_CACHE_HITS.fetch_add(1, Relaxed);
        TIER_FETCH_BYTES.fetch_add(bytes, Relaxed);
    } else {
        TIER_FETCH_MISSES.fetch_add(1, Relaxed);
        TIER_FETCH_BYTES.fetch_add(bytes_moved, Relaxed);
    }
    weights
}

/// The face refusal a fetched expert must pass before its use is counted: a pack with NO
/// CPU stream ([`Proj::served_cpu_face`] `None`) used to reach the matvec and panic a
/// worker indexing an empty face — refused here with the face kind named.
pub(crate) fn fetch_expert_refuse(
    table: &TierTable,
    layer: usize,
    expert: usize,
    weights: &Arc<ExpertW>,
) -> Result<(), TierError> {
    for (tensor, p) in [("gateup", &weights.gateup), ("down", &weights.down)] {
        if p.served_cpu_face().is_none() {
            return Err(TierError {
                layer,
                expert,
                tensor,
                face: p.cpu_face(),
                detail: "every stream the CPU dispatch reads is empty (a GPU-only or \
                         dead-face-shed pack)"
                    .to_string(),
            });
        }
    }
    let _ = table;
    Ok(())
}

/// One expert's three slab raws, pread: (ggml type, bytes) per slab — gate, up, down.
pub type FetchSlabs = ((u32, Vec<u8>), (u32, Vec<u8>), (u32, Vec<u8>));

/// The read plans for one expert's three slabs.
pub type GgufSlabPlans = (
    crate::serve::model::tiers_gguf::SlabPlan,
    crate::serve::model::tiers_gguf::SlabPlan,
    crate::serve::model::tiers_gguf::SlabPlan,
);

/// One routed pick's fetched expert, LAZY on the cache: the weights are packed (miss) or
/// peeked (hit), and the caller commits the use — touch or insert, counters — in the routed
/// order, exactly where the serial path's per-use fetch sat.
pub struct FetchedExpert {
    pub weights: Arc<ExpertW>,
    /// the entry was already in the cache (a use-time touch refreshes it)
    pub hit: bool,
    /// when the driver's fetch phase began — the commit's milliseconds print
    pub t0: std::time::Instant,
}

/// Thread `t`'s `[start, end)` slice of `len` reads spread over `nthreads`: contiguous, in
/// order, every item exactly once, and never past the end. A trailing thread gets an empty
/// slice when the split does not divide evenly (`len = 34` on 8 threads: chunk 5, thread 7
/// starts at 35, clamped to 34).
pub(super) fn read_slice(len: usize, nthreads: usize, t: usize) -> (usize, usize) {
    let chunk = len.div_ceil(nthreads);
    ((t * chunk).min(len), ((t + 1) * chunk).min(len))
}

/// The fetch/miss-compute thread cap: `SERVEFOLD_FETCH_THREADS` (default 8). The parallel
/// fetch's reads and the pool's parallel miss compute share the one cap, so one knob sizes
/// both halves of the miss path.
pub(crate) fn fetch_threads() -> usize {
    std::env::var("SERVEFOLD_FETCH_THREADS")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(8)
        .max(1)
}

/// **THE PARALLEL FETCH** — all of a layer's routed misses pread together, then pack and
/// commit IN THE ROUTED ORDER, so the fetched faces and the cache's state are the serial
/// path's, token for token: the reads run on a small bounded pool (one fresh `File` per
/// thread per split — `read_exact_at` is a pread, position-independent), while the packing
/// and the cache stay serial, because the commit's order IS the cache's eviction order and
/// [`fetch_expert_gguf_body`] is the one pack body both paths run. GGUF sources parallelize;
/// anything else falls back to the serial [`fetch_expert`] per expert. The thread cap is
/// `SERVEFOLD_FETCH_THREADS` (default 8).
pub fn fetch_experts_parallel(
    table: &TierTable,
    layer: usize,
    picks: &[(usize, &ExpertLoc)],
) -> Vec<Result<FetchedExpert, TierError>> {
    let threads = fetch_threads();
    // 1. THE CACHE PASS, routed order — exactly [`fetch_expert`]'s, counters included.
    let mut out: Vec<Option<Result<FetchedExpert, TierError>>> = picks
        .iter()
        .map(|(e, _)| {
            let cache = tier_lock(&table.cache);
            // read-only: the LRU touch happens at USE time (the caller's routed order)
            cache.peek(*e).map(|weights| {
                Ok(FetchedExpert {
                    weights,
                    hit: true,
                    t0: std::time::Instant::now(),
                })
            })
        })
        .collect();
    let misses: Vec<usize> = (0..picks.len()).filter(|&k| out[k].is_none()).collect();
    // 2. THE READS, concurrently — the slab plans come off the fetch records under one lock,
    // then each worker preads its slice through its own file handles.
    let plans: Option<Vec<GgufSlabPlans>> = {
        let src = tier_lock(&table.src);
        match &*src {
            TierSource::Gguf(s) => Some(
                misses
                    .iter()
                    .map(|&k| {
                        let (_e, loc) = picks[k];
                        let slab = loc.slab.as_ref().unwrap_or_else(|| {
                            panic!(
                                "tiers: GGUF fetch of {} without its slab offsets — only the \
                                 GGUF loader builds a GGUF tier source",
                                loc.gate
                            )
                        });
                        (
                            s.slab_plan(&loc.gate, slab.gate_off, slab.gate_len),
                            s.slab_plan(&loc.up, slab.up_off, slab.up_len),
                            s.slab_plan(&loc.down, slab.down_off, slab.down_len),
                        )
                    })
                    .collect(),
            ),
            _ => None,
        }
    };
    let read = |plan: &(String, u64, usize, u32)| -> (u32, Vec<u8>) {
        let (path, at, len, ty) = plan;
        let mut raw = vec![0u8; *len];
        let f = std::fs::File::open(path).unwrap_or_else(|e| panic!("tiers: open {path}: {e}"));
        // the fetch path keeps the page-cache copy (warm re-fetch measured 1.35 ms against
        // 3.7 ms with a release — see gguf::read_at for where the release belongs)
        f.read_exact_at(&mut raw, *at)
            .unwrap_or_else(|e| panic!("tiers: read {path} at {at}: {e}"));
        (*ty, raw)
    };
    let mut raws: Vec<Option<FetchSlabs>> = std::vec![None; misses.len()];
    if let Some(plans) = &plans {
        let nthreads = threads.min(misses.len()).max(1);
        let done: Vec<Vec<FetchSlabs>> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for t in 0..nthreads {
                let (start, end) = read_slice(misses.len(), nthreads, t);
                let slice = &plans[start..end];
                handles.push(scope.spawn(move || {
                    slice
                        .iter()
                        .map(|(g, u, d)| (read(g), read(u), read(d)))
                        .collect::<Vec<_>>()
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("the fetch read pool panicked"))
                .collect()
        });
        for (k, r) in done.into_iter().flatten().enumerate() {
            raws[k] = Some(r);
        }
    }
    // 3. THE PACK+COMMIT PASS, routed order — the same body, the same tail, one expert at a
    // time. A source the parallel reads cannot serve (safetensors) fetches serially here.
    for (k, &mi) in misses.iter().enumerate() {
        let (e, loc) = picks[mi];
        let weights = match raws[k].take() {
            Some((g, u, d)) => fetch_expert_gguf_body(table, layer, e, loc, g, u, d),
            // raws is None only for a source the parallel reads do not serve (safetensors):
            // pack through the body ALONE ([`fetch_expert_weights`], no caller lock held —
            // it takes the src lock itself), never through [`fetch_expert`]: that committed
            // HERE (insert + counters) and AGAIN at the caller's [`fetch_expert_use`] — the
            // +2 fetches the serving fixtures caught. The one commit stays at the use, in
            // the routed order.
            None => fetch_expert_weights(table, layer, e, loc),
        };
        // the commit (face refusal + cache insert + counters) is the CALLER's, per pick
        // in the routed order — the cache operations must interleave with the serving
        // exactly as the serial path's did
        out[mi] = Some(match weights {
            Ok(w) => Ok(FetchedExpert {
                weights: w,
                hit: false,
                t0: std::time::Instant::now(),
            }),
            Err(err) => Err(err),
        });
    }
    out.into_iter()
        .map(|o| o.expect("every routed pick must have been fetched or cached"))
        .collect()
}

/// **The GGUF pack body both fetch paths run** — [`fetch_expert`] over its own serial
/// reads, [`fetch_experts_parallel`] over concurrently pread slabs: the same empty-slab
/// check, the same file-precision dispatch (Q4_K gate/up 1:1 through the passthrough
/// chart, a Q5_K/Q6_K/Q8_0 slab on its OWN block bytes through the native face, anything
/// else the role chart), the same bytes in, one implementation. The `s` accesses the
/// serial path had became the `(type, raw)` tuples the concurrent phase pread.
fn fetch_expert_gguf_body(
    table: &TierTable,
    layer: usize,
    expert: usize,
    loc: &ExpertLoc,
    gate: (u32, Vec<u8>),
    up: (u32, Vec<u8>),
    down: (u32, Vec<u8>),
) -> Result<Arc<ExpertW>, TierError> {
    use crate::serve::gguf::{GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0};
    let slab = loc.slab.as_ref().unwrap_or_else(|| {
        panic!(
            "tiers: GGUF fetch of {} without its slab offsets — only the GGUF loader \
             builds a GGUF tier source",
            loc.gate
        )
    });
    // FILE-PRECISION SERVING, the resident loop's own dispatch per slab: Q4_K
    // gate/up 1:1 through the passthrough chart, a Q5_K/Q6_K/Q8_0 slab on its OWN
    // block bytes (the native face), anything else the role chart. Every refusal
    // is a `TierError` naming the tensor and the face kind - never a zero-byte
    // face, never a matvec panic. The mirror (tests) reads the slab a second time
    // as f32; serving reads only the file's own bytes.
    let (gty, uty, dty) = (gate.0, up.0, down.0);
    let native_able = |t: u32| matches!(t, GGML_TYPE_Q5_K | GGML_TYPE_Q6_K | GGML_TYPE_Q8_0);
    let native = |tensor: &'static str, ty: u32, raw: Vec<u8>, m: usize, k: usize, cpu: &[f32]| {
        crate::serve::model::quant::native_face_proj(tensor, ty, raw, m, k, table.mirror, cpu)
            .map_err(|e| TierError {
                layer,
                expert,
                tensor,
                face: "native",
                detail: e,
            })
    };
    // MIRROR loads serve the VERBATIM dequant (the resident loop's contract), so
    // the passthrough and native arms are serving-only (`!table.mirror`) — the
    // chart arm below packs the cpu-only mirror face.
    let mut gateup = if !table.mirror
        && gty == crate::serve::gguf::GGML_TYPE_Q4_K
        && uty == crate::serve::gguf::GGML_TYPE_Q4_K
    {
        let graw = gate.1;
        let uraw = up.1;
        let passthrough = |tensor: &'static str, raw: Vec<u8>| {
            crate::serve::model::quant::q4k_passthrough_raw(tensor, raw, table.hidden).map_err(
                |e| TierError {
                    layer,
                    expert,
                    tensor,
                    face: "q4k-passthrough",
                    detail: e,
                },
            )
        };
        let mut gt = passthrough("gate", graw)?;
        let ut = passthrough("up", uraw)?;
        gt.rowq.extend_from_slice(&ut.rowq);
        gt.dfr.extend_from_slice(&ut.dfr);
        gt.lofr.extend_from_slice(&ut.lofr);
        gt.m += ut.m;
        gt
    } else if !table.mirror && native_able(gty) && gty == uty {
        let graw = gate.1;
        let uraw = up.1;
        let mut rown = graw;
        rown.extend_from_slice(&uraw);
        native(
            "gate",
            gty,
            rown,
            2 * slab.gate_len as usize / table.hidden,
            table.hidden,
            &[],
        )?
    } else {
        let gw_type = gate.0;
        let graw = gate.1;
        let uw_type = up.0;
        let uraw = up.1;
        let gw = crate::serve::gguf::dequant_raw(&loc.gate, gw_type, &graw, slab.gate_len as usize)
            .unwrap_or_else(|e| panic!("tiers-gguf: {}: {e}", loc.gate));
        let uw = crate::serve::gguf::dequant_raw(&loc.up, uw_type, &uraw, slab.up_len as usize)
            .unwrap_or_else(|e| panic!("tiers-gguf: {}: {e}", loc.up));
        pack_proj_f32(
            table.gateup_carrier,
            &[&gw, &uw],
            table.hidden,
            table.mirror,
        )
    };
    // the down slab: the SAME dispatch, independently of the gateup's - a Q5_K
    // down behind a Q4_K gateup takes the native face here exactly as the resident
    // loop packs it, and only a non-native type falls to the role chart.
    let mut down = if !table.mirror && native_able(dty) {
        let draw = down.1;
        native(
            "down",
            dty,
            draw,
            slab.down_len as usize / table.moe_dff,
            table.moe_dff,
            &[],
        )?
    } else {
        let dw =
            crate::serve::gguf::dequant_raw(&loc.down, down.0, &down.1, slab.down_len as usize)
                .unwrap_or_else(|e| panic!("tiers-gguf: {}: {e}", loc.down));
        let d = pack_proj_f32(table.down_carrier, &[&dw], table.moe_dff, table.mirror);
        drop(dw);
        d
    };
    shed_dead_faces(&mut gateup, table.mirror);
    shed_dead_faces(&mut down, table.mirror);
    Ok(Arc::new(ExpertW { gateup, down }))
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
// THE LAYER-AHEAD PREFETCH READS (`SERVEFOLD_ROUTE_HEADS`) — the issue counted a read per
// missing candidate ([`TierTable::prefetch_candidates`]); these functions fetch the payloads
// on a background thread and land them as cache content, so the reads of layer L + 1 and the
// compute of layer L overlap and nothing waits at issue time. Same pread, same packing, same
// LRU insertion as the demand path ([`fetch_experts_parallel`], [`TierCache::insert`]) — a
// prefetched expert is the bytes the demand path would have read. The demand counters are not
// touched: the read was counted at issue, and the payload pays for itself when a route uses
// it ([`TIER_PREFETCH_HITS`]) or not ([`TIER_PREFETCH_WASTED`]).
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// **THE PREFETCH READS** — `picks` are `(expert, file location)` pairs of layer `layer`'s
/// not-cached candidates, fetched on ONE background thread through the tier's own fetch path
/// ([`fetch_experts_parallel`]: the GGUF slabs pread together on its bounded pool, the pack
/// through the one body both paths run) and committed with [`TierCache::insert_prefetch`].
/// A refused fetch — a face the dispatcher cannot serve, an empty slab — is one stderr line;
/// a diagnostic must not take the token down with it.
pub(crate) fn prefetch_issue(table: Arc<TierTable>, layer: usize, picks: Vec<(usize, ExpertLoc)>) {
    let spawned = std::thread::Builder::new()
        .name("moe-prefetch".to_string())
        .spawn(move || {
            let refs: Vec<(usize, &ExpertLoc)> =
                picks.iter().map(|&(e, ref loc)| (e, loc)).collect();
            let fetched = fetch_experts_parallel(&table, layer, &refs);
            for (k, &(e, _)) in picks.iter().enumerate() {
                match &fetched[k] {
                    Ok(f) => prefetch_commit(&table, e, f.weights.clone()),
                    Err(err) => eprintln!(
                        "[moe-prefetch] layer {layer} expert {e}: prefetch refused, dropped: {err}"
                    ),
                }
            }
        });
    if let Err(err) = spawned {
        eprintln!("[moe-prefetch] layer {layer}: the prefetch thread refused to spawn ({err}) — the reads are dropped");
    }
}

/// One prefetch payload's landing: cache content only, no demand counters, no pending record
/// (pending was recorded at issue).
fn prefetch_commit(table: &TierTable, expert: usize, weights: Arc<ExpertW>) {
    let mut cache = tier_lock(&table.cache);
    cache.insert_prefetch(expert, weights, table.bytes[expert], table.cpu_budget);
}

// ══════════════════════════════════════════════════════════════════════════════════════════════
// THE TIER BILL — the run's counters, split the way the prefetch splits them, printed once a
// run: in the `[speed]` line of the decode examples and as a row of the `SERVEFOLD_MEM=1`
// report. Nothing here reads the environment; the callers decide where it goes.
// ══════════════════════════════════════════════════════════════════════════════════════════════

/// The bill's numbers: `(demand fetches, prefetch reads, prefetch hits, prefetch wastes,
/// demand uses, demand cache hits)`.
pub(crate) fn tier_bill_numbers() -> (u64, u64, u64, u64, u64, u64) {
    (
        TIER_FETCH_MISSES.load(Relaxed),
        TIER_PREFETCH_READS.load(Relaxed),
        TIER_PREFETCH_HITS.load(Relaxed),
        TIER_PREFETCH_WASTED.load(Relaxed),
        TIER_FETCHES.load(Relaxed),
        TIER_CACHE_HITS.load(Relaxed),
    )
}

/// The bill as a `[speed]`-line suffix — `""` when the run moved nothing (the gate-off run's
/// `[speed]` line stays byte-for-byte the old one), else e.g.
/// ` · demand 68 · prefetch 109 · prefetch-hit 41 · prefetch-wasted 3 · demand-cache-hit 65.2%`.
/// Demand fetches are the routed uses that missed the cache; the hit rate is the cache's, on
/// demand uses ([`TIER_CACHE_HITS`] over [`TIER_FETCHES`]).
pub fn tier_bill_suffix() -> String {
    let (demand, reads, hits, wasted, uses, cache_hits) = tier_bill_numbers();
    if demand == 0 && reads == 0 {
        return String::new();
    }
    let rate = if uses > 0 {
        100.0 * cache_hits as f64 / uses as f64
    } else {
        0.0
    };
    format!(
        " · demand {demand} · prefetch {reads} · prefetch-hit {hits} · prefetch-wasted {wasted} · demand-cache-hit {rate:.1}%"
    )
}

/// Zeros the tier counters — the decode examples' seam between the prefill pass and the
/// decode pass, so the `[speed]` bill states what the DECODE window moved (the simulator's
/// quantities), not the run's prefill history. The caches' contents are untouched: the
/// prefill warmed them, and the decode window runs on that state. Any prefetch record still
/// outstanding from the prefill stays in its cache and settles as it would have.
pub fn tier_counters_reset() {
    TIER_FETCHES.store(0, Relaxed);
    TIER_FETCH_MISSES.store(0, Relaxed);
    TIER_CACHE_HITS.store(0, Relaxed);
    TIER_FETCH_BYTES.store(0, Relaxed);
    TIER_EVICTIONS.store(0, Relaxed);
    TIER_PREFETCH_READS.store(0, Relaxed);
    TIER_PREFETCH_HITS.store(0, Relaxed);
    TIER_PREFETCH_WASTED.store(0, Relaxed);
}
