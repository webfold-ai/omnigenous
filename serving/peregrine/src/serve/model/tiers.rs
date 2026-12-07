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
//! [`super::expert_cache`]. [`TIER_FETCHES`] counts every routed USE of a non-resident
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
use apeiron::map::hashtrinity::Table;
use modelfold::simt::Carrier;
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
/// Traffic comes from the process route tally when a prior serving pass completed a window
/// (the first-pass/stored-table seam), else the loader plans uniform traffic.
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
    Some(TierOpts {
        device_budget: tier0_budget_from_env(),
        cpu_budget,
        traffic: super::moe::stored_traffic(),
    })
}

/// The tier caches' eviction policy: `SERVEFOLD_TIER_POLICY=lru` (today's behaviour, the
/// default) or `freq` — the recency + frequency policy of [`super::expert_cache`]. Meaningful
/// only inside the tier path (`SERVEFOLD_MOE_TIERS` set builds the caches; unset builds none).
/// An empty value is the unset gate; anything unparsable refuses loudly, the way a mistyped gate
/// must. Read when a tier cache is BUILT — [`TierCache::default`] — once per cache, no ambient
/// state afterwards.
pub fn tier_policy_from_env() -> PolicyKind {
    let Ok(v) = std::env::var("SERVEFOLD_TIER_POLICY") else {
        return PolicyKind::Lru;
    };
    if v.trim().is_empty() {
        return PolicyKind::Lru;
    }
    PolicyKind::parse(v.trim()).unwrap_or_else(|e| panic!("SERVEFOLD_TIER_POLICY={v}: {e}"))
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
    fn touch(&mut self, expert: usize) -> Option<Arc<ExpertW>> {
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

    /// Inserts at hottest, evicting until the budget holds again — under `lru` the least
    /// recently used entries, under `freq` whichever experts the policy names (lowest frequency
    /// class, least recently used inside the class).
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
                    TIER_EVICTIONS.fetch_add(1, Relaxed);
                }
                self.bytes += bytes;
                self.entries.push((expert, weights, bytes));
                while self.bytes > budget && self.entries.len() > 1 {
                    let Some(v) = cache.next_victim(token) else {
                        break;
                    };
                    if take_payload(&mut self.entries, &mut self.bytes, v as usize) {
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
}

/// Fetch one non-resident expert through the loader's own expert body: the same read and the
/// same pack call (`pack_proj_codebook` for safetensors, `pack_proj_f32` for GGUF) at the same
/// carriers the load loop used, shed the same way, behind the layer's fetch cache and its
/// policy. A hit never touches the checkpoint; a miss packs from disk and then evicts, so the
/// cache holds at most the tier-1 budget.
pub fn fetch_expert(
    table: &TierTable,
    layer: usize,
    expert: usize,
    loc: &ExpertLoc,
) -> Arc<ExpertW> {
    {
        let mut cache = tier_lock(&table.cache);
        if let Some(hit) = cache.touch(expert) {
            TIER_FETCHES.fetch_add(1, Relaxed);
            TIER_CACHE_HITS.fetch_add(1, Relaxed);
            TIER_FETCH_BYTES.fetch_add(table.bytes[expert], Relaxed);
            return hit;
        }
    }
    let t0 = std::time::Instant::now();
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
                use crate::serve::gguf::{GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0};
                let slab = loc.slab.as_ref().unwrap_or_else(|| {
                    panic!(
                        "tiers: GGUF fetch of {} without its slab offsets — only the GGUF loader \
                         builds a GGUF tier source",
                        loc.gate
                    )
                });
                let (gty, uty, dty) = (s.ty_of(&loc.gate), s.ty_of(&loc.up), s.ty_of(&loc.down));
                let native_able = |t: u32| {
                    matches!(t, GGML_TYPE_Q5_K | GGML_TYPE_Q6_K | GGML_TYPE_Q8_0)
                };
                let (mut gateup, mut down) = if gty == crate::serve::gguf::GGML_TYPE_Q4_K
                    && uty == crate::serve::gguf::GGML_TYPE_Q4_K
                {
                    let (_, graw) = s.slab_raw(&loc.gate, slab.gate_off, slab.gate_len);
                    let mut gt = crate::serve::model::quant::q4k_passthrough_raw(
                        &loc.gate,
                        graw,
                        table.hidden,
                    )
                    .unwrap_or_else(|er| panic!("tiers: {}: {er}", loc.gate));
                    let (_, uraw) = s.slab_raw(&loc.up, slab.up_off, slab.up_len);
                    let ut = crate::serve::model::quant::q4k_passthrough_raw(
                        &loc.up,
                        uraw,
                        table.hidden,
                    )
                    .unwrap_or_else(|er| panic!("tiers: {}: {er}", loc.up));
                    gt.rowq.extend_from_slice(&ut.rowq);
                    gt.dfr.extend_from_slice(&ut.dfr);
                    gt.lofr.extend_from_slice(&ut.lofr);
                    gt.m += ut.m;
                    let dw = s.slab(&loc.down, slab.down_off, slab.down_len);
                    (
                        gt,
                        pack_proj_f32(
                            table.down_carrier,
                            &[&dw],
                            table.moe_dff,
                            table.mirror,
                        ),
                    )
                } else if native_able(gty) && gty == uty && native_able(dty) {
                    let (_, graw) = s.slab_raw(&loc.gate, slab.gate_off, slab.gate_len);
                    let (_, uraw) = s.slab_raw(&loc.up, slab.up_off, slab.up_len);
                    let (_, draw) = s.slab_raw(&loc.down, slab.down_off, slab.down_len);
                    let mut rown = graw;
                    rown.extend_from_slice(&uraw);
                    let gateup = crate::serve::model::quant::native_face_proj(
                        &loc.gate,
                        gty,
                        rown,
                        2 * slab.gate_len as usize / table.hidden,
                        table.hidden,
                        table.mirror,
                        &[],
                    )
                    .unwrap_or_else(|er| panic!("tiers: {}: {er}", loc.gate));
                    let down = crate::serve::model::quant::native_face_proj(
                        &loc.down,
                        dty,
                        draw,
                        slab.down_len as usize / table.moe_dff,
                        table.moe_dff,
                        table.mirror,
                        &[],
                    )
                    .unwrap_or_else(|er| panic!("tiers: {}: {er}", loc.down));
                    (gateup, down)
                } else {
                    let gw = s.slab(&loc.gate, slab.gate_off, slab.gate_len);
                    let uw = s.slab(&loc.up, slab.up_off, slab.up_len);
                    let gateup = pack_proj_f32(
                        table.gateup_carrier,
                        &[&gw, &uw],
                        table.hidden,
                        table.mirror,
                    );
                    drop((gw, uw));
                    let dw = s.slab(&loc.down, slab.down_off, slab.down_len);
                    let down = pack_proj_f32(
                        table.down_carrier,
                        &[&dw],
                        table.moe_dff,
                        table.mirror,
                    );
                    drop(dw);
                    (gateup, down)
                };
                shed_dead_faces(&mut gateup, table.mirror);
                shed_dead_faces(&mut down, table.mirror);
                Arc::new(ExpertW { gateup, down })
            }
        }
    };
    let bytes = table.bytes[expert];
    {
        let mut cache = tier_lock(&table.cache);
        cache.insert(expert, weights.clone(), bytes, table.cpu_budget);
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
    weights
}
