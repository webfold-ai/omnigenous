//! **The KV tier dial of the qwen4exp DEVICE chain** (Orca item 579, experiment E3b): which share
//! of the int8 KV lives on the card and which sits in the cold tier (host memory), stated before
//! the context is built.
//!
//! At main the device chain has one tier — everything the context reaches is on the card, sized at
//! `kv_cap()` — and the only KV dial is the cap. This module adds the resident SHARE as a dial the
//! context build reads once: [`set_kv_tier`] before `Engine::load`/`GpuDecode::new`, and the
//! attention layers' store planes move to host memory with a compact pool of `P` blocks per
//! (layer, kv-head) on the device, filled for the misses (apeiron's `pool_alloc` / `pool_fill` /
//! `flash_partial` compact form — the dense chain's own `KvPool` mechanism, no new kernel).
//!
//! # The floor the selection imposes
//!
//! `pool_alloc` is sound iff `P ≥ |kept|` (`victims_suffice_iff_pool_covers_shortlist`), and the
//! QSA cut keeps up to `idx_top_k / kpool` complete pools plus the partial tail pool. So the
//! resident share cannot go below [`floor_pslots`] pools, whatever the arm asks: an arm below it
//! is still built (the harness runs it until the kernel's own overflow counter trips) but every
//! number from it is invalid, and [`KvPoolGeom::admissible`] says so before the run starts.
//!
//! # What a position costs
//!
//! The device planes at main are K int8 (`nkv·hd` B), an f32 K scale per kv-head (`4·nkv` B) and V
//! at **f16** (`2·nkv·hd` B) — [`plane_bytes_per_position`], 1,544 B on the item-523 checkpoint
//! (`nh 16, nkv 2, hd 256`), 15,440 B per position over its 10 attention layers. The int8 K/V +
//! f32 scales form the serving boundary records (`CpuState`, `HybridCold`, 10,400 B/position) is
//! the CPU chain's and the cold store's; apeiron's flash at the pinned tag (v0.4.2, as
//! v0.4.1) has an int8-V form only non-compact, so the tiered arms carry f16 V. Stated here so
//! a table never quotes 10,400 for a device row.

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

/// The resident share an arm asks for. `FromStr` accepts the names and a plain pool count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvShare {
    /// The incumbent: the store planes on the device, no pool.
    Full,
    /// A pool of half the run's pools.
    Half,
    /// A pool of a quarter of the run's pools.
    Quarter,
    /// The smallest pool the selection admits ([`floor_pslots`]).
    Floor,
    /// An explicit pool size, in pools.
    Slots(u32),
}

impl KvShare {
    pub fn parse(s: &str) -> Option<KvShare> {
        Some(match s.trim().to_ascii_lowercase().as_str() {
            "full" => KvShare::Full,
            "half" => KvShare::Half,
            "quarter" => KvShare::Quarter,
            "floor" => KvShare::Floor,
            other => KvShare::Slots(other.parse().ok()?),
        })
    }
}

impl std::fmt::Display for KvShare {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            KvShare::Full => write!(f, "full"),
            KvShare::Half => write!(f, "half"),
            KvShare::Quarter => write!(f, "quarter"),
            KvShare::Floor => write!(f, "floor"),
            KvShare::Slots(p) => write!(f, "slots{p}"),
        }
    }
}

/// The dial as the context build reads it: the share, and the run's position count the fractions
/// are taken of (`n_prompt_max + n_gen + margin` — the positions the run will reach).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvTier {
    pub share: KvShare,
    pub n_run: usize,
}

impl Default for KvTier {
    fn default() -> Self {
        KvTier {
            share: KvShare::Full,
            n_run: 0,
        }
    }
}

impl KvTier {
    pub const FULL: KvTier = KvTier {
        share: KvShare::Full,
        n_run: 0,
    };
    pub fn is_full(&self) -> bool {
        self.share == KvShare::Full
    }
}

// the dial: three atomics, read once by `GpuDecode::new_qwen4`
static SHARE_KIND: AtomicU32 = AtomicU32::new(0);
static SHARE_SLOTS: AtomicU32 = AtomicU32::new(0);
static N_RUN: AtomicUsize = AtomicUsize::new(0);

/// The share's kind word in the cell (0 full, 1 half, 2 quarter, 3 floor, 4 explicit).
const fn kind_of(share: KvShare) -> u32 {
    match share {
        KvShare::Full => 0,
        KvShare::Half => 1,
        KvShare::Quarter => 2,
        KvShare::Floor => 3,
        KvShare::Slots(_) => 4,
    }
}

fn share_of(kind: u32, slots: u32) -> KvShare {
    match kind {
        1 => KvShare::Half,
        2 => KvShare::Quarter,
        3 => KvShare::Floor,
        4 => KvShare::Slots(slots),
        _ => KvShare::Full,
    }
}

/// Set the KV tier the next device context is built with (call before `Engine::load`).
pub fn set_kv_tier(tier: KvTier) {
    if let KvShare::Slots(p) = tier.share {
        SHARE_SLOTS.store(p, Ordering::Relaxed);
    }
    N_RUN.store(tier.n_run, Ordering::Relaxed);
    SHARE_KIND.store(kind_of(tier.share), Ordering::Release);
}

/// The KV tier the next device context is built with.
pub fn kv_tier() -> KvTier {
    let kind = SHARE_KIND.load(Ordering::Acquire);
    KvTier {
        share: share_of(kind, SHARE_SLOTS.load(Ordering::Relaxed)),
        n_run: N_RUN.load(Ordering::Relaxed),
    }
}

/// The smallest pool (in pools) that can serve the QSA cut on every position: the `idx_top_k /
/// kpool` complete pools the cut keeps at full context plus the partial tail pool it always
/// appends (`idx_pair_fold`: `nkept = ntop + 1` when `kpool ∤ pos + 1`).
pub fn floor_pslots(kpool: usize, idx_top_k: usize) -> u32 {
    debug_assert!(
        kpool > 1 && idx_top_k > 0,
        "QSA needs kpool > 1 and a budget"
    );
    (idx_top_k / kpool + 1) as u32
}

/// The pool the dial resolves to on one attention layer. `None` for [`KvShare::Full`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvPoolGeom {
    /// pools per (layer, kv-head) on the device
    pub pslots: u32,
    /// positions per pool (the layer's `compress` ratio)
    pub kpool: u32,
    /// positions the pool holds per kv-head (`pslots · kpool`)
    pub ppos: u32,
    /// pools the run reaches (`ceil(n_run / kpool)`)
    pub nb_run: u32,
    /// the selection floor ([`floor_pslots`])
    pub floor: u32,
    /// `pslots ≥ floor`: false means the kernel's overflow counter will trip and the run's
    /// numbers are invalid — stated before the run, not discovered after it
    pub admissible: bool,
}

/// Resolve the dial on one layer. `None` for the full-resident arm.
pub fn resolve(tier: &KvTier, kpool: usize, idx_top_k: usize) -> Option<KvPoolGeom> {
    if tier.is_full() {
        return None;
    }
    let floor = floor_pslots(kpool, idx_top_k);
    let nb_run = tier.n_run.div_ceil(kpool) as u32;
    let pslots = match tier.share {
        KvShare::Full => unreachable!("handled above"),
        KvShare::Half => nb_run.div_ceil(2),
        KvShare::Quarter => nb_run.div_ceil(4),
        KvShare::Floor => floor,
        KvShare::Slots(p) => p,
    };
    Some(KvPoolGeom {
        pslots,
        kpool: kpool as u32,
        ppos: pslots * kpool as u32,
        nb_run,
        floor,
        admissible: pslots >= floor,
    })
}

/// Bytes one position occupies in the device planes of ONE attention layer: `nkv·hd` int8 K
/// codes, `4·nkv` bytes of f32 K scale, `2·nkv·hd` bytes of f16 V. 1,544 on the item-523
/// checkpoint.
pub const fn plane_bytes_per_position(kn: usize, nkv: usize) -> usize {
    kn + 4 * nkv + 2 * kn
}

/// Bytes one position occupies over every attention layer (the per-position figure a row quotes).
pub const fn kv_bytes_per_position(kn: usize, nkv: usize, attn_layers: usize) -> usize {
    plane_bytes_per_position(kn, nkv) * attn_layers
}

/// The compact pool's bytes on the card: `pslots·kpool` positions, every kv-head (the figure
/// [`plane_bytes_per_position`] already spans), every attention layer — the planes the context
/// allocates per layer: `pk = nkv·ppos·hd`, `pv = 2·nkv·ppos·hd`, `psk = 4·nkv·ppos`.
///
/// STEP 2's correction: the first receipt multiplied by `nkv` a second time and quoted twice the
/// bytes the context allocates (the 2K passes of 2026-12-18 carry that figure; the table
/// recomputes from the geometry).
pub const fn resident_bytes(geom: &KvPoolGeom, kn: usize, nkv: usize, attn_layers: usize) -> usize {
    geom.ppos as usize * plane_bytes_per_position(kn, nkv) * attn_layers
}

/// The cold store's bytes on the host: the planes at the full cap, every attention layer
/// (`kcq = kn·tmax`, `sk = 4·nkv·tmax`, `vc = 2·kn·tmax` per layer) — no second `nkv` factor.
pub const fn cold_bytes(tmax: usize, kn: usize, nkv: usize, attn_layers: usize) -> usize {
    tmax * plane_bytes_per_position(kn, nkv) * attn_layers
}

/// The kept-list length the QSA cut produces at `pos` — `idx_pair_fold`'s own rule on the host:
/// `min(floor((pos+1)/kpool), idx_top_k/kpool)` complete pools plus the partial tail when
/// `kpool ∤ pos+1`. The hit/miss tally's `hits = Σ kept − misses` uses it.
pub fn kept_at(pos: usize, kpool: usize, idx_top_k: usize) -> u32 {
    let n = pos + 1;
    let n_pool = n / kpool;
    let ntop = n_pool.min(idx_top_k / kpool);
    (ntop + usize::from(n_pool * kpool < n)) as u32
}

// ── THE TWO-BACKENDS CAPTURE (the owner addendum on item 598) ─────────────────────────────────

/// One attention read to copy out for the two-backends row: the layer and the position. The
/// position must be a KEEP-ALL one (`kept_at(pos) == n_pool + tail`, i.e. the cut has not
/// dropped a pool yet) so the device's knot read IS the dense causal read the basis's CPU core
/// computes; [`capture_is_keep_all`] says so.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvCapture {
    /// the attention layers to copy the read out of, at `pos`
    pub layers: Vec<usize>,
    pub pos: usize,
}

pub fn capture_is_keep_all(pos: usize, kpool: usize, idx_top_k: usize) -> bool {
    (pos + 1) / kpool <= idx_top_k / kpool
}

static CAPTURE: std::sync::Mutex<Option<KvCapture>> = std::sync::Mutex::new(None);

/// Arm the capture for the next device context (call before `Engine::load`).
pub fn set_kv_capture(c: Option<KvCapture>) {
    *CAPTURE.lock().unwrap() = c;
}

/// The capture the next device context is built with.
pub fn kv_capture() -> Option<KvCapture> {
    CAPTURE.lock().unwrap().clone()
}

// ── WHAT A BUILT CONTEXT ANSWERS (the row's receipt) ────────────────────────────────────────

/// The tier a device context was built with, in the units a table quotes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvTierInfo {
    pub share: KvShare,
    /// pools per (layer, kv-head) on the device (0 when full)
    pub pslots: u32,
    /// positions the pool holds per kv-head
    pub ppos: u32,
    pub kpool: u32,
    /// the selection floor, in pools
    pub floor: u32,
    /// pools the dial's run reaches
    pub nb_run: u32,
    /// `pslots ≥ floor`
    pub admissible: bool,
    /// every tiered layer resolved to the same geometry
    pub uniform: bool,
    pub kn: usize,
    pub nkv: usize,
    pub attn_layers: usize,
    /// the cap the store planes were sized for
    pub tmax: u32,
    /// the compact pool's bytes on the card
    pub resident_bytes: usize,
    /// the cold store's bytes on the host (0 when full: the store IS the resident tier)
    pub cold_bytes: usize,
    /// what one position costs in the planes, over every attention layer (15,440 on the 35B)
    pub bytes_per_position: usize,
}

impl KvTierInfo {
    /// The resident share of the run's positions (`ppos / (nb_run · kpool)`), 1.0 when full.
    pub fn resident_share(&self) -> f64 {
        if self.pslots == 0 {
            return 1.0;
        }
        (self.ppos as f64 / (self.nb_run * self.kpool) as f64).min(1.0)
    }
    /// Resident bytes per position of the run: the pool over the run's positions.
    pub fn resident_bytes_per_run_position(&self) -> f64 {
        if self.pslots == 0 {
            return self.bytes_per_position as f64;
        }
        self.resident_bytes as f64 / (self.nb_run * self.kpool) as f64
    }
    /// Cold bytes per position of the run: the whole store (every position has a cold copy).
    pub fn cold_bytes_per_run_position(&self) -> f64 {
        if self.pslots == 0 {
            0.0
        } else {
            self.bytes_per_position as f64
        }
    }
}

/// The run's hit/miss tally over the (layer, kv-head, step) fills, since the last fresh state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KvTally {
    /// pools that crossed store → pool (the misses)
    pub misses: u64,
    /// kept entries found resident (`Σ kept − misses`)
    pub hits: u64,
    /// `P < |kept|` events: nonzero invalidates every number from the run
    pub overflow: u64,
    /// (layer, step) pairs tallied
    pub steps: u64,
    /// bytes the misses moved: `misses · kpool · (kn + 4·nkv + 2·kn)`, filled by the caller
    pub miss_bytes: u64,
}

/// Assemble the receipt from the built context's facts: the first tiered layer's geometry (and
/// whether every tiered layer resolved to it), the plane geometry and the cap.
pub fn tier_info(
    share: KvShare,
    geoms: &[KvPoolGeom],
    kn: usize,
    nkv: usize,
    attn_layers: usize,
    tmax: u32,
) -> KvTierInfo {
    let first = geoms.first().copied();
    let uniform = geoms.windows(2).all(|w| w[0] == w[1]);
    let bytes_per_position = kv_bytes_per_position(kn, nkv, attn_layers);
    let (pslots, ppos, kpool, floor, nb_run, admissible) = first
        .map_or((0, 0, 0, 0, 0, true), |g| {
            (g.pslots, g.ppos, g.kpool, g.floor, g.nb_run, g.admissible)
        });
    KvTierInfo {
        share,
        pslots,
        ppos,
        kpool,
        floor,
        nb_run,
        admissible,
        uniform,
        kn,
        nkv,
        attn_layers,
        tmax,
        resident_bytes: first.map_or(0, |g| resident_bytes(&g, kn, nkv, attn_layers)),
        cold_bytes: if first.is_some() {
            cold_bytes(tmax as usize, kn, nkv, attn_layers)
        } else {
            0
        },
        bytes_per_position,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // the item-523 checkpoint: nh 16, nkv 2, hd 256, 10 attention layers, compress 4, top_k 2048
    const KN: usize = 2 * 256;
    const NKV: usize = 2;
    const KPOOL: usize = 4;
    const TOP_K: usize = 2048;
    const ATTN: usize = 10;

    #[test]
    fn the_floor_is_the_cut_plus_the_tail() {
        assert_eq!(floor_pslots(KPOOL, TOP_K), 513);
    }

    #[test]
    fn the_35b_position_costs_1544_per_layer_and_15440_in_all() {
        assert_eq!(plane_bytes_per_position(KN, NKV), 1_544);
        assert_eq!(kv_bytes_per_position(KN, NKV, ATTN), 15_440);
        // the serving boundary's int8 K/V form, for the record a table must not mix with it
        assert_eq!(ATTN * NKV * (2 * 256 + 8), 10_400);
    }

    #[test]
    fn the_8k_arms_are_admissible_and_the_2k_half_and_quarter_are_not() {
        // ~8K: 8,210 prompt + 128 generated + 16 pin margin = 8,354 positions → 2,089 pools
        let full = KvTier {
            share: KvShare::Half,
            n_run: 8_354,
        };
        assert!(resolve(&KvTier::FULL, KPOOL, TOP_K).is_none());
        let half = resolve(&full, KPOOL, TOP_K).expect("half");
        assert_eq!(
            (half.nb_run, half.pslots, half.admissible),
            (2_089, 1_045, true)
        );
        let quarter = resolve(
            &KvTier {
                share: KvShare::Quarter,
                n_run: 8_354,
            },
            KPOOL,
            TOP_K,
        )
        .expect("quarter");
        assert_eq!((quarter.pslots, quarter.admissible), (523, true));
        let floor = resolve(
            &KvTier {
                share: KvShare::Floor,
                n_run: 8_354,
            },
            KPOOL,
            TOP_K,
        )
        .expect("floor");
        assert_eq!(
            (floor.pslots, floor.ppos, floor.admissible),
            (513, 2_052, true)
        );
        // ~2K: 2,062 + 144 = 2,206 positions → 552 pools: half and quarter sit under the floor
        let small = KvTier {
            share: KvShare::Half,
            n_run: 2_206,
        };
        let half2k = resolve(&small, KPOOL, TOP_K).expect("half at 2K");
        assert_eq!(
            (half2k.nb_run, half2k.pslots, half2k.admissible),
            (552, 276, false)
        );
        let quarter2k = resolve(
            &KvTier {
                share: KvShare::Quarter,
                n_run: 2_206,
            },
            KPOOL,
            TOP_K,
        )
        .expect("quarter at 2K");
        assert_eq!((quarter2k.pslots, quarter2k.admissible), (138, false));
        let floor2k = resolve(
            &KvTier {
                share: KvShare::Floor,
                n_run: 2_206,
            },
            KPOOL,
            TOP_K,
        )
        .expect("floor at 2K");
        assert!(floor2k.admissible);
    }

    #[test]
    fn the_pool_bytes_are_stated_from_the_geometry() {
        let floor = resolve(
            &KvTier {
                share: KvShare::Floor,
                n_run: 8_354,
            },
            KPOOL,
            TOP_K,
        )
        .expect("floor");
        // 513 pools · 4 positions · 1,544 B (the figure already spans the 2 kv-heads) · 10 layers:
        // the planes the context allocates — pk nkv·ppos·hd + pv 2·nkv·ppos·hd + psk 4·nkv·ppos
        assert_eq!(
            resident_bytes(&floor, KN, NKV, ATTN),
            513 * 4 * 1_544 * 10
        );
        assert_eq!(
            resident_bytes(&floor, KN, NKV, ATTN),
            floor.ppos as usize * (NKV * 256 + 4 * NKV + 2 * NKV * 256) * ATTN
        );
        // the cold store at the E3a cap: 12,288 positions of 1,544 B, 10 layers (189.8 MiB)
        assert_eq!(cold_bytes(12_288, KN, NKV, ATTN), 12_288 * 1_544 * 10);
    }

    #[test]
    fn kept_counts_the_cut_and_the_tail_the_way_idx_pair_fold_does() {
        // before the cut binds, every complete pool is kept, plus the partial tail
        assert_eq!(kept_at(0, KPOOL, TOP_K), 1); // one partial pool
        assert_eq!(kept_at(3, KPOOL, TOP_K), 1); // one complete pool, no tail
        assert_eq!(kept_at(4, KPOOL, TOP_K), 2); // one complete + the tail
        assert_eq!(kept_at(2_047, KPOOL, TOP_K), 512); // 512 complete pools exactly, no tail: keep-all
        assert_eq!(kept_at(2_048, KPOOL, TOP_K), 513); // 512 complete + the new tail: keep-all
        assert_eq!(kept_at(2_051, KPOOL, TOP_K), 512); // 513 complete, cut to 512, no tail
        assert_eq!(kept_at(2_052, KPOOL, TOP_K), 513); // the cut's 512 + the new tail
        assert_eq!(kept_at(8_209, KPOOL, TOP_K), 513); // the cut bound at 8K
    }

    #[test]
    fn the_receipt_quotes_the_share_in_the_run_s_units() {
        let geoms: Vec<KvPoolGeom> = [3usize, 7, 39]
            .iter()
            .map(|&li| {
                resolve(
                    &KvTier {
                        share: KvShare::Quarter,
                        n_run: 8_354,
                    },
                    KPOOL,
                    TOP_K,
                )
                .unwrap_or_else(|| panic!("layer {li}"))
            })
            .collect();
        let full = tier_info(KvShare::Full, &[], KN, NKV, ATTN, 12_288);
        assert_eq!(
            (
                full.resident_share(),
                full.cold_bytes,
                full.resident_bytes_per_run_position() as usize
            ),
            (1.0, 0, 15_440)
        );
        let quarter = tier_info(KvShare::Quarter, &geoms, KN, NKV, ATTN, 12_288);
        assert!(quarter.uniform && quarter.admissible);
        assert_eq!(quarter.pslots, 523);
        // 523 pools · 4 positions = 2,092 of the run's 2,089 pools: a quarter of the run
        assert!((quarter.resident_share() - 2_092.0 / 8_356.0).abs() < 1e-12);
        assert_eq!(quarter.resident_bytes, 523 * 4 * 1_544 * 10);
        assert_eq!(quarter.cold_bytes, 12_288 * 1_544 * 10);
        assert_eq!(quarter.cold_bytes_per_run_position(), 15_440.0);
        // the pool's bytes per resident position are the store's own (the same planes, compact):
        // a quarter of the run costs a quarter of the store's run bytes
        let per_position = plane_bytes_per_position(KN, NKV) as f64 * ATTN as f64;
        assert!((quarter.resident_bytes as f64 / quarter.ppos as f64 - per_position).abs() < 1e-9);
    }

    #[test]
    fn the_capture_position_must_be_keep_all() {
        assert!(capture_is_keep_all(2_047, KPOOL, TOP_K));
        assert!(!capture_is_keep_all(2_051, KPOOL, TOP_K));
        assert!(capture_is_keep_all(0, KPOOL, TOP_K));
    }

    #[test]
    fn the_names_parse_and_the_unknown_do_not() {
        for (s, want) in [
            ("full", KvShare::Full),
            ("half", KvShare::Half),
            ("quarter", KvShare::Quarter),
            ("floor", KvShare::Floor),
            ("600", KvShare::Slots(600)),
        ] {
            assert_eq!(KvShare::parse(s), Some(want), "{s}");
        }
        assert_eq!(KvShare::parse("third"), None);
        assert_eq!(KvShare::parse("-1"), None);
    }

    #[test]
    fn the_dial_round_trips_through_the_cell() {
        // the pure encode/decode, so no test mutates the process cell a device build may read
        for share in [
            KvShare::Full,
            KvShare::Half,
            KvShare::Quarter,
            KvShare::Floor,
            KvShare::Slots(777),
        ] {
            let slots = match share {
                KvShare::Slots(p) => p,
                _ => 0,
            };
            assert_eq!(share_of(kind_of(share), slots), share, "{share:?}");
        }
    }
}
