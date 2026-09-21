//! **The delta-gather pool** — the caller-side half of `DEC_KNOT_COMPACT`, which the shader has
//! and nothing fills.
//!
//! `flash_partial`'s compact addressing (`modelfold/src/simt_nn/sparse.rs`, the `COMPACT` comment)
//! says it plainly: "With a scattered upload writing kept block `j` into staging slot `j`, key `v`
//! lives at `j·blk + off`, so the resident K/V is O(budget)". The decode driver never wrote that
//! upload — `gpu.rs` gates the flag off with "the hot-window half is not built yet … turning this
//! on without the scattered upload would read uninitialised staging."
//!
//! The naive filler re-uploads every kept block every step. That is what `DEC_KNOT_HOSTKV`
//! measures today. It is also unnecessary: **a stored key is not a function of the step that reads
//! it**, so a block already resident needs no second fetch, however the selection moved.
//! Sanguine `ColdTierDecode.delta_serve_is_exact` states exactly that, and its quantifier order is
//! the point — the faithfulness hypothesis constrains the pool, and the selection is universally
//! quantified after it, so the guarantee holds for *every* kept set, including one sharing nothing
//! with the step that filled the pool. Re-address in full, re-fetch only the misses.
//!
//! MEASURED (coldkv, Qwen2.5-14B, 32768-token store, gitlab.tas.twn.network/lucas/coldkv):
//! carryover from the previous step's shortlist is **89.93%**, and against every past step
//! **94.90%** — so the bytes are there to keep. Delta gather took host traffic 1168.6 → 150.7
//! MiB/step; least-recently-used eviction took it to **60.0 MiB/step, 19.5× under the baseline**.
//!
//! Two results decide the shape and neither is a dial:
//!
//! * **Capacity.** `ColdTierDecode.victims_suffice_iff_pool_covers_shortlist` is an **iff**: the
//!   free slots plus the resident-but-unwanted ones absorb the misses exactly when `P ≥ |kept|`.
//!   Sufficiency says the policy never faces a bad choice; necessity says no cleverer policy buys
//!   a smaller pool. [`KvPool::plan`] asserts it rather than guessing a margin — coldkv carried
//!   `pool_rows = 20480` for a 16384-row shortlist until the theorem said 4096 of those rows were
//!   guesswork, and that slack was what pushed the delta gather off its best operating point.
//! * **Policy.** Capacity above the floor pays *only* under recency. Measured: taking the
//!   lowest-index free slot gave 150.7 MiB/step at `P = 12288` **and 150.7 at `P = 16384`** — 4096
//!   extra slots bought exactly nothing, because arbitrary eviction discards the rows about to
//!   return. LRU at that same `P`: 60.0 MiB/step.

/// A miss to be filled: copy the KV of `block` into pool slot `slot`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fill {
    pub block: u32,
    pub slot: u32,
}

/// The plan for one decode step: where each kept block now lives, and what must be fetched.
#[derive(Debug, Default)]
pub struct Plan {
    /// `slots[j]` is the pool slot holding `kept[j]` — what compact addressing must read instead
    /// of the list position `j`.
    pub slots: Vec<u32>,
    /// The misses, in slot order. Only these cross the link.
    pub fills: Vec<Fill>,
}

/// Residency over a fixed set of `capacity` block slots, evicting least-recently-used.
///
/// One pool per (layer, kv-head) tier in the caller; this type is the bookkeeping only — it moves
/// no bytes and knows nothing about K, V or their quantisation.
pub struct KvPool {
    capacity: u32,
    /// block id → slot, or `-1` when absent. DENSE, not a map: block ids are bounded by
    /// `tmax/blk` (1024 blocks for a 32k store at blk=32, 65536 at 2M), so the whole index is a
    /// few hundred KB and the lookup is a load. It is also the same shape the device side needs —
    /// a buffer indexed by block — so the port does not change data structure when it crosses.
    slot_of: Vec<i32>,
    /// slot → the block it holds (`None` = never filled).
    block_at: Vec<Option<u32>>,
    /// slot → the step that last *selected* it. Selection, not fill: a block that keeps being
    /// chosen must keep its slot however long ago it arrived.
    last_used: Vec<u64>,
    /// Monotone step counter; `plan` stamps hits and fills with it.
    clock: u64,
    /// Lifetime counters, for the same accounting coldkv reports (`gathered` bytes per step).
    pub hits: u64,
    pub misses: u64,
}

impl KvPool {
    /// `capacity` is in BLOCKS, and must be at least the largest kept-set the selector can
    /// produce — see `victims_suffice_iff_pool_covers_shortlist`. `nblocks` is the store's block
    /// count, `tmax.div_ceil(blk)`, and bounds every id the selector can name.
    pub fn new(capacity: u32, nblocks: u32) -> KvPool {
        KvPool {
            capacity,
            slot_of: vec![-1; nblocks as usize],
            block_at: vec![None; capacity as usize],
            last_used: vec![0; capacity as usize],
            clock: 0,
            hits: 0,
            misses: 0,
        }
    }

    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    /// Blocks currently resident. Never exceeds `capacity`.
    pub fn resident(&self) -> usize {
        self.block_at.iter().filter(|b| b.is_some()).count()
    }

    fn lookup(&self, b: u32) -> Option<u32> {
        match self.slot_of.get(b as usize) {
            None | Some(-1) => None,
            Some(&s) => Some(s as u32),
        }
    }

    /// The block-id table must cover every id the selector can name. `nblocks` grows with the
    /// context (`len.div_ceil(block)`), so a table sized from one step's count is a panic waiting
    /// for a longer one — size from the index's `maxblk`, and grow here rather than trust it.
    fn widen(&mut self, b: u32) {
        if b as usize >= self.slot_of.len() {
            self.slot_of.resize(b as usize + 1, -1);
        }
    }

    /// Plan one step against `kept` — the selector's compacted block list for this (layer, head).
    ///
    /// Re-addressing is the caller's; this only decides where the bytes are. Hits keep their slot
    /// and are re-stamped, so they cannot be evicted by a miss later in the same step (that is the
    /// "never evict a row THIS step wants" half of the theorem, and it is what makes the `P ≥
    /// |kept|` bound sufficient). Misses take the least-recently-selected slots that remain.
    ///
    /// `kept` may repeat a block; the plan is still correct (the repeat is a hit) and no block is
    /// fetched twice.
    pub fn plan(&mut self, kept: &[u32]) -> Plan {
        assert!(
            kept.len() <= self.capacity as usize,
            "pool of {} blocks cannot hold a {}-block kept set — \
             ColdTierDecode.victims_suffice_iff_pool_covers_shortlist requires P >= |kept|",
            self.capacity,
            kept.len()
        );
        self.clock += 1;
        let now = self.clock;
        let mut plan = Plan {
            slots: Vec::with_capacity(kept.len()),
            fills: Vec::new(),
        };

        // Pass 1 — stamp the hits, so pass 2 cannot evict them. Misses are marked and resolved
        // after, which is what keeps the bound tight: at this point every slot still holding a
        // block this step wants carries `now`, and nothing else does.
        let mut want: Vec<Option<u32>> = Vec::with_capacity(kept.len());
        for &b in kept {
            match self.lookup(b) {
                Some(s) => {
                    self.last_used[s as usize] = now;
                    self.hits += 1;
                    want.push(Some(s));
                }
                None => want.push(None),
            }
        }

        // Pass 2 — place the misses. A block appearing twice in `kept` is filled once: the second
        // occurrence finds it resident because pass 2 updates `slot_of` as it goes.
        for (j, &b) in kept.iter().enumerate() {
            if want[j].is_some() {
                plan.slots.push(want[j].unwrap());
                continue;
            }
            if let Some(s) = self.lookup(b) {
                self.last_used[s as usize] = now;
                self.hits += 1;
                plan.slots.push(s);
                continue;
            }
            self.widen(b);
            let s = self.victim(now);
            if let Some(old) = self.block_at[s as usize] {
                self.slot_of[old as usize] = -1;
            }
            self.block_at[s as usize] = Some(b);
            self.last_used[s as usize] = now;
            self.slot_of[b as usize] = s as i32;
            self.misses += 1;
            plan.fills.push(Fill { block: b, slot: s });
            plan.slots.push(s);
        }
        plan
    }

    /// The least-recently-selected slot that this step does not already want.
    ///
    /// Empty slots come first (they carry `last_used = 0` and no block), then the oldest. A slot
    /// stamped `now` is in use by this step's kept set and is never returned — with `P >= |kept|`
    /// asserted in `plan`, such a slot always exists.
    fn victim(&self, now: u64) -> u32 {
        let mut best = u32::MAX;
        let mut best_age = u64::MAX;
        for s in 0..self.capacity {
            let u = self.last_used[s as usize];
            if u == now {
                continue; // wanted by this step — the one slot class eviction may not touch
            }
            if self.block_at[s as usize].is_none() {
                return s; // never filled: free, and cheaper than any eviction
            }
            if u < best_age {
                best_age = u;
                best = s;
            }
        }
        debug_assert!(best != u32::MAX, "P >= |kept| is asserted in plan()");
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Block-id space for the tests — every id below stays inside it.
    const NB: u32 = 4096;

    fn plan_blocks(p: &mut KvPool, kept: &[u32]) -> (Vec<u32>, Vec<u32>) {
        let pl = p.plan(kept);
        (pl.slots, pl.fills.iter().map(|f| f.block).collect())
    }

    /// The pool is transparent to the addressing: whatever the kept set, every entry ends up at a
    /// slot holding exactly that block. `delta_serve_is_exact` in the coordinate the caller sees.
    #[test]
    fn every_kept_block_lands_in_a_slot_holding_it() {
        let mut p = KvPool::new(8, 64);
        for kept in [
            vec![3, 1, 4, 1, 5],
            vec![9, 2, 6],
            vec![5, 3, 5, 8, 9, 7, 9],
            vec![0],
            vec![],
        ] {
            let pl = p.plan(&kept);
            assert_eq!(pl.slots.len(), kept.len());
            for (j, &b) in kept.iter().enumerate() {
                assert_eq!(
                    p.block_at[pl.slots[j] as usize],
                    Some(b),
                    "slot for kept[{j}] does not hold block {b}"
                );
            }
            // A block wanted twice is fetched once.
            let mut f: Vec<u32> = pl.fills.iter().map(|x| x.block).collect();
            f.sort_unstable();
            let n = f.len();
            f.dedup();
            assert_eq!(f.len(), n, "a block was filled twice in one step");
        }
    }

    /// Eviction never takes a slot this step wants — the half of the theorem that makes `P >=
    /// |kept|` sufficient. Run at the tight bound, where every slot is in play.
    #[test]
    fn eviction_never_takes_an_in_use_slot() {
        let cap = 6u32;
        let mut p = KvPool::new(cap, NB);
        let mut prev: Vec<u32> = (0..cap).collect();
        p.plan(&prev);
        // Rotate the kept set so each step half-overlaps the last, at exactly |kept| == capacity.
        for step in 1..40u32 {
            let kept: Vec<u32> = (0..cap).map(|i| step * 3 + i).collect();
            let pl = p.plan(&kept);
            let mut seen = vec![false; cap as usize];
            for (j, &b) in kept.iter().enumerate() {
                let s = pl.slots[j];
                assert!(!seen[s as usize], "two distinct kept blocks share slot {s}");
                seen[s as usize] = true;
                assert_eq!(p.block_at[s as usize], Some(b));
            }
            prev = kept;
        }
        assert_eq!(prev.len(), cap as usize);
    }

    /// `P >= |kept|` is what the assert says, and one under it is refused rather than silently
    /// corrupting a slot.
    #[test]
    #[should_panic(expected = "P >= |kept|")]
    fn a_pool_below_the_bound_is_refused() {
        let mut p = KvPool::new(4, 64);
        p.plan(&[1, 2, 3, 4, 5]);
    }

    /// The measured claim, reproduced as a property: on a trace with high carryover the fetches
    /// track the CHURN, not the kept-set size. coldkv measured 89.93% one-step carryover and a
    /// 7.8x byte cut; here a 90%-overlap trace must fetch ~10% of the set per step.
    #[test]
    fn fetches_track_churn_not_kept_size() {
        let cap = 128u32;
        let keep = 100usize;
        let mut p = KvPool::new(cap, NB);
        let mut kept: Vec<u32> = (0..keep as u32).collect();
        p.plan(&kept);
        let (mut fetched, mut wanted) = (0usize, 0usize);
        for step in 1..60u32 {
            // Slide by 10 of 100 — 90% carryover, the measured regime.
            kept = kept[10..].to_vec();
            kept.extend((0..10).map(|i| keep as u32 + step * 10 + i));
            let pl = p.plan(&kept);
            fetched += pl.fills.len();
            wanted += kept.len();
        }
        let rate = fetched as f64 / wanted as f64;
        assert!(
            (0.08..=0.12).contains(&rate),
            "fetch rate {rate:.3} should track the 10% churn, not the kept-set size"
        );
    }

    /// Capacity above the floor pays only under recency. LRU must beat an arbitrary-but-legal
    /// policy on the same trace — coldkv measured 150.7 MiB/step for lowest-index eviction at BOTH
    /// P=12288 and P=16384, against 60.0 for LRU at the larger P.
    ///
    /// The trace returns to recently-used blocks, which is what the 94.90%-against-every-past-step
    /// carryover says the real one does.
    #[test]
    fn recency_beats_arbitrary_when_capacity_exceeds_the_floor() {
        // An arbitrary-but-legal policy: the lowest-indexed slot this step does not want.
        fn arbitrary_run(cap: u32, trace: &[Vec<u32>]) -> usize {
            let mut block_at: Vec<Option<u32>> = vec![None; cap as usize];
            let mut fetched = 0usize;
            for kept in trace {
                let mut held = vec![false; NB as usize];
                for b in block_at.iter().flatten() {
                    held[*b as usize] = true;
                }
                let mut wanted = vec![false; NB as usize];
                for &b in kept {
                    wanted[b as usize] = true;
                }
                for &b in kept {
                    if held[b as usize] {
                        continue;
                    }
                    let s = (0..cap as usize)
                        .find(|&s| !block_at[s].is_some_and(|x| wanted[x as usize]))
                        .expect("P >= |kept|");
                    block_at[s] = Some(b);
                    fetched += 1;
                }
            }
            fetched
        }

        // 64 blocks kept per step out of a 96-block working set that drifts slowly: blocks leave
        // and come back, so history is worth holding. Capacity is 2x the floor.
        let keep = 64usize;
        let cap = 128u32;
        let trace: Vec<Vec<u32>> = (0..80u32)
            .map(|t| {
                (0..keep as u32)
                    .map(|i| (i * 7 + t * 5) % 96 + (t / 20) * 96)
                    .collect()
            })
            .collect();

        let mut lru = KvPool::new(cap, NB);
        for kept in &trace {
            lru.plan(kept);
        }
        let arb = arbitrary_run(cap, &trace);
        eprintln!(
            "  LRU fetched {} blocks, arbitrary fetched {arb} ({:.2}x)",
            lru.misses,
            arb as f64 / lru.misses as f64
        );
        assert!(
            (lru.misses as usize) < arb,
            "LRU fetched {} where arbitrary fetched {arb} — recency must pay above the floor",
            lru.misses
        );
    }
}
