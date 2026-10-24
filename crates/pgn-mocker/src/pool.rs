// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A physical KV block pool with prefix caching. Rewritten from the model in aisimulate-core's
//! `engine/cache/vllm_block_pool.rs` (reference-counted cached copies, an inactive LRU whose head is evicted first,
//! tail-first release so a request's shared prefix is evicted last), without its host/disk tiers, grouped pools,
//! pending-transfer holds or Belady oracle. Slots live in a vector; the hash index is a sorted vector.

#[derive(Debug, Clone, Copy)]
struct Slot {
    hash: Option<u64>,
    refs: u32,
    /// Release stamp; among unreferenced cached slots the smallest is evicted first.
    stamp: u64,
    free: bool,
}

#[derive(Debug)]
pub(crate) struct BlockPool {
    slots: Vec<Slot>,
    free: Vec<usize>,
    /// `(hash, slot)` sorted by hash; at most one slot per hash is indexed.
    index: Vec<(u64, usize)>,
    clock: u64,
}

impl BlockPool {
    pub(crate) fn new(blocks: usize) -> Self {
        Self {
            slots: vec![
                Slot {
                    hash: None,
                    refs: 0,
                    stamp: 0,
                    free: true
                };
                blocks
            ],
            free: (0..blocks).rev().collect(),
            index: Vec::new(),
            clock: 0,
        }
    }

    pub(crate) fn capacity(&self) -> usize {
        self.slots.len()
    }

    fn find(&self, hash: u64) -> Option<usize> {
        self.index
            .binary_search_by(|(h, _)| h.cmp(&hash))
            .ok()
            .map(|i| self.index[i].1)
    }

    /// Number of unreferenced cached slots (evictable).
    pub(crate) fn inactive(&self) -> usize {
        self.slots
            .iter()
            .filter(|s| !s.free && s.refs == 0 && s.hash.is_some())
            .count()
    }

    pub(crate) fn free_blocks(&self) -> usize {
        self.free.len()
    }

    /// Blocks held by requests (referenced, cached or private).
    pub(crate) fn active(&self) -> usize {
        self.slots.iter().filter(|s| !s.free && s.refs > 0).count()
    }

    /// Leading blocks of `hashes` present in the cache (referenced or not).
    pub(crate) fn leading_hits(&self, hashes: &[u64]) -> usize {
        hashes
            .iter()
            .take_while(|h| self.find(**h).is_some())
            .count()
    }

    /// Leading blocks of `hashes` present and currently referenced by some request.
    pub(crate) fn leading_active_hits(&self, hashes: &[u64]) -> usize {
        hashes
            .iter()
            .take_while(|h| self.find(**h).is_some_and(|s| self.slots[s].refs > 0))
            .count()
    }

    /// Of the first `n` hashes (all present), how many are unreferenced right now.
    pub(crate) fn inactive_among(&self, hashes: &[u64]) -> usize {
        hashes
            .iter()
            .filter(|h| self.find(**h).is_some_and(|s| self.slots[s].refs == 0))
            .count()
    }

    /// Take a reference on the cached block for `hash`. Panics if absent (callers check `leading_hits`).
    pub(crate) fn acquire_cached(&mut self, hash: u64) -> usize {
        let s = self.find(hash).expect("acquire_cached on a missing hash");
        self.slots[s].refs += 1;
        s
    }

    /// A fresh private block: from the free list, else by evicting the least recently released cached block.
    pub(crate) fn alloc(&mut self) -> Option<usize> {
        if let Some(s) = self.free.pop() {
            self.slots[s] = Slot {
                hash: None,
                refs: 1,
                stamp: 0,
                free: false,
            };
            return Some(s);
        }
        let victim = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.refs == 0 && s.hash.is_some())
            .min_by_key(|(i, s)| (s.stamp, *i))
            .map(|(i, _)| i)?;
        let h = self.slots[victim].hash.take().expect("cached");
        let pos = self
            .index
            .binary_search_by(|(x, _)| x.cmp(&h))
            .expect("indexed");
        self.index.remove(pos);
        self.slots[victim] = Slot {
            hash: None,
            refs: 1,
            stamp: 0,
            free: false,
        };
        Some(victim)
    }

    /// Make a full block cache-visible under `hash`, unless another copy already is.
    pub(crate) fn register(&mut self, slot: usize, hash: u64) {
        if self.slots[slot].hash.is_some() {
            return;
        }
        if let Err(pos) = self.index.binary_search_by(|(x, _)| x.cmp(&hash)) {
            self.index.insert(pos, (hash, slot));
            self.slots[slot].hash = Some(hash);
        }
    }

    /// Drop one reference per slot, in the given order. Cached blocks become evictable (stamped in release order);
    /// private blocks return to the free list.
    pub(crate) fn release(&mut self, slots: impl IntoIterator<Item = usize>) {
        for s in slots {
            let slot = &mut self.slots[s];
            assert!(slot.refs > 0, "release of an unreferenced block");
            slot.refs -= 1;
            if slot.refs == 0 {
                if slot.hash.is_some() {
                    self.clock += 1;
                    slot.stamp = self.clock;
                } else {
                    *slot = Slot {
                        hash: None,
                        refs: 0,
                        stamp: 0,
                        free: true,
                    };
                    self.free.push(s);
                }
            }
        }
    }

    /// Structural checks used by tests: counts add up and the index agrees with the slots.
    pub(crate) fn check(&self) -> Result<(), String> {
        let free = self.slots.iter().filter(|s| s.free).count();
        if free != self.free.len() {
            return Err(format!(
                "free list {} vs free slots {free}",
                self.free.len()
            ));
        }
        if self.free_blocks() + self.inactive() + self.active() != self.capacity() {
            return Err("free + inactive + active != capacity".into());
        }
        for (h, s) in &self.index {
            if self.slots[*s].hash != Some(*h) {
                return Err("index entry disagrees with slot".into());
            }
        }
        let hashed = self.slots.iter().filter(|s| s.hash.is_some()).count();
        if hashed != self.index.len() {
            return Err("hashed slots != index entries".into());
        }
        if self.index.windows(2).any(|w| w[0].0 >= w[1].0) {
            return Err("index not strictly sorted".into());
        }
        Ok(())
    }
}
