//! **THE CARRIED STATE** — [`Session`]'s own reads and writes (absorb, the yanks, the junction
//! check, the rewind floor), the fold-time PROVENANCE that decides which of those tokens the
//! session itself wrote, and the two reductions over a retained set (`reuse_split`, `evict_topk`).

use super::*;
use std::sync::atomic::Ordering;

/// **Fold-time provenance**: split `toks` into `(length, is_self)` runs by LOCATING the generator's
/// own emissions inside it (see [`Session::emits`]). Everything not matched is text the session
/// READ — the prompt, the user, the system card.
///
/// Exact by construction, and fail-open: an emission that does not appear verbatim (a retokenised
/// junction) leaves its run unmarked, so the worst case is the behaviour this replaces. The straddle
/// branch handles an emission split across two absorb calls, which is the normal case — the head
/// advances by a query-window's worth per turn, not by a turn. `emits` is consumed FIFO: emissions
/// occur in order and the head only extends, so a located emission is never revisited.
///
/// A free function, not a method, so the queue algebra is testable without a model.
fn provenance(emits: &mut Vec<Vec<usize>>, toks: &[usize]) -> Vec<(usize, bool)> {
    let (mut segs, mut cur) = (Vec::new(), 0usize);
    while let Some(j) = emits.iter().position(|e| locate(toks, cur, e).is_some()) {
        // Take the first QUEUED emission that occurs at or after `cur`. Anything queued before it is
        // dropped as unlocatable: emissions arrive in order, so a later one turning up first proves
        // the earlier one is not in this stream verbatim (a retokenised junction, or a turn the
        // client edited away). Without the drop ONE mismatch stalls the queue for the rest of the
        // session and every later turn silently goes unmarked — measured, before this line: the
        // absorbed-self guard read 30.0 % where the assistant's share of the transcript is ~55 %.
        if j > 0 {
            GATHER_STATS[4].fetch_add(
                emits.drain(..j).map(|e| e.len() as u64).sum::<u64>(),
                Ordering::Relaxed,
            );
        }
        let e = emits[0].clone();
        let (i, l) = locate(toks, cur, &e).unwrap_or((cur, 0));
        if i > cur {
            segs.push((i - cur, false));
        }
        segs.push((l, true));
        cur = i + l;
        if l == e.len() {
            emits.remove(0);
        } else {
            emits[0] = e[l..].to_vec(); // straddles the end of this slice; the rest is next call's
        }
    }
    if cur < toks.len() {
        segs.push((toks.len() - cur, false));
    }
    segs
}

/// **The same provenance, at PREFILL, WITHOUT consuming the queue**: which positions of `toks` the
/// session itself wrote.
///
/// [`Session::absorb`] marks the head. The ACTIVE WINDOW is a different sequence — yanked evidence ++
/// the query tail — and it is re-folded into the substrate by [`Engine::route_recall`] every turn,
/// because a reassembled window is never a prefix of the last one. Those sites passed a constant
/// `mine = false` on the reasoning that the caller knows the author; the caller does not, because the
/// window it hands over contains the model's own recent replies, re-rendered by the client. So the
/// generator's text entered the store as READ text once per turn it survived in the window, 2–3×
/// over, and `retrieve` voted every copy back at it.
///
/// The queue is NOT consumed here: those emissions are still owed to a later `absorb` (the head has
/// not reached them yet), and marking is not locating. Same `locate`, same FIFO order, same
/// fail-open: an emission that is not here verbatim leaves its positions unmarked.
pub(crate) fn self_mask(emits: &[Vec<usize>], toks: &[usize]) -> Vec<bool> {
    let mut m = vec![false; toks.len()];
    let (mut cur, mut q) = (0usize, 0usize);
    while q < emits.len() {
        // emissions arrive in order and the window only extends forward, so one that turns up first
        // proves the earlier ones are not in THIS slice — skip them without dropping them.
        let Some(j) = (q..emits.len()).find(|&j| locate(toks, cur, &emits[j]).is_some()) else {
            break;
        };
        let (i, l) = locate(toks, cur, &emits[j]).unwrap();
        m[i..i + l].iter_mut().for_each(|b| *b = true);
        cur = i + l;
        q = j + 1;
    }
    m
}

/// Where a queued emission sits in `toks[cur..]`: `(start, length)` for a whole occurrence, or for
/// the PREFIX of it that straddles the end of the slice. `None` when it is not here at all — which,
/// for the newest emission, is simply "it is still inside the un-absorbed query tail".
fn locate(toks: &[usize], cur: usize, e: &[usize]) -> Option<(usize, usize)> {
    if e.is_empty() || cur >= toks.len() {
        return None;
    }
    if toks.len() >= cur + e.len() {
        if let Some(i) = (cur..=toks.len() - e.len()).find(|&i| toks[i..i + e.len()] == e[..]) {
            return Some((i, e.len()));
        }
    }
    let maxl = (toks.len() - cur).min(e.len() - 1);
    (1..=maxl)
        .rev()
        .find(|&l| toks[toks.len() - l..] == e[..l])
        .map(|l| (toks.len() - l, l))
}

/// The walker's store, with provenance armed. `SERVEFOLD_SELFGATHER=allow` is the NULL CONTROL — it
/// leaves the generator's own output gatherable (the behaviour before this flag) while the marking
/// and [`GATHER_STATS`] keep running, so the A/B is ONE binary and both arms print the same meter.
/// Rows ≈ 1M buckets keeps chains at their true occurrence count.
pub(crate) fn new_store(order_h: usize) -> ColdStore {
    let mut s = ColdStore::new(1 << 20, order_h);
    s.skip_self = std::env::var("SERVEFOLD_SELFGATHER").as_deref() != Ok("allow");
    s.skip_self_votes = !self_vote_allow();
    s
}

/// **`SERVEFOLD_SELFVOTE=allow` — the null control for STORE AUTHORSHIP + the vote's self filter.**
///
/// One flag, one lane, both halves: with it set the prefill re-fold marks nothing ([`self_mask`] is
/// still computed, so `GATHER_STATS[5]`/`[6]` read the same on both sides) and
/// [`modelfold::ColdStore::skip_self_votes`] stays off, which is the pre-lane behaviour exactly —
/// `ROADMAP.md` DoD 3's standing requirement that a lane reproduce its baseline bit-for-bit when off.
/// Distinct from `SERVEFOLD_SELFGATHER`, which is `589cdc9`'s SPAN lane: the two reads were measured
/// separately and each owns its own control.
pub(crate) fn self_vote_allow() -> bool {
    std::env::var("SERVEFOLD_SELFVOTE").as_deref() == Ok("allow")
}

impl Session {
    /// **What the substrate ACTUALLY HOLDS**, as the retained token stream — for instruments that
    /// must distinguish *the store lost it* from *the address missed it*.
    ///
    /// `rp`'s MEMORY column was shown on 2026-08-03 to be exactly the gather's DELIVERY rate (read
    /// 8/8 at 0.5B, 3/3 at 1.5B — perfect when the span arrives, empty-handed when it does not), so
    /// the whole ladder regression sits upstream of the read. Two causes remain and they take
    /// opposite fixes: the fact is IN the store and the address did not find it, or it is NOT in the
    /// store at all (absorption/eviction — absorbed-self runs 52.7% → 63.0% up the ladder at an
    /// identical store size). Nothing could tell them apart because `sub` is private and no harness
    /// could ask. This is that question, read-only.
    pub fn store_stream(&self) -> Option<&[u32]> {
        self.sub.as_ref().map(|st| st.span(0, st.len()))
    }
    /// **The boundary read**: the logits after the last folded token, verbatim — the same slice
    /// the sampler argmaxes. Read-only, for instruments that must rank a token against what the
    /// model actually scored (the qwen4 first-token rank check; 2026-12-07).
    pub fn last_logits(&self) -> &[f32] {
        &self.last_logits
    }
    /// **Absorb history into the SUBSTRATE ONLY** — the walker reads a stream at the store's speed
    /// (~200 M tok/s) without paying the model's O(n) prefill or any KV. The tokens are retrievable
    /// (exactly, at any distance) but never enter the decode state, so this is how a 1M-token context is
    /// "read" with a small active window. Returns the substrate's token count. No-op without
    /// `GenParams::recall`.
    pub fn absorb(&mut self, toks: &[usize]) -> usize {
        let u: Vec<u32> = toks.iter().map(|&t| t as u32).collect();
        let mut at = 0usize;
        for (n, mine) in provenance(&mut self.emits, toks) {
            let seg = &u[at..at + n];
            if let Some(key) = &mut self.key {
                key.fold_marked(seg, mine);
            }
            if let Some(sub) = &mut self.sub {
                sub.fold_marked(seg, mine);
            }
            at += n;
            GATHER_STATS[2].fetch_add(n as u64, Ordering::Relaxed);
            if mine {
                GATHER_STATS[3].fetch_add(n as u64, Ordering::Relaxed);
            }
        }
        self.sub.as_ref().map_or(0, |s| s.len())
    }

    /// A span of the walker's own history with the generator's own output SUBTRACTED — the
    /// history-indexed twin of [`modelfold::ColdStore::clip_self`], for the lane and track gathers.
    ///
    /// `history` and the KEY store's stream are written by the same call in the same order
    /// ([`Engine::walk_prefill`]), so a history index IS a key-store position and the marks apply
    /// unchanged. With no key store there is no provenance here — and that configuration
    /// (`recall_key_order == recall_order`) already reads spans at drifting offsets, so it is not a
    /// new hole.
    pub fn history_span(&self, lo: usize, hi: usize) -> Vec<usize> {
        let (lo, hi) = (lo.min(self.history.len()), hi.min(self.history.len()));
        let Some(k) = self.key.as_ref() else {
            return self.history[lo..hi].to_vec();
        };
        // Keep the LONGEST contiguous non-self stretch rather than deleting self positions in place:
        // dropping interior tokens welds two unrelated sentences together, which is the splice
        // `recall_spans_keyed`'s own merge comment already paid for.
        let (mut a, mut b, mut s) = (lo, lo, lo);
        for p in lo..=hi {
            if p == hi || (k.skip_self && k.is_self(p)) {
                if p - s > b - a {
                    (a, b) = (s, p);
                }
                s = p + 1;
            }
        }
        GATHER_STATS[0].fetch_add((b - a) as u64, Ordering::Relaxed);
        GATHER_STATS[1].fetch_add(k.self_count(a, b) as u64, Ordering::Relaxed);
        self.history[a..b].to_vec()
    }

    /// Length of the walker's retained history stream — the index space [`Session::history_span`]
    /// reads and the gather's candidate positions live in. Read-only instrument accessor
    /// (`rp`'s `RP_VERIFY` replay clamps its derived spans the way `gather_sem` clamps its reads).
    pub fn history_len(&self) -> usize {
        self.history.len()
    }

    /// Tokens in the substrate (absorbed + folded).
    pub fn substrate_len(&self) -> usize {
        self.sub.as_ref().map_or(0, |s| s.len())
    }

    /// The substrate's exact footprint in bytes (one link per token + the stream + row heads).
    pub fn substrate_bytes(&self) -> usize {
        self.sub.as_ref().map_or(0, |s| s.bytes())
    }

    /// **The boost lane's resident cost** — the resonance index behind [`Engine::spinor_read`].
    ///
    /// Reported apart from [`Self::substrate_bytes`] because it is a different store with a different
    /// growth law: `O(n/stride)` keys of `dim` f32 plus a position and its CSLS `r(k)`, against the
    /// substrate's `O(n)` positions. Zero when the lane is off, so adding this column does not move a
    /// baseline number. `AGENTS.md` § *Measurement discipline*: a mechanism reports its memory or it
    /// is not reported.
    pub fn resonance_bytes(&self) -> usize {
        self.res
            .iter()
            .map(|(k, _, _)| k.len() * 4 + std::mem::size_of::<(usize, f32)>())
            .sum()
    }

    /// The exact continuations of the current suffix as `(token, count)` votes — the induction read,
    /// complete over the whole substrate (`cold_retrieve_exact_complete`).
    pub fn recall_votes(&self, order: usize) -> Vec<(u32, i32)> {
        let Some(sub) = &self.sub else {
            return Vec::new();
        };
        let k = order.min(self.toks.len());
        let q: Vec<u32> = self.toks[self.toks.len() - k..]
            .iter()
            .map(|&t| t as u32)
            .collect();
        sub.retrieve(&q)
    }

    /// **The yank**: the span around the most recent place the current suffix occurred — `back` tokens
    /// before it and `ahead` after — to splice into the active window ("scroll up and re-read"). `None`
    /// if the suffix was never seen. O(1) amortized ([`modelfold::ColdStore::find`]).
    pub fn recall_span(&self, order: usize, back: usize, ahead: usize) -> Option<Vec<usize>> {
        let sub = self.sub.as_ref()?;
        let k = order.min(self.toks.len());
        let q: Vec<u32> = self.toks[self.toks.len() - k..]
            .iter()
            .map(|&t| t as u32)
            .collect();
        let p = sub.find(&q)?;
        Some(
            sub.span(p.saturating_sub(back), p + ahead)
                .iter()
                .map(|&t| t as usize)
                .collect(),
        )
    }
    /// **The address, as a position** — the most recent substrate position whose `recall_order`
    /// context is exactly `key`'s tail ([`modelfold::ColdStore::find`]). `None` if never said.
    ///
    /// [`Self::recall_span`] hard-codes the key to the session's own suffix and [`Self::rarest_key`]
    /// chooses it by rarity; a LOOK LOOP has to address a key it was handed (the referent it just
    /// read off the previous span), so the two halves — locate, then read — are separable here.
    pub fn find_key(&self, key: &[usize]) -> Option<usize> {
        let sub = self.sub.as_ref()?;
        let q: Vec<u32> = key.iter().map(|&t| t as u32).collect();
        sub.find(&q)
    }

    /// **The read, at a position** — the span `[lo, hi)` of the lossless substrate. The yank with
    /// the address already known.
    ///
    /// ⚠ **`cold_store_is_lossless_at_one_slot_per_token` does NOT cover this call, and it used to
    /// be cited here as if it did.** That theorem
    /// (`Closures/Engineering/FinderRecall.lean:327`) has two conjuncts, both about a KEYED read:
    /// `p ∈ filter (ctx p = q) (chainFold …) ↔ (p ∈ zs ∧ ctx p = q)` — complete ∧ sound retrieval
    /// for a query `q` — and `Σ_r length = zs.length`, one slot per token. An arbitrary `[lo, hi)`
    /// SPAN READ has no `q`, so neither conjunct is about it. What holds this call up is the
    /// stream's own append-only indexing, clamped to `sub.len()` here.
    /// * **Proved (riding):** the KEYED half — that [`Self::find_key`]/[`modelfold::ColdStore::find`]
    ///   return exactly the positions whose stored context matches, no eviction and no spurious hit.
    /// * **Interpreted (bridge):** that the theorem's `ctx : ℕ → K` position index is this
    ///   `ColdStore` over surface tokens (`STATE.md` failure mode 6 names exactly this theorem —
    ///   *"true, and about a position index over surface tokens"*, where `AC2` needs a memory that
    ///   ANSWERS).
    pub fn span_at(&self, lo: usize, hi: usize) -> Vec<usize> {
        let Some(sub) = self.sub.as_ref() else {
            return Vec::new();
        };
        sub.span(lo.min(sub.len()), hi.min(sub.len()))
            .iter()
            .map(|&t| t as usize)
            .collect()
    }

    /// Does `head` still agree with the track we already laid? Compares the last few absorbed prompt
    /// tokens, kept in `absorbed_tail`, against the same slice of `head`.
    ///
    /// It deliberately does NOT consult the substrate's stream. The store is shared: `absorb` lays the
    /// prompt head into it AND `route_recall` folds every token the decode loop touches (active window
    /// and generated alike). Those interleave, so stream position `absorbed` does not index the
    /// `absorbed`-th prompt token — a junction check that indexed the stream drifted by exactly the
    /// tokens generation had folded and started resetting healthy tracks after a couple of turns.
    /// Keeping the tail independently is O(JUNCTION) and layout-proof.
    pub fn track_matches(&self, head: &[usize]) -> bool {
        if head.len() < self.absorbed {
            return false;
        }
        let lo = self.absorbed.saturating_sub(self.absorbed_tail.len());
        self.absorbed_tail
            .iter()
            .zip(&head[lo..self.absorbed])
            .all(|(&a, &b)| a == b)
    }

    /// Abandon the track and start a fresh one — the divergence path. The decode state is left alone;
    /// only the substrate identity is rebuilt.
    pub fn reset_track(&mut self, p: &GenParams) {
        self.sub = p.recall.then(|| new_store(p.recall_order));
        self.key = match (p.recall, p.recall_key_order) {
            (true, k) if k > 0 && k != p.recall_order => Some(new_store(k)),
            _ => None,
        };
        // the addresses index `history`, which is being cleared, so they go with it
        self.sem = (p.recall && sem_look()).then(|| {
            modelfold::runtime::semantic::SemStore::new(self.sem.as_ref().map_or(0, |s| s.dim))
        });
        self.sem_sys = 0;
        // the encoder's KV indexes the history being cleared, so it goes with it
        self.sem_st = None;
        self.sem_carry = None;
        self.absorbed = 0;
        self.absorbed_tail.clear();
        self.history.clear();
        self.emits.clear(); // the abandoned track's emissions can no longer be located in it
    }

    /// **The retrieval KEY: the rarest context in `window` that actually occurs in the substrate.**
    ///
    /// The suffix-keyed [`Self::recall_span`] only works when the query's own tail was already said
    /// verbatim in the history — true of a hand-built needle whose planted sentence echoes the
    /// question, false in general. A real question ("what is the special magic number for
    /// harsh-briefly?") shares only its RARE part with the statement that answers it, and that part
    /// is not at the end. So scan every context in the window and keep the one with the smallest
    /// non-zero verified occurrence count: rarest = most informative = the one whose single match
    /// localises the answer. Ties break toward the LONGER prefix (more context agreed).
    ///
    /// This is the retrieval-margin object of `GenerationCoherenceLaws` law 4, not a new mechanism:
    /// a key occurring once has maximal margin over the rest of the stream; a key occurring 10⁴ times
    /// has none. Returns `(end index within `window`, substrate position, occurrences)`.
    pub fn rarest_key(&self, window: &[usize]) -> Option<(usize, usize, usize)> {
        let store = self.key.as_ref().or(self.sub.as_ref())?;
        let w: Vec<u32> = window.iter().map(|&t| t as u32).collect();
        // A common context can chain for millions of links; we only need to know it IS common.
        store.rarest_key(&w, 4096)
    }

    /// Up to `k` yanked spans, rarest key first, in STREAM order — the multi-fact yank.
    pub fn recall_spans_keyed(
        &self,
        window: &[usize],
        back: usize,
        ahead: usize,
        k: usize,
    ) -> Vec<Vec<usize>> {
        let Some(store) = self.key.as_ref().or(self.sub.as_ref()) else {
            return Vec::new();
        };
        let w: Vec<u32> = window.iter().map(|&t| t as u32).collect();
        let mut hits = store.rarest_keys(&w, 4096, k);
        hits.sort_by_key(|&(_, p, _)| p); // read them back in the order the history said them
                                          // MERGE overlapping and adjacent windows before cutting them out. Keys chosen from one
                                          // question routinely land near each other, and emitting each `[p-back, p+ahead)` separately
                                          // splices the same text in twice and joins it mid-sentence — the model then reads
                                          // "...spare batteries. The an open crumb. The northern..." and answers as if the context were
                                          // noise. One merged span per region reads as prose and costs less of the window.
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for &(_, p, _) in &hits {
            // Clip to the run of READ text around the match BEFORE merging: a `back`/`ahead` window
            // reaches into the neighbouring turn, and next to a user line the neighbouring turn is
            // the model's own reply. `skip_self` off ⇒ identity.
            let (lo, hi) = store.clip_self(p, p.saturating_sub(back), p + ahead);
            match ranges.last_mut() {
                Some(last) if lo <= last.1 => last.1 = last.1.max(hi),
                _ => ranges.push((lo, hi)),
            }
        }
        ranges
            .into_iter()
            .map(|(lo, hi)| {
                let s: Vec<usize> = store.span(lo, hi).iter().map(|&t| t as usize).collect();
                GATHER_STATS[0].fetch_add(s.len() as u64, Ordering::Relaxed);
                GATHER_STATS[1].fetch_add(store.self_count(lo, hi) as u64, Ordering::Relaxed);
                s
            })
            .collect()
    }

    /// `true` when this session's folded stream is a prefix of `prompt` — the state can be reused
    /// and only `prompt[toks.len()..]` needs prefilling.
    pub fn is_prefix_of(&self, prompt: &[usize]) -> bool {
        prompt.len() >= self.toks.len() && prompt[..self.toks.len()] == self.toks[..]
    }

    /// Longest common prefix (in tokens) between the folded stream and `prompt` — how much of the
    /// state survives a retokenization-boundary divergence (BPE re-merging the junction between a
    /// prior turn's last token and the next turn's template text shifts one boundary; everything
    /// before it is byte-identical and stays valid).
    pub fn lcp(&self, prompt: &[usize]) -> usize {
        self.toks
            .iter()
            .zip(prompt)
            .take_while(|(a, b)| a == b)
            .count()
    }

    /// The furthest-back position ≤ `n` this state can rewind to, or `None` if it cannot rewind.
    /// Full-KV and sparse-read states index KV by position and attention only ever reads `0..=pos`,
    /// so any rewind + overwrite-forward is exact. The COLD state rewinds to a BLOCK boundary:
    /// sealed balls strictly before the boundary cover unchanged positions, blocks at/after it are
    /// re-summarized live until they re-fill and re-seal — the index never reads a stale ball. The
    /// spine (evicting) state cannot rewind: eviction dropped the suffix irreversibly.
    pub(crate) fn rewind_floor(&self, n: usize) -> Option<usize> {
        match &self.st {
            DecodeState::Kv(_) | DecodeState::Spinor(_, _) => Some(n),
            DecodeState::Cold(cd) => Some(n - n % cd.block),
            DecodeState::Spine(_) => None,
            // the delta-net carry is DESTRUCTIVE in the same sense the spine's eviction is: the
            // state is decayed and rank-1 updated in place, so the pre-update value is gone and no
            // rewind reconstructs it. The attention quarter could rewind; the recurrent three
            // quarters cannot, and the state is one object.
            // the delta-net carry cannot rewind (see above), and that binds the whole state even
            // though the cold tier's own KV rewinds to a block boundary exactly as `Cold` does.
            DecodeState::Hybrid(_) | DecodeState::HybridCold(_) => None,
            // the qwen4exp carry is destructive in exactly the same sense (the delta-net quarter
            // decays and rank-1 updates in place; the hc streams are the current token's residual).
            DecodeState::Qwen4(_) => None,
            // the qwen4 hc DEVICE state is the same carry one tier down: the delta-net states live
            // in the device's recurrent buffers, advanced by the call, with no host mirror to
            // rebuild from — no rewind floor, same reasoning as the `Hybrid` arms.
            #[cfg(feature = "gpu")]
            DecodeState::Gpu4(_) => None,
            // the as-stored Bonsai chain's delta-net carry and KV advance in place, with no host
            // mirror to rebuild them from — the same destructive carry as `Hybrid`/`Gpu4`.
            #[cfg(feature = "gpu")]
            DecodeState::Bonsai => None,
            // the GPU KV is a plain per-position cache like `Kv`, overwritten forward, so a rewind to
            // any position is exact — same reasoning as the `Kv` arm. Under the batched-prefill
            // bridge the floor is additionally capped at the MIRROR's watermark: positions past it
            // exist only in device caches another session may since have overwritten, and capping
            // here makes the batched prefill refold them into the mirror (≤ one turn's emission).
            // With the bridge off the watermark is 0 and `.max(0)`… would pin the floor at 0 — so the
            // cap applies only when the bridge is ON, keeping the off path exactly `Some(n)`.
            #[cfg(feature = "gpu")]
            DecodeState::Gpu(_, watermark) => {
                if crate::serve::gpu::gpu_prefill_on() {
                    Some(n.min(*watermark))
                } else {
                    Some(n)
                }
            }
        }
    }
}

/// **The prefill split, as a total function of ONE frame's two numbers.**
///
/// Returns `(carried, folded)`: how much of `prompt_len` the state already held, and how much this
/// call must re-fold. `carried + folded == prompt_len` always, which is the postcondition the caller
/// used to violate.
///
/// WHY THIS IS A FUNCTION AND NOT A SUBTRACTION AT THE PRINT SITE. `server.rs` measured `reused`
/// against the prompt it received, then the WALKER rebound `prompt` to the reassembled active window
/// — a shorter, different sequence — and the print subtracted the first from the second. Two frames,
/// one `usize`: `172 - 258` wrapped to `18446744073709551530`, and the tok/s column derived from it
/// read `210716005841282976.0`. Both numbers were individually true and their difference was
/// nonsense. This is the same defect class as `[RP-SCHED]` (`turns - (turns/3).max(nrev+1)` wrapping
/// at `turns=1` and printing `probed at [18446744073709551610, …]`), and it is closed the same way:
/// the quantity is computed once, where both terms are in scope, and the consumer only reads it.
pub fn reuse_split(carried_toks: usize, prompt_len: usize) -> (usize, usize) {
    let carried = carried_toks.min(prompt_len);
    (carried, prompt_len - carried)
}

/// **The hot-KV eviction**: keep the `keep` highest-scoring positions of a resident set, drop the
/// rest. Split out of `tlb_main` for the same reason as `spinor_fold` — this is the reduction that
/// decides what the model FORGETS, so it is the one that has to be a function of its contents.
///
/// **The scores themselves were already order-free** — they are built by `max` and scaled by a
/// uniform decay, and `max` is a commutative monoid. The defect was entirely in the CUT: sorting on
/// the score alone left tied positions ordered by the table's address layout, so which of a tied
/// pair survived `take(keep)` was an artefact of insertion history. Exact ties are the norm here,
/// not the exception: the score is `0.9^k · max p`, so every position last touched at the same step
/// with the same peak attention carries bit-identical mass.
///
/// The combiner is now `(score desc, position DESC)` — a total order on data the entries already
/// carry, and the tie-break is the recency prior the cache already assumes elsewhere (the sink and
/// recent-window anchors): at equal decayed score, keep the later token.
pub fn evict_topk(
    res: apeiron::map::hashtrinity::CoordMap<usize, f64>,
    keep: usize,
) -> apeiron::map::hashtrinity::CoordMap<usize, f64> {
    if res.len() <= keep {
        return res;
    }
    if keep == 0 {
        return apeiron::map::hashtrinity::CoordMap::coordinate();
    }
    // `select_nth_unstable_by`, not a full sort. The survivors go straight back into a map, so their
    // relative order is not observable — only the SET is, and under a total order the top-`keep` set
    // is unique. This also buys back what the tie key costs: sorting on the score alone lets pdqsort
    // shortcut through the (many) equal runs, and giving every element a distinct key takes that
    // shortcut away; an O(n) selection does not need it.
    let mut v: Vec<(usize, f64)> = res.into_iter().collect();
    v.select_nth_unstable_by(keep - 1, |a, b| b.1.total_cmp(&a.1).then(b.0.cmp(&a.0)));
    v.truncate(keep);
    v.into_iter().collect()
}

#[cfg(test)]
mod tests_reuse {
    use super::reuse_split;

    /// **THE REGRESSION, at its exact numbers.** A carried session holding 258 tokens, handed the
    /// walker's 172-token active window. The old print site computed `172 - 258` on `usize` and
    /// reported `prefilled 18446744073709551530`, `210716005841282976.0 tok/s`.
    #[test]
    fn walker_rebind_does_not_wrap() {
        let (carried, folded) = reuse_split(258, 172);
        assert_eq!(
            (carried, folded),
            (172, 0),
            "the walker's shorter window must not wrap"
        );
        assert!(folded < 1 << 40, "prefilled wrapped: {folded}");
    }

    /// The postcondition, over the whole grid including every inversion. This is what makes the
    /// split a function rather than a subtraction: the two reported numbers ALWAYS partition the
    /// prompt, so no consumer can derive a third, inconsistent one.
    #[test]
    fn split_partitions_the_prompt() {
        for carried_toks in 0..64usize {
            for prompt_len in 0..64usize {
                let (c, f) = reuse_split(carried_toks, prompt_len);
                assert_eq!(
                    c + f,
                    prompt_len,
                    "split lost tokens at ({carried_toks}, {prompt_len})"
                );
                assert!(c <= carried_toks, "reported more reuse than the state held");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{provenance, self_mask};

    /// **The provenance queue locates the generator's own text in the head it gets back.**
    ///
    /// The gate for the fold-time marking behind `Session::absorb`: read text must stay unmarked
    /// (`[WALK-3]` — a recall system must be free to repeat what it looked up), the emission must be
    /// marked wherever it lands, and an emission split across two absorb calls must be marked in
    /// both halves. `emits` is drained only by a located match, so a stalled queue shows up in
    /// `GATHER_STATS[3]` instead of silently disarming the filter.
    #[test]
    fn provenance_marks_only_what_the_generator_wrote() {
        // one whole emission inside a head of user/template text
        let mut q = vec![vec![7, 8, 9]];
        assert_eq!(
            provenance(&mut q, &[1, 2, 7, 8, 9, 3]),
            vec![(2, false), (3, true), (1, false)]
        );
        assert!(q.is_empty(), "a located emission leaves the queue");
        // read text alone is never marked, and the emission stays queued for a later head
        let mut q = vec![vec![7, 8, 9]];
        assert_eq!(provenance(&mut q, &[1, 2, 3]), vec![(3, false)]);
        assert_eq!(q, vec![vec![7, 8, 9]]);
        // STRADDLE: the head ends mid-emission; the remainder is marked on the next call
        let mut q = vec![vec![7, 8, 9]];
        assert_eq!(provenance(&mut q, &[1, 7, 8]), vec![(1, false), (2, true)]);
        assert_eq!(q, vec![vec![9]]);
        assert_eq!(provenance(&mut q, &[9, 4]), vec![(1, true), (1, false)]);
        assert!(q.is_empty());
        // two emissions in one head, in order, with user text between them
        let mut q = vec![vec![7, 8], vec![5, 6]];
        assert_eq!(
            provenance(&mut q, &[7, 8, 1, 5, 6]),
            vec![(2, true), (1, false), (2, true)]
        );
        assert!(q.is_empty());
        // the segments always tile the input exactly — the fold indexes by them
        let mut q = vec![vec![7, 8]];
        let segs = provenance(&mut q, &[0, 7, 8, 0, 0]);
        assert_eq!(segs.iter().map(|&(n, _)| n).sum::<usize>(), 5);
        // **ONE UNLOCATABLE EMISSION MUST NOT STALL THE QUEUE.** The first never appears verbatim (a
        // retokenised junction); the second does. Without the drop the queue jams on the first and
        // every later turn goes unmarked while the counter still prints a number — measured at 30.0 %
        // absorbed-self against an assistant share of ~55 %.
        let mut q = vec![vec![99, 98], vec![5, 6]];
        assert_eq!(
            provenance(&mut q, &[1, 5, 6, 2]),
            vec![(1, false), (2, true), (1, false)]
        );
        assert!(
            q.is_empty(),
            "the unlocatable emission is dropped, not left to jam the queue"
        );
        // and a not-yet-arrived emission is NOT dropped: nothing later has arrived either
        let mut q = vec![vec![7, 8], vec![5, 6]];
        assert_eq!(provenance(&mut q, &[1, 2]), vec![(2, false)]);
        assert_eq!(q.len(), 2);
    }

    /// **THE AUTHORSHIP GATE: a reply the PREFILL re-folded must not be gatherable or votable.**
    ///
    /// The whole path, on one store, with no model in it: a turn is emitted and folded at decode
    /// (marked), then the client hands the transcript back and the walker re-prefills the reassembled
    /// window — where the same reply appears again, and used to enter as READ text. The assertion is
    /// the one `589cdc9` could not make: after the re-fold the reply's continuation is neither
    /// yankable (`find`) nor votable (`retrieve`). `[WALK-3]` is the second half — the user's line,
    /// keyed identically, still resolves.
    #[test]
    fn a_prefill_refolded_reply_is_neither_gathered_nor_voted() {
        const CTX: [usize; 3] = [7, 8, 9];
        let (user, reply) = (vec![7usize, 8, 9, 555, 60], vec![7usize, 8, 9, 777, 61]);
        // the queue after one turn: the emission, not yet located in any absorbed head.
        let emits = vec![reply.clone()];
        // the reassembled active window the walker hands to `session_generate_stream`: quoted
        // evidence (read text) ++ the query tail, which carries the model's own reply verbatim.
        let mut window: Vec<usize> = vec![1, 2, 3];
        window.extend_from_slice(&user);
        window.extend_from_slice(&reply);
        window.extend_from_slice(&[4, 5]);
        let m = self_mask(&emits, &window);
        assert_eq!(
            m.iter().filter(|&&b| b).count(),
            reply.len(),
            "exactly the reply is marked"
        );
        assert!(m[8..13].iter().all(|&b| b), "the reply's own positions");
        assert!(
            !m[3..8].iter().any(|&b| b),
            "[WALK-3]: the user's line stays read text"
        );

        let mut s = modelfold::ColdStore::new(1 << 12, 3);
        s.skip_self = true;
        s.skip_self_votes = true;
        // decode-time copy of the reply, then the prefill re-fold of the whole window under the mask.
        s.fold_marked(&reply.iter().map(|&t| t as u32).collect::<Vec<_>>(), true);
        let mut at = 0usize;
        while at < window.len() {
            let end = (at + 1..=window.len())
                .find(|&e| e == window.len() || m[e] != m[at])
                .unwrap();
            let seg: Vec<u32> = window[at..end].iter().map(|&t| t as u32).collect();
            s.fold_marked(&seg, m[at]);
            at = end;
        }
        let q: Vec<u32> = CTX.iter().map(|&t| t as u32).collect();
        let votes = s.retrieve(&q);
        assert!(
            !votes.iter().any(|&(t, _)| t == 777),
            "the re-folded reply must cast no vote: {votes:?}"
        );
        assert_eq!(
            votes.iter().find(|&&(t, _)| t == 555).map(|&(_, c)| c),
            Some(1),
            "[WALK-3]: read text votes"
        );
        let hit = s
            .find(&q)
            .expect("the read occurrence must survive the filter");
        assert_eq!(
            s.span(hit, hit + 1),
            [555u32],
            "the yank lands on the user's line, not the reply"
        );
        // the same store with the prefill copy MISMARKED — the defect, asserted so the gate can fail.
        let mut bad = modelfold::ColdStore::new(1 << 12, 3);
        bad.skip_self = true;
        bad.skip_self_votes = true;
        bad.fold_marked(&reply.iter().map(|&t| t as u32).collect::<Vec<_>>(), true);
        bad.fold_marked(&window.iter().map(|&t| t as u32).collect::<Vec<_>>(), false);
        assert!(
            bad.retrieve(&q).iter().any(|&(t, _)| t == 777),
            "unmarked, the re-fold votes the reply back"
        );
    }
}
