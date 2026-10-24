/-!
# Indexer events: ordered delivery with gap detection, and prefix-closed removal

Core Lean only (no Mathlib). Models the semantics read from upstream's `lib/kv-router/src/indexer` (see
`crates/ROADMAP.md`): a worker's events carry consecutive ids, an event is applied only when its id is exactly
`last + 1`, anything else is a gap (or a duplicate) and is not applied, and the receiver recovers from a gap by
loading a dump of the state at some id and replaying the events after it.

Part 1 is generic over any deterministic state machine. It proves:

* `sync_recvAll`: whatever the network does (loss, duplication, reordering), as long as every delivered message is a
  real entry of the sender's log, the receiver's state is exactly the sequential state after `last` events;
* `dump_sync`: loading a dump taken at any id keeps that invariant, so recovery cannot fork the state;
* `reaches`: if the ids `a .. a + n - 1` arrive in order (other messages may be interleaved), the receiver gets
  at least as far as `a + n - 1`, and `complete_state` says that at the end of the log it equals the sender's state.

Part 2 instantiates the machine with the cutoff semantics of one chain: the state is how many leading blocks the
worker still holds, a store at the cutoff extends it, a removal at position `p` truncates it to `p`. It proves
the cutoff is always prefix-closed, removals commute with each other and are idempotent, and that a removal and a
store at the same position do not commute. That last fact is why ordered delivery is needed at all, which is
what Part 1 supplies.

What this file does NOT prove: that the Rust indexer implements these definitions (it was read, not run, and there
is no differential test yet); anything about the tree of chains (a worker holds many chains and a removal on a shared
prefix affects every descendant; here there is one chain); the concurrent data structures; or liveness beyond "if
the missing events are ever delivered in order". Dump contents are assumed correct.
-/

namespace IndexerCutoff

/-! ## Part 1: any state machine behind an ordered, gap-detecting receiver -/

section Replay

variable {σ E : Type}

/-- Sequential state after applying `es` in order. -/
def run (step : σ → E → σ) (s : σ) (es : List E) : σ := es.foldl step s

structure Recv (σ : Type) where
  state : σ
  last : Nat

/-- Apply a message only when its id is exactly `last + 1`. A larger id is a gap, a smaller or equal id is a
duplicate; both leave the receiver untouched (the real indexer additionally buffers and asks for a dump). -/
def recv (step : σ → E → σ) (r : Recv σ) (m : Nat × E) : Recv σ :=
  if m.1 = r.last + 1 then ⟨step r.state m.2, m.1⟩ else r

def recvAll (step : σ → E → σ) (r : Recv σ) (ms : List (Nat × E)) : Recv σ :=
  ms.foldl (recv step) r

/-- The message is the log's real entry for its id (ids start at 1). -/
def Genuine (log : List E) (m : Nat × E) : Prop :=
  1 ≤ m.1 ∧ log[m.1 - 1]? = some m.2

/-- The receiver's state is the sequential state after `last` events of the log. -/
def Sync (step : σ → E → σ) (init : σ) (log : List E) (r : Recv σ) : Prop :=
  r.last ≤ log.length ∧ r.state = run step init (log.take r.last)

theorem sync_recv (step : σ → E → σ) (init : σ) (log : List E) (r : Recv σ) (m : Nat × E)
    (hs : Sync step init log r) (hm : Genuine log m) : Sync step init log (recv step r m) := by
  unfold recv
  split
  · rename_i h
    obtain ⟨hle, hst⟩ := hs
    obtain ⟨h1, hget⟩ := hm
    have hid : m.1 - 1 = r.last := by omega
    rw [hid] at hget
    have hlt : r.last < log.length := by
      have := (List.getElem?_eq_some_iff.mp hget).1
      exact this
    refine ⟨by simp only; omega, ?_⟩
    simp only
    rw [h, List.take_add_one, hget, hst]
    simp [run, List.foldl_append]
  · exact hs

theorem sync_recvAll (step : σ → E → σ) (init : σ) (log : List E) (ms : List (Nat × E)) :
    ∀ r : Recv σ, Sync step init log r → (∀ m ∈ ms, Genuine log m) →
      Sync step init log (recvAll step r ms) := by
  induction ms with
  | nil => intro r hs _; exact hs
  | cons m ms ih =>
    intro r hs hall
    exact ih (recv step r m) (sync_recv step init log r m hs (hall m (by simp)))
      (fun x hx => hall x (by simp [hx]))

/-- Loading a dump taken after `n` events (any `n` up to the log length) is in sync. Recovery from a gap
cannot fork the state. -/
theorem dump_sync (step : σ → E → σ) (init : σ) (log : List E) (n : Nat) (hn : n ≤ log.length) :
    Sync step init log ⟨run step init (log.take n), n⟩ := ⟨hn, rfl⟩

/-- At the end of the log the receiver's state is the sender's state. -/
theorem complete_state (step : σ → E → σ) (init : σ) (log : List E) (r : Recv σ)
    (hs : Sync step init log r) (hl : r.last = log.length) : r.state = run step init log := by
  obtain ⟨_, hst⟩ := hs
  rw [hst, hl, List.take_length]

theorem recv_last_mono (step : σ → E → σ) (r : Recv σ) (m : Nat × E) :
    r.last ≤ (recv step r m).last := by
  unfold recv; split
  · rename_i h; simp only; omega
  · exact Nat.le_refl _

theorem recvAll_last_mono (step : σ → E → σ) (ms : List (Nat × E)) :
    ∀ r : Recv σ, r.last ≤ (recvAll step r ms).last := by
  induction ms with
  | nil => intro r; exact Nat.le_refl _
  | cons m ms ih =>
    intro r
    exact Nat.le_trans (recv_last_mono step r m) (ih (recv step r m))

/-- Progress: if the ids `a, a+1, .., a+n-1` occur in order among the delivered messages (junk, duplicates and
other ids may be interleaved) and the receiver is already at least at `a - 1`, it ends at least at `a + n - 1`. -/
theorem reaches (step : σ → E → σ) (ms : List (Nat × E)) :
    ∀ (a n : Nat) (r : Recv σ), List.Sublist (List.range' a n) (ms.map Prod.fst) → a ≤ r.last + 1 →
      a + n ≤ (recvAll step r ms).last + 1 := by
  induction ms with
  | nil =>
    intro a n r hsub ha
    have : List.range' a n = [] := List.sublist_nil.mp hsub
    have hn : n = 0 := by
      cases n with
      | zero => rfl
      | succ k => simp [List.range'] at this
    subst hn; simpa using ha
  | cons m ms ih =>
    intro a n r hsub ha
    have hmono := recv_last_mono step r m
    cases n with
    | zero =>
      have := recvAll_last_mono step ms (recv step r m)
      simp only [recvAll, List.foldl_cons] at this ⊢
      omega
    | succ k =>
      simp only [List.map_cons, List.range'] at hsub
      cases hsub with
      | cons _ h =>
        -- the head message is not the next wanted id
        have := ih a (k + 1) (recv step r m) (by simpa [List.range'] using h) (by omega)
        simpa [recvAll] using this
      | cons_cons _ h =>
        -- the head message carries id `a`
        have hadv : m.1 ≤ (recv step r m).last := by
          unfold recv
          split
          · rename_i hh; simp only; omega
          · rename_i hh; omega
        have := ih (m.1 + 1) k (recv step r m) h (by omega)
        simp only [recvAll, List.foldl_cons] at this ⊢
        omega

end Replay

/-! ## Part 2: the cutoff semantics of one chain -/

/-- A worker's coverage of one chain: the number of leading blocks it holds. The held set is
`{i | i < cut}`, which is prefix-closed by construction. -/
abbrev Cutoff := Nat

inductive Ev where
  /-- the worker stored the block at this position -/
  | stored (pos : Nat)
  /-- the worker removed the block at this position -/
  | removed (pos : Nat)

/-- A store extends coverage only when it is the next block; a store beyond the cutoff has a missing parent and
adds nothing to the prefix. A removal at `pos` truncates coverage to `pos`. -/
def apply (c : Cutoff) : Ev → Cutoff
  | .stored p => if p = c then c + 1 else c
  | .removed p => min c p

def held (c : Cutoff) (i : Nat) : Prop := i < c

/-- Prefix-closed: holding block `i` means holding every earlier block. -/
theorem held_prefix_closed (c : Cutoff) : ∀ i j, j ≤ i → held c i → held c j := by
  intro i j hji hi; unfold held at *; omega

/-- After a removal at `p` nothing at or beyond `p` is held. -/
theorem removed_truncates (c p : Nat) : ∀ i, p ≤ i → ¬ held (apply c (.removed p)) i := by
  intro i hi h; simp [apply, held] at h; omega

/-- ... and everything before `p` that was held is still held (a removal does not punch holes). -/
theorem removed_keeps_earlier (c p : Nat) : ∀ i, i < p → held c i → held (apply c (.removed p)) i := by
  intro i hip hi; simp [apply, held] at *; omega

theorem removed_comm (c p q : Nat) :
    apply (apply c (.removed p)) (.removed q) = apply (apply c (.removed q)) (.removed p) := by
  show min (min c p) q = min (min c q) p
  omega

theorem removed_idem (c p : Nat) :
    apply (apply c (.removed p)) (.removed p) = apply c (.removed p) := by
  show min (min c p) p = min c p
  omega

/-- A store at the cutoff and a removal at the same position do not commute, so the order of a worker's events
matters. This is why Part 1's `last + 1` rule is needed. -/
theorem store_removed_not_comm :
    ∃ c p, apply (apply c (.stored p)) (.removed p) ≠ apply (apply c (.removed p)) (.stored p) := by
  refine ⟨0, 0, ?_⟩
  simp [apply]

/-- The router's per-worker score for a request that matches `q` leading blocks of this chain. -/
def score (c : Cutoff) (q : Nat) : Nat := min c q

theorem score_le_cutoff (c q : Nat) : score c q ≤ c := Nat.min_le_left c q
theorem score_le_match (c q : Nat) : score c q ≤ q := Nat.min_le_right c q

/-- A removal never raises a worker's score. -/
theorem removed_score_mono (c p q : Nat) : score (apply c (.removed p)) q ≤ score c q := by
  simp only [score, apply]; omega

/-- Delivery faults cannot change what a worker is believed to hold: for any delivery of genuine messages the
receiver's cutoff is the cutoff after exactly `last` of the worker's events. -/
theorem cutoff_receiver_sync (log : List Ev) (ms : List (Nat × Ev)) (r : Recv Cutoff)
    (hs : Sync apply 0 log r) (hall : ∀ m ∈ ms, Genuine log m) :
    (recvAll apply r ms).state = run apply 0 (log.take (recvAll apply r ms).last) :=
  (sync_recvAll apply 0 log ms r hs hall).2

end IndexerCutoff
