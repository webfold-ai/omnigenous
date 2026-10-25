/-!
# KV identity: what the block-hash chain and the router's prefix score guarantee

Core Lean only (no Mathlib), so it builds in seconds. Models `pgn-tokens` (a hard fork of dynamo-tokens):

* a block hash is a `u64`; a sequence hash is also a `u64`;
* the sequence hash at position 0 is the block hash itself, and at every later position it is
  `step parent block_hash`, where `step` is `compute_next_sequence_hash` (xxh3 over the pair);
* the router scores a worker by the length of the longest common prefix of two such chains.

`step` is abstract here, so nothing below depends on xxh3. A 64-bit hash of a 128-bit input cannot be
injective, so there are collisions. The theorems say exactly what survives that: a false match needs a
collision, and nothing else.

What this file does NOT prove: any bound on how likely a collision is (that is a birthday argument over xxh3's
output distribution, not a property of the chain), that the Rust code implements `go`/`seqHashes` (tested by
differential vectors in `tests/kv_identity_laws.rs`), or anything about the router's concurrent data structures.
-/

namespace KvIdentity

/-- A hash value. Rust uses `u64`; the laws below do not use the width. -/
abbrev Hash := Nat

/-- `step h b = step h' b'` although the inputs differ. -/
def Collision (step : Hash → Hash → Hash) (h b h' b' : Hash) : Prop :=
  step h b = step h' b' ∧ ¬ (h = h' ∧ b = b')

/-- The chain step has no collision on any pair of inputs. Never true of a real 64-bit hash over all inputs;
it is the hypothesis that makes "equal hash" mean "equal prefix", and what a collision bound would discharge
for the finitely many pairs actually in play. -/
def NoCollision (step : Hash → Hash → Hash) : Prop :=
  ∀ h b h' b', ¬ Collision step h b h' b'

/-- Chain states after each block, starting from state `h`. -/
def go (step : Hash → Hash → Hash) : Hash → List Hash → List Hash
  | _, [] => []
  | h, b :: bs => step h b :: go step (step h b) bs

/-- Sequence hashes of a list of block hashes: the first block's hash, then the chain. -/
def seqHashes (step : Hash → Hash → Hash) : List Hash → List Hash
  | [] => []
  | b :: bs => b :: go step b bs

theorem go_length (step : Hash → Hash → Hash) (h : Hash) (xs : List Hash) :
    (go step h xs).length = xs.length := by
  induction xs generalizing h with
  | nil => rfl
  | cons x xs ih => simp [go, ih]

/-- The streaming law: hashing a longer sequence continues from the state of the shorter one, with no rescan.
This is `state_spine_append` for the chain. -/
theorem go_append (step : Hash → Hash → Hash) (h : Hash) (xs ys : List Hash) :
    go step h (xs ++ ys) = go step h xs ++ go step (xs.foldl step h) ys := by
  induction xs generalizing h with
  | nil => simp [go]
  | cons x xs ih => simp [go, List.foldl, ih]

/-- The hash at position `i` depends only on the first `i + 1` blocks: extending a sequence never changes the
hashes already computed. This is why a prefix cached under one request is found by another. -/
theorem seqHashes_prefix (step : Hash → Hash → Hash) (xs ys : List Hash) :
    (seqHashes step (xs ++ ys)).take xs.length = seqHashes step xs := by
  cases xs with
  | nil => simp [seqHashes]
  | cons b bs =>
    simp only [List.cons_append, seqHashes, List.length_cons, List.take_succ_cons, go_append]
    congr 1
    rw [List.take_left' (go_length step b bs)]

/-- Length of the longest common prefix of two lists. This is the router's overlap score over hash lists. -/
def lcp : List Hash → List Hash → Nat
  | a :: as, b :: bs => if a = b then lcp as bs + 1 else 0
  | _, _ => 0

theorem lcp_comm (xs ys : List Hash) : lcp xs ys = lcp ys xs := by
  induction xs generalizing ys with
  | nil => cases ys <;> simp [lcp]
  | cons x xs ih =>
    cases ys with
    | nil => simp [lcp]
    | cons y ys =>
      simp only [lcp]
      by_cases h : x = y
      · subst h; simp [ih]
      · have h' : ¬ y = x := fun e => h e.symm
        simp [h, h']

theorem lcp_self (xs : List Hash) : lcp xs xs = xs.length := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [lcp, ih]

theorem lcp_le_left (xs ys : List Hash) : lcp xs ys ≤ xs.length := by
  induction xs generalizing ys with
  | nil => cases ys <;> simp [lcp]
  | cons x xs ih =>
    cases ys with
    | nil => simp [lcp]
    | cons y ys =>
      simp only [lcp, List.length_cons]
      split
      · have := ih ys; omega
      · omega

/-- A sequence that extends another scores exactly the shorter one's length against it. -/
theorem lcp_append_self (xs ys : List Hash) : lcp xs (xs ++ ys) = xs.length := by
  induction xs with
  | nil => cases ys <;> simp [lcp]
  | cons x xs ih => simp [lcp, ih]

/-- Core lemma: from states `h` and `h'`, chains of block lists `xs` and `ys` agree for exactly as long as the
states agree and the blocks agree, provided the step has no collision. -/
theorem lcp_go (step : Hash → Hash → Hash) (hnc : NoCollision step) (xs : List Hash) :
    ∀ (h h' : Hash) (ys : List Hash),
      lcp (go step h xs) (go step h' ys) = if h = h' then lcp xs ys else 0 := by
  induction xs with
  | nil => intro h h' ys; cases ys <;> split <;> simp [go, lcp]
  | cons x xs ih =>
    intro h h' ys
    cases ys with
    | nil => split <;> simp [go, lcp]
    | cons y ys =>
      simp only [go, lcp]
      by_cases hs : step h x = step h' y
      · have hxy : h = h' ∧ x = y := by
          refine Classical.byContradiction fun hne => ?_
          exact hnc h x h' y ⟨hs, hne⟩
        obtain ⟨rfl, rfl⟩ := hxy
        simp [ih]
      · by_cases hh : h = h'
        · subst hh
          have hxy : ¬ x = y := fun e => hs (by rw [e])
          simp [hs, hxy]
        · simp [hs, hh]

/-- **Soundness of the router's score.** With no collision in the chain step, the overlap computed over sequence
hashes equals the true number of shared leading blocks. A false overlap therefore needs a hash collision. -/
theorem overlap_sound (step : Hash → Hash → Hash) (hnc : NoCollision step) (xs ys : List Hash) :
    lcp (seqHashes step xs) (seqHashes step ys) = lcp xs ys := by
  cases xs with
  | nil => cases ys <;> simp [seqHashes, lcp]
  | cons x xs =>
    cases ys with
    | nil => simp [seqHashes, lcp]
    | cons y ys =>
      simp only [seqHashes, lcp]
      by_cases hxy : x = y
      · subst hxy
        simp [lcp_go step hnc xs x x ys]
      · simp [hxy]

/-- The same statement as a single implication, for use as a lemma elsewhere. -/
theorem overlap_le_true_prefix (step : Hash → Hash → Hash) (hnc : NoCollision step) (xs ys : List Hash) :
    lcp (seqHashes step xs) (seqHashes step ys) ≤ min xs.length ys.length := by
  rw [overlap_sound step hnc]
  have h1 := lcp_le_left xs ys
  have h2 := lcp_le_left ys xs
  rw [lcp_comm] at h2
  omega

/-! ## Event application: counts commute, sets do not

The router learns what each worker holds from a stream of store and remove events. If events can arrive out of
order, the state must not depend on the order. Counts (a signed multiplicity per key) satisfy that. A set does not. -/

/-- A signed multiplicity per key. -/
abbrev Counts := Nat → Int

def store (k : Nat) (c : Counts) : Counts := fun j => if j = k then c j + 1 else c j
def evict (k : Nat) (c : Counts) : Counts := fun j => if j = k then c j - 1 else c j

theorem store_comm (a b : Nat) (c : Counts) : store a (store b c) = store b (store a c) := by
  funext j; simp only [store]; split <;> split <;> omega

theorem evict_comm (a b : Nat) (c : Counts) : evict a (evict b c) = evict b (evict a c) := by
  funext j; simp only [evict]; split <;> split <;> omega

theorem store_evict_comm (a b : Nat) (c : Counts) : store a (evict b c) = evict b (store a c) := by
  funext j; simp only [store, evict]; split <;> split <;> omega

/-- A remove exactly undoes a store, and the reverse, so a rejected shard can be undone bit for bit. -/
theorem evict_store (k : Nat) (c : Counts) : evict k (store k c) = c := by
  funext j; simp only [store, evict]; split <;> omega

theorem store_evict (k : Nat) (c : Counts) : store k (evict k c) = c := by
  funext j; simp only [store, evict]; split <;> omega

/-- A set of keys, which is what a plain presence flag gives. -/
abbrev PresenceSet := Nat → Bool

def sstore (k : Nat) (s : PresenceSet) : PresenceSet := fun j => if j = k then true else s j
def sevict (k : Nat) (s : PresenceSet) : PresenceSet := fun j => if j = k then false else s j

/-- With presence flags, a remove that arrives before its store leaves a block marked present that the worker
no longer holds. The two orders end in different states. -/
theorem presence_events_not_commutative :
    ∃ (k : Nat) (s : PresenceSet), sevict k (sstore k s) ≠ sstore k (sevict k s) := by
  refine ⟨0, fun _ => false, ?_⟩
  intro h
  have := congrFun h 0
  simp [sevict, sstore] at this

end KvIdentity
