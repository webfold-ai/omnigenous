/-!
# Worker selection: deterministic tie-breaking and monotonicity

Core Lean only (no Mathlib). Models the selection logic read from upstream's `lib/kv-router/src/scheduling/selector/
reference.rs` (see `crates/UPSTREAM.md`): each candidate gets a cost, the lowest cost wins, and equal costs are broken
by the lowest worker key (the `LowestKey` mode of the Rust crate `pgn-kv-score`).

The cost is modelled over natural numbers, in block units, for the default (prefill) role with the credit decay off:

    cost = scale * (isl + prefill - credit * overlap) + decode + weight * reqs        (truncated subtraction = max 0)

Proved:

* `select_mem`, `select_min`: the selected candidate is in the list and no candidate is strictly better;
* `select_eq_of_same_members`: if worker keys are distinct, the result depends only on which candidates are present, not
  on their order. This is determinism of tie-breaking: equal costs always resolve to the lowest key;
* `cost_mono_overlap`: at equal load, more overlap never raises a candidate's cost;
* `cost_mono_load`: at equal overlap, more load (prefill backlog, decode blocks or active requests) never lowers it;
* `winner_stays_winner`: a selected candidate that gains overlap is still selected;
* `loser_stays_loser`: a candidate that was not selected and gains load is still not selected.

What this file does NOT prove: that the Rust code implements these definitions. It models the logic read from source
and the Rust is tested against the same laws (`tests/laws.rs`), not linked to this file. Not modelled: floating point
(costs here are exact naturals), the credit decay (it makes the other workers' costs depend on the load floor, so a
third party can overtake when a loser raises its load; the Rust test checks only that the loser itself stays out), the
decode-role branch, shared-cache credit, taint multipliers, the softmax at positive temperature, the randomized
reservoir tie-break (only the deterministic lowest-key mode), pinned workers, and the precondition that cached tokens
do not exceed the prompt (without it the upstream formula is not monotone in overlap: a host-tier weight above 1 breaks it,
found by the Rust property test). Weights are natural numbers here.
-/

namespace Scoring

structure Cand where
  key : Nat
  overlap : Nat
  prefill : Nat
  decode : Nat
  reqs : Nat

structure Params where
  isl : Nat
  scale : Nat
  credit : Nat
  weight : Nat

def cost (p : Params) (c : Cand) : Nat :=
  p.scale * (p.isl + c.prefill - p.credit * c.overlap) + c.decode + p.weight * c.reqs

/-- `a` is strictly better than `b`: lower cost, or equal cost and lower key. -/
def better (p : Params) (a b : Cand) : Prop :=
  cost p a < cost p b ∨ (cost p a = cost p b ∧ a.key < b.key)

instance (p : Params) (a b : Cand) : Decidable (better p a b) := by
  unfold better; exact inferInstance

theorem better_trans (p : Params) {a b c : Cand} (h1 : better p a b) (h2 : better p b c) : better p a c := by
  unfold better at *; omega

theorem better_asymm (p : Params) {a b : Cand} (h : better p a b) : ¬ better p b a := by
  unfold better at *; omega

/-- Not strictly better is transitive: the order on `(cost, key)` is total. -/
theorem not_better_trans (p : Params) {a b c : Cand}
    (h1 : ¬ better p a b) (h2 : ¬ better p b c) : ¬ better p a c := by
  unfold better at *; omega

/-- Fold keeping the better of the incumbent and the next candidate; on a tie in both cost and key the incumbent stays. -/
def pick (p : Params) : Cand → List Cand → Cand
  | best, [] => best
  | best, x :: xs => pick p (if better p x best then x else best) xs

def select (p : Params) : List Cand → Option Cand
  | [] => none
  | x :: xs => some (pick p x xs)

theorem pick_mem (p : Params) : ∀ (xs : List Cand) (best : Cand), pick p best xs = best ∨ pick p best xs ∈ xs
  | [], best => by simp [pick]
  | x :: xs, best => by
    simp only [pick]
    rcases pick_mem p xs (if better p x best then x else best) with h | h
    · rw [h]
      by_cases hb : better p x best
      · simp [hb]
      · simp [hb]
    · simp [h]

theorem pick_min (p : Params) :
    ∀ (xs : List Cand) (best : Cand), ∀ y, (y = best ∨ y ∈ xs) → ¬ better p y (pick p best xs)
  | [], best => by
    intro y hy
    simp only [pick]
    rcases hy with rfl | hy
    · exact fun h => by unfold better at h; omega
    · cases hy
  | x :: xs, best => by
    intro y hy
    simp only [pick]
    have ih := pick_min p xs (if better p x best then x else best)
    by_cases hb : better p x best
    · have e : (if better p x best then x else best) = x := if_pos hb
      rw [e] at ih ⊢
      rcases hy with hy | hy
      · subst hy
        exact fun h => ih x (Or.inl rfl) (better_trans p hb h)
      · rcases List.mem_cons.1 hy with hy | hy
        · subst hy; exact ih _ (Or.inl rfl)
        · exact ih y (Or.inr hy)
    · have e : (if better p x best then x else best) = best := if_neg hb
      rw [e] at ih ⊢
      rcases hy with hy | hy
      · subst hy; exact ih _ (Or.inl rfl)
      · rcases List.mem_cons.1 hy with hy | hy
        · subst hy; exact not_better_trans p hb (ih best (Or.inl rfl))
        · exact ih y (Or.inr hy)

theorem select_mem (p : Params) (l : List Cand) (r : Cand) (h : select p l = some r) : r ∈ l := by
  cases l with
  | nil => simp [select] at h
  | cons x xs =>
    simp only [select, Option.some.injEq] at h
    subst h
    rcases pick_mem p xs x with h | h
    · rw [h]; exact List.mem_cons_self
    · exact List.mem_cons_of_mem _ h

theorem select_min (p : Params) (l : List Cand) (r : Cand) (h : select p l = some r) :
    ∀ y ∈ l, ¬ better p y r := by
  cases l with
  | nil => simp [select] at h
  | cons x xs =>
    simp only [select, Option.some.injEq] at h
    subst h
    intro y hy
    apply pick_min p xs x y
    simpa [List.mem_cons] using hy

theorem select_isSome (p : Params) (x : Cand) (xs : List Cand) : ∃ r, select p (x :: xs) = some r :=
  ⟨_, rfl⟩

theorem select_nil (p : Params) : select p [] = none := rfl

/-- Worker keys are distinct among the candidates. -/
def KeysDistinct (l : List Cand) : Prop := ∀ x ∈ l, ∀ y ∈ l, x.key = y.key → x = y

/-- Determinism of tie-breaking: with distinct keys the selection depends only on the set of candidates. -/
theorem select_eq_of_same_members (p : Params) (l1 l2 : List Cand)
    (hk : KeysDistinct l1) (hmem : ∀ x, x ∈ l1 ↔ x ∈ l2) (r1 r2 : Cand)
    (h1 : select p l1 = some r1) (h2 : select p l2 = some r2) : r1 = r2 := by
  have m1 := select_mem p l1 r1 h1
  have m2 := select_mem p l2 r2 h2
  have n1 := select_min p l1 r1 h1
  have n2 := select_min p l2 r2 h2
  have a : ¬ better p r2 r1 := n1 r2 ((hmem r2).2 m2)
  have b : ¬ better p r1 r2 := n2 r1 ((hmem r1).1 m1)
  have hc : cost p r1 = cost p r2 ∧ r1.key = r2.key := by
    unfold better at a b; omega
  exact hk r1 m1 r2 ((hmem r2).2 m2) hc.2

/-- Existence of a selection: a non-empty list always yields one (no silent failure). -/
theorem select_total (p : Params) (l : List Cand) (h : l ≠ []) : ∃ r, select p l = some r := by
  cases l with
  | nil => exact absurd rfl h
  | cons x xs => exact select_isSome p x xs

theorem cost_mono_overlap (p : Params) (c : Cand) (o : Nat) (h : c.overlap ≤ o) :
    cost p { c with overlap := o } ≤ cost p c := by
  unfold cost
  have h1 : p.credit * c.overlap ≤ p.credit * o := Nat.mul_le_mul_left _ h
  have h2 : p.scale * (p.isl + c.prefill - p.credit * o) ≤ p.scale * (p.isl + c.prefill - p.credit * c.overlap) :=
    Nat.mul_le_mul_left _ (by omega)
  simp only
  omega

theorem cost_mono_load (p : Params) (c : Cand) (pf d r : Nat)
    (hp : c.prefill ≤ pf) (hd : c.decode ≤ d) (hr : c.reqs ≤ r) :
    cost p c ≤ cost p { c with prefill := pf, decode := d, reqs := r } := by
  unfold cost
  have h2 : p.scale * (p.isl + c.prefill - p.credit * c.overlap) ≤ p.scale * (p.isl + pf - p.credit * c.overlap) :=
    Nat.mul_le_mul_left _ (by omega)
  have h3 : p.weight * c.reqs ≤ p.weight * r := Nat.mul_le_mul_left _ hr
  simp only
  omega

/-- A minimum under `better` (nothing strictly better) of a list with distinct keys is exactly what `select` returns. -/
theorem select_unique_min (p : Params) (l : List Cand) (r : Cand) (hk : KeysDistinct l)
    (hr : r ∈ l) (hmin : ∀ y ∈ l, ¬ better p y r) : select p l = some r := by
  have hne : l ≠ [] := by
    intro h; rw [h] at hr; cases hr
  obtain ⟨r', h'⟩ := select_total p l hne
  have m' := select_mem p l r' h'
  have n' := select_min p l r' h'
  have a : ¬ better p r r' := n' r hr
  have b : ¬ better p r' r := hmin r' m'
  have hc : cost p r = cost p r' ∧ r.key = r'.key := by
    unfold better at a b; omega
  rw [h', hk r' m' r hr hc.2.symm]

/-- A selected candidate that gains overlap (same key, same load) is still selected. -/
theorem winner_stays_winner (p : Params) (c : Cand) (rest : List Cand) (o : Nat)
    (hk' : KeysDistinct ({ c with overlap := o } :: rest))
    (hw : select p (c :: rest) = some c) (ho : c.overlap ≤ o) :
    select p ({ c with overlap := o } :: rest) = some { c with overlap := o } := by
  have hmono := cost_mono_overlap p c o ho
  have base := select_min p _ c hw
  apply select_unique_min p _ _ hk' List.mem_cons_self
  intro y hy
  rcases List.mem_cons.1 hy with rfl | hy
  · intro h; unfold better at h; omega
  · have h := base y (List.mem_cons_of_mem _ hy)
    unfold better at h ⊢
    simp only
    omega

/-- A candidate that was not selected and gains load is still not selected: the old winner is still the winner. -/
theorem loser_stays_loser (p : Params) (c : Cand) (rest : List Cand) (r : Cand)
    (hsel : select p (c :: rest) = some r) (hne : r ≠ c)
    (pf d q : Nat) (hp : c.prefill ≤ pf) (hd : c.decode ≤ d) (hq : c.reqs ≤ q)
    (hk' : KeysDistinct ({ c with prefill := pf, decode := d, reqs := q } :: rest)) :
    select p ({ c with prefill := pf, decode := d, reqs := q } :: rest) = some r := by
  have hmono := cost_mono_load p c pf d q hp hd hq
  have base := select_min p _ r hsel
  have rmem := select_mem p _ r hsel
  have rrest : r ∈ rest := by
    rcases List.mem_cons.1 rmem with h | h
    · exact absurd h hne
    · exact h
  apply select_unique_min p _ _ hk' (List.mem_cons_of_mem _ rrest)
  intro y hy
  rcases List.mem_cons.1 hy with rfl | hy
  · have h := base c List.mem_cons_self
    unfold better at h ⊢
    simp only
    omega
  · exact base y (List.mem_cons_of_mem _ hy)

end Scoring
