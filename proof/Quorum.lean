/-!
# Training-group quorum: minimum size, generation, determinism, commit gate, heal source

Core Lean only (no Mathlib, no imports). This is a MODEL, written by reading the logic of upstream torchft's
lighthouse (`src/lighthouse.rs`, `quorum_compute`: the healthy participants, the `min_replicas` check, the
generation / quorum id) and of PCCL's idea of aborting a collective and retrying with fewer peers. It is not linked
to any implementation: no code in the repository is extracted from or checked against these definitions, and the
Rust and Python sources were read, not run.

Two places where the model is deliberately not the upstream logic:

* Upstream `quorum_compute` returns a "fast quorum" as soon as every member of the previous quorum is still healthy,
  BEFORE its `min_replicas` check. The model applies the minimum-size gate to every formation. So the claim
  `form_none_below` is a property of this model, and it is stricter than upstream on the fast path.
* A training-step `commit` is not in the lighthouse at all (it belongs to the manager). The model adds a
  `ready` report and a `commit` event as an abstract gate with the stated precondition.

The model, all over `Nat` replica ids:

* `formQuorum minR ps` forms a quorum from the participant list `ps` (duplicates removed) if it has at least `minR`
  distinct members, and returns `none` otherwise.
* `step` is one event: `join`, `leave`, `ready`, `commit` or `form`. A successful `form` increments the generation
  `gen` and records `(gen, members)` in `formed`.
* `healSource` picks, from a quorum's (replica, step) pairs, a pair with the maximum step.

Proved:

* `form_none_below`, `form_size`, `form_members_mem`: a quorum is formed only when it has at least `minR` distinct
  members, and its members are exactly the distinct participants.
* `gen_step_mono`, `gen_run_mono`: the generation never decreases along any sequence of events.
* `same_gen_same_members`: in any run from the start state, two recorded quorums with the same generation have the
  same member list (`formed` never holds two different quorums with one generation). This is determinism of the
  sequential run, not a claim about concurrent or partitioned replicas.
* `commit_needs_ready`: a `commit` that counts as a committed step requires a non-empty quorum whose every member
  has reported `ready`.
* `leave_form_members`: after `leave r` and then `form`, each new member was an old member, or joined since the last
  formation and is not `r`. A failed formation leaves the members unchanged, which is why the old-member
  disjunct is needed. `joinInv_run` shows the precondition `JoinInv` holds in every reachable state.
* `pickMax_spec`, `healSource_mem_max`, `healSource_some_of_ne_nil`: `healSource` returns a member of the list
  with a maximum step, and returns some value exactly when the list is non-empty.

What this file does NOT prove: that torchft or PCCL implements these definitions, or any refinement between them;
liveness (that a quorum eventually forms, or that a commit eventually happens); the heartbeat timeouts, the
join-timeout straggler wait, the half-of-healthy split-brain check, or the fast-quorum shortcut (see above); the
network, message loss, or the manager's real `should_commit` protocol; that a recovering replica receives the
weights it asks for; any link between `healSource` and the generation `gen` (the heal source is chosen from a list
of step pairs supplied as an input, and the model does not say where that list comes from).
-/

namespace Quorum

/-! ## Part 1: the minimum-size gate -/

/-- Form a quorum from the participants `ps` when there are at least `minR` distinct ones. -/
def formQuorum (minR : Nat) (ps : List Nat) : Option (List Nat) :=
  if minR ≤ ps.eraseDups.length then some ps.eraseDups else none

/-- Below the minimum, no quorum is formed. -/
theorem form_none_below (minR : Nat) (ps : List Nat) (h : ps.eraseDups.length < minR) :
    formQuorum minR ps = none := by
  unfold formQuorum
  rw [if_neg (by omega)]

/-- A formed quorum has at least `minR` members. -/
theorem form_size (minR : Nat) (ps q : List Nat) (h : formQuorum minR ps = some q) :
    minR ≤ q.length := by
  unfold formQuorum at h
  split at h
  · rename_i hm
    have hq : ps.eraseDups = q := Option.some.inj h
    rw [← hq]
    exact hm
  · exact absurd h (by simp)

/-- The members of a formed quorum are exactly the participants, with duplicates removed. -/
theorem form_members_mem (minR : Nat) (ps q : List Nat) (h : formQuorum minR ps = some q) (x : Nat) :
    x ∈ q ↔ x ∈ ps := by
  unfold formQuorum at h
  split at h
  · have hq : ps.eraseDups = q := Option.some.inj h
    rw [← hq, List.mem_eraseDups]
  · exact absurd h (by simp)

/-! ## Part 2: events, generation, determinism -/

inductive Ev where
  | join (r : Nat)
  | leave (r : Nat)
  | ready (r : Nat)
  | commit
  | form

structure St where
  /-- the current generation (quorum id) -/
  gen : Nat
  /-- members of the current quorum -/
  members : List Nat
  /-- replicas that have joined and are waiting for the next quorum -/
  pending : List Nat
  /-- replicas that joined since the last formation (includes `pending`) -/
  joiners : List Nat
  /-- replicas that have reported ready for the next step -/
  ready : List Nat
  /-- number of committed steps -/
  committed : Nat
  /-- every quorum formed so far, with its generation -/
  formed : List (Nat × List Nat)

def start : St :=
  { gen := 0, members := [], pending := [], joiners := [], ready := [], committed := 0, formed := [] }

/-- The commit gate: a non-empty quorum whose every member has reported ready. -/
def canCommit (s : St) : Bool :=
  !s.members.isEmpty && s.members.all (fun m => decide (m ∈ s.ready))

theorem canCommit_spec (s : St) :
    canCommit s = true ↔ s.members ≠ [] ∧ ∀ m ∈ s.members, m ∈ s.ready := by
  unfold canCommit
  simp only [Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq, Bool.not_eq_true',
    List.isEmpty_eq_false_iff, ne_eq]

/-- One event. A `form` that fails leaves the state unchanged. A `commit` whose gate fails changes nothing. -/
def step (minR : Nat) (s : St) : Ev → St
  | .join r => { s with pending := r :: s.pending, joiners := r :: s.joiners }
  | .leave r =>
      { s with pending := s.pending.filter (fun x => x != r), ready := s.ready.filter (fun x => x != r) }
  | .ready r => { s with ready := r :: s.ready }
  | .commit =>
      if canCommit s = true then { s with ready := [], committed := s.committed + 1 } else s
  | .form =>
      match formQuorum minR s.pending with
      | none => s
      | some q =>
          { s with gen := s.gen + 1, members := q, pending := [], joiners := [], ready := [],
                   formed := s.formed ++ [(s.gen + 1, q)] }

def run (minR : Nat) (s : St) (es : List Ev) : St := es.foldl (step minR) s

/-- A single event never decreases the generation. -/
theorem gen_step_mono (minR : Nat) (s : St) (e : Ev) : s.gen ≤ (step minR s e).gen := by
  cases e with
  | join r => exact Nat.le_refl _
  | leave r => exact Nat.le_refl _
  | ready r => exact Nat.le_refl _
  | commit =>
    simp only [step]
    split
    · exact Nat.le_refl _
    · exact Nat.le_refl _
  | form =>
    simp only [step]
    split
    · exact Nat.le_refl _
    · simp only
      omega

/-- Along any sequence of events (join, leave, ready, commit, form) the generation never decreases. -/
theorem gen_run_mono (minR : Nat) (es : List Ev) : ∀ s : St, s.gen ≤ (run minR s es).gen := by
  induction es with
  | nil => intro s; exact Nat.le_refl _
  | cons e es ih =>
    intro s
    exact Nat.le_trans (gen_step_mono minR s e) (ih _)

/-- Invariant on the record of formed quorums: every record is at or below the current generation, and a
generation identifies at most one record. -/
def FormedInv (s : St) : Prop :=
  (∀ e ∈ s.formed, e.1 ≤ s.gen) ∧
    (∀ e ∈ s.formed, ∀ f ∈ s.formed, e.1 = f.1 → e.2 = f.2)

theorem formedInv_start : FormedInv start := by
  refine ⟨?_, ?_⟩
  · intro e he
    simp [start] at he
  · intro e he
    simp [start] at he

theorem formedInv_step (minR : Nat) (s : St) (e : Ev) (h : FormedInv s) : FormedInv (step minR s e) := by
  obtain ⟨h1, h2⟩ := h
  cases e with
  | join r => exact ⟨h1, h2⟩
  | leave r => exact ⟨h1, h2⟩
  | ready r => exact ⟨h1, h2⟩
  | commit =>
    simp only [step]
    split
    · exact ⟨h1, h2⟩
    · exact ⟨h1, h2⟩
  | form =>
    simp only [step]
    split
    · exact ⟨h1, h2⟩
    · rename_i q _
      refine ⟨?_, ?_⟩
      · intro x hx
        simp only [List.mem_append, List.mem_singleton] at hx
        rcases hx with hx | hx
        · have := h1 x hx
          simp only
          omega
        · subst hx
          simp
      · intro x hx y hy hxy
        simp only [List.mem_append, List.mem_singleton] at hx hy
        rcases hx with hx | hx <;> rcases hy with hy | hy
        · exact h2 x hx y hy hxy
        · subst hy
          have := h1 x hx
          simp only at hxy
          omega
        · subst hx
          have := h1 y hy
          simp only at hxy
          omega
        · subst hx; subst hy; rfl

theorem formedInv_run (minR : Nat) (es : List Ev) : ∀ s : St, FormedInv s → FormedInv (run minR s es) := by
  induction es with
  | nil => intro s h; exact h
  | cons e es ih =>
    intro s h
    exact ih _ (formedInv_step minR s e h)

/-- Determinism of the sequential run: two quorums recorded with the same generation in one run from the start
state have the same member list. -/
theorem same_gen_same_members (minR : Nat) (es : List Ev) (g : Nat) (m1 m2 : List Nat)
    (h1 : (g, m1) ∈ (run minR start es).formed) (h2 : (g, m2) ∈ (run minR start es).formed) :
    m1 = m2 :=
  (formedInv_run minR es start formedInv_start).2 _ h1 _ h2 rfl

/-! ## Part 3: the commit gate -/

/-- A committed step (the counter moves) happens only when the quorum is non-empty and every member is ready. -/
theorem commit_needs_ready (minR : Nat) (s : St)
    (h : (step minR s .commit).committed = s.committed + 1) :
    s.members ≠ [] ∧ ∀ m ∈ s.members, m ∈ s.ready := by
  simp only [step] at h
  split at h
  · rename_i hc
    exact (canCommit_spec s).mp hc
  · omega

/-! ## Part 4: leaving and the next quorum -/

/-- Every replica in `pending` joined since the last formation. -/
def JoinInv (s : St) : Prop := ∀ x ∈ s.pending, x ∈ s.joiners

theorem joinInv_start : JoinInv start := by
  intro x hx
  simp [start] at hx

theorem joinInv_step (minR : Nat) (s : St) (e : Ev) (h : JoinInv s) : JoinInv (step minR s e) := by
  cases e with
  | join r =>
    intro x hx
    simp only [step, List.mem_cons] at hx ⊢
    rcases hx with hx | hx
    · exact Or.inl hx
    · exact Or.inr (h x hx)
  | leave r =>
    intro x hx
    simp only [step, List.mem_filter] at hx ⊢
    exact h x hx.1
  | ready r =>
    intro x hx
    exact h x hx
  | commit =>
    simp only [step]
    split
    · intro x hx; exact h x hx
    · intro x hx; exact h x hx
  | form =>
    simp only [step]
    split
    · intro x hx; exact h x hx
    · intro x hx
      simp at hx

theorem joinInv_run (minR : Nat) (es : List Ev) : ∀ s : St, JoinInv s → JoinInv (run minR s es) := by
  induction es with
  | nil => intro s h; exact h
  | cons e es ih =>
    intro s h
    exact ih _ (joinInv_step minR s e h)

/-- After `leave r` and then `form` (with `JoinInv`): each new member was an old member, or joined since the last
formation and is not `r`. If the formation fails, the members are unchanged, so the old-member case is needed. -/
theorem leave_form_members (minR : Nat) (s : St) (r : Nat) (hi : JoinInv s) (x : Nat)
    (hx : x ∈ (run minR s [.leave r, .form]).members) :
    x ∈ s.members ∨ (x ∈ s.joiners ∧ x ≠ r) := by
  simp only [run, List.foldl_cons, List.foldl_nil, step] at hx
  split at hx
  · exact Or.inl hx
  · rename_i q hq
    simp only at hx
    rw [form_members_mem minR _ q hq x] at hx
    simp only [List.mem_filter] at hx
    right
    exact ⟨hi x hx.1, by simpa using hx.2⟩

/-! ## Part 5: choosing a heal source -/

/-- Scan a list of (replica, step) pairs, keeping the pair with the larger step (ties keep the earlier one). -/
def better (a q : Nat × Nat) : Nat × Nat := if a.2 < q.2 then q else a

theorem better_mem (a q : Nat × Nat) : better a q = a ∨ better a q = q := by
  unfold better
  split
  · exact Or.inr rfl
  · exact Or.inl rfl

theorem better_ge_left (a q : Nat × Nat) : a.2 ≤ (better a q).2 := by
  unfold better
  split
  · rename_i h; omega
  · omega

theorem better_ge_right (a q : Nat × Nat) : q.2 ≤ (better a q).2 := by
  unfold better
  split
  · omega
  · rename_i h; omega

def pickMax (acc : Nat × Nat) : List (Nat × Nat) → Nat × Nat
  | [] => acc
  | q :: qs => pickMax (better acc q) qs

theorem pickMax_spec (ps : List (Nat × Nat)) : ∀ acc : Nat × Nat,
    pickMax acc ps ∈ acc :: ps ∧ ∀ q ∈ acc :: ps, q.2 ≤ (pickMax acc ps).2 := by
  induction ps with
  | nil =>
    intro acc
    refine ⟨by simp [pickMax], ?_⟩
    intro q hq
    have : q = acc := by simpa [pickMax] using hq
    subst this
    simp [pickMax]
  | cons p ps ih =>
    intro acc
    show pickMax (better acc p) ps ∈ acc :: p :: ps ∧
      ∀ q ∈ acc :: p :: ps, q.2 ≤ (pickMax (better acc p) ps).2
    obtain ⟨hmem, hmax⟩ := ih (better acc p)
    have hb : better acc p ∈ acc :: p :: ps := by
      rcases better_mem acc p with h | h <;> rw [h] <;> simp
    refine ⟨?_, ?_⟩
    · rcases List.mem_cons.mp hmem with h | h
      · rw [h]; exact hb
      · simp [h]
    · intro x hx
      rcases List.mem_cons.mp hx with h | h
      · subst h
        have h1 := hmax (better x p) (by simp)
        have h2 := better_ge_left x p
        omega
      · rcases List.mem_cons.mp h with h' | h'
        · subst h'
          have h1 := hmax (better acc x) (by simp)
          have h2 := better_ge_right acc x
          omega
        · exact hmax x (by simp [h'])

/-- Heal source: a pair with the maximum step of the quorum, or `none` for an empty quorum. -/
def healSource : List (Nat × Nat) → Option (Nat × Nat)
  | [] => none
  | p :: ps => some (pickMax p ps)

/-- A non-empty quorum always yields a heal source. -/
theorem healSource_some_of_ne_nil (qs : List (Nat × Nat)) (h : qs ≠ []) :
    ∃ p, healSource qs = some p := by
  cases qs with
  | nil => exact absurd rfl h
  | cons p ps => exact ⟨pickMax p ps, rfl⟩

/-- The chosen heal source is a member of the quorum, and its step is at least every member's step. -/
theorem healSource_mem_max (qs : List (Nat × Nat)) (p : Nat × Nat) (h : healSource qs = some p) :
    p ∈ qs ∧ ∀ q ∈ qs, q.2 ≤ p.2 := by
  cases qs with
  | nil => simp [healSource] at h
  | cons x xs =>
    have hp : pickMax x xs = p := Option.some.inj h
    subst hp
    obtain ⟨hmem, hmax⟩ := pickMax_spec xs x
    exact ⟨by simpa using hmem, fun q hq => hmax q (by simpa using hq)⟩

end Quorum
