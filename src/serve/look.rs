//! **THE LOOK LOOP: look, read, look again** — the walker's gather as an iterated
//! `address → read → append` step, with both injected conditions (the covered set, the budget) and
//! the [`Rest`] it reports. Model-free by construction, so the halt gate is testable without one.
//!
//! ⚠ **The affine reading `x ↦ A·x + B` this header used to lead with is a BRIDGE, not this loop's
//! algebra.** The state is a TOKEN WINDOW and the step is `address → read → append`: there is no
//! scalar `A`, no `B`, and no contraction is established for it. [`look_loop`]'s warrant block says
//! what does carry the halt.

/// **`SERVEFOLD_LOOK=off` — the null control for the ADDRESS lane** (`ROADMAP.md` D3's standing
/// requirement: every new lane ships an env-var null control and reproduces its baseline
/// bit-for-bit with the lane off). With it set [`Session::sem`] is never built, so
/// [`Engine::sem_absorb`] returns at its first line and [`Engine::walk_prefill`] falls through to
/// the gather chain it ran before — one binary, both arms.
pub(crate) fn sem_look() -> bool {
    std::env::var("SERVEFOLD_LOOK").as_deref() != Ok("off")
}

/// The address encoder carries its own KV across requests and embeds each delta at its ABSOLUTE
/// position — see [`Engine::sem_absorb`]. `SERVEFOLD_SEM_PROCESSIVE=off` restores the fresh-state,
/// delta-local encoder bit-for-bit, which is the null control D3 requires of every lane.
pub(crate) fn sem_processive() -> bool {
    std::env::var("SERVEFOLD_SEM_PROCESSIVE").as_deref() != Ok("off")
}

/// Why a look loop stopped. Every run reports one of these; a run with no `Rest` is a run that did
/// not halt, which is the property this enum exists to make observable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rest {
    /// **The rest.** Every address the window offers is already covered, so the consult appends
    /// nothing and `x_{n+1} = x_n`. That is a property of THIS loop's covered-set condition (see
    /// [`look_loop`]); reading it as `selectStep v v = v` or as `fe_rest_is_minimizer`'s fixed point
    /// is a bridge onto those algebras, not a theorem about a token window.
    Balanced,
    /// The window addresses nothing at all: no referent in it bears on this history.
    Silent,
    /// The look budget ran out. The second injected condition, and the only one that is a dial.
    Cap,
    /// The next span would push the active window past its token budget (D0's 5–50).
    Budget,
}

/// One completed look loop.
pub struct Run {
    /// The active window handed to the model: evidence in stream order, then the question.
    pub window: Vec<usize>,
    /// The `[lo, hi)` substrate ranges read, in the order they were read. `len()` = looks taken.
    pub reads: Vec<(usize, usize)>,
    /// How many times the address was consulted (≥ `reads.len()`: the last consult is the one that
    /// finds nothing new and rests).
    pub consults: usize,
    /// Spans read and DISCARDED by the verify step ([`look_loop_verify`]) — they joined the covered
    /// set without taking window room. Always 0 under [`look_loop`]'s keep-everything verify.
    pub skipped: usize,
    /// Why it stopped.
    pub rest: Rest,
}

/// **THE LOOK LOOP: look, read, look again.** `address` maps a window to candidate substrate
/// positions, best first; `read` maps a position to the `(lo, hi, span)` it yanks. Both are
/// injected so the halt gate can drive this with no model at all.
///
/// The state is the active window and one look is `address(window) → read → append`:
///
/// * **the question** is the injected boundary; it never changes and never leaves the window.
/// * **address → read** — the previous read's text is the next address's input, which is why
///   iteration composes where one look cannot.
/// * **rest** — a consult that appends nothing: `x_{n+1} = x_n`.
///
/// **WHY IT RESTS, and this is the loop's OWN argument.** Termination is trivial — `for _ in
/// 0..max_looks` bounds the iterations whatever the address does. The interesting property is that
/// it reaches [`Rest::Balanced`], a genuine rest rather than the `Cap` dial, and that is the
/// covered-set condition: `reads` is append-only and a candidate falling inside any recorded
/// `[lo, hi)` is skipped, so every accepted step strictly shrinks the set of positions that can
/// still move the window — a finite set under a strictly decreasing measure. Delete the line marked
/// THE INJECTED CONDITION below and that measure stops decreasing: the same span is re-read every
/// look and the run burns `max_looks` on one position.
///
/// ## What is established here, and by what
///
/// * **Proved (native):** by the construction above — accepted steps are bounded by the number of
///   addressable positions, so `moved == 0` ([`Rest::Balanced`]) is reached unless a break fires
///   first, and no span is read twice. `Silent`, `Cap` and `Budget` are explicit breaks. This is
///   the whole halting argument; nothing below it is load-bearing.
/// * **Interpreted (bridge):** every settling/free-energy reading of that halt.
///   `FreeEnergyPrinciple.fe_rest_is_minimizer` (`Closures/Folding/FreeEnergyPrinciple.lean:46`) is
///   `(constantStep (1−η·a) (η·a·m)).apply x = x ↔ x = m` — a 1-D affine contraction on a SCALAR
///   quadratic, hypothesis `η·a ≠ 0` — and `SpinorRecall.decay_recall_settles:94` is
///   `‖citerate A B S₀ n − B/(1−A)‖ = ‖A‖ⁿ·‖S₀ − B/(1−A)‖` over ℂ. This loop's state is a token
///   window and its step is neither scalar nor affine: there is no `a`, no `m`, no `A`, and no
///   contraction is established for it. The algebra those theorems prove is real; that this loop
///   *is* that algebra is a reading, and the halt above does not depend on it.
/// * **Interpreted (bridge):** `RecursionFloor.condRec_is_the_bu_boundary:291`, whose object is two
///   SKI reductions (`condRec' K ↠ K`, `condRec' (S K) ↠ Ω`). That the covered-set boolean here is
///   that injected condition is a reading of the shape, not an instance of the theorem.
/// * **Interpreted (bridge):** `select_flaw_is_the_NB_break` / `select_is_two_paths_past_the_monad`
///   (`selectStep : ℕ → ℕ → ℕ`) read as "the question is the asymmetry" and "a cycle RESTS, it does
///   not spin".
///
/// ⚠ The free-energy citation here was written by an earlier instance of this assistant and then
/// carried as a theorem. `AGENTS.md`: *"do not cite your own prior instance's interpretation as a
/// theorem."*
///
/// `max_looks = 1` is the SINGLE look — `Engine::walk_prefill`'s one-pass gather. `per_look` is how
/// many spans one look may take, i.e. the "just gather more" control.
pub fn look_loop(
    question: &[usize],
    address: impl FnMut(&[usize]) -> Vec<usize>,
    read: impl Fn(usize) -> (usize, usize, Vec<usize>),
    max_looks: usize,
    per_look: usize,
    budget: usize,
) -> Run {
    look_loop_verify(
        question,
        address,
        read,
        |_, _| true,
        max_looks,
        per_look,
        budget,
    )
}

/// **[`look_loop`] with a VERIFY-DISCARD step** — read the span, then decide whether it may hold
/// window room. A discarded span joins the covered set (it is never re-read) and appends nothing,
/// so the loop keeps walking the ranking and the room is spent only on spans the verifier kept.
///
/// This is D2's post-lookup keep-or-discard: the decision reads the span itself — paid for by the
/// read — which is exactly the shape `LeverClassification.realizable_gate_helps_iff` scores
/// (`gatedLoss G ≤ gatedLoss ∅ ↔ ∑_{c∈G} w_c (cf − cl) ≤ 0`; the theorem is definitional, so the
/// MEASUREMENT licenses the gate, never the citation — `rp`'s `RP_VERIFY` replay computes that
/// scalar over the served store, and the 2026-08-07 8B reading at the fixed extent was ≤ 0 with
/// delivery 5/12 → 10/12 against an in-replay oracle of 12/12). `ROADMAP.md`'s standing rule
/// (scalar ≤ 0 before wiring) is what gates any caller arming this.
///
/// The halt argument extends unchanged: kept AND discarded ranges both shrink the coverable set,
/// so a consult that neither keeps nor discards anything is a genuine [`Rest::Balanced`]; a consult
/// that only discarded still made progress (the covered set grew) and the loop continues.
pub fn look_loop_verify(
    question: &[usize],
    mut address: impl FnMut(&[usize]) -> Vec<usize>,
    read: impl Fn(usize) -> (usize, usize, Vec<usize>),
    mut verify: impl FnMut(&[usize], &[usize]) -> bool,
    max_looks: usize,
    per_look: usize,
    budget: usize,
) -> Run {
    let mut ev: Vec<usize> = Vec::new();
    let mut reads: Vec<(usize, usize)> = Vec::new();
    let mut skips: Vec<(usize, usize)> = Vec::new();
    let mut consults = 0usize;
    let mut rest = Rest::Cap;
    'looks: for _ in 0..max_looks {
        let mut win = ev.clone();
        win.extend_from_slice(question);
        consults += 1;
        let cands = address(&win);
        if cands.is_empty() {
            rest = Rest::Silent;
            break;
        }
        let (mut moved, mut touched) = (0usize, 0usize);
        for p in cands {
            if moved == per_look {
                break;
            }
            // THE INJECTED CONDITION — this is the line the halt argument rests on: it is what
            // makes the coverable set strictly shrink. (`condRec_is_the_bu_boundary` is the SKI
            // reading of that shape, not a theorem about this loop — see the warrant block.)
            // Discarded ranges count: a span the verifier rejected is covered, not forgotten.
            if reads
                .iter()
                .chain(skips.iter())
                .any(|&(lo, hi)| p >= lo && p < hi)
            {
                continue;
            }
            let (lo, hi, span) = read(p);
            if span.is_empty() {
                continue;
            }
            if !verify(&ev, &span) {
                skips.push((lo, hi));
                touched += 1;
                continue;
            }
            if ev.len() + span.len() + question.len() > budget {
                rest = Rest::Budget;
                break 'looks;
            }
            reads.push((lo, hi));
            ev.extend_from_slice(&span);
            moved += 1;
            touched += 1;
        }
        // The field did not move AND nothing new was covered: every candidate was already read or
        // rejected. This is the rest.
        if touched == 0 {
            rest = Rest::Balanced;
            break;
        }
    }
    let mut window = ev;
    window.extend_from_slice(question);
    Run {
        window,
        reads,
        consults,
        skipped: skips.len(),
        rest,
    }
}

#[cfg(test)]
mod tests {
    use super::sem_look;

    /// **`SERVEFOLD_LOOK=off` is the null control** (`ROADMAP.md` D3). The default is the lane ON,
    /// so both arms run one binary and the meter reads on both sides.
    #[test]
    fn the_address_lane_has_an_env_var_null_control() {
        assert!(
            sem_look(),
            "default is ON — the lane is the served path, not an opt-in"
        );
        assert_eq!(
            std::env::var("SERVEFOLD_LOOK").as_deref() != Ok("off"),
            sem_look()
        );
    }
}
