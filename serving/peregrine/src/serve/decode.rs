//! **THE DECODE STATE, AND THE ONE PLACE A TOKEN LOOP MAY EXIST** — the prefill (batched
//! wherever [`DecodeState::batches`] says the kernel can drive it), the per-position advance, and
//! the two constructors that select which read a session serves (cold ≻ spine ≻ spinor ≻ full KV).

use super::*;
use std::sync::atomic::Ordering;

/// Disarms `POOL_DIAG` on scope exit — an early return or a panic must not leave it armed
/// through the next prefill, which would fold prefill selections into a decode-only number.
pub(crate) struct PoolDisarm;
impl Drop for PoolDisarm {
    fn drop(&mut self) {
        crate::serve::model::set_pool_diag_armed(false);
    }
}

impl Engine {
    /// **Does generation run through the SHARED device context?** — i.e. must a whole turn be
    /// serialized against other turns.
    ///
    /// `Engine::gpu`'s own doc has said since it was written that "CONCURRENT sessions are NOT
    /// correct: they would interleave writes into one KV. The mutex serializes them but does not
    /// make them right." That mutex is held per STEP, so two turns interleave token by token, and
    /// the hybrid stack is worse than the dense one: the dense arm can at least re-seed the device
    /// KV from a session's CPU mirror when the owner changes (`seed_kv`), while the delta-net carry
    /// lives ONLY on the device and has no mirror to re-seed from — so a second concurrent turn
    /// simply overwrites the first one's recurrent state.
    ///
    /// MEASURED through the server, 2026-08-18, Qwen3.5-0.8B on the device: four concurrent chat
    /// requests returned `0/4` of the text the same four requests returned sequentially, and all
    /// four replies were word salad (`"The user The\nuser User the thethe theisis.The.The's"`).
    /// The server's own module doc claimed "fully concurrent generation" and was wrong.
    ///
    /// So the server takes ONE lock for the whole turn when this is true. Concurrency becomes a
    /// QUEUE rather than a corruption, which is what llama.cpp does without continuous batching, and
    /// costs no throughput at batch 1 — decode is bandwidth-bound, so two interleaved turns on one
    /// device were never going to be faster than two sequential ones. Per-session device KV +
    /// batched decode is the real fix and is not this.
    pub fn device_serialized(&self) -> bool {
        #[cfg(feature = "gpu")]
        let shared = self.gpu.is_some() || self.bonsai.is_some();
        #[cfg(not(feature = "gpu"))]
        let shared = false;
        shared
    }

    /// The decode-loop step keeps the kernel's NATIVE f32 logits (`cpu_step_f32`): the matvec only
    /// ever accumulates f32, so the old f64 logits were a pure widening — a 1.2 MB convert-write +
    /// doubled argmax read per token for the 151936-entry lm head. Token choice is identical
    /// (widening is monotone); the pub f64 API (`forward`, `cpu_step`) is untouched.
    /// **THE prefill — the one place a token loop may exist.**
    ///
    /// Batched whenever the state is a plain KV cache, which is bit-exact against stepping over ALL
    /// positions and 3.45x faster (`servefold prefill <model> 640`). The token loop survives here
    /// and NOWHERE else, because `Cold`/`Spinor`/`Spine`/`Gpu` have no batched kernel — and keeping
    /// it in exactly one function is what lets `scripts/check-prefill.py` fail on every other
    /// occurrence instead of asking each author to remember.
    ///
    /// Returns the final `(logits, hidden)`, matching [`Self::advance_h`]'s contract.
    pub(crate) fn prefill(
        &self,
        st: &mut DecodeState,
        toks: &[usize],
    ) -> (Vec<f32>, Option<Vec<f64>>) {
        if toks.is_empty() {
            return (Vec::new(), None);
        }
        // ── THE CHUNKED HYBRID PREFILL (`SERVEFOLD_CHUNKED_PREFILL=<1..=64>`) ────────────────
        // apeiron's composed kernel `delta_head_chunk` carries one head across up to 64 steps of a
        // chunk — exact against its own step oracle at C = 1, within its stated bound B(C) above —
        // which is precisely the piece the "hybrid does not batch" argument below said did not
        // exist. Under the dial the delta-net quarter composes per chunk
        // (`cpu_prefill_qwen35_chunked`), and the qwen4exp stack folds through its own chunk read
        // (`cpu_prefill_qwen4exp_chunked` — delta-net composed per chunk, hc/PLE/attention/MoE
        // per row, the head for the LAST row only); conv, the four projections and the attention
        // quarter stay per token, exactly as the fallback loop runs them. Unset, this block is
        // not entered and everything below is today's schedule byte for byte — pinned by
        // `chunk_prefill_tests::gate_off_prefill_is_the_committed_sequential_path` and
        // `qwen4_prefill_tests::qwen4_dial_off_prefill_is_the_committed_sequential_path`; the
        // measured equivalence numbers live beside those tests, not in this comment.
        if crate::serve::model::chunked_prefill_chunk() > 0 {
            let rows = match st {
                DecodeState::Hybrid(s) => Some(crate::serve::model::cpu_prefill_qwen35_chunked(
                    &self.model,
                    s,
                    toks,
                )),
                DecodeState::Qwen4(s) => {
                    let rows =
                        crate::serve::model::cpu_prefill_qwen4exp_chunked(&self.model, s, toks);
                    // empty = the dial was read as 0 (the guard above should have caught it,
                    // but the dial is read per call): fall back rather than return no rows.
                    (!rows.is_empty()).then_some(rows)
                }
                DecodeState::HybridCold(s) => {
                    crate::serve::model::set_pool_diag_armed(true);
                    let _pool_disarm = PoolDisarm;
                    Some(crate::serve::model::cpu_prefill_qwen35_cold_chunked(
                        &self.model,
                        s,
                        toks,
                    ))
                }
                // THE QWEN4 HC DEVICE CHAIN under the dial (Orca item 578): the prompt in
                // chunks of the dial's width (auto sized for THIS chain), each through
                // `step_qwen4_chunk`, the head for the last row only.
                #[cfg(feature = "gpu")]
                DecodeState::Gpu4(host) => {
                    let chunk = crate::serve::model::chunk_auto::resolve_chunked_prefill_device(
                        &self.model,
                    );
                    if chunk == 0 {
                        None
                    } else {
                        let mut g = self
                            .gpu
                            .as_ref()
                            .expect("gpu state without a context")
                            .lock()
                            .unwrap();
                        let mut out: Vec<f64> = Vec::new();
                        let n_chunks = toks.len().div_ceil(chunk);
                        for (i, sub) in toks.chunks(chunk).enumerate() {
                            let l = g.step_qwen4_chunk(&self.model, host, sub, i + 1 == n_chunks);
                            if i + 1 == n_chunks {
                                out = l.iter().map(|&v| f64::from(v)).collect();
                            }
                        }
                        Some(vec![out])
                    }
                }
                // THE AS-STORED BONSAI DEVICE CHAIN under the dial (Orca item 709): the prompt
                // through `DeviceChain::prefill_prompt` - the projections batched over the
                // PQ2_0 chart, every per-row kernel rebound at its row's byte offset.
                #[cfg(feature = "gpu")]
                DecodeState::Bonsai => {
                    let chunk = crate::serve::model::chunked_prefill_chunk();
                    if chunk == 0 {
                        None
                    } else {
                        let mut ch = self
                            .bonsai
                            .as_ref()
                            .expect("bonsai state without a chain")
                            .lock()
                            .unwrap();
                        // the state carries no position of its own here: `prefill` is the
                        // whole-sequence read, positions 0..toks.len()
                        let mut rows = ch
                            .prefill_prompt(toks, 0, chunk, false)
                            .unwrap_or_else(|e| panic!("bonsai chunked prefill: {e}"));
                        Some(vec![rows
                            .pop()
                            .unwrap_or_default()
                            .iter()
                            .map(|&x| f64::from(x))
                            .collect()])
                    }
                }
                _ => None,
            };
            if let Some(rows) = rows {
                // the hybrid read returns LOGITS (its head ran inside the forward), like the
                // fallback arm below — no hidden, so the ridge adapter does not apply here either.
                let l = rows
                    .last()
                    .map(|row| row.iter().map(|&x| x as f32).collect())
                    .unwrap_or_default();
                return (l, None);
            }
        }
        // ONE policy, not two: `DecodeState::batches()` already decides which faces the batched
        // kernel can drive, and it is a TOTAL match precisely so this question cannot be answered
        // differently in two places. `Spinor` carries a `CpuState` and its budget is the kernel's
        // `topk`, so it batches exactly like `Kv` — an earlier draft of this function checked only
        // `Kv` and silently re-narrowed the very policy the enum exists to state.
        let batched = match st {
            DecodeState::Kv(cs) => Some(crate::serve::model::cpu_prefill_batched(
                &self.model,
                cs,
                0,
                toks,
                0,
            )),
            DecodeState::Spinor(cs, topk) => {
                let k = *topk;
                Some(crate::serve::model::cpu_prefill_batched(
                    &self.model,
                    cs,
                    0,
                    toks,
                    k,
                ))
            }
            _ => None,
        };
        if let Some(hs) = batched {
            if let Some(h) = hs.last() {
                let mut l = apply_lm_f32(&self.model, h);
                if let Some(a) = &self.adapter {
                    a.apply(h, &mut l);
                }
                return (l, Some(h.clone()));
            }
        }
        // PREFILL-EXEMPT: the sole fallback, and it is NOT an abandoned path — it is the three
        // faces `batches()` returns false for, each for a stated reason. `Cold` and `Spine` drive
        // per-step index machinery (block sealing, retained-set eviction) that `cpu_prefill_batched`
        // does not run; `Gpu` has its own loop and holds no `CpuState` for the stack to fill. Giving
        // Cold/Spine a batched kernel is real work and it is what would make arm (j)'s tok/s
        // comparable to (a1)'s — see `STATE.md` OPEN 3(d). Every OTHER sequential prefill in the
        // tree is a bug and `check-prefill.py` fails on it.
        // This loop's interior rows have NO reader: the function returns only the last
        // `(logits, hidden)`, and nothing here routes, folds or learns from an interior row. So
        // under the head-last dial the Gpu4 arm skips the head for every row but the last (the
        // other arms ignore the flag — the CPU chain is not changed by this).
        let head_last = crate::serve::prefill_head_last_on();
        let mut out = (Vec::new(), None);
        for (i, &t) in toks.iter().enumerate() {
            let want_head = !head_last || i + 1 == toks.len();
            out = self.advance_h(st, i, t, want_head);
        }
        out
    }

    pub(crate) fn advance(&self, st: &mut DecodeState, pos: usize, tok: usize) -> Vec<f32> {
        self.advance_h(st, pos, tok, true).0
    }

    /// [`Self::advance`] that also hands back the hidden state, so a session can fold
    /// `(hidden, next)` into its own weight adapter. `None` for the spine state, whose read does not
    /// expose a hidden — that state runs unadapted and unlearning, stated rather than silently skipped.
    /// `want_head` arms the Gpu4 arm's lm-head segment only (PREFILL HEAD LAST, `prefill_head_
    /// last_on`): decode steps pass `true`; a prefill loop passes `false` for the rows whose logits
    /// nothing reads.
    pub(crate) fn advance_h(
        &self,
        st: &mut DecodeState,
        pos: usize,
        tok: usize,
        want_head: bool,
    ) -> (Vec<f32>, Option<Vec<f64>>) {
        // The flag only arms the Gpu4 arm's head segment; without the device feature it has no
        // reader, and this states that instead of warning.
        #[cfg(not(feature = "gpu"))]
        let _ = want_head;
        // The hidden state is computed FIRST and the head applied after, so the fold's closed-form
        // weight-side finetune (`RidgeFold`'s `ΔW`, `TrainingCollapse` §11 `anchoredHead`) can add
        // its logit delta on exactly the surface it was folded on. Without an adapter this is
        // byte-for-byte the old path (`cpu_step_f32` IS `apply_lm_f32 ∘ cpu_hidden`).
        let hidden = match st {
            DecodeState::Kv(s) => Some(cpu_hidden(&self.model, s, pos, tok, 0)),
            DecodeState::Spinor(s, topk) => Some(cpu_hidden(&self.model, s, pos, tok, *topk)),
            DecodeState::Cold(cd) => {
                // POOL_DIAG arms HERE, not in a harness: this is the served decode step, so every
                // caller — `rp`, `session`, the OpenAI endpoint — measures the same quantity, and
                // prefill (which folds into the same `ColdStats`) is excluded for the same reason
                // COLD_ACCOUNT takes deltas around this one call. Carryover is how much of THIS
                // token's selection the previous TOKEN already had; a prefill chunk cannot answer
                // it. Disarmed this is one relaxed atomic load.
                crate::serve::model::set_pool_diag_armed(true);
                let _pool_disarm = PoolDisarm;
                // COLD_ACCOUNT: DELTAS around the one call, so the ratio is this DECODE step's and
                // not the prefill's (`cpu_prefill_batched_cold` folds into the same `ColdStats`).
                if !cold_account_on() {
                    Some(cpu_hidden_cold_live(&self.model, cd, pos, tok))
                } else {
                    let s = |a: &std::sync::atomic::AtomicU64| a.load(Ordering::Relaxed);
                    let (g0, t0, h0) = (
                        s(&cd.stats.gathered),
                        s(&cd.stats.total),
                        s(&cd.stats.headsteps),
                    );
                    let h = cpu_hidden_cold_live(&self.model, cd, pos, tok);
                    COLD_ACCOUNT[0].fetch_add(s(&cd.stats.gathered) - g0, Ordering::Relaxed);
                    COLD_ACCOUNT[1].fetch_add(s(&cd.stats.total) - t0, Ordering::Relaxed);
                    COLD_ACCOUNT[2].fetch_add(1, Ordering::Relaxed);
                    COLD_ACCOUNT[3].fetch_add(s(&cd.stats.headsteps) - h0, Ordering::Relaxed);
                    Some(h)
                }
            }
            // the GPU path returns LOGITS, not a hidden: the lm_head runs on device. So it short-
            // circuits below rather than flowing through `apply_lm_f32`. Consequence, stated not
            // hidden: the ridge adapter (`RidgeAdapter::apply`, which needs the hidden) does NOT
            // apply on this path yet — `[SETTLE]`/`[AC3-RIDGE]` stay CPU-only until the final hidden
            // is also read back. The qwen4 hc chain is the same shape, and the CPU qwen4 state
            // returns no hidden either, so the consequence carries over unchanged.
            #[cfg(feature = "gpu")]
            DecodeState::Gpu(_, _) => None,
            #[cfg(feature = "gpu")]
            DecodeState::Gpu4(_) => None,
            // the as-stored device chain returns LOGITS (its head runs inside the chain), like
            // the Gpu arms.
            #[cfg(feature = "gpu")]
            DecodeState::Bonsai => None,
            // the spine state's read does not expose a hidden (its eviction happens inside the
            // step), so it runs unadapted — stated, not silently ignored.
            DecodeState::Spine(_) => None,
            // `cpu_step_qwen35` returns LOGITS (it applies the head itself), so like the GPU arm it
            // short-circuits below rather than flowing through `apply_lm_f32`. Same consequence,
            // stated rather than hidden: the ridge adapter needs the hidden and does NOT apply on
            // this path yet.
            DecodeState::Hybrid(_) | DecodeState::HybridCold(_) => None,
            // same as the hybrid arms: `cpu_step_qwen4exp` returns LOGITS (its head hc mix runs
            // inside the forward), so it short-circuits below and carries no hidden for the
            // ridge adapter.
            DecodeState::Qwen4(_) => None,
        };
        match hidden {
            Some(h) => {
                let mut l = apply_lm_f32(&self.model, &h);
                if let Some(a) = &self.adapter {
                    a.apply(&h, &mut l);
                }
                (l, Some(h))
            }
            None => match st {
                // The recurrent carry is ADVANCED BY THE CALL, so `st.pos` is the only truth about
                // where this state is and a caller-supplied `pos` that disagrees means a rewind or a
                // reorder happened that this state cannot represent (`rewind_floor` returns `None`
                // for exactly that reason). Asserted rather than trusted: a silent desync here
                // decays the wrong state by the wrong number of steps and still returns plausible
                // logits.
                DecodeState::HybridCold(s) => {
                    assert_eq!(
                        s.pos, pos,
                        "hybrid cold decode state is at {} but was asked for position {pos} — the \
delta-net carry is destructive and cannot be rewound or replayed out of order",
                        s.pos
                    );
                    crate::serve::model::set_pool_diag_armed(true);
                    let _pool_disarm = PoolDisarm;
                    (
                        cpu_step_qwen35_cold(&self.model, s, tok)
                            .iter()
                            .map(|&x| x as f32)
                            .collect(),
                        None,
                    )
                }
                DecodeState::Hybrid(s) => {
                    assert_eq!(
                        s.pos, pos,
                        "hybrid decode state is at {} but was asked for position {pos} — the \
delta-net carry is destructive and cannot be rewound or replayed out of order",
                        s.pos
                    );
                    (
                        cpu_step_qwen35(&self.model, s, tok)
                            .iter()
                            .map(|&x| x as f32)
                            .collect(),
                        None,
                    )
                }
                DecodeState::Qwen4(s) => {
                    assert_eq!(
                        s.base.pos, pos,
                        "qwen4exp decode state is at {} but was asked for position {pos} — the \
delta-net carry is destructive and cannot be rewound or replayed out of order",
                        s.base.pos
                    );
                    (
                        cpu_step_qwen4exp(&self.model, s, tok)
                            .iter()
                            .map(|&x| x as f32)
                            .collect(),
                        None,
                    )
                }
                DecodeState::Spine(s) => (
                    cpu_step_spine(&self.model, s, pos, tok)
                        .iter()
                        .map(|&x| x as f32)
                        .collect(),
                    None,
                ),
                #[cfg(feature = "gpu")]
                DecodeState::Gpu(mirror, watermark) => {
                    let mut g = self
                        .gpu
                        .as_ref()
                        .expect("gpu state without a context")
                        .lock()
                        .unwrap();
                    // THE SEED — the other half of the batched-prefill bridge. When the mirror covers
                    // this position and the device caches do not continue it (a batched prefill just
                    // rebuilt the window, or another session owned the device), upload the mirror's
                    // KV once and decode from there. Guarded on the watermark so that with
                    // `SERVEFOLD_GPU_PREFILL` off (watermark pinned at 0) this arm is byte-identical
                    // to the pre-bridge code: step only, no seed, ever (D3 null).
                    let owner = mirror.as_ref() as *const crate::serve::model::CpuState as usize;
                    if pos > 0 && *watermark >= pos && (g.owner != owner || g.dev_len != pos) {
                        g.seed_kv(mirror, pos);
                        g.owner = owner;
                    }
                    let l = g.step(pos, tok).to_vec();
                    g.dev_len = pos + 1;
                    // hand the hidden back too — without it `SessionRidge::learn` never fires and the
                    // per-session weight carry is silently dead (measured: ledger count 0).
                    (l, Some(g.last_hidden().to_vec()))
                }
                // THE QWEN4 HC CHAIN — the dense parts on the device, the hc mixes, the PLE module
                // and the routed experts as host seams inside `step_qwen4`. The carry is ADVANCED BY
                // THE CALL (the delta-net states live in the device's recurrent buffers), so the same
                // destructiveness assert the other carry arms make applies here: a caller-supplied
                // `pos` that disagrees is a rewind this state cannot represent. The logits return
                // with NO hidden — the CPU qwen4 arm below has the same shape (its head hc mix is
                // the final norm, and no ridge hidden is defined for it), so the per-session weight
                // carry is off on this path exactly as it is there.
                #[cfg(feature = "gpu")]
                DecodeState::Gpu4(host) => {
                    assert_eq!(
                        host.pos, pos,
                        "qwen4 gpu decode state is at {} but was asked for position {pos} — the \
delta-net carry is destructive and cannot be rewound or replayed out of order",
                        host.pos
                    );
                    let mut g = self
                        .gpu
                        .as_ref()
                        .expect("gpu state without a context")
                        .lock()
                        .unwrap();
                    let l = g.step_qwen4(&self.model, host, tok, want_head).to_vec();
                    (l, None)
                }
                // THE AS-STORED BONSAI DEVICE CHAIN. Its position is carried by the caller like
                // the `Gpu` arm's; the chain's recurrent carry and KV are advanced in place.
                #[cfg(feature = "gpu")]
                DecodeState::Bonsai => {
                    let mut ch = self
                        .bonsai
                        .as_ref()
                        .expect("bonsai state without a chain")
                        .lock()
                        .unwrap();
                    let l = ch
                        .step(tok, pos)
                        .unwrap_or_else(|e| panic!("bonsai device chain: {e}"));
                    (l, None)
                }
                _ => unreachable!(),
            },
        }
    }

    /// A fresh carried session whose decode state is selected by `p` exactly as `generate` selects
    /// it (cold ≻ spine ≻ spinor ≻ full KV).
    /// The decode state alone, as `new_session` selects it (cold ≻ spine ≻ spinor ≻ full KV). Split
    /// out because a WINDOW change must be able to rebuild the decode state without destroying the
    /// session's carried history.
    pub(crate) fn fresh_decode_state(&self, p: &GenParams) -> DecodeState {
        // ── AND QWEN4EXP IS ITS OWN STATE, AHEAD OF EVERY FLAG ─────────────────────────────────
        // Hyper-connection streams have no dense/cold/spinor form: like the hybrid branch below,
        // the branch is on the CONFIG (`cfg.hc > 1`), not on a dial. `--cold` is not honoured on
        // this stack — the cold tier knows the qwen3.5 carry but not the hc streams — and this
        // says so rather than silently serving a forward that would read the wrong residual.
        //
        // THE DEVICE PATH IS NO LONGER FORCED OFF HERE: `SERVEFOLD_GPU` with a built context now
        // selects the qwen4 hc chain (`GpuDecode::new_qwen4` — the hc mixes, the per-layer
        // embeddings and the routed experts run as host seams around per-stage device segments,
        // `GpuDecode::step_qwen4`), which is what `DecodeState::Gpu4` carries. The hc streams and
        // the PLE conv history are HOST state, per session, in the variant. Without the flag, or
        // without a device context, the CPU reference state is served exactly as before.
        if self.model.cfg.hc > 1 {
            if p.cold || p.spinor || p.flat_store {
                eprintln!(
                    "qwen4exp: the cold/spinor/flat-store reads have no hyper-connection form — \
                     serving the plain hc state"
                );
            }
            // `SERVEFOLD_GPU_ONLY` on this chain released the device-only CPU faces
            // (`release_qwen4_device_only_faces`, engine.rs), and the CPU hc state this branch
            // falls back to streams exactly those faces. Refused by name — reading an emptied
            // `rowh`/`rown` would be silent zeros, not an error. The same statement the dense
            // arm below makes.
            #[cfg(feature = "gpu")]
            assert!(
                std::env::var_os("SERVEFOLD_GPU_ONLY").is_none()
                    || !(p.cold || p.spinor || p.flat_store),
                "SERVEFOLD_GPU_ONLY released the qwen4 chain's device-only CPU faces; the \
cold/spinor/flat-store reads cannot run. Drop the flag, or serve those on a separate process."
            );
            #[cfg(feature = "gpu")]
            if std::env::var_os("SERVEFOLD_GPU").is_some() && !p.cold && !p.spinor && !p.flat_store
            {
                if let Some(g) = self.gpu.as_ref() {
                    // a FRESH state must be fresh on the device too: the delta-net carries and the
                    // attention KV live in the device buffers (`reset_recurrent` zeroes the
                    // recurrent half; a fresh session's KV reads are all at positions this sequence
                    // writes first — the same argument the hybrid arm below makes).
                    g.lock().unwrap().reset_recurrent();
                    return DecodeState::Gpu4(Box::new(crate::serve::gpu::Qwen4Host::new(
                        &self.model.cfg,
                    )));
                }
                eprintln!("SERVEFOLD_GPU: context unavailable — falling back to the CPU hc path");
            }
            return DecodeState::Qwen4(Box::new(crate::serve::model::Qwen4State::new(
                &self.model.cfg,
            )));
        }
        // ── THE AS-STORED BONSAI DEVICE CHAIN ────────────────────────────────────────────────────
        // `Engine::bonsai` exists only when the carrier is `as-stored` AND `SERVEFOLD_GPU` was
        // asked for. The chain owns the whole forward (PQ2_0 gemvs, the GDN recurrence, the
        // attention read), so this is a decode state of its own, not a mirror of `Gpu`.
        // cold/spinor/flat-store have no chain form (its KV is the host cache it carries); they
        // fall through to the CPU hybrid arm below, which serves the same stored blocks.
        #[cfg(feature = "gpu")]
        if let Some(ch) = self
            .bonsai
            .as_ref()
            .filter(|_| !p.cold && !p.spinor && !p.flat_store)
        {
            ch.lock().unwrap().reset();
            return DecodeState::Bonsai;
        }
        // ── THE MODEL DECIDES THIS ONE, AHEAD OF EVERY FLAG ──────────────────────────────────────
        // A hybrid stack has no dense forward to fall back to: `cpu_hidden`, `cpu_step_spine` and
        // `cpu_hidden_cold_live` all read a model whose every layer holds a KV, and 48 of this
        // one's 64 blocks hold a recurrent carry instead. Selecting any of them here would not
        // serve a different attention, it would read uninitialised projections. So the branch is on
        // the CONFIG, not on a dial, and the dials that cannot be honoured say so rather than
        // silently serving something else.
        if self.model.cfg.dn.is_some() {
            // ── AND THE DEVICE PATH NOW HAS A DELTA-NET LAYER KIND ───────────────────────────
            // `GpuDecode::new` knew two layer kinds (dense, routed) and would have built an
            // attention chain over projections a recurrent layer does not carry. It knows three, so
            // the hybrid stack is no longer categorically CPU-only. The flag still has to be asked
            // for, and the cold/spinor reads still have no device form — same statement the dense
            // arm below makes, for the same reason.
            #[cfg(feature = "gpu")]
            if std::env::var_os("SERVEFOLD_GPU").is_some() && !p.cold && !p.spinor {
                if let Some(g) = self.gpu.as_ref() {
                    // **CLEAR THE DELTA-NET CARRY — a FRESH state must be fresh on the device too.**
                    // `pos` addresses the KV; nothing addresses the recurrent state, so without this
                    // a new sequence inherits the previous one's. Through the server that read as
                    // `''`, `'4user.'` and `'<|im_start|>user.4'` on the second and later requests —
                    // the `4` answering a `2+2` request minutes earlier — at full tok/s with zero
                    // argmax mismatches. See `GpuDecode::reset_recurrent`.
                    g.lock().unwrap().reset_recurrent();
                    return DecodeState::Gpu(Box::new(self.new_gpu_mirror()), 0);
                }
                eprintln!(
                    "SERVEFOLD_GPU: context unavailable — falling back to the CPU hybrid path"
                );
            }
            // The cold tier IS wired for this stack now, and it is the interesting half: only the
            // attention quarter grows, so `HybridCold` sizes its ball index for those layers alone.
            // `spinor`/`flat_store` still have no delta-net form and say so rather than silently
            // serving the full KV.
            if p.cold {
                return DecodeState::HybridCold(Box::new(HybridCold::new(
                    &self.model,
                    p.block,
                    p.keep_blocks(),
                )));
            }
            if p.spinor || p.flat_store {
                eprintln!(
                    "hybrid: the spinor/flat-store reads have no delta-net form — serving the full \
                     KV on the attention quarter. `--cold` is the bounded one."
                );
            }
            return DecodeState::Hybrid(Box::new(HybridState::new(&self.model.cfg)));
        }
        // `SERVEFOLD_GPU=1` selects the device path. It is checked FIRST and deliberately does not
        // compose with cold/spine/spinor yet: those are CPU reads over `CpuState`, and pretending
        // otherwise would silently serve a different attention than the flag asked for.
        #[cfg(feature = "gpu")]
        if std::env::var_os("SERVEFOLD_GPU").is_some() {
            if p.cold || p.spinor {
                eprintln!("SERVEFOLD_GPU: cold/spinor reads are CPU-side; serving DENSE on the GPU instead");
            }
            if let Some(g) = self.gpu.as_ref() {
                // dense models have no recurrent buffers, so this is a no-op there — called anyway
                // so the two arms cannot drift if a recurrent dense variant ever lands
                g.lock().unwrap().reset_recurrent();
                // the mirror starts empty at watermark 0 — with the bridge dial off it stays there,
                // and this state behaves exactly as the old field-less `Gpu` variant did.
                return DecodeState::Gpu(Box::new(self.new_gpu_mirror()), 0);
            }
            eprintln!("SERVEFOLD_GPU: context unavailable — falling back to the CPU path");
        }
        // `SERVEFOLD_GPU_ONLY` released the CPU weight mirrors these paths stream. Refused by
        // name: reading an emptied `rowq`/`dmf` would be silent zeros, not an error.
        assert!(
            std::env::var_os("SERVEFOLD_GPU_ONLY").is_none() || !(p.cold || p.spinor),
            "SERVEFOLD_GPU_ONLY released the CPU weight mirrors; the cold/spinor reads cannot run. \
Drop the flag, or serve those on a separate process."
        );
        if p.cold {
            // production cold store: full int8 KV in the cold tier + write-time-amortized ball index,
            // gather the `keep_blocks()` heaviest `block`-blocks per query.
            DecodeState::Cold(ColdDecode::new(&self.model.cfg, p.block, p.keep_blocks()))
        } else if p.spinor && p.flat_store {
            // flat-VRAM: O(budget) resident store (sinks=4, window=64, the rest heaviest-mass).
            DecodeState::Spine(SpineState::new(&self.model.cfg, p.budget, 4, 64))
        } else if p.spinor {
            DecodeState::Spinor(self.new_state(), p.budget)
        } else {
            DecodeState::Kv(self.new_state())
        }
    }

    pub fn new_session(&self, p: &GenParams) -> Session {
        let c = &self.model.cfg;
        let st = self.fresh_decode_state(p);
        // the walker's substrate: rows ≈ 1M buckets keeps chains at their true occurrence count.
        let sub = if p.recall {
            Some(new_store(p.recall_order))
        } else {
            None
        };
        // The KEY index — a SECOND store at a short order, and the reason is `verify`: a hit requires
        // the query and the stored context to agree on all `order_h` tokens. At order 6 a question
        // phrased "the special magic number for harsh-briefly" cannot match a statement phrased "the
        // special magic numbers for harsh-briefly" (number/numbers), so the needle is unreachable by
        // exact suffix match no matter how lossless the store is. A short order keys on the RARE part
        // alone (`harsh - briefly`), which is what actually identifies the location. Kept separate so
        // the vote path keeps its long context (short-order votes are near-uniform and useless).
        let key = match (p.recall, p.recall_key_order) {
            (true, k) if k > 0 && k != p.recall_order => Some(new_store(k)),
            _ => None,
        };
        Session {
            emits: Vec::new(),
            st,
            pos: 0,
            toks: Vec::new(),
            carried: 0,
            folded: 0,
            last_logits: Vec::new(),
            // seeded ONCE here; the stream then advances across turns (see the field's doc).
            rng: p.seed | 1,
            sub,
            key,
            // The address rides with the substrate: it addresses positions the substrate holds, so
            // it cannot outlive it. `walk_columns`/`walk_lane` are separate arms and unaffected.
            sem: (p.recall && sem_look())
                .then(|| modelfold::runtime::semantic::SemStore::new(c.hidden)),
            sem_sys: 0,
            sem_st: None,
            sem_carry: None,
            absorbed: 0,
            absorbed_tail: Vec::new(),
            history: Vec::new(),
            track: p.walk_columns.then(|| poskey::Track::new(c.hidden)),
            // tbits 8 per the lane's own note ("~8 keeps the distractor floor near zero"); 8 tables
            // for tolerance — more tables recover weaker near-twins, which is the graceful-degradation
            // knob the vote margin theorem describes. Window 8 matches the embedding's co-occurrence
            // window, so the pooled key summarises the same span the modes were built over.
            lane: self
                .spectral
                .as_ref()
                .filter(|_| p.walk_lane)
                .map(|se| modelfold::SpectralLane::new(se.clone(), 8, 8, 8)),
            // The vote lane shares the key space and the table geometry exactly — only the payload
            // differs — so `agree` means the same thing in both and the two arms are comparable.
            vlane: self
                .spectral
                .as_ref()
                .filter(|_| p.vote_lane)
                .map(|se| modelfold::SpectralLane::new(se.clone(), 8, 8, 8)),
            said: Vec::new(),
            ridge: p
                .ttl
                .then(|| SessionRidge::new(c.hidden, c.vocab, p.ttl_lam, p.ttl_beta)),
            res: Vec::new(),
            resv: Vec::new(),
            spin: Vec::new(),
            last_hidden: None,
            beta: BetaFold::new(),
        }
    }
}
