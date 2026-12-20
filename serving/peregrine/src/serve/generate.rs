//! **THE EMISSION PATH** — one loop for every arm: prefill the delta, penalise the carried
//! utterance, mix the boost, draw, fold back. The `λR` support ([`penalty_support`]) and the
//! sampler live here with it, because the collapse fix was a property of the SUPPORT and not of
//! the sampler.

use super::*;
use std::sync::atomic::Ordering;

impl Engine {
    /// Generate up to `p.max_tokens` continuation tokens for `prompt` — the B/U streaming fold: prefill
    /// folds the prompt into state, then each step samples the boundary (next token) off the
    /// accumulator and folds it back. Returns the generated tokens (prompt excluded).
    pub fn generate(&self, prompt: &[usize], p: &GenParams) -> Vec<usize> {
        self.generate_stream(prompt, p, |_| true)
    }

    /// Streaming form: `on_token` fires with each token as it is produced (the SSE hook); return
    /// `false` from it to stop early. Returns the full generated sequence.
    pub fn generate_stream(
        &self,
        prompt: &[usize],
        p: &GenParams,
        on_token: impl FnMut(usize) -> bool,
    ) -> Vec<usize> {
        let mut sess = self.new_session(p);
        self.session_generate_stream(&mut sess, prompt, p, on_token)
    }

    /// The carried-session generate: fold only `prompt[sess.toks.len()..]` (the caller checked
    /// `sess.is_prefix_of(prompt)`; a non-prefix `prompt` gets a fresh state), then decode. Sampled
    /// tokens are folded back into the session, so the state after the call covers
    /// `prompt + returned tokens` — ready for the next turn's delta.
    pub fn session_generate_stream(
        &self,
        sess: &mut Session,
        prompt: &[usize],
        p: &GenParams,
        mut on_token: impl FnMut(usize) -> bool,
    ) -> Vec<usize> {
        // THE MIRROR HOLE (the batched-prefill bridge's one soundness rule). Under
        // `SERVEFOLD_GPU_PREFILL` the Gpu state's `CpuState` mirror advances only through the
        // PREFILL; decoded positions live in the device caches alone. A continuation prompt that
        // extends the folded stream (`is_prefix_of` true, no rewind) would hand the stack a
        // `pos0` past the watermark, and the stack would re-seed its caches from a mirror with a
        // HOLE over every decoded token — measured at 0.5B as fluent garbage from turn 2 (the
        // stack folded on zeroed KV for positions 23..36). So a Gpu session always refolds past
        // the watermark: ≤ one reply's tokens per turn, at the batched rate.
        #[cfg(feature = "gpu")]
        if let DecodeState::Gpu(_, wm) = &sess.st {
            if crate::serve::gpu::gpu_prefill_on() && sess.toks.len() > *wm {
                let k = *wm;
                sess.toks.truncate(k);
                sess.pos = k;
            }
        }
        if !sess.is_prefix_of(prompt) {
            // Divergence inside the folded stream. Rewindable states keep (a state-sound floor of)
            // the LCP, capped one short of the prompt so at least one token refolds and regenerates
            // the boundary logits; non-rewindable states start fresh.
            let keep = sess.lcp(prompt).min(prompt.len().saturating_sub(1));
            match sess.rewind_floor(keep) {
                Some(k) if k > 0 => {
                    sess.toks.truncate(k);
                    sess.pos = k;
                }
                // THE CARRY. Rebuild only the decode state — the track (`sub`/`key`/`absorbed`), the
                // learned adapter (`ridge`) and the walker's history SURVIVE. Replacing the whole
                // session here would silently discard everything the walker had absorbed and learned
                // the moment its active window changed, which under the walker is EVERY turn (and
                // always, for the flat spine state, whose `rewind_floor` is `None`). That is the motor
                // detaching again, one level down.
                _ => {
                    sess.st = self.fresh_decode_state(p);
                    sess.pos = 0;
                    sess.toks.clear();
                    sess.last_logits.clear();
                    // the hidden belonged to the state just dropped; pairing it with a token from the
                    // fresh state would fold a mismatched observation.
                    sess.last_hidden = None;
                }
            }
        }
        // THE PREFILL SPLIT, recorded here because here is the only place both terms exist in the
        // same frame: the rewind/carry above has just settled how much of the state survived, and
        // `prompt` is final. Everything downstream READS these; nothing re-derives them.
        (sess.carried, sess.folded) = reuse_split(sess.toks.len(), prompt.len());
        // NOT `p.seed | 1` — see `Session::rng`. Re-seeding here made every turn replay one
        // random sequence, which is what `[RP-3]`'s "38 of 40 identical turns" actually was.
        if sess.rng == 0 {
            sess.rng = p.seed | 1;
        }
        let mut out = Vec::new();
        let mut step = 0i32;
        // WHO WROTE THIS WINDOW. The prefill below re-folds `prompt` into the substrate, and under the
        // walker `prompt` is the reassembled active window — the model's own recent replies included.
        // Read the author off the emission queue once, per position, before any of it is folded.
        let smask = self_mask(&sess.emits, prompt);
        let apply_mine = !self_vote_allow();
        // prefill the DELTA — everything past the already-folded prefix. A fresh session with an
        // empty prompt folds token 1 (the old first-token fallback) so there is always a boundary read.
        if sess.toks.is_empty() && prompt.is_empty() {
            sess.last_logits = self.advance(&mut sess.st, 0, 1);
            sess.pos = 1;
            sess.toks.push(1);
            self.route_recall(sess, p, false);
            self.route_resonance(sess, p);
        }
        // ── BATCHED PREFILL (`[PREFILL-1]`) ──────────────────────────────────────────────────────
        // The loop below folds one token at a time through `advance_h`, i.e. it prefills at DECODE
        // speed: each token streams the whole ~290 MB chart to do one dot per row. The walker cannot
        // amortize that over turns — its window is reassembled every turn, so `is_prefix_of` fails and
        // all ~640 tokens refold — but it CAN amortize it over the window, because those tokens are
        // available at once. `cpu_prefill_batched` runs the same stack over a chunk of positions with
        // every row load shared, and it is bit-identical (same kernels, same reduction order, same
        // attention function), so this is a speed change and not a model change.
        //
        // Only the KV-shaped states batch. Cold/spine keep their own per-step index machinery and the
        // GPU path has its own loop; they fall through to the sequential loop unchanged.
        //
        // Everything the per-token loop does BESIDES the forward — the ridge learn/apply, the recall
        // route, the token bookkeeping — still runs strictly in position order below the batch. It can:
        // the adapter and the recall vote touch only LOGITS, never the hidden state, so a batch of
        // hiddens computed up front is exactly what the sequential order would have produced.
        let replan_on = replan_enabled_from_env() && prompt.len() > sess.toks.len();
        if replan_on {
            begin_prefill_replan_tally(self.model.cfg.layers, self.model.cfg.n_experts);
        }
        let bchunk = prefill_batch();
        if bchunk > 1 && sess.st.batches() && prompt.len() > sess.toks.len() + 1 {
            let head = m_head(&self.model);
            let mut logits = vec![0f32; 0];
            let mut i = sess.toks.len();
            while i < prompt.len() {
                let n = bchunk.min(prompt.len() - i);
                let chunk: Vec<usize> = prompt[i..i + n].to_vec();
                let topk = match &sess.st {
                    DecodeState::Spinor(_, k) => *k,
                    _ => 0,
                };

                // ── THE CHUNKED HYBRID PREFILL (`SERVEFOLD_CHUNKED_PREFILL=<1..=64>`) ─────────
                // `batches()` admits Hybrid/HybridCold ONLY under the dial, so this branch IS the
                // consumer of that arm — the two must stay wired together (the Spine defect below
                // is the record of what happens when they are not; the exhaustive `other` panic in
                // the match further down is the backstop). The delta-net quarter composes per
                // chunk through apeiron's `delta_head_chunk`; conv, the four projections and the
                // attention quarter stay per token at the positions this loop already walks. The
                // per-position bookkeeping below is the fallback loop's, verbatim. Gate off, this
                // branch is not entered and the hybrid faces prefill one token at a time, exactly
                // as before.
                if matches!(
                    &sess.st,
                    DecodeState::Hybrid(_) | DecodeState::HybridCold(_)
                ) {
                    let rows = match &mut sess.st {
                        DecodeState::Hybrid(s) => {
                            assert_eq!(
                                s.pos, sess.pos,
                                "hybrid decode state is at {} but was asked for position {} — the \
delta-net carry is destructive and cannot be rewound or replayed out of order",
                                s.pos, sess.pos
                            );
                            crate::serve::model::cpu_prefill_qwen35_chunked(&self.model, s, &chunk)
                        }
                        DecodeState::HybridCold(s) => {
                            assert_eq!(
                                s.pos, sess.pos,
                                "hybrid cold decode state is at {} but was asked for position {} — \
the delta-net carry is destructive and cannot be rewound or replayed out of order",
                                s.pos, sess.pos
                            );
                            crate::serve::model::set_pool_diag_armed(true);
                            let _pool_disarm = crate::serve::decode::PoolDisarm;
                            crate::serve::model::cpu_prefill_qwen35_cold_chunked(
                                &self.model,
                                s,
                                &chunk,
                            )
                        }
                        _ => unreachable!("guarded by the matches! above"),
                    };
                    for (j, row) in rows.into_iter().enumerate() {
                        let t = chunk[j];
                        if beta_folds() {
                            sess.beta.fold(&sess.last_logits, t);
                        }
                        if let (Some(r), Some(h)) = (sess.ridge.as_mut(), sess.last_hidden.as_ref())
                        {
                            let w = surprisal_bits(&sess.last_logits, t) / p.ttl_surprise.max(1e-6);
                            r.learn(h, t, w);
                        }
                        let l: Vec<f32> = row.iter().map(|&x| x as f32).collect();
                        // the hybrid read carries no hidden — its head ran inside the forward, so
                        // like `advance_h`'s `Hybrid` arm there is no ridge APPLY and no adapter
                        // here; the learn above already read the PREVIOUS hidden.
                        sess.last_hidden = None;
                        sess.last_logits = l;
                        sess.pos += 1;
                        sess.toks.push(t);
                        self.route_prefill(
                            sess,
                            p,
                            smask.get(i + j).copied().unwrap_or(false),
                            apply_mine,
                        );
                        self.route_resonance(sess, p);
                    }
                    i += n;
                    continue;
                }

                // ── THE CHUNKED BONSAI PREFILL (`SERVEFOLD_CHUNKED_PREFILL`, Orca item 709) ──
                // The as-stored device chain's chunk graph: `cw` rows per batch GEMM, every
                // per-row kernel rebound at its row's byte offset. The carry advances in row
                // order inside the call, so the state is exactly `n` sequential steps' after it.
                #[cfg(feature = "gpu")]
                if matches!(&sess.st, DecodeState::Bonsai) {
                    let cw = crate::serve::model::chunked_prefill_chunk();
                    let n = cw.min(prompt.len() - i);
                    let ids: Vec<usize> = prompt[i..i + n].to_vec();
                    let interior = p.ttl || p.recall || self.adapter.is_some() || beta_folds();
                    let rows = {
                        let mut ch = self
                            .bonsai
                            .as_ref()
                            .expect("bonsai state without a chain")
                            .lock()
                            .unwrap();
                        ch.prefill_prompt(&ids, sess.pos, cw, interior)
                            .unwrap_or_else(|e| panic!("bonsai chunked prefill: {e}"))
                    };
                    // the same per-position bookkeeping the other arms run; the chain's read is
                    // LOGITS, not a hidden, so there is no ridge apply and no adapter here
                    let last_only = !interior;
                    for (j, &t) in ids.iter().enumerate() {
                        if !last_only {
                            if beta_folds() {
                                sess.beta.fold(&sess.last_logits, t);
                            }
                            if let (Some(r), Some(h)) =
                                (sess.ridge.as_mut(), sess.last_hidden.as_ref())
                            {
                                let w =
                                    surprisal_bits(&sess.last_logits, t) / p.ttl_surprise.max(1e-6);
                                r.learn(h, t, w);
                            }
                            sess.last_logits = rows[j].clone();
                        }
                        sess.last_hidden = None;
                        sess.pos += 1;
                        sess.toks.push(t);
                        self.route_prefill(
                            sess,
                            p,
                            smask.get(i + j).copied().unwrap_or(false),
                            apply_mine,
                        );
                        self.route_resonance(sess, p);
                    }
                    if last_only {
                        sess.last_logits = rows[0].clone();
                    }
                    i += n;
                    continue;
                }

                // `SERVEFOLD_PREFILL_STACK` takes the chunk WHOLE on the device (one upload, one
                // submit, one readback). `SERVEFOLD_PREFILL_GPU` is the older projections-only
                // offload — every layer round-trips the activation through the host, which
                // `[PREFILL-GPU]` measured at 73 % of the wired chunk. Either dial off (or Vulkan /
                // the GPU face absent, or a sparse read armed) and the CPU arm runs unchanged.
                //
                // WHICH ROWS THE LOOP BELOW ACTUALLY READS. Row `j` is read to grade token `j+1`
                // (`surprisal_bits` → `SessionRidge::learn`), to be mutated by the adapter/ridge,
                // and by `route_recall`'s top1−top2 margin — all three of which are OFF by default.
                // With `ttl`, `recall` and `SERVEFOLD_RIDGE` all clear, every interior row is
                // `to_vec`'d into `sess.last_logits` and immediately overwritten, and the `w` above
                // is dead: only row `n−1` survives the loop, to sample the first generated token.
                // So the default path asks the device for ONE row and the lm head runs over one
                // tile — 371 MiB of PCIe and 640 rows of GEMM become 19 MiB and 32.
                //
                // This is named, not inferred: `LogitRows` documents why `logits: None` was NOT
                // safe to read as "not needed", and the product gate runs the same turn under both
                // arms (plain, and with the walker's recall+ttl dials) precisely to catch it.
                // `derived_temp` joins the list because [`BetaFold::fold`] reads the per-position
                // row: without it the device runs the `Last` tail and the interior rows the
                // estimator is defined over never exist.
                let interior = p.ttl || p.recall || self.adapter.is_some() || beta_folds();
                #[cfg(feature = "gpu")]
                let want = if interior {
                    crate::serve::gpu::LogitRows::All
                } else {
                    crate::serve::gpu::LogitRows::Last
                };
                #[cfg(feature = "gpu")]
                let mut slock = match &sess.st {
                    // the GPU-decode bridge takes the stack under ITS dial (`SERVEFOLD_GPU_PREFILL`),
                    // not `SERVEFOLD_PREFILL_STACK` — one flag must not arm the other's path, or its
                    // D3 null control stops isolating anything (`stack_for_generate`'s own rule).
                    DecodeState::Gpu(_, _) => {
                        self.stack_for_gpu_decode(bchunk).map(|m| m.lock().unwrap())
                    }
                    _ => self.stack_for_generate(bchunk).map(|m| m.lock().unwrap()),
                };
                #[cfg(feature = "gpu")]
                let stacked: Option<Vec<Vec<f64>>> = match (&mut slock, &mut sess.st) {
                    (Some(g), DecodeState::Kv(s) | DecodeState::Spinor(s, _)) => {
                        g.run(&self.model, s, sess.pos, &chunk, topk, want, None)
                    }
                    // THE BRIDGE, prefill half: the stack folds the chunk's KV into the MIRROR
                    // batched; the decode half (`advance_h`) seeds the device caches from it once.
                    // The watermark moves only on success, so a refused chunk falls through to the
                    // CPU-batched arm below, which also keeps the mirror complete.
                    (Some(g), DecodeState::Gpu(s, wm)) => {
                        let r = g.run(&self.model, s, sess.pos, &chunk, 0, want, None);
                        if r.is_some() {
                            *wm = sess.pos + n;
                        }
                        r
                    }
                    _ => None,
                };
                // the stack's logit rows are READ straight out of the mapped readback buffer, so
                // the slice taken here must match the graph that was run: `n` rows under `All`, the
                // single last row under `Last`.
                #[cfg(feature = "gpu")]
                let mapped: Option<&[f32]> = if stacked.is_some() {
                    slock.as_ref().map(|g| {
                        if interior {
                            g.logits(n)
                        } else {
                            g.last_logits()
                        }
                    })
                } else {
                    None
                };
                #[cfg(not(feature = "gpu"))]
                let stacked: Option<Vec<Vec<f64>>> = None;
                #[cfg(not(feature = "gpu"))]
                let mapped: Option<&[f32]> = None;
                let hs = match stacked {
                    Some(h) => h,
                    None => {
                        // sized HERE, not before the device call: `n · vocab` f32 is 389 MB at
                        // b = 640, and zeroing it on a chunk the device answers is a memset of a
                        // buffer nothing reads.
                        logits.clear();
                        logits.resize(n * head, 0.0);
                        #[cfg(feature = "gpu")]
                        let mut lock = self.prefill_gpu_ctx(bchunk).map(|m| m.lock().unwrap());
                        #[cfg(feature = "gpu")]
                        let off: Option<
                            &mut dyn crate::serve::model::ProjOffload,
                        > = lock
                            .as_mut()
                            .map(|g| &mut **g as &mut dyn crate::serve::model::ProjOffload);
                        #[cfg(not(feature = "gpu"))]
                        let off: Option<
                            &mut dyn crate::serve::model::ProjOffload,
                        > = None;
                        let (hs, off) = match &mut sess.st {
                            DecodeState::Kv(s) | DecodeState::Spinor(s, _) => {
                                // the offload is threaded through by value and handed back, so the
                                // lm head below reuses the one context instead of a second borrow
                                let mut o = off;
                                let h = cpu_prefill_batched_with(
                                    &self.model,
                                    s,
                                    sess.pos,
                                    &chunk,
                                    topk,
                                    o.take(),
                                );
                                (h, o)
                            }
                            // COLD, arm (j) and the served walker. Same kernel, cold gather +
                            // per-chunk seal (`cpu_prefill_batched_cold`), verified bit-exact
                            // against the token loop by `PREFILL_COLD=1 servefold prefill`:
                            // hidden != 0 AND gathered != 0 at b=640, 3.38x. No projection
                            // offload on this arm yet — the device path is Kv/Spinor only.
                            DecodeState::Cold(cd) => {
                                let h = crate::serve::model::cpu_prefill_batched_cold(
                                    &self.model,
                                    cd,
                                    sess.pos,
                                    &chunk,
                                );
                                (h, off)
                            }
                            // the bridge's CPU fallback: same batched kernel as `Kv`, into the
                            // mirror — bit-identical KV to the per-token CPU fold, so the seed
                            // uploads exactly what the CPU path would have held.
                            #[cfg(feature = "gpu")]
                            DecodeState::Gpu(s, wm) => {
                                let mut o = off;
                                let h = cpu_prefill_batched_with(
                                    &self.model,
                                    s,
                                    sess.pos,
                                    &chunk,
                                    0,
                                    o.take(),
                                );
                                *wm = sess.pos + n;
                                (h, o)
                            }
                            // SPINE, arm (k) `CARRY+FLAT-STORE`. `cpu_prefill_spine` batches the four
                            // projections and leaves append/attend/mass/evict sequential — the
                            // argument `DecodeState::batches` states, gated bit-exact against `n`
                            // sequential `cpu_step_spine` calls over the logits AND the surviving
                            // carry.
                            //
                            // ⚠⚠ **THIS ARM WAS MISSING AND THE `unreachable!` BELOW WAS REACHED.**
                            // `fb8b25f` (2026-08-05) flipped `batches()` from `false` to `true` for
                            // `Spine` and never added the arm that consumes it, so every Spine session
                            // that took the batched path panicked
                            // `internal error: entered unreachable code: guarded by the matches!
                            // above`. Found 2026-08-08 by `servefold session` at 8B: arm (k) has NEVER
                            // RUN since that commit. The comment on the fallback claimed a `matches!`
                            // guard that does not exist in this file — **a guard asserted in prose is
                            // not a guard**, and the two places that must agree (`batches()` and this
                            // match) had no construction tying them together.
                            DecodeState::Spine(sp) => {
                                let h = crate::serve::model::cpu_prefill_spine(&self.model, sp, sess.pos, &chunk);
                                (h, off)
                            }
                            // Reachable only if `DecodeState::batches` admits a variant this match
                            // does not handle — the defect above, in one line. Named rather than
                            // `unreachable!` so the next divergence reports WHICH state instead of a
                            // panic that reads as impossible.
                            other => panic!(
                                "DecodeState::batches() admitted {} but the batched prefill has no arm \
                                 for it — add the arm, or return false in batches(). These two must be \
                                 changed together.",
                                other.kind()
                            ),
                        };
                        let _ = off;
                        let refs: Vec<&[f64]> = hs.iter().map(|v| v.as_slice()).collect();
                        #[cfg(feature = "gpu")]
                        apply_lm_batch_f32_with(
                            &self.model,
                            &refs,
                            &mut logits,
                            lock.as_mut()
                                .map(|g| &mut **g as &mut dyn crate::serve::model::ProjOffload),
                        );
                        #[cfg(not(feature = "gpu"))]
                        apply_lm_batch_f32(&self.model, &refs, &mut logits);
                        hs
                    }
                };
                // ONE row was written, not `n`, when the device ran the `Last` tail — so the row
                // slice below is taken only on the path that has `n` rows to take it from. The
                // interior work it guards is exactly the work `interior` said is off: `r.learn`
                // and `r.apply` need `sess.ridge`, `a.apply` needs the adapter, and `route_recall`
                // returns at its first line with `p.recall` clear. `surprisal_bits` goes with them
                // — its `w` is dead without the ridge, and it is a full 151 936-entry max + exp-sum
                // per position, so the default path was paying for it 640 times to discard it.
                let last_only = mapped.is_some() && !interior;
                #[cfg(feature = "gpu")]
                let lrows: &[f32] = mapped.unwrap_or(&logits);
                #[cfg(not(feature = "gpu"))]
                let lrows: &[f32] = &logits;
                for (j, &t) in chunk.iter().enumerate() {
                    if !last_only {
                        if beta_folds() {
                            sess.beta.fold(&sess.last_logits, t);
                        }
                        // `w` feeds `SessionRidge::learn` and NOTHING else — computing it with no
                        // ridge attached was a dead full-vocab max+exp pass per interior position
                        // (151 936 entries × 640 positions per walk turn at 8B, for a value nothing
                        // read; the `last_only` arm already skips it for exactly this reason).
                        // Guarding the pair is bit-identical: same reader, same order.
                        if let (Some(r), Some(h)) = (sess.ridge.as_mut(), sess.last_hidden.as_ref())
                        {
                            let w = surprisal_bits(&sess.last_logits, t) / p.ttl_surprise.max(1e-6);
                            r.learn(h, t, w);
                        }
                        let mut l = lrows[j * head..(j + 1) * head].to_vec();
                        if let Some(a) = &self.adapter {
                            a.apply(&hs[j], &mut l);
                        }
                        if let Some(r) = sess.ridge.as_ref() {
                            r.apply(&hs[j], &mut l, p.ttl_gate);
                        }
                        sess.last_logits = l;
                    }
                    sess.last_hidden = Some(hs[j].clone());
                    sess.pos += 1;
                    sess.toks.push(t);
                    self.route_prefill(
                        sess,
                        p,
                        smask.get(i + j).copied().unwrap_or(false),
                        apply_mine,
                    );
                    self.route_resonance(sess, p);
                }
                // the carried row the decode samples from — the one row the tail computed.
                if last_only {
                    sess.last_logits = lrows[..head].to_vec();
                }
                i += n;
            }
        }
        // PREFILL HEAD LAST (the Gpu4 arm of this loop). Which interior rows still need the head:
        // the beta fold reads the PREVIOUS row at every position, `route_recall`'s D1 margin scans
        // it, `route_resonance` reads it — exactly the readers the batched arm above names
        // `interior`, and all OFF by default. The ridge learn/apply and the adapter are
        // structurally dead on this state (the Gpu4 arm of `advance_h` returns NO hidden, and both
        // guards need one), so `ttl` is not in the set here. With the readers off and the dial on
        // (`SERVEFOLD_PREFILL_HEAD_LAST=0` turns it off), the head runs at the LAST prompt row
        // only — the one row the decode samples from.
        let head_last = crate::serve::prefill_head_last_on();
        let interior_heads = beta_folds() || p.recall || p.vote_lane;
        let base = sess.toks.len();
        for (j, &t) in prompt[base..].iter().enumerate() {
            // LEARN: the previous hidden was followed by `t`. This is observed text — the walker
            // updating the track where it steps. Teacher-forced, one pass, no gradients.
            if beta_folds() {
                sess.beta.fold(&sess.last_logits, t);
            }
            // same dead-value guard as the batched arm above: `w` has exactly one reader.
            if let (Some(r), Some(h)) = (sess.ridge.as_mut(), sess.last_hidden.as_ref()) {
                let w = surprisal_bits(&sess.last_logits, t) / p.ttl_surprise.max(1e-6);
                r.learn(h, t, w);
            }
            let want_head = !head_last || interior_heads || base + j + 1 == prompt.len();
            let (mut l, h) = self.advance_h(&mut sess.st, sess.pos, t, want_head);
            if let (Some(r), Some(hh)) = (sess.ridge.as_ref(), h.as_ref()) {
                r.apply(hh, &mut l, p.ttl_gate);
            }
            sess.last_hidden = h;
            sess.last_logits = l;
            sess.pos += 1;
            sess.toks.push(t);
            self.route_prefill(
                sess,
                p,
                smask.get(base + j).copied().unwrap_or(false),
                apply_mine,
            );
            self.route_resonance(sess, p);
        }
        if replan_on {
            if let Some(tally) = finish_prefill_replan_tally() {
                if let Some(res) = self.replan_after_prefill(&tally, replan_alpha_from_env()) {
                    eprintln!(
                        "[moe-replan] {} layers x {} experts re-planned in {:.3} ms",
                        res.plans.len(),
                        self.model.cfg.n_experts,
                        res.elapsed_us as f64 / 1000.0
                    );
                }
            }
        }
        // decode — sample the boundary, emit, fold it back.
        //
        // COLD_ACCOUNT's baseline is taken HERE, not at entry: everything above is PREFILL (the
        // batched cold kernel plus the residual per-token tail), and folding its volume into the
        // ratio would report the prompt's gather as the decode's.
        let cold0 = cold_account();
        //
        // The temperature is READ here, not taken: with `SERVEFOLD_TEMP=derive` the draw runs at
        // `1/β` where `β` is what this turn's OBSERVED tokens settled (`BetaFold`). The final
        // partial batch is settled first so a prompt shorter than `BETA_BATCH` still moves it.
        let derived = derived_temp();
        if beta_folds() {
            sess.beta.settle();
            // the counter, not a claim: an arm whose estimator never folded a position is the
            // silent no-op `STATE.md` § DISCIPLINE names, and it would still print results.
            eprintln!(
                "[beta] β {:.4} · T {:.4} · observed {} · steps {}",
                sess.beta.beta,
                sess.beta.temperature(),
                sess.beta.seen,
                sess.beta.steps
            );
        }
        let temp = if derived {
            sess.beta.temperature()
        } else {
            p.temperature
        };
        // ⚠ THE DRAW AND THE READ ARE DIFFERENT OPERATING POINTS, and that split is the measurement.
        // Emission stays on `temp` — measured, greedy 7/20 against the derived `T`'s 0/20, and
        // derived because with `D = E_q[−log p]` and `R = H(q) ≥ 0` both minimised at `q = δ_argmax`
        // no `λ ≥ 0` selects `T > 0`. `mode_mass` is not a draw: it is a READ of the field's shape,
        // and reading it at the sampler's dial reports the shape of a distribution the model never
        // claimed. It runs at `1/β`, the multiplier the observed stream settled.
        let ftemp = if beta_reads() {
            sess.beta.temperature()
        } else {
            temp
        };
        let mut fld = (0usize, 0usize, 0.0f64);
        // ── THE BOOST LANE (`SERVEFOLD_SPINOR_BIAS`, off by default) ────────────────────────────
        // `docs/NULLCELL-DERIVATION.md` §7 names the boost for the paste defect — *"`spinor_read`'s
        // superposed distribution"* — and it had never been decoded through a path that carries the
        // `λR` asymmetry, because `generate_spinor` holds no `Session`. Here it does: the mix lands
        // BELOW `apply_rep_pen` and ABOVE `sample_f32`, so the read rides the same penalty support,
        // the same temperature and the same nucleus every other arm is graded through.
        //
        // The carry is per-utterance, exactly as in `generate_spinor`: the read is fixed for the
        // turn and the contraction ramps it in (`1 − lam^k`).
        //
        // `armed` is the FLAG; the read may still be empty (no key space, nothing folded yet). Those
        // two states are counted apart on purpose — `SPINOR_STATS[0]` vs `[1]` — because a lane that
        // never fired and a lane that fired and found nothing print the same arm score otherwise.
        let armed = spinor_bias();
        let blam = spinor_lam();
        let mut bcarry: apeiron::map::hashtrinity::CoordMap<usize, f32> =
            apeiron::map::hashtrinity::CoordMap::coordinate();
        // DECODE starts here: everything per emitted token — the penalty, the boost mix, the
        // sample, the forward, and the walker's own per-step reads. Prefill is already done above,
        // which is the whole point of measuring the two apart.
        let t_decode = std::time::Instant::now();
        // `SERVEFOLD_DECODE_PROF=1` — the decode loop's HOST share, measured instead of assumed:
        // the 8B harness reads 18.7 ms/tok against the kernel's 8.46, and the difference was
        // attributed to "the sampler, the vote lane, the rep-pen copy" without a split. Four
        // accumulators (penalty copy, sampler draw, forward incl. submit+wait, route lanes),
        // printed once per call. Read-only; unset costs four dead Instant::now branches.
        let prof = std::env::var_os("SERVEFOLD_DECODE_PROF").is_some();
        let mut prf = [0f64; 4];
        for _ in 0..p.max_tokens {
            // Penalise ONLY what this turn GENERATED — never the prompt. Penalising the prompt tail
            // suppresses the retrieved evidence itself: measured in `[WALK-3]`, the model retrieved
            // `K-7734`, had its digits penalised because they sat in the yanked span, and emitted the
            // adjacent invention `K-7423`. A recall system must be free to repeat what it looked up;
            // the loop it must not repeat is its OWN last utterance — `sess.said`, carried.
            let carried: &[usize] = if local_penalty() { &[] } else { &sess.said };
            let t_p = prof.then(std::time::Instant::now);
            let pl = apply_rep_pen(
                &sess.last_logits,
                &penalty_support(carried, &out, p.rep_window),
                p.rep_pen,
            );
            if let Some(t) = t_p {
                prf[0] += t.elapsed().as_secs_f64();
            }
            // ── THE BOOST, mixed into the POST-PENALTY field ────────────────────────────────────
            // Order is deliberate and it is the A/B's soundness condition. `apply_rep_pen` branches
            // on the SIGN of a logit; `ln p` is negative everywhere, so mixing FIRST would flip the
            // whole vocabulary onto the other branch (`STATE.md` OPEN 3(b) names that exact hazard)
            // and the two sides of this A/B would differ in the penalty as well as in the read. Mixed
            // here, the base half is penalised in precisely the form every other arm is graded
            // through, and `α → 0` recovers the baseline field exactly.
            //
            // The boost half is NOT penalised, and that is `[WALK-3]`: a recall system must be free
            // to emit what it looked up — the loop it must not repeat is its own utterance, which is
            // what `said` (already folded into `pl`) covers. What this arm gains over
            // `generate_spinor` is everything after this line: a carried `said` support, a
            // temperature, a nucleus and an actual draw, none of which that path has.
            let pl = match armed {
                None => pl,
                Some(alpha) => {
                    SPINOR_STATS[0].fetch_add(1, Ordering::Relaxed);
                    SPINOR_STATS[3].fetch_add(sess.spin.len() as u64, Ordering::Relaxed);
                    if sess.spin.is_empty() {
                        pl
                    } else {
                        SPINOR_STATS[1].fetch_add(1, Ordering::Relaxed);
                        spinor_carry(&mut bcarry, &sess.spin, blam);
                        let pm = spinor_mix(&pl, &bcarry, alpha);
                        if fmax_at(&pm) != fmax_at(&pl) {
                            SPINOR_STATS[2].fetch_add(1, Ordering::Relaxed);
                        }
                        // back onto the logit scale the sampler reads. `ln` is monotone, so the pick
                        // is unchanged, and for every token the base did not underflow it is an
                        // AFFINE shift (`ln p = l − lse`) — the temperature and the nucleus act on
                        // the mixed distribution exactly as they act on the model's own.
                        pm.iter().map(|&x| x.max(f32::MIN_POSITIVE).ln()).collect()
                    }
                }
            };
            if field_probe() {
                fld.0 += 1;
                let p1 = mode_mass(&pl, ftemp);
                fld.2 += p1;
                // The nucleus is a SINGLETON exactly when the mode already carries `top_p` mass:
                // `sample` cuts at the first index whose cumulative mass reaches `top_p`, so the draw
                // is then deterministic and the temperature is decoration — the difference between
                // "the model repeats" and "the sampler never sampled". (Reading it as
                // `select_is_two_paths_past_the_monad`'s B face is a bridge; the counter is the
                // evidence.)
                if p1 >= p.top_p {
                    fld.1 += 1;
                }
            }
            let t_s = prof.then(std::time::Instant::now);
            let next = sample_f32(&pl, temp, p.top_p, &mut sess.rng);
            if let Some(t) = t_s {
                prf[1] += t.elapsed().as_secs_f64();
            }
            out.push(next);
            if Some(next) == p.eos || !on_token(next) {
                break;
            }
            // READ but do NOT learn: folding its own samples would be self-reinforcement — the
            // adapter boosting whatever the model already preferred, a feedback loop dressed as
            // learning. The walker learns from text it read, not from text it wrote.
            //
            // And the cue DECAYS as it is consumed: the fold delivers the recalled item, then hands
            // the utterance back to the model. Held at full strength it goes on matching the stored
            // continuation and recites the sentence the fact came in.
            step += 1;
            let scale = p.ttl_decay.powi(step);
            let t_f = prof.then(std::time::Instant::now);
            let (mut l, h) = self.advance_h(&mut sess.st, sess.pos, next, true);
            if let Some(t) = t_f {
                prf[2] += t.elapsed().as_secs_f64();
            }
            if let (Some(r), Some(hh)) = (sess.ridge.as_ref(), h.as_ref()) {
                r.apply_scaled(hh, &mut l, p.ttl_gate, scale);
            }
            sess.last_hidden = h;
            sess.last_logits = l;
            sess.pos += 1;
            sess.toks.push(next);
            let t_r = prof.then(std::time::Instant::now);
            self.route_recall(sess, p, true);
            self.route_resonance(sess, p);
            if let Some(t) = t_r {
                prf[3] += t.elapsed().as_secs_f64();
            }
        }
        if prof && !out.is_empty() {
            eprintln!(
                "[decode-prof] {} tok · penalty {:.1} ms · sampler {:.1} · forward(submit+read) {:.1} · route {:.1} · other {:.1}",
                out.len(), prf[0] * 1e3, prf[1] * 1e3, prf[2] * 1e3, prf[3] * 1e3,
                (t_decode.elapsed().as_secs_f64() - prf.iter().sum::<f64>()) * 1e3
            );
        }
        DECODE_STATS[0].fetch_add(t_decode.elapsed().as_nanos() as u64, Ordering::Relaxed);
        DECODE_STATS[1].fetch_add(out.len() as u64, Ordering::Relaxed);
        if fld.0 > 0 {
            eprintln!(
                "[field] steps {} · singleton-nucleus {}/{} · mean mode mass {:.4} · read at β {:.4} (T {:.4}){}",
                fld.0, fld.1, fld.0, fld.2 / fld.0 as f64,
                1.0 / ftemp.max(1e-9), ftemp,
                if beta_reads() { "" } else { "  [SERVEFOLD_BETA=off — the β=1 read]" }
            );
        }
        // ── IS THE COLD BUDGET BINDING? (`COLD_ACCOUNT=1`) ───────────────────────────────────────
        // One line, once per call, from counters the step already had to touch. `mean gath` /
        // `mean avail` are per HEAD-STEP (one (layer, query-head) gather), which is the unit the
        // selection actually runs in; `ratio` is their quotient. A ratio of 1.000 means every block
        // passed the cut — `⌈len/block⌉ ≤ keep`, the budget never bound, and any speed/quality claim
        // from that run is a claim about the DENSE read wearing the cold path's name.
        if cold_account_on() {
            let now = cold_account();
            let d: [u64; 4] = std::array::from_fn(|i| now[i] - cold0[i]);
            let (gath, avail, steps, hs) = (d[0], d[1], d[2], d[3]);
            if steps > 0 {
                let (block, keep) = match &sess.st {
                    DecodeState::Cold(cd) => (cd.block, cd.keep_blocks),
                    _ => (0, 0),
                };
                let r = gath as f64 / avail.max(1) as f64;
                let nblk = if block > 0 {
                    sess.pos.div_ceil(block)
                } else {
                    0
                };
                eprintln!(
                    "[cold-account] steps {steps} · head-steps {hs} · gathered {gath} / {avail} = {:.4} \
                     · mean {:.1} gathered / {:.1} available per head-step · block {block} keep {keep} \
                     · ctx {} ⇒ {} blocks · {}",
                    r,
                    gath as f64 / hs.max(1) as f64,
                    avail as f64 / hs.max(1) as f64,
                    sess.pos,
                    nblk,
                    if r >= 1.0 {
                        "NOT BINDING — the gather read 100% of the context (dense, by another name)"
                    } else {
                        "BINDING"
                    }
                );
            }
        }
        // This call's emissions join the carried utterance — the λR support the NEXT turn descends —
        // and queue for PROVENANCE, to be located in the head the client hands back (`Session::emits`).
        let mine: Vec<usize> = out.iter().copied().filter(|&t| Some(t) != p.eos).collect();
        sess.said.extend(mine.iter().copied());
        if !mine.is_empty() {
            sess.emits.push(mine);
        }
        out
    }
}

/// **The λR support — the tokens the repetition penalty may see, and the only carried term in
/// `F = D + λR` the decode loop has.**
///
/// `said` is the session's OWN prior utterances, `out` is this call's. Both are capped at `win`; the
/// PROMPT is deliberately absent (`[WALK-3]`: penalising the prompt tail suppressed a retrieved
/// `K-7734` into the invention `K-7423`).
///
/// The defect this closes: the support used to be `out` alone, so at the first step of every turn it
/// was EMPTY and the field the sampler saw was the model's raw field, unmoved from the turn before.
/// Raising `rep_pen` to 1.15 at temperature 0.9 never moved the number because no penalty value can
/// act on an empty support.
///
/// * **Interpreted (bridge):** `select_is_two_paths_past_the_monad`'s two faces read onto that —
///   `selectStep v v = v` as "an unchanged field re-picks", `selectStep v (v+b) = v+b` as "`rep_pen`
///   IS that `b`". The theorem is over `selectStep : ℕ → ℕ → ℕ` and sedenion zero divisors; the
///   sampler here is an argmax over an f32 logit vector under a divisive penalty. The reading named
///   the repair correctly and the measurement (see [`apply_rep_pen`]) is what establishes it.
fn penalty_support(said: &[usize], out: &[usize], win: usize) -> Vec<usize> {
    let mut v = said[said.len().saturating_sub(win)..].to_vec();
    v.extend_from_slice(&out[out.len().saturating_sub(win)..]);
    v
}

/// First-max index of an f32 field — the same tie rule the greedy pick uses (`>` , so the LOWEST
/// index wins a tie). Exists so `SPINOR_STATS[2]` compares two fields under one selection rule
/// rather than two spellings of it.
fn fmax_at(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .fold((0usize, f32::NEG_INFINITY), |a, (i, &x)| {
            if x > a.1 {
                (i, x)
            } else {
                a
            }
        })
        .0
}

fn argmax(v: &[f64]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, _)| i)
        .unwrap()
}

/// `sample` over the kernel-native f32 logits. Greedy (the hot path) argmaxes f32 directly — same
/// token as the f64 argmax since f32→f64 widening is monotone. The temperature/top-p path widens
/// once and reuses the f64 `sample` (sampling already pays a vocab sort; the widen is noise there,
/// and the draws stay bit-identical to the old path).
///
/// Divide the logits of recently emitted tokens by `pen` (or multiply, if negative) — the standard
/// CTRL-style repetition penalty, applied to a COPY so the carried `last_logits` stay the model's own.
///
/// This exists because greedy decode on an unmoved field re-picks what it picked last turn, and the
/// fix is to inject asymmetry rather than to add a policy.
///
/// **What carries that conclusion is the MEASUREMENT, not a theorem.** Scoping the penalty's
/// support to the carried utterance took walk turn echo **48.1% → 4.9%** and trunc **28.3% →
/// 0.8%**, singleton-nucleus **33.2% → 6.7%**, at +0.5% s/turn (`034ef69`), with `generate_spinor`
/// — pure argmax, never calls this — as the internal control that barely moved. The unit test
/// `the_penalty_must_see_the_carried_utterance_not_only_this_turn` pins it.
///
/// * **Interpreted (bridge):** `select_is_two_paths_past_the_monad`, which used to be cited here as
///   the proof. Its object is `selectStep : ℕ → ℕ → ℕ` — a 2-ary selection over naturals — plus the
///   existence of sedenion zero divisors. This decode loop's object is an argmax over ℝ^151936 with
///   a per-token penalty, so the theorem does not prove greedy decode non-selective; it names the
///   SHAPE (balanced ⇒ identity, `b > 0` ⇒ the pick moves) that the measurement then exhibited.
fn apply_rep_pen(logits: &[f32], recent: &[usize], pen: f32) -> Vec<f32> {
    let mut v = logits.to_vec();
    if pen == 1.0 {
        return v;
    }
    for &t in recent {
        if let Some(x) = v.get_mut(t) {
            *x = if *x > 0.0 { *x / pen } else { *x * pen };
        }
    }
    v
}

/// `SERVEFOLD_REPPEN=local` — the NULL CONTROL for [`penalty_support`]: drop the carried half and
/// reproduce the pre-fix behaviour exactly, in the same binary. An arm whose control is a different
/// build is an across-run comparison, which this repo has already been burned by twice.
fn local_penalty() -> bool {
    std::env::var("SERVEFOLD_REPPEN")
        .map(|v| v == "local")
        .unwrap_or(false)
}

/// The softmax mass of the MODE at `temp` — one max + one logsumexp pass, no sort. `p1 >= top_p` is
/// exactly the condition under which [`sample`]'s nucleus is a singleton.
fn mode_mass(logits: &[f32], temp: f64) -> f64 {
    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let t = temp.max(1e-9);
    let z: f64 = logits.iter().map(|&l| ((l as f64 - mx) / t).exp()).sum();
    1.0 / z.max(1e-300)
}

fn sample_f32(logits: &[f32], temp: f64, top_p: f64, rng: &mut u64) -> usize {
    if temp <= 0.0 {
        return logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap();
    }
    let wide: Vec<f64> = logits.iter().map(|&v| v as f64).collect();
    sample(&wide, temp, top_p, rng)
}

/// One categorical draw from `logits` under temperature + nucleus (top-p). `temp == 0` → argmax.
///
/// **THE NUCLEUS SORT IS BOUNDED-COLLECTION, AND THE DRAW IS BIT-IDENTICAL — by the following
/// argument, not by a tuned constant.** The original body stable-sorted ALL `n = vocab`
/// probabilities per draw (151 936 at 8B — measured as the bulk of ~10 ms/tok of host time in a
/// decode whose kernel is 8.46 ms). But the cumulative walk only ever consumes the sorted PREFIX
/// up to mass `top_p`, so it suffices to sort a SUBSET guaranteed to contain that prefix:
///
///   collect every candidate with `p_i ≥ ε`, `ε = (1 − top_p) / (2n)`. The discarded mass is
///   `Σ_{p<ε} p < n·ε = (1 − top_p)/2`, so the collected mass exceeds `1 − (1−top_p)/2 =
///   (1 + top_p)/2 ≥ top_p` (`top_p ≤ 1`) — the cumulative walk crosses `top_p` INSIDE the
///   collection. Sorted descending, every collected element outranks every discarded one
///   (`p ≥ ε > p'`), so the collection is a PREFIX of the full sorted order; `Vec::sort_by` is
///   stable and the collection preserves index order, so ties break identically; the same `exp`,
///   the same summation order for `z`, the same walk, the same `next_unit` draw ⇒ the same token,
///   same seed, same stream. The f64 margin is `(1−top_p)/2` (0.025 at top_p 0.95) against ulp-
///   level rounding in `Σp ≈ 1` — thirteen orders of magnitude of slack.
///
/// This is an argument in a comment, not yet a law: it is worth a small Sanguine lemma
/// (`bounded_collection_contains_the_nucleus_prefix` — object: a finite probability vector, a
/// stable order, a mass bound; it would root beside the selection lemmas in
/// `Substrate/Algebra/Neural`, nothing model-specific), and until that exists the gate is the
/// measured one: `SERVEFOLD_SAMPLER=full` runs the original whole-vocabulary sort, and transcripts
/// at shared seeds are `cmp`-identical across the two bodies (checked at 0.5B and 8B).
fn sample(logits: &[f64], temp: f64, top_p: f64, rng: &mut u64) -> usize {
    if temp <= 0.0 {
        return argmax(logits);
    }
    let mx = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let mut probs: Vec<(usize, f64)> = logits
        .iter()
        .enumerate()
        .map(|(i, &l)| (i, ((l - mx) / temp).exp()))
        .collect();
    let z: f64 = probs.iter().map(|x| x.1).sum();
    for x in probs.iter_mut() {
        x.1 /= z;
    }
    if top_p < 1.0 {
        if sampler_full() {
            probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        } else {
            let eps = (1.0 - top_p) / (2.0 * probs.len() as f64);
            let mut cand: Vec<(usize, f64)> =
                probs.iter().filter(|x| x.1 >= eps).copied().collect();
            cand.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            probs = cand;
        }
        let (mut cum, mut cut) = (0.0, probs.len());
        for (i, x) in probs.iter().enumerate() {
            cum += x.1;
            if cum >= top_p {
                cut = i + 1;
                break;
            }
        }
        probs.truncate(cut);
        let zz: f64 = probs.iter().map(|x| x.1).sum();
        for x in probs.iter_mut() {
            x.1 /= zz;
        }
    }
    let r = next_unit(rng);
    let mut cum = 0.0;
    for (i, pv) in &probs {
        cum += pv;
        if r <= cum {
            return *i;
        }
    }
    probs.last().map(|x| x.0).unwrap_or(0)
}

/// `SERVEFOLD_SAMPLER=full` — the null control for the bounded-collection nucleus: the original
/// whole-vocabulary stable sort, in the same binary. Flagless-default follows the
/// `rank_conts_cpu` precedent ("there is no flag: a slow path that can be selected is a slow path
/// that will be selected") because the two bodies are draw-identical by the argument above AND by
/// the transcript gate; the flag exists so that claim stays checkable in one binary forever.
fn sampler_full() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| {
        std::env::var("SERVEFOLD_SAMPLER")
            .map(|v| v == "full")
            .unwrap_or(false)
    })
}

/// xorshift64 → [0, 1). Deterministic from the seed, so a fixed seed reproduces the same draws.
fn next_unit(s: &mut u64) -> f64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    (*s >> 11) as f64 / (1u64 << 53) as f64
}

#[cfg(test)]
mod tests {
    use super::{apply_rep_pen, penalty_support, sample, sample_f32};

    /// **THE COLLAPSE GATE.** `walk-Halloran-s1` emitted one 72-token reply byte-for-byte on 33 of 40
    /// turns against 33 different user lines. The field was unmoved because the only asymmetry the
    /// decode loop carries, `rep_pen`, was applied to `out` alone: EMPTY at the first step of every
    /// turn, so the penalty had no support to act on no matter what `rep_pen` is set to.
    /// (`select_is_two_paths_past_the_monad`'s B face is the SHAPE — `selectStep v v = v` over ℕ —
    /// read onto that; this test is what establishes it for the sampler.)
    ///
    /// Both halves are asserted, or the test cannot fail on the bug: the old support re-picks, the
    /// carried support does not. Greedy (`temperature = 0`) is deliberate — a pure argmax, so
    /// nothing here can pass by a lucky draw.
    #[test]
    fn the_penalty_must_see_the_carried_utterance_not_only_this_turn() {
        // a field whose top-2 margin is inside `rep_pen = 1.15`'s bite: 4.0/1.15 = 3.478 < 3.8.
        let field = [4.0f32, 3.8, 1.0];
        let (mut r, prev) = (0xC0FFEEu64 | 1, vec![0usize]);
        // OLD SUPPORT — this call's own tokens only, and at step 0 there are none.
        assert!(penalty_support(&[], &[], 96).is_empty());
        assert_eq!(
            sample_f32(&apply_rep_pen(&field, &[], 1.15), 0.0, 1.0, &mut r),
            0,
            "balanced-field identity"
        );
        // CARRIED SUPPORT — the previous turn's utterance is in it, so `b > 0` lands on the incumbent.
        assert_eq!(
            penalty_support(&prev, &[], 96),
            prev,
            "the carried utterance must reach the penalty"
        );
        assert_ne!(
            sample_f32(
                &apply_rep_pen(&field, &penalty_support(&prev, &[], 96), 1.15),
                0.0,
                1.0,
                &mut r
            ),
            0,
            "select_flaw_is_the_NB_break: an asymmetric b > 0 moves the pick off the One"
        );
        // and the window still caps BOTH halves, so a long session cannot grow the penalty's support.
        let long: Vec<usize> = (0..500).collect();
        assert_eq!(penalty_support(&long, &long, 96).len(), 192);
    }

    #[test]
    fn greedy_is_argmax() {
        let mut r = 1;
        assert_eq!(sample(&[0.1, 0.9, 0.3, -1.0], 0.0, 1.0, &mut r), 1);
    }

    #[test]
    fn temp_sampling_is_deterministic_and_in_range() {
        let l = [0.1, 2.0, 0.3, 0.05, -1.0];
        let (mut a, mut b) = (42, 42);
        let (xa, xb) = (sample(&l, 0.8, 0.95, &mut a), sample(&l, 0.8, 0.95, &mut b));
        assert_eq!(xa, xb); // same seed → same draw
        assert!(xa < l.len());
    }

    #[test]
    fn nucleus_keeps_a_valid_index() {
        let mut r = 7;
        assert!(sample(&[1.0, 1.0, 1.0], 1.0, 0.5, &mut r) < 3);
    }
}
