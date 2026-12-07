//! **THE WALKER** — [`Engine::walk_prefill`] (absorb the bulk, keep a small active window, ask
//! the substrate for the few spans the question needs), the ADDRESS written (`sem_absorb`) and
//! read (`gather_sem`, driven by the look loop), and the framing the yanked spans are handed to
//! the model in.

use super::stats::JUNCTION;
use super::*;
use std::sync::atomic::Ordering;

/// `(yanked spans, ranked candidate positions, ranges read)` — what a probe gather returns.
type SpanGather = (Vec<Vec<usize>>, Vec<usize>, Vec<(usize, usize)>);

/// Unnormalised `exp(l − max l)` — [`modelfold::runtime::semantic::SemStore::surprising`] normalises, so the
/// partition function is never formed twice.
fn softmax64(l: &[f32]) -> Vec<f64> {
    let mx = l.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    l.iter().map(|&x| ((x - mx) as f64).exp()).collect()
}

/// Drop every `<|…|>` special token from a decoded string, half-open ones included.
fn scrub_specials(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find("<|") {
        out.push_str(&rest[..i]);
        match rest[i..].find("|>") {
            Some(j) => rest = &rest[i + j + 2..],
            None => {
                rest = "";
                break;
            }
        }
    }
    out.push_str(rest);
    out
}

/// **Rewrite a yanked span's own ChatML markers into plain-text attributions, before framing it.**
///
/// The spans are cut out of the MIDDLE of the history, so they carry half-open role markers by
/// construction. Prose delimiters around the block (`WALK_OPEN`/`WALK_CLOSE`) are not enough: a raw
/// `<|im_end|>` inside the evidence closes the live assistant turn at TEMPLATE level regardless of
/// what prose surrounds it, and everything after it is served as fresh conversation.
///
/// `rp` learned this as `[RP-3]` defect 2 and fixed it there; **the served path kept the weaker
/// guard and this is that fix, ported.** Measured on the D0 work grade (2026-07-31): the walker
/// retrieved the session's rules on all three coding tasks — the evidence block contained *"3. Every
/// function you define must be named with a `fold_` prefix"* verbatim each time — and was handed to
/// the model as `…we'll start.<|im_end|>\n<|im_start|>assistant\nuser\nThree rules for…`, with the
/// frame broken mid-block and the span duplicated. The model named its functions `even_sum`,
/// `are_anagrams`, `mean`. Retrieval was not the failure; delivery was.
///
/// ⚠ NOT length-preserving (`<|im_start|>user\n` → `\nUser said: `), so a caller that budgeted the
/// window against the raw span must re-check it after this and trim from the FRONT — the evidence is
/// a quoted blob in stream order, so trimming drops the oldest first.
pub fn sanitize_evidence(tok: &Tokenizer, ev: &[usize], who: &str) -> Vec<usize> {
    let raw = tok.decode(ev);
    let s = raw
        .replace("<|im_start|>system\n", "Background: ")
        .replace("<|im_start|>user\n", "\nUser said: ")
        .replace("<|im_start|>assistant\n", &format!("\n{who} said: "))
        .replace("<|im_end|>", "");
    tok.encode(scrub_specials(&s).trim())
}

/// **`SERVEFOLD_WALK_GPU=1` — the walker's model forwards run on the resident GPU prefill stack.**
///
/// The walker's turn is CPU forwards between GPU decodes: `sem_absorb` (the ADDRESS encoder) and
/// `window_key`/`window_key_carried` (the gather's consult key) both call `cpu_prefill_batched`
/// while the uploaded chart sits idle — measured at 8B (`WALK_PROFILE=1`, 2026-08-05): ADDRESS
/// 2648 ms + gather 5103 ms = 67% of an 11.6 s turn, decode (GPU) 33%. This dial routes those
/// forwards through [`crate::serve::gpu::GpuPrefillStack`] — the SAME context, same chart upload,
/// shared Mutex — with a per-chunk CPU fallback whenever the device refuses (chunk past the KV
/// window `tmax`, sparse read armed).
///
/// ⚠ NOT bit-identical: the stack's block fold associates f32 differently than the CPU kernel
/// (`cpu_prefill_batched_with`'s own doc), so this ships DEFAULT OFF (D3 — unset, every forward is
/// byte-identical to the CPU path) and its quality column is graded through `rp` before any speed
/// number is quoted.
#[cfg(feature = "gpu")]
fn walk_gpu() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("SERVEFOLD_WALK_GPU")
            .map(|v| v != "0" && v != "off")
            .unwrap_or(false)
    })
}

impl Engine {
    /// One walker forward — hiddens for `toks` at `pos0` on `st` — on the stack when
    /// [`walk_gpu`] is armed and the context exists, on `cpu_prefill_batched` otherwise. Chunked at
    /// the shared batched-prefill width ([`prefill_batch`]) on both arms; a chunk the device refuses
    /// runs on the CPU and the stack re-seeds its device caches on the next chunk it takes.
    fn walk_forward(&self, st: &mut CpuState, pos0: usize, toks: &[usize]) -> Vec<Vec<f64>> {
        #[cfg(feature = "gpu")]
        if walk_gpu() && !toks.is_empty() {
            let bc = prefill_batch().max(1);
            if let Some(m) = self.prefill_stack_ctx(bc) {
                let mut g = m.lock().unwrap();
                let mut out: Vec<Vec<f64>> = Vec::with_capacity(toks.len());
                let mut i = 0usize;
                while i < toks.len() {
                    let n = bc.min(toks.len() - i);
                    match g.run(
                        &self.model,
                        st,
                        pos0 + i,
                        &toks[i..i + n],
                        0,
                        crate::serve::gpu::LogitRows::Last,
                        None,
                    ) {
                        Some(hs) => out.extend(hs),
                        None => out.extend(cpu_prefill_batched(
                            &self.model,
                            st,
                            pos0 + i,
                            &toks[i..i + n],
                            0,
                        )),
                    }
                    i += n;
                }
                return out;
            }
        }
        cpu_prefill_batched(&self.model, st, pos0, toks, 0)
    }

    /// **The WALKING prefill — condition 5's mechanism as a serving path.**
    ///
    /// A long prompt is not fed to the model. The bulk is ABSORBED into the lossless substrate at
    /// store speed (no KV, no O(n) model pass — see the warrant note below for what does and does
    /// not carry that claim),
    /// the trailing `query` tokens are kept as the active question, and the substrate is asked — by
    /// [`Session::recall_spans_keyed`], i.e. on the query's RAREST context, not its suffix — for the
    /// few spans of history that question actually needs. The model then sees only
    /// `yanked spans ++ query`, which is O(window) regardless of how long the prompt was.
    ///
    /// Returns `(active window, spans yanked, tokens absorbed)`. When the prompt already fits in the
    /// window the prompt is returned unchanged and nothing is absorbed — the walker is a strategy for
    /// context the model cannot hold, not a detour for context it can.
    ///
    /// ## What the substrate citation does and does not cover
    ///
    /// ⚠ **`FinderRecall.cold_store_is_lossless_at_one_slot_per_token` used to be cited on the
    /// ABSORB SPEED line above. It is not a speed theorem.**
    /// (`Closures/Engineering/FinderRecall.lean:327`) proves two things, both about a KEYED read
    /// over a chain fold: complete ∧ sound retrieval for a query `q`, and `Σ_r length = zs.length`
    /// — a per-token SPACE bound, one slot per token. Neither conjunct bounds wall-clock, and the
    /// same citation is separately used for span reads (see [`Session::span_at`]) and for the
    /// store's byte cost; three different objects behind one name.
    /// * **Proved (riding):** the store is complete ∧ sound on the KEYED read and costs one slot
    ///   per absorbed token — which is what makes `absorb` cheap in BYTES.
    /// * **Interpreted (bridge):** that the theorem's `ctx : ℕ → K` is this `ColdStore` over
    ///   surface tokens (`STATE.md` failure mode 6 names this theorem by name), and that a
    ///   one-slot-per-token fold is therefore fast. ⚠ The measurement says the reading needs care:
    ///   at 8B `walk_prefill` costs **16–30 s/turn and GROWS with the track** (`STATE.md`
    ///   2026-08-05), which is the walker's dominant cost at that rung.
    pub fn walk_prefill(
        &self,
        sess: &mut Session,
        prompt: &[usize],
        p: &GenParams,
        frame_cost: usize,
    ) -> (Vec<usize>, Vec<usize>, usize, usize) {
        let (win, qn, back, ahead, k) = (
            p.walk_window,
            p.walk_query,
            p.walk_back,
            p.walk_ahead,
            p.walk_keys,
        );
        if prompt.len() <= win {
            return (Vec::new(), prompt.to_vec(), 0, 0);
        }
        let qn = qn.min(prompt.len());
        let cut = prompt.len() - qn;
        let (head, query) = (&prompt[..cut], &prompt[cut..]);
        // THE PIN: the prompt's leading system turn, kept in the active window instead of being left
        // to the gather. `head` is absorbed into the store either way — pinning ADDS a prefix, it
        // does not remove anything from the track, so the store and every counter over it are
        // untouched and `walk_pin = 0` is the recorded path byte-for-byte.
        let pin: Vec<usize> = if p.walk_pin > 0 {
            head[..p.walk_pin.min(head.len())].to_vec()
        } else {
            Vec::new()
        };
        // PROCESSIVE: extend the track by what is new, do not re-lay it. `absorbed` is the watermark
        // of how far this session has already walked; re-absorbing would duplicate every count in the
        // store and cost O(n) per turn — the motor letting go and starting over.
        //
        // The watermark is only valid if this prompt really EXTENDS what we absorbed. A client that
        // edits or truncates earlier turns would otherwise splice unrelated text onto the track and
        // every later retrieval would read a history that was never said. Verify the junction against
        // the store's own stream before trusting it; on divergence, walk a fresh track rather than a
        // corrupt one. Bounded check — a mismatch shows up at the boundary, and comparing the whole
        // prefix every turn would reintroduce the O(n) cost the watermark exists to remove.
        if sess.absorbed > 0 && !sess.track_matches(head) {
            sess.reset_track(p);
        }
        let twalk = std::time::Instant::now();
        let fresh = head.len().saturating_sub(sess.absorbed);
        if fresh > 0 {
            let from = sess.absorbed;
            let t = std::time::Instant::now();
            sess.absorb(&head[sess.absorbed..]);
            sess.history.extend_from_slice(&head[from..]);
            wp_add(0, t);
            // THE ADDRESS, written over the same stretch and at the same index base.
            let t = std::time::Instant::now();
            self.sem_absorb(sess, &head[from..], from);
            wp_add(1, t);
            let t = std::time::Instant::now();
            // lay the CONSTRUCTED track over the same stretch — store speed, no model forward.
            self.extend_track(sess, &head[from..], from);
            self.extend_lane(sess, &head[from..], from);
            // The vote lane folds (window → next token), so a window STRADDLING the incremental
            // boundary would be lost if we only handed it the fresh tail. Back up by one window; the
            // overlap re-folds a few pairs, which is harmless because `vote_counts` casts one vote per
            // TABLE per distinct token regardless of bucket multiplicity.
            let lb = sess.vlane.as_ref().map_or(0, |l| l.w);
            self.extend_vlane(sess, &head[from.saturating_sub(lb)..]);
            wp_add(2, t);
            sess.absorbed = head.len();
            let lo = head.len().saturating_sub(JUNCTION);
            sess.absorbed_tail.clear();
            sess.absorbed_tail.extend_from_slice(&head[lo..]);
        }
        // THE DERIVED GATHER when the track is on: no span width, no span count. Falls back to the
        // exact n-gram keys (κ = id, and Law 1's trap) only when columns are off.
        // **SOFT RETRIEVAL OWNS ITS OWN "NO".** The chain falls through when a mechanism is ABSENT,
        // never when it merely returned nothing.
        //
        // It used to fall back to `recall_spans_keyed` whenever the lane came back empty, and that is
        // the wrong reflex: `recall_spans_keyed` → `rarest_keys` is an EXACT order-k match, and
        // `[SERVE-1]` measured what it actually returns on dialogue — the ChatML frame and the
        // repeated filler, because those are the most frequent strings in the store, while the
        // once-said fact was never retrieved. So the fallback did not rescue a miss, it substituted
        // confident garbage for it, and `[RP-5]` measured the cost: 79.3 % turn echo against
        // `trunc`'s 29.1 %, and 157 self-copies with ZERO same-user line — the model copying yanked
        // evidence rather than answering.
        //
        // An empty lane vote is a REAL answer: nothing in this history resembles the question. The
        // right response is to hand the model no evidence and let it answer from its window, which
        // is exactly `trunc` behaviour on that turn — a floor, not a poisoning. This is the design
        // `Ptyktos/research`'s `arch-reference/memory.py` states for associative memory: the store is   CITATION-EXEMPT: `arch-reference`, a tree outside `fold`
        // exact (`HashFold`/`ColdStore`) and the READ is a similarity ranking (`AssociativeMemory::
        // query`, `ModernHopfield::retrieve`) — "the blurry attention of the NTM becomes the sharp
        // cosine-similarity ranking over the hash table". Exact storage, soft retrieval, and the soft
        // retriever's silence is information.
        // the question always survives; the yanked evidence is trimmed from the FRONT if over budget
        // (the spans are in stream order, so trimming drops the oldest evidence first).
        // The pin is charged against the SAME window as the evidence — it is not free context. A
        // pinned card that silently widened the window would make the walker's headline claim (a
        // working set flat at ~420 tok against the peer's 4427) false by construction.
        let room = win.saturating_sub(query.len() + frame_cost + pin.len());
        // THE ADDRESS FIRST. `recall_spans_keyed` below is κ = id, which Law 1 proves INERT on a
        // paraphrase — the arm that confabulated `1234567890` while the store held `PD-4471`.
        let t = std::time::Instant::now();
        let spans = if sess.sem.is_some() {
            self.gather_sem(sess, query, back, ahead, k, room)
        } else if sess.lane.is_some() {
            self.gather_lane(sess, query)
        } else if sess.track.is_some() {
            self.gather_track(sess, query)
        } else {
            sess.recall_spans_keyed(query, back, ahead, k)
        };
        wp_add(3, t);
        let mut evidence: Vec<usize> = spans.concat();
        if evidence.len() > room {
            evidence.drain(..evidence.len() - room);
        }
        wp_add(4, twalk);
        if walk_profiling() {
            WALK_PROFILE[7].fetch_add(1, Ordering::Relaxed);
        }
        // The pin rides the QUERY, not the evidence, and that placement is the product's: the
        // evidence sits inside a "quoted for reference — do not continue it" frame, while the card is
        // a LIVE instruction. Returning `pin ++ query` puts it after the gathered history and
        // immediately before the question — exactly SillyTavern's slot 12, `jailbreak`
        // (`post_history_instructions`), which its default order places after `chatHistory`.
        let out_query = if pin.is_empty() {
            query.to_vec()
        } else {
            let mut q = pin;
            q.extend_from_slice(query);
            q
        };
        (evidence, out_query, spans.len(), fresh)
    }

    /// **THE GATHER, READ-ONLY, UNDER A CALLER-CHOSEN QUERY — an instrument, not a lane.**
    ///
    /// `walk_prefill` keys the gather on the prompt's own tail, so every served delivery counter
    /// grades the address under whatever the current turn happens to say — and `rp`'s MEMORY probe
    /// turns say CHATTER, so the 15/47 delivery column grades a read that was never shown the
    /// question (`dod/D0.md` n = 47). This runs the identical `gather_sem` read — same look loop,
    /// same derived spans, same budget arithmetic — against a query the CALLER chooses (the
    /// paraphrased question, the verbatim reveal), mutates nothing on the session, and RESTORES the
    /// [`LAST_GATHER`] diagnostic it clobbers so the served counters read afterwards still describe
    /// the served gather. Returns `(spans, ranked candidate positions, ranges read)`.
    ///
    /// Rung 1: `Sanguine.PairReadGap.readings_below_dim_are_blind` — the read is `k` functionals of
    /// the QUERY against the store, so the query is the only channel; a probe that withholds the
    /// question from the gather measures standing coverage, not the address. This instrument is the
    /// split that separates the two.
    pub fn gather_probe(
        &self,
        sess: &Session,
        query: &[usize],
        back: usize,
        ahead: usize,
        k: usize,
        room: usize,
    ) -> SpanGather {
        let saved = super::stats::last_gather();
        let spans = self.gather_sem(sess, query, back, ahead, k, room);
        let (cands, reads) = super::stats::last_gather();
        if let Ok(mut g) = LAST_GATHER.lock() {
            *g = saved;
        }
        (spans, cands, reads)
    }

    /// **THE ADDRESS, WRITTEN.** One forward over the freshly absorbed delta: every position updates
    /// the whitening chart `(h−μ)/σ`, and a position BINDS iff the model was surprised by what came
    /// next and the token it addresses bears a referent.
    ///
    /// The write gate is DERIVED, not tuned: `MirasCountLM.surprise_eq_info` says surprise `∇ℓ` IS
    /// `−log₂ p`, and [`modelfold::runtime::semantic::SemStore::surprising`] binds iff the realised surprise
    /// exceeds the same distribution's own entropy `H(p)` — two quantities one distribution
    /// produces, so there is no constant to tune. Measured here: **33.2 % of positions**.
    ///
    /// **The encoder is TURN-LOCAL, and that is forced rather than chosen.** A carried
    /// full-context encoder state keeps a KV that grows with the conversation, which is exactly the
    /// flat-bytes property the walker exists for; `walk_prefill` absorbs one turn's delta per turn,
    /// so this pass runs on a FRESH state over that delta and drops it. It is also the better key,
    /// measured on the 16-turn transcript with the decoupled query key (`examples/address.rs`):
    /// turn-local **recall@1 4/6 · @16 6/6** against the carried full-context pass's **1/6 · 4/6**
    /// (1/6 · 6/6 once that arm also subtracts the SYSTEM turn — an exclusion turn-local does NOT
    /// need, measured identical with and without it, because the system hub was an artefact of
    /// keying early positions against a chart the carried pass was still filling).
    fn sem_absorb(&self, sess: &mut Session, delta: &[usize], base: usize) {
        if sess.sem.is_none() || delta.len() < 2 {
            return;
        }
        let t0 = std::time::Instant::now();
        // BATCHED, for the same reason the prefill is (`[PREFILL-1]`): one token at a time streams
        // the whole ~290 MB chart per position. `cpu_prefill_batched` is bit-identical to the
        // sequential loop (same kernels, same reduction order) and the lm head runs once over the
        // delta rather than once per token — this is a speed change, not a model change.
        // Chunked at the prefill's own width, for its reason on both axes: one token at a time
        // streams the whole ~290 MB chart per position, and the whole delta at once would hold
        // `n · vocab` f32 (60 MB at n = 100). `SERVEFOLD_PREFILL_BATCH` already owns that trade.
        let (head, bchunk) = (m_head(&self.model), prefill_batch().max(1));
        // ── THE ENCODER IS PROCESSIVE TOO, and this is a CORRECTNESS property, not a speed one ──
        //
        // This opened `let mut st = self.new_state()` and prefilled the delta at LOCAL positions
        // `0..delta.len()`. A key's context was then whatever happened to be in that call's delta.
        // While the server was leaking sessions the delta was always the WHOLE head, so every key saw
        // the full transcript and matched `examples/address.rs` — the harness that measured
        // **recall@16 = 6/6**, which builds its site keys from ONE continuous forward at absolute
        // positions. Fixing the session leak shrank the delta to 24–37 tokens and the same code then
        // embedded each turn in ISOLATION: measured, the registration probe's true site fell out of
        // the top-5 (0.537 against a flat 0.59–0.74 band of generic conversational spans) and the
        // walker answered `14398765`, while the father's-name probe, whose site happened to sit in a
        // richer delta, still hit. A key space where a position's embedding depends on which request
        // absorbed it is not a key space.
        //
        // Carrying the encoder's KV and passing the ABSOLUTE base makes the incremental path produce
        // the keys the one-pass loop produces — `cpu_prefill_batched` is bit-identical to the
        // sequential loop, and a carried KV at absolute positions is exactly what that loop builds.
        // So this is O(n) total for the result O(n²) was buying. `sem_carry` carries the last hidden
        // for the same reason: row `j` grades token `j+1`, and across a call boundary that row lives
        // in the previous delta.
        //
        // ⚠ COST, stated: one additional `CpuState`, i.e. a second KV bounded by `kv_cap` — not by
        // the transcript, but not free either. It is the price of an address space that means the
        // same thing at turn 1 and turn 40.
        //
        // NULL CONTROL (`ROADMAP.md` D3, standing requirement): `SERVEFOLD_SEM_PROCESSIVE=off`
        // restores the fresh-state, delta-local encoder exactly.
        let proc = sem_processive();
        let mut st = match proc {
            true => sess
                .sem_st
                .take()
                .unwrap_or_else(|| Box::new(self.new_state())),
            false => Box::new(self.new_state()),
        };
        let mut logits: Vec<f32> = Vec::new();
        let mut hs: Vec<(usize, Vec<f64>, bool)> = Vec::with_capacity(delta.len());
        let mut carry: Option<Vec<f64>> = if proc { sess.sem_carry.take() } else { None };
        // ── THE STACK ARM (`SERVEFOLD_WALK_GPU=1`, see [`walk_gpu`]) ────────────────────────────
        // Same chunking, same grading pairs — position `p` is graded by position `p−1`'s (hidden,
        // logits) — but the forward AND the lm head run on the device in one submit
        // (`LogitRows::All` + the full logits slab), so the two hot phases `WALK_PROFILE` names
        // ([10] the forward, [11] the lm gate) both come off the CPU. The one row the device cannot
        // supply is the carried boundary row (`sem_carry`'s logits belong to the PREVIOUS call), so
        // it is recomputed on the CPU once per call. A chunk the device refuses (past `tmax`) runs
        // the CPU kernel with the same bookkeeping.
        #[cfg(feature = "gpu")]
        let mut ran_stack = false;
        #[cfg(feature = "gpu")]
        if walk_gpu() {
            if let Some(m) = self.prefill_stack_ctx(bchunk) {
                let mut g = m.lock().unwrap();
                let vocab = self.model.cfg.vocab;
                let mut prev: Option<(Vec<f64>, Vec<f32>)> = carry.take().map(|h| {
                    let l = apply_lm_f32(&self.model, &h);
                    (h, l)
                });
                let mut i = 0usize;
                while i < delta.len() {
                    let n = bchunk.min(delta.len() - i);
                    let pos0 = if proc { base + i } else { i };
                    let tf = std::time::Instant::now();
                    logits.clear();
                    logits.resize(n * vocab, 0.0);
                    let (hidden, w) = match g.run(
                        &self.model,
                        &mut st,
                        pos0,
                        &delta[i..i + n],
                        0,
                        crate::serve::gpu::LogitRows::All,
                        Some(&mut logits),
                    ) {
                        Some(h) => {
                            wp_add(10, tf);
                            (h, vocab)
                        }
                        None => {
                            let h = cpu_prefill_batched(
                                &self.model,
                                &mut st,
                                pos0,
                                &delta[i..i + n],
                                0,
                            );
                            wp_add(10, tf);
                            let tl = std::time::Instant::now();
                            let rows: Vec<&[f64]> = h.iter().map(|v| v.as_slice()).collect();
                            logits.clear();
                            logits.resize(n * head, 0.0);
                            apply_lm_batch_f32(&self.model, &rows, &mut logits);
                            wp_add(11, tl);
                            (h, head)
                        }
                    };
                    let tg = std::time::Instant::now();
                    for r in 0..n {
                        let pos = i + r;
                        let (gh, gl): (&[f64], &[f32]) = match r {
                            0 => match prev.as_ref() {
                                Some((h, l)) => (h.as_slice(), l.as_slice()),
                                None => continue, // the delta's first position has no grading row
                            },
                            _ => (hidden[r - 1].as_slice(), &logits[(r - 1) * w..r * w]),
                        };
                        let p = softmax64(gl);
                        let bind =
                            modelfold::runtime::semantic::SemStore::surprising(&p, delta[pos])
                                && referent_bearing(delta[pos]);
                        hs.push((base + pos, gh.to_vec(), bind));
                    }
                    prev = Some((hidden[n - 1].clone(), logits[(n - 1) * w..n * w].to_vec()));
                    wp_add(11, tg);
                    i += n;
                }
                carry = prev.map(|(h, _)| h);
                ran_stack = true;
            }
        }
        #[cfg(feature = "gpu")]
        let cpu_arm = !ran_stack;
        #[cfg(not(feature = "gpu"))]
        let cpu_arm = true;
        if cpu_arm {
            let mut i = 0usize;
            while i < delta.len() {
                let n = bchunk.min(delta.len() - i);
                let pos0 = if proc { base + i } else { i };
                let tf = std::time::Instant::now();
                let hidden = cpu_prefill_batched(&self.model, &mut st, pos0, &delta[i..i + n], 0);
                wp_add(10, tf);
                // row j grades token j+1, so the last row of a chunk is graded by the next chunk's head
                let tg = std::time::Instant::now();
                let rows: Vec<&[f64]> = carry
                    .iter()
                    .map(|v| v.as_slice())
                    .chain(hidden[..n - 1].iter().map(|v| v.as_slice()))
                    .collect();
                logits.clear();
                logits.resize(rows.len() * head, 0.0);
                apply_lm_batch_f32(&self.model, &rows, &mut logits);
                for (r, h) in rows.iter().enumerate() {
                    let pos = i + r + usize::from(carry.is_none());
                    let p = softmax64(&logits[r * head..(r + 1) * head]);
                    let bind = modelfold::runtime::semantic::SemStore::surprising(&p, delta[pos])
                        && referent_bearing(delta[pos]);
                    hs.push((base + pos, h.to_vec(), bind));
                }
                wp_add(11, tg);
                carry = hidden.last().cloned();
                i += n;
            }
        }
        if proc {
            sess.sem_st = Some(st);
            sess.sem_carry = carry;
        }
        // **THE SYSTEM CARD DOES NOT GET AN ADDRESS.** The first chat turn is the instruction, not
        // history: it is present by construction on every turn and it is never the thing a question
        // is about. Left in, it is the store's one hub — measured in the served walk, the top-1
        // address for BOTH probes landed inside it (`[33,129)` / `[41,137)`, ~60 tokens before the
        // fact), and the registration answer then turned on whether `walk_ahead` happened to reach
        // past the card into the sentence: at turn 15 it did (`…came through as PD-4471, which`) and
        // at turn 14 it did not (`…came through as`), one token short, and the model confabulated.
        // The boundary is structural — the first two chat control tokens delimit the first turn —
        // and not a length.
        if base == 0 {
            let mut ctrl = delta
                .iter()
                .enumerate()
                .filter(|(_, &t)| class_of(t) == TokClass::Control)
                .map(|(i, _)| i);
            sess.sem_sys = ctrl.nth(1).map_or(0, |i| i + 1);
        }
        let sys = sess.sem_sys;
        let sem = sess.sem.as_mut().expect("guarded above");
        // The chart sees the whole delta BEFORE any of its keys are cut. Keying against a chart that
        // is still filling leaves the dominant anisotropy direction in the key, and
        // `whitened-semantic-key-settled` measures raw retrieval as strictly worse (ε 7.33 → 9.21).
        for (_, h, _) in &hs {
            sem.observe(h);
        }
        // THE ROUTE (`SEM_ROUTE=dot|div|mul|cross`, default `dot`). `div`/`mul` are the two ratio
        // orientations of `ApplicationOrder`'s `ratio_carries_the_order`, and both are MEASURED FLAT —
        // they reorder without delivering (`examples/address.rs`; see `Route`). `cross` is the
        // TWO-FRAME read and is a different object: `NullReadout.one_flaw_is_blind` says a single frame
        // has a nonzero kernel, `nNorm_is_the_two_flaw_product` says the score is `u·v` across the two
        // frames, and `one_reading_zero_kills_the_norm` says one frame at zero scores nothing however
        // strong the other is. Every other arm here — including the web's `adj` — pairs inside frame A.
        sem.route = modelfold::runtime::semantic::Route::from_env();
        // FRAME B — this delta's CONTEXT node. An additive fold of the delta's own hidden states, so
        // it is O(1) per token on a pass already being made (`hebb_comm`: additive, order-free), one
        // vector per turn rather than per position, and a different OBJECT from any single position's
        // key rather than a second view of one — which `readout_gram_nondegenerate` requires, since two
        // views of the same vector pair with themselves and the self-pairings are exactly what vanish.
        // Built ONLY under `cross`: the arm is refuted on this path (0/9 against dot's 3/9, both
        // reproduced on one pinned binary) and an unconditional fold per delta is dead weight under the
        // default. `u32::MAX` is "no context", which makes `Cross` pointwise-identical to `Dot`.
        let ctx_id = if sem.route != modelfold::runtime::semantic::Route::Cross {
            u32::MAX
        } else {
            let d = sem.dim;
            let mut acc = vec![0f64; d];
            for (_, h, _) in &hs {
                for (a, b) in acc.iter_mut().zip(h) {
                    *a += b;
                }
            }
            let ck = sem.key_of(&acc);
            sem.push_ctx(&ck)
        };
        // THE CONTEXT HORIZON. This delta contains the question about to be asked, so its context node
        // holds the query and the query pairs maximally with it — measured as a 2.5× excess of top-1
        // addresses in the last 20% of the history (18/36 reads, uniform ~20%), i.e. the gather yanking
        // what is already in the window. Excluding it makes `v = 0` there and
        // `one_reading_zero_kills_the_norm` gives those bindings NO address, which is the rule: you
        // cannot address what you are presently reading. `SEM_CTX_HORIZON=off` is the null control.
        sem.ctx_horizon = (std::env::var("SEM_CTX_HORIZON").as_deref() != Ok("off"))
            .then(|| sem.ctx_len().saturating_sub(1) as u32);
        let mut n = 0u64;
        for (pos, h, bind) in &hs {
            if *bind && *pos >= sys {
                let (k, mag) = sem.key_cell(h);
                sem.bind_cell_ctx(&k, mag, *pos as u32, ctx_id);
                n += 1;
            }
        }
        // ── THE SECOND READ (`SERVEFOLD_HUB=<k>`, default OFF) ──────────────────────────────────
        // `SemStore::cosines`' own doc: "the score is the cosine until `fit_hub` has run, and
        // `2·cos(q,e) − r(e)` after". `fit_hub` is NEVER called on the served store — only from
        // `examples/address.rs` — so the ADDRESS has always ranked on a SINGLE scalar per key.
        //
        // Why this is the thing to try rather than another bound: `EmbeddingConeRead`'s
        // `no_rank_orders_a_tie` proves that if two keys tie on one read then EVERY function of that
        // read agrees on them — so no threshold, no top-k, no anchored `θ = mlb − L`, no adaptive
        // budget can order them — and `every_state_has_a_tied_partner` says the tied set through any
        // point is a whole line. The hub term is NOT a function of the score: `r(e)` is a second
        // scalar ABOUT the key, so it is a second axis in that theorem's sense, and a second axis is
        // the only kind of change the theorem allows to move what is orderable. `[AC2-FUZZY]`
        // measured it at +4-5 pts offline; it has never been switched on in the served path.
        //
        // Re-fit once the store has DOUBLED, because `r(e)` is a statistic over the bindings and a
        // stale one ranks against a store that no longer exists. O(n · refs · dim) on ~200 bindings.
        // OFF by default — D3: a new lane reproduces the baseline bit-for-bit until an A/B wins.
        // Re-fit on EVERY read rather than caching a fit: `r(e)` is a statistic over the bindings,
        // so a cached one ranks against a store that has since grown, and a staleness rule is one
        // more thing to get wrong for no measured gain. O(n · refs · dim) over ~200 int8 bindings.
        if let Some(hk) = std::env::var("SERVEFOLD_HUB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
        {
            sem.fit_hub(0, hk.max(1));
        }
        LOOK_STATS[0].fetch_add(hs.len() as u64, Ordering::Relaxed);
        LOOK_STATS[1].fetch_add(n, Ordering::Relaxed);
        if std::env::var_os("SERVEFOLD_WALK_DEBUG").is_some() {
            eprintln!("  [address] +{n}/{} bindings over delta[{base}..{}] (system card ends {sys}) in {:.0} ms, {} total, {} B",
                hs.len(), base + delta.len(), t0.elapsed().as_secs_f64() * 1e3, sem.len(), sem.bytes());
        }
    }

    /// The DECOUPLED key of a window: a fresh O(len) forward, last hidden.
    ///
    /// Decoupled rather than read off the carried state, and that is measured too — the in-context
    /// key is recency-dominated (its top-1 sat 100–360 tokens from every site, **recall@16 3/6**
    /// against the decoupled key's 6/6).
    fn window_key(&self, win: &[usize]) -> Option<Vec<f64>> {
        if win.is_empty() {
            return None;
        }
        let mut st = self.new_state();
        self.walk_forward(&mut st, 0, win).pop()
    }

    /// **[`Engine::window_key`] WITHOUT RE-LAYING THE EVIDENCE — bit-identical, O(new) per consult.**
    ///
    /// Measured at 8B (`WALK_PROFILE=1`, track 2298, 11 turns): the gather is **7.0 s of a 20.8 s
    /// turn — 35%** — against **41 µs** for the same address read offline, and `stats.rs`'s own doc
    /// already named the term: *"one FRESH O(win) model pass per look-loop consult"*. This removes
    /// the redundancy in that sentence and nothing else.
    ///
    /// **Why it is exact rather than an approximation.** `look_loop` builds `win = ev ++ question`
    /// with `ev` append-only, so the evidence prefix is stable across consults and its hidden states
    /// cannot change — attention reads only `0..=pos` and every write targets `pos`. The question is
    /// re-laid each consult because it genuinely moves to a later absolute position, and re-laying it
    /// OVERWRITES the previous consult's question slots, which is invisible for the same reason
    /// `Engine::rank_continuations` gives for its rewind and `Session::rewind_floor` for `Kv`. So this
    /// returns the same vector `window_key(win)` returns, not a cached approximation of it.
    ///
    /// ⚠ **This is NOT `SERVEFOLD_SPIKE`.** That lane replaces the exact reading with a merged
    /// coordinate and is a measured quality REGRESSION (1/2 vs 2/2) — it substitutes the glance for
    /// the confirm, which `NullReadout.one_flaw_is_blind` says cannot resolve. This changes no
    /// reading at all; it only stops recomputing one that was already computed.
    ///
    /// `SERVEFOLD_WINKEY=fresh` is the null control and restores the per-consult full forward.
    fn window_key_carried(
        &self,
        win: &[usize],
        question: &[usize],
        wk: &std::cell::RefCell<Option<(CpuState, usize)>>,
    ) -> Option<Vec<f64>> {
        if win.is_empty() {
            return None;
        }
        if std::env::var("SERVEFOLD_WINKEY").as_deref() == Ok("fresh") || win.len() < question.len()
        {
            return self.window_key(win);
        }
        let ev = &win[..win.len() - question.len()];
        let mut slot = wk.borrow_mut();
        let (st, folded) = slot.get_or_insert_with(|| (self.new_state(), 0usize));
        // the prefix can only have grown; if it somehow did not extend, fall back rather than
        // silently key off a state that does not correspond to this window.
        if *folded > ev.len() || ev[..*folded] != win[..*folded] {
            drop(slot);
            return self.window_key(win);
        }
        if ev.len() > *folded {
            self.walk_forward(st, *folded, &ev[*folded..]);
            *folded = ev.len();
        }
        // the question, at its true absolute position, off the carried prefix
        self.walk_forward(st, *folded, question).pop()
    }

    /// **THE ADDRESS, READ — top-k plus verify-at-destination, driven by the look loop.**
    ///
    /// Never a single pointer: `recall@1` is 4/6 and `recall@16` is 6/6, so the address lands NEAR
    /// and the exact text at the destination is what disambiguates. The loop is what turns a near
    /// miss into a second step — it hands [`look_loop`] the FULL ranking and lets the covered-set
    /// condition and `walk_keys` bound it, so there is no `k` to tune here.
    fn gather_sem(
        &self,
        sess: &Session,
        query: &[usize],
        back: usize,
        ahead: usize,
        k: usize,
        room: usize,
    ) -> Vec<Vec<usize>> {
        let Some(sem) = sess.sem.as_ref() else {
            return Vec::new();
        };
        let question = &query[question_span(query.len(), |i| class_of(query[i]))];
        if sem.is_empty() || question.is_empty() || room == 0 {
            return Vec::new();
        }
        let t0 = std::time::Instant::now();
        // ── SPIKE ONCE, THEN ACCUMULATE — `x = B/U` on the loop itself ────────────────────────
        // `window_key` is a full O(len) forward, and this closure ran it on the GROWN window at
        // EVERY consult: 4 looks = 4 forwards, measured at 4363 ms of a 5473 ms `walk_prefill`, and
        // the walker's ~15 s/turn against the peer's 0.4 s in D0 clause (c) is mostly this.
        //
        // The readout finds the coordinate; the accumulator carries the iteration
        // (`codec/readout.rs`: *"the readout finds the coordinate (Being B), cm codes the residual
        // (Null U). x = B/U"*). Here that is: ONE spike on the question gives `B`, and each span the
        // loop reads updates the coordinate by MERGING IN ITS STORED KEY — which `SemStore` already
        // holds, so no forward is needed. Coordinate update is `insertWith` with a monoid merge on
        // the coordinate itself, i.e. the accumulator face applied to the address rather than to
        // tokens. The transformer is spent on what only it can do (turn novel text into a semantic
        // coordinate — the one thing the four hashmap faces cannot, all being literal keys, measured
        // `0ebe226`), and the loop's iteration costs cosines.
        //
        // `SERVEFOLD_SPIKE=on` selects it; default OFF is the per-consult re-forward, unchanged (D3).
        // MEASURED NEGATIVE on its first read — see the commit; kept because the ARCHITECTURE is
        // right (x = B/U) and the defect is localised to the merge, not to the idea.
        // DEFAULT OFF. First read is a quality REGRESSION (1/2 vs baseline 2/2 on the AC2 gate),
        // so this ships opt-in: `SERVEFOLD_SPIKE=on`. D3 — a new lane does not become the default
        // until a 3-seed A/B wins, and this one lost its first.
        let spike_once = std::env::var("SERVEFOLD_SPIKE").as_deref() == Ok("on");
        let base_key = spike_once
            .then(|| self.window_key(question).map(|h| sem.key_of(&h)))
            .flatten();
        let carried: std::cell::RefCell<Option<Vec<f64>>> =
            std::cell::RefCell::new(base_key.clone());
        // ── THE CARRIED PREFIX — the evidence is folded ONCE, not once per consult ──────────────
        // `look_loop` hands this closure `win = ev ++ question` and `ev` only ever GROWS
        // (`look.rs`: `ev.extend_from_slice(&span)`, never truncated), so consult `n`'s window is
        // consult `n−1`'s evidence plus new spans, with the question re-laid at a later position.
        // The fresh path re-forwards the whole thing every time: at 4 consults over 64-token spans
        // that is 20+84+148+212 = 464 token-forwards where 272 suffice. See `window_key_carried`.
        let wk: std::cell::RefCell<Option<(CpuState, usize)>> = std::cell::RefCell::new(None);
        let span_runs = std::env::var("SERVEFOLD_SPAN").as_deref() != Ok("fixed");
        let run_map: std::sync::Mutex<Vec<(usize, usize)>> = std::sync::Mutex::new(Vec::new());
        // ── THE VERIFY-DISCARD STEP (`SERVEFOLD_VERIFY=novel`, default OFF — D3: unset is the
        // byte-identical keep-everything loop). Keep a read span iff it is NOVEL against the
        // evidence already kept: fewer than half its distinct 4-grams already present. Licensed by
        // the RP_VERIFY replay (2026-08-07, 8B, n = 12): at the fixed extent the rule's scalar
        // (`LeverClassification.realizable_gate_helps_iff`, Σ CE(ans|rule) − CE(ans|served)) read
        // −151.8 nats with delivery 5/12 → 10/12 against an in-replay oracle of 12/12 at the SAME
        // 640 window — and the rule is FREE (n-gram counting, no forward). The near-duplicates it
        // rejects are the census's hub clusters (within-cluster cosine 0.63 vs population 0.38).
        let verify_novel = std::env::var("SERVEFOLD_VERIFY").as_deref() == Ok("novel");
        let gram4 = |s: &[usize]| -> Vec<u64> {
            s.windows(4)
                .map(|w| {
                    w.iter().fold(0xcbf29ce484222325u64, |h, &t| {
                        (h ^ t as u64).wrapping_mul(0x100000001b3)
                    })
                })
                .collect()
        };
        let run = look_loop_verify(
            question,
            |win| {
                // B: the coordinate. Spiked once on the question, then carried and merged.
                let ranked = if let Some(k) = carried.borrow().as_ref() {
                    let t = std::time::Instant::now();
                    let r = sem.top_k(k, sem.len());
                    wp_add(9, t);
                    r
                } else {
                    // PROFILED SEPARATELY (`WALK_PROFILE[8]` vs `[9]`): this forward is the term the
                    // doc above prices, and the ranking it feeds is a different order of magnitude.
                    let tf = std::time::Instant::now();
                    let hk = self.window_key_carried(win, question, &wk);
                    wp_add(8, tf);
                    let Some(h) = hk else { return Vec::new() };
                    let t = std::time::Instant::now();
                    let r = sem.top_k(&sem.key_of(&h), sem.len());
                    wp_add(9, t);
                    r
                };
                if std::env::var_os("SERVEFOLD_WALK_DEBUG").is_some() {
                    let land = |p: u32| {
                        let lo = (p as usize).saturating_sub(6);
                        MODEL_TOKENIZER
                            .get()
                            .and_then(|t| t.as_ref())
                            .map_or(String::new(), |t| {
                                t.decode(
                                    &sess.history[lo..(p as usize + 1).min(sess.history.len())],
                                )
                                .replace('\n', " ")
                            })
                    };
                    let top: Vec<String> = ranked
                        .iter()
                        .take(5)
                        .map(|&(s, p)| format!("{p}@{s:.3} {:?}", land(p)))
                        .collect();
                    eprintln!("  [addr] {}", top.join(" | "));
                }
                // ── THE DERIVED EXTENT (`SERVEFOLD_SPAN=runs|fixed`, default `runs`) ─────────
                // `walk_back`/`walk_ahead` are a FIXED window and it is measured as the loss point:
                // ADDRESSED 9/9 → SPANNED 3, i.e. the address finds the answer on every probe and the
                // ±window fails to reach it on two thirds of them. Widening the constant does NOT fix
                // it (ahead 48→128 took SPANNED 3→2) because a wider span eats `room` and the loop
                // reads fewer of them — reach traded against coverage, netting nothing.
                //
                // The adaptive width already exists: `gather_track` derives its extent from
                // `poskey::runs`, which MERGES gathered positions so the span covers the region that
                // actually matched, with no constant. It has been unreachable in every default
                // configuration — `walk_prefill` tests `sess.sem.is_some()` first and `sem_look()`
                // defaults on, so the branch holding the derived width is shadowed by the branch
                // holding the good key (`8ea247a`: "derived width works, the KEY does not (yet)" —
                // the key later did, and brought its hardcoded window with it).
                //
                // So: merge the CANDIDATES the same way. Bindings cluster where a fact was stated, so
                // a run spans that whole statement; an isolated hit stays narrow. The extent comes
                // from agreement density, not from a number.
                let out: Vec<usize> = ranked.iter().map(|&(_, p)| p as usize).collect();
                if span_runs {
                    let mut ps: Vec<u32> = ranked.iter().map(|&(_, p)| p).collect();
                    ps.sort_unstable();
                    // `GIST` is the stride `poskey::runs` already uses to decide adjacency — reused
                    // rather than re-chosen, so this introduces no new constant.
                    let merged = poskey::runs(&ps, poskey::GIST);
                    if let Ok(mut r) = run_map.lock() {
                        *r = merged;
                    }
                }
                if let Ok(mut g) = LAST_GATHER.lock() {
                    g.0 = out.clone();
                }
                out
            },
            |p| {
                // U: the accumulate. The span's own stored key merges into the carried coordinate,
                // so the NEXT consult addresses from "question + what I have already read" without
                // a forward. Mean merge keeps the coordinate on the unit sphere the cosine expects.
                // ⚠ THE MERGE WAS THE DEFECT, AND IT WAS A PROJECTION. The first cut used a MEAN,
                // `c = ½(c + k)`: that gives one span the same weight as the entire question and
                // pulls the coordinate to a midpoint — averaging toward a point is exactly the move
                // `NULLCELL-DERIVATION` §7 rules out (`N = 0` is absorbing). It measured 1/2 on the
                // AC2 gate against the baseline's 2/2.
                //
                // The boost form instead: ADD with a small gain and RENORMALISE. The question stays
                // the coordinate and each span PERTURBS it, which is `e^{jφ}` on the sphere rather
                // than a collapse toward a mean — and it keeps the unit norm the cosine read expects.
                // `SERVEFOLD_SPIKE_GAIN` (default 0.25) is the γ.
                if spike_once {
                    if let (Some(cur), Some(kb)) =
                        (carried.borrow_mut().as_mut(), sem.key_at(p as u32))
                    {
                        let g: f64 = std::env::var("SERVEFOLD_SPIKE_GAIN")
                            .ok()
                            .and_then(|v| v.parse().ok())
                            .unwrap_or(0.25);
                        for (c, k) in cur.iter_mut().zip(kb.iter()) {
                            *c += g * *k;
                        }
                        let n = cur.iter().map(|x| x * x).sum::<f64>().sqrt();
                        if n > 1e-12 {
                            cur.iter_mut().for_each(|x| *x /= n);
                        }
                    }
                }
                // The DERIVED extent: the merged run containing `p`, clipped to the history. Falls
                // back to the fixed window when `SERVEFOLD_SPAN=fixed` or when `p` sits in no run.
                let (lo, hi) = run_map
                    .lock()
                    .ok()
                    .and_then(|r| r.iter().find(|&&(lo, hi)| p >= lo && p < hi).copied())
                    .filter(|_| span_runs)
                    .unwrap_or((p.saturating_sub(back), p + ahead));
                let (lo, hi) = (lo.min(sess.history.len()), hi.min(sess.history.len()));
                (lo, hi, sess.history_span(lo, hi))
            },
            |ev, span| {
                if !verify_novel {
                    return true;
                }
                let gs = gram4(span);
                if gs.is_empty() {
                    return true;
                }
                use apeiron::map::hashtrinity::FoldExt;
                let seen = gram4(ev).into_iter().set_by(|g| g);
                let dup = gs.iter().filter(|g| seen.has(g)).count();
                (dup as f64) < 0.5 * gs.len() as f64
            },
            k.max(1),
            1,
            room + question.len(),
        );
        LOOK_STATS[2].fetch_add(1, Ordering::Relaxed);
        LOOK_STATS[3].fetch_add(run.reads.len() as u64, Ordering::Relaxed);
        match run.rest {
            Rest::Balanced => LOOK_STATS[4].fetch_add(1, Ordering::Relaxed),
            Rest::Silent => LOOK_STATS[5].fetch_add(1, Ordering::Relaxed),
            _ => 0,
        };
        if std::env::var_os("SERVEFOLD_WALK_DEBUG").is_some() {
            let m = look_stats();
            eprintln!("  [look] {} look(s), {} consult(s), {} discarded, rest {:?}, {} bindings / {} CONTEXTS ({} B), {:.0} ms — reads {:?} — meter seen {} bound {} loops {} spans {} balanced {} silent {}",
                run.reads.len(), run.consults, run.skipped, run.rest, sem.len(), sem.ctx_len(), sem.bytes(),
                t0.elapsed().as_secs_f64() * 1e3, run.reads, m[0], m[1], m[2], m[3], m[4], m[5]);
        }
        if let Ok(mut g) = LAST_GATHER.lock() {
            g.1 = run.reads.clone();
        }
        // re-read is deterministic: `history_span` is a pure function of the history and the marks
        run.reads
            .iter()
            .map(|&(lo, hi)| sess.history_span(lo, hi))
            .collect()
    }
}

#[cfg(test)]
mod winkey_tests {
    use super::*;

    /// **THE CARRY IS AN IDENTITY, ASSERTED RATHER THAN ARGUED.** `window_key_carried` claims to
    /// return exactly what `window_key` returns while forwarding O(new) tokens instead of O(win).
    /// The whole justification for shipping it on by default is that bit-exactness, so it is checked
    /// against the fresh path over a GROWING window — the append-only shape `look_loop` produces —
    /// at every consult, not just the last.
    ///
    /// ⚠ This test needs a loaded model and is `#[ignore]`d for the same reason the other model tests
    /// here are: `cargo test -p bedrock --release -- --ignored winkey` with a model present.
    #[test]
    #[ignore]
    fn carried_window_key_is_the_fresh_one_at_every_consult() {
        let dir = std::env::var("SERVEFOLD_TEST_MODEL").unwrap_or_else(|_| {
            format!(
                "{}/models/qwen2.5-0.5b-instruct",
                std::env::var("HOME").unwrap()
            )
        });
        crate::serve::set_kv_cap(2048);
        let eng = Engine::load(&dir, crate::serve::Precision::Tern3, 0);
        let question: Vec<usize> = (100..118).collect();
        let spans: Vec<Vec<usize>> = (0..4)
            .map(|s| ((200 + s * 64)..(200 + s * 64 + 64)).collect())
            .collect();
        let wk: std::cell::RefCell<Option<(CpuState, usize)>> = std::cell::RefCell::new(None);
        let mut ev: Vec<usize> = Vec::new();
        for (i, sp) in std::iter::once(&Vec::new()).chain(spans.iter()).enumerate() {
            ev.extend_from_slice(sp);
            let mut win = ev.clone();
            win.extend_from_slice(&question);
            let fresh = eng.window_key(&win).expect("fresh key");
            let carried = eng
                .window_key_carried(&win, &question, &wk)
                .expect("carried key");
            assert_eq!(fresh.len(), carried.len(), "consult {i}: length");
            for (j, (a, b)) in fresh.iter().zip(&carried).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "consult {i}, dim {j}: {a} vs {b} — the carry is \
                    only sound if it is BIT-identical; a tolerance here would be the claim quietly weakening");
            }
        }
    }
}
