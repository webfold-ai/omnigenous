//! **CONSTRUCTION AND LOADING** — [`Engine::load`] (which REFUSES fatal flag combinations at
//! startup), the shared GPU contexts, the batched-prefill width policy, and the whole-sequence
//! reads a loaded checkpoint offers (`forward`, `bits_per_token`, `fold_ridge`).

use super::*;
use nous::gpu::simt::Carrier;
use std::sync::atomic::Ordering;

/// Positions per batched-prefill chunk (`SERVEFOLD_PREFILL_BATCH`, `1` or `0` = the old one-token-at-
/// a-time loop). The chunk is a memory dial, not a numerics one: the batch's logits buffer is
/// `chunk · vocab · 4` bytes (32 × 151936 × 4 ≈ 19 MB on qwen2.5-0.5b), and the win saturates once the
/// per-thread row slice is being reused enough times to leave DRAM — see `[PREFILL-2]`.
pub(crate) fn prefill_batch() -> usize {
    let v = PREFILL_BATCH.load(Ordering::Relaxed);
    if v != usize::MAX {
        return v;
    }
    let e = std::env::var("SERVEFOLD_PREFILL_BATCH")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(32);
    PREFILL_BATCH.store(e, Ordering::Relaxed);
    e
}

/// `usize::MAX` = not yet read from the environment.
static PREFILL_BATCH: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(usize::MAX);

/// The batched-prefill chunk width, for callers that must SHARE the policy rather than re-pick it.
///
/// Exists because `servefold decode` had a literal `512` for its own chunking — a number that is a
/// property of neither the model's vocab nor its hidden width, while this function is the one place
/// that trade is actually reasoned about (`chunk · vocab · 4` bytes of logits buffer). A second
/// opinion on a policy is a policy that drifts.
pub fn prefill_batch_width() -> usize {
    prefill_batch()
}

/// Set the batched-prefill chunk at runtime (`0`/`1` = the sequential loop). The equivalence gate
/// needs both settings inside ONE process to compare the two generations token for token.
pub fn set_prefill_batch(n: usize) {
    PREFILL_BATCH.store(n, Ordering::Relaxed);
}

/// `SERVEFOLD_PREFILL_HEAD_LAST` — the prefill loops' head-last dial for the qwen4 device chain:
/// default ON, a prefill asks [`crate::serve::gpu::GpuDecode::step_qwen4`] for the head at the
/// LAST prompt row only (the one row whose logits are served). `=0` turns the optimisation off
/// and every prefill row runs the head again — the A/B arm this change's proof is graded through.
/// Decode steps always run the head; the prefill loops also keep it on every row when an interior
/// row's logits have a live reader (`--recall`'s D1 margin, the vote lane, `SERVEFOLD_BETA`) —
/// the same policy the batched arm states as `interior` (generate.rs). Lives beside the prefill
/// width policy because it IS prefill policy, not a device fact.
pub fn prefill_head_last_on() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| {
        std::env::var_os("SERVEFOLD_PREFILL_HEAD_LAST")
            .map(|v| v != "0" && v != "off")
            .unwrap_or(true)
    })
}

/// Rows of the lm head actually applied (`m` of the head projection — NOT `cfg.vocab`, which can be
/// smaller than the padded head a checkpoint ships).
pub(crate) fn m_head(m: &Model) -> usize {
    m.lm.as_ref().unwrap_or(&m.embed).m
}

impl Engine {
    /// The shared GPU prefill context, built on first use and sized for `maxb` positions. `None`
    /// whenever the dial is off or the device/GPU-face is unavailable — the caller then runs the CPU
    /// arm, which is the fallback the gate compares against.
    #[cfg(feature = "gpu")]
    pub(crate) fn prefill_gpu_ctx(
        &self,
        maxb: usize,
    ) -> Option<&std::sync::Mutex<crate::serve::gpu::GpuPrefill>> {
        self.prefill_gpu
            .get_or_init(|| {
                std::env::var_os("SERVEFOLD_PREFILL_GPU")?;
                let t0 = std::time::Instant::now();
                let g = crate::serve::gpu::GpuPrefill::new(&self.model, maxb.max(32));
                if let Some(g) = &g {
                    eprintln!(
                        "[prefill-gpu] {} charts, {:.1} MB VRAM, bt={} in {:.0} ms",
                        g.n_charts(),
                        g.vram_bytes() as f64 / (1 << 20) as f64,
                        crate::serve::gpu::prefill_bt(),
                        t0.elapsed().as_secs_f64() * 1e3
                    );
                }
                g.map(std::sync::Mutex::new)
            })
            .as_ref()
    }

    /// The shared GPU-RESIDENT prefill context (`SERVEFOLD_PREFILL_STACK`), built on first use and
    /// sized for `maxb` positions. When this is `Some` it takes the chunk WHOLE — norms, quantize,
    /// RoPE, attention, SwiGLU, the four projections and the lm head — and `prefill_gpu`'s
    /// projection-only offload is not consulted for it.
    ///
    /// **[`Self::prefill_stack_ctx`] answers "does the context exist"; WHO may use it is the
    /// caller's dial.** The generate-path prefill takes it only under `SERVEFOLD_PREFILL_STACK`
    /// ([`Self::stack_for_generate`]); the walker's forwards take it only under
    /// `SERVEFOLD_WALK_GPU` (`walker.rs`). One flag must not arm the other's path, or its D3 null
    /// control stops isolating anything.
    #[cfg(feature = "gpu")]
    pub(crate) fn stack_for_generate(
        &self,
        maxb: usize,
    ) -> Option<&std::sync::Mutex<crate::serve::gpu::GpuPrefillStack>> {
        std::env::var_os("SERVEFOLD_PREFILL_STACK")?;
        self.prefill_stack_ctx(maxb)
    }

    /// The GPU-decode batched-prefill BRIDGE's view of the stack (`SERVEFOLD_GPU_PREFILL`) — the
    /// same shared context, its own dial, same rule as [`Self::stack_for_generate`]: one flag must
    /// not arm the other's path.
    #[cfg(feature = "gpu")]
    pub(crate) fn stack_for_gpu_decode(
        &self,
        maxb: usize,
    ) -> Option<&std::sync::Mutex<crate::serve::gpu::GpuPrefillStack>> {
        if !crate::serve::gpu::gpu_prefill_on() {
            return None;
        }
        self.prefill_stack_ctx(maxb)
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn prefill_stack_ctx(
        &self,
        maxb: usize,
    ) -> Option<&std::sync::Mutex<crate::serve::gpu::GpuPrefillStack>> {
        self.prefill_stack
            .get_or_init(|| {
                // `SERVEFOLD_WALK_GPU` (the walker's forwards on the resident stack) builds the same
                // context: one chart upload, shared by both consumers through the same Mutex.
                if std::env::var_os("SERVEFOLD_PREFILL_STACK").is_none()
                    && std::env::var_os("SERVEFOLD_WALK_GPU").is_none()
                    && !crate::serve::gpu::gpu_prefill_on()
                    && !crate::serve::gpu::cloze_gpu_on()
                {
                    return None;
                }
                let t0 = std::time::Instant::now();
                let g = crate::serve::gpu::GpuPrefillStack::new(&self.model, maxb.max(32));
                if let Some(g) = &g {
                    eprintln!(
                        "[prefill-stack] resident, {:.1} MB VRAM, tmax {}, bt={} in {:.0} ms",
                        g.vram_bytes() as f64 / (1 << 20) as f64,
                        g.tmax(),
                        crate::serve::gpu::prefill_bt(),
                        t0.elapsed().as_secs_f64() * 1e3
                    );
                }
                g.map(std::sync::Mutex::new)
            })
            .as_ref()
    }
}

impl Engine {
    /// Load `dir` (a safetensors checkpoint) at `prec`. `ncalib` is the calibration-token budget for
    /// the error-feedback precisions (`Tern3`, `Gptq`); ignored by the plain carriers.
    /// **REFUSE FATAL FLAG COMBINATIONS AT STARTUP.** The 40 `SERVEFOLD_*` dials are the real API
    /// and their PRODUCT is what actually runs; each was added by one session needing one knob, and
    /// nobody owned the combinations. Three of them cost this project days, all by degrading
    /// SILENTLY rather than failing:
    ///
    ///   * `LEAN`+`Q2` with an empty `Q2_KEEP` → **21.38 bits/token, past the 17.21 uniform line**.
    ///     Every speed number in a whole session was measured on a model that could not predict
    ///     text, and the argmax-vs-self gate could not see it (`[Q2-CARRIER]`).
    ///   * `WALK` without `recall` → `new_session` builds no `ColdStore` and `absorb` no-ops, so the
    ///     walker truncates to its window and reports success with an EMPTY evidence block
    ///     (`[SERVE-1]`). Forced in `server.rs` now, but the library must not permit it either.
    ///   * `LANE` without `SPECTRAL` → the lane is filtered out on `self.spectral` and the exact
    ///     n-gram key runs instead, which is the read measured to return the chat template.
    ///
    /// Refusing costs one line at startup. Not refusing cost a week of measuring the wrong thing.
    fn refuse_fatal_flags() {
        let on = |k: &str| std::env::var_os(k).is_some();
        let mut fatal: Vec<String> = Vec::new();
        if on("SERVEFOLD_LEAN") && on("SERVEFOLD_Q2") {
            let keep = std::env::var("SERVEFOLD_Q2_KEEP").unwrap_or_else(|_| "down,qkv,o".into());
            if keep.trim().is_empty() {
                fatal.push(
                    "SERVEFOLD_LEAN + SERVEFOLD_Q2 with an EMPTY SERVEFOLD_Q2_KEEP: the uniform \
                     2-bit carrier scores 21.38 bits/token against a 17.21 uniform line — it does \
                     not serve the model ([Q2-CARRIER]). Set SERVEFOLD_Q2_KEEP=down,qkv,o (3.41) \
                     or unset SERVEFOLD_Q2."
                        .into(),
                );
            }
        }
        if on("SERVEFOLD_LANE") && !on("SERVEFOLD_SPECTRAL") {
            fatal.push(
                "SERVEFOLD_LANE without SERVEFOLD_SPECTRAL=<corpus>: the spectral key is never \
                 built, `new_session` filters the lane out, and the EXACT n-gram key runs instead \
                 — the read measured returning the chat template rather than the fact ([SERVE-1])."
                    .into(),
            );
        }
        if !fatal.is_empty() {
            eprintln!("\nservefold: REFUSING TO START — fatal flag combination(s):");
            for f in &fatal {
                eprintln!("  * {f}");
            }
            eprintln!("\nSee INDEX.md (generated) for the full flag table.");
            std::process::exit(2);
        }
    }

    pub fn load(dir: &str, prec: Precision, ncalib: usize) -> Engine {
        Self::refuse_fatal_flags();
        assert!(
            !crate::serve::CountLmModel::is_dir(dir),
            "{dir} holds a countlm.seed: it is a byte count model, not a checkpoint — open it with \
`Backend::open` / `CountLmModel::load` and serve it with `serve_countlm`"
        );
        // **The detection arms below are attached to F16/Q8/Q4/Q2 ONLY.** `Precision::Tern3` — the
        // DEFAULT carrier of `gpu_decode_bench` — fell straight past them into `load_model_tern3`,
        // which reads `config.json` and the `self_attn.*` names a delta-net stack does not have. On
        // a `.gguf` that surfaced as `config.json: Os { code: 20, NotADirectory }`, a message that
        // names neither the carrier nor the architecture; on an HF hybrid DIRECTORY the config
        // parse would succeed and it would get further before failing on a missing tensor.
        //
        // There is no tern3 loader for these stacks, so the answer is a refusal by name and not a
        // fallback — the same reason `pack_src` refuses an empty face rather than serving one.
        assert!(
            !matches!(prec, Precision::Tern3)
                || !(model::is_hybrid_checkpoint(dir) || model::is_moe_checkpoint(dir)),
            "carrier `tern3` has no loader for this checkpoint: {dir} is a {} stack, and only \
F16/Q8/Q4/Q2 carry `load_model_qwen35*` / `load_model_moe`. Re-run with `--carrier q4`.",
            if model::is_hybrid_checkpoint(dir) {
                "gated-delta-net HYBRID"
            } else {
                "mixture-of-experts"
            }
        );
        let model = match prec {
            // MoE checkpoints take the same carriers through a different FFN reader. The f32
            // mirror is NOT built for them: at Qwen3-30B-A3B it would be 122 GB against 46 GB of
            // RAM, and nothing reads it — `cpu_matvec_f32_with` dispatches on the row chart, which
            // every one of these carriers fills. `embed` keeps its mirror inside the loader, since
            // its forward is a gather.
            // HYBRID (Qwen3.5/3.8) checkpoints: 3 gated-delta-net blocks to every 1 full attention.
            // Detected, not named — and taken BEFORE the MoE arm, because `qwen35moe` is both and
            // the delta-net is the half that decides the forward and the state.
            //
            // No f32 mirror, for the reason the MoE arm gives and more so: at Qwen3.8-27B it is
            // 109 GB against 62 GB of RAM, and `assert_mirror_fits` refuses the carriers that would
            // build one before a tensor is read.
            Precision::F16
            | Precision::Q8
            | Precision::Q4
            | Precision::Q2
            | Precision::AsStored
                if model::is_hybrid_checkpoint(dir) =>
            {
                // AsStored builds no carrier: the folded GGUF's own blocks are the weights. It is
                // served BY NAME — `load_model_qwen35_as_stored_gguf` requires the fold contract
                // and PQ2_0 folded tensors and refuses anything else with the file's name — and
                // the plain loaders below refuse a folded file under any other carrier (the lock,
                // PR #84, kept from both sides).
                if prec == Precision::AsStored {
                    assert!(
                        dir.ends_with(".gguf"),
                        "carrier `as-stored` serves a PrismML-folded qwen35 GGUF (prism.hadamard.*) only: {dir} is a hybrid directory, not a GGUF"
                    );
                    assert!(
                        !model::is_qwen4exp_gguf(dir),
                        "carrier `as-stored` serves a PrismML-folded qwen35 GGUF (prism.hadamard.*) only: {dir} is a qwen4exp GGUF"
                    );
                    model::load_model_qwen35_as_stored_gguf(dir)
                } else {
                    let c = match prec {
                        Precision::F16 => Carrier::F16,
                        Precision::Q8 => Carrier::Q8,
                        Precision::Q2 => Carrier::Q2,
                        _ => Carrier::Q4,
                    };
                    // Qwen4 (architecture `qwen4exp`): hyper-connections, an attention indexer
                    // and per-layer embeddings on top of the hybrid stack; its own GGUF reader.
                    if dir.ends_with(".gguf") && model::is_qwen4exp_gguf(dir) {
                        model::load_model_qwen4exp_gguf(dir, c, false)
                    } else if dir.ends_with(".gguf") {
                        model::load_model_qwen35_gguf(dir, c, false)
                    } else {
                        model::load_model_qwen35(dir, c, false)
                    }
                }
            }
            Precision::F16 | Precision::Q8 | Precision::Q4 | Precision::Q2
                if model::is_moe_checkpoint(dir) =>
            {
                let c = match prec {
                    Precision::F16 => Carrier::F16,
                    Precision::Q8 => Carrier::Q8,
                    Precision::Q2 => Carrier::Q2,
                    _ => Carrier::Q4,
                };
                model::load_model_moe(dir, c, false)
            }
            Precision::F16 => model::load_model(dir, Carrier::F16, true),
            Precision::Q8 => model::load_model(dir, Carrier::Q8, true),
            Precision::Q4 => model::load_model(dir, Carrier::Q4, true),
            Precision::Q2 => model::load_model(dir, Carrier::Q2, true),
            // SERVEFOLD_LEAN streams the tern3 pack per-tensor (drops the f32 mirror) so large models
            // fit in RAM at load — identical charts to the naive (ncalib=0) path. Ignores ncalib/gptq.
            //
            // `SERVEFOLD_PACK_CACHE=1` (unset = byte-identical pre-cache path): the packed Model is a
            // pure function of (shards, pack flags), re-derived on every start at ~4 min and a
            // 33–50 GB peak for an 8B. Cache HIT loads the stored faces directly — same bytes, no
            // F16 materialisation, so the peak collapses to roughly the pack's own size. MISS packs
            // normally and saves. `=verify` packs AND loads, byte-compares every face
            // (`pack_models_differ`), and serves the fresh pack. GPTQ (`ncalib > 0`) never caches —
            // its charts depend on calibration data, not only the shards.
            Precision::Tern3 => {
                let lean = std::env::var_os("SERVEFOLD_LEAN").is_some();
                let fresh = || {
                    if lean {
                        model::load_model_tern3_lean(dir)
                    } else {
                        model::load_model_tern3(dir, ncalib, ncalib > 0)
                    }
                };
                match model::pack_cache_mode() {
                    Some(verify) if ncalib == 0 => {
                        let fp = model::pack_fingerprint(dir, lean);
                        let path = format!("{}/tern3.pack", dir.trim_end_matches('/'));
                        let t0 = std::time::Instant::now();
                        match model::load_pack(&path, fp) {
                            Some(cached) if verify => {
                                let packed = fresh();
                                match model::pack_models_differ(&cached, &packed) {
                                    Some(d) => panic!("SERVEFOLD_PACK_CACHE=verify: cache differs from the fresh pack at {d} — refusing (stale key logic, not a stale file: the fingerprint matched)"),
                                    None => eprintln!("pack-cache: VERIFIED byte-identical to the fresh pack ({path})"),
                                }
                                packed
                            }
                            Some(cached) => {
                                eprintln!(
                                    "pack-cache: HIT {path} ({:.1} s)",
                                    t0.elapsed().as_secs_f64()
                                );
                                cached
                            }
                            None => {
                                let m = fresh();
                                let t1 = std::time::Instant::now();
                                match model::save_pack(&m, &path, fp) {
                                    Ok(()) => eprintln!("pack-cache: MISS — saved {path} ({:.1} s write)", t1.elapsed().as_secs_f64()),
                                    Err(e) => eprintln!("pack-cache: MISS and save failed ({e}) — serving the fresh pack"),
                                }
                                m
                            }
                        }
                    }
                    _ => fresh(),
                }
            }
            Precision::Gptq(n) => model::load_model_gptq(dir, Carrier::Q4, n, true),
            // The as-stored face exists only for a folded qwen35 GGUF (the hybrid arm above); on
            // anything else it is a refusal by name, never a silent carrier.
            Precision::AsStored => {
                panic!(
                    "carrier `as-stored` serves a PrismML-folded qwen35 GGUF (prism.hadamard.*) only: {dir} is not a hybrid checkpoint"
                )
            }
            // Two native-ternary checkpoint formats exist and they are NOT interchangeable, so
            // dispatch on what the file declares rather than on the flag. `load_model_ternary`
            // wants PACKED codes (U8, 4 trits/byte, per-tensor scale) — BitNet's shape. Bonsai
            // (`QLlamaForCausalLM`) ships bf16 weights whose values are literally {-1, 0, +1}
            // plus a per-ROW `.scales` tensor, and `load_model_bonsai` is the loader that applies
            // them. Sending Bonsai through the packed path drops the row scales, which is not a
            // precision loss but a scrambling: measured, even the 16-level q4 chart produced
            // "msrolhtmlhtmlhtml..." from a model that reads perfectly with its scales applied.
            Precision::Ternary => {
                let arch =
                    std::fs::read_to_string(format!("{dir}/config.json")).unwrap_or_default();
                if arch.contains("QLlama") {
                    model::load_model_bonsai(dir)
                } else {
                    model::load_model_ternary(dir)
                }
            }
        };
        // `SERVEFOLD_MEM=1` prints the resident-memory accounting (per weight face, KV, RSS, peak).
        // No-op with the var unset; the served numbers cannot move either way.
        model::mem_report(&model, "after load");
        // `SERVEFOLD_RIDGE=<ledger.rfld>` attaches the closed-form weight-side finetune. Solving is
        // one `hidden×hidden` inversion at load, then the read is O(hidden·vocab) per token.
        let adapter = std::env::var("SERVEFOLD_RIDGE").ok().map(|p| {
            let mut r = modelfold::RidgeFold::load(&p)
                .unwrap_or_else(|e| panic!("SERVEFOLD_RIDGE {p}: {e}"));
            // the READ-side dials — λ (how much the frozen base is trusted over the domain) and β
            // (the delta's gain) are properties of the read, not the fold, so one ledger serves any
            // setting without refolding.
            let envf = |k: &str, d: f32| {
                std::env::var(k)
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(d)
            };
            let (lam, beta) = (
                envf("SERVEFOLD_RIDGE_LAM", 1.0),
                envf("SERVEFOLD_RIDGE_BETA", 1.0),
            );
            r.set_dials(lam, beta);
            let a = RidgeAdapter::new(r);
            eprintln!(
                "ridge adapter: {} folded observations from {p} (λ={lam}, β={beta})",
                a.rf.count()
            );
            a
        });
        // SERVEFOLD_SPECTRAL=<corpus> builds the shared key space once. The recipe is the harness's
        // MEASURED one, not a guess: symmetric-normalized co-occurrence (the diffusion embedding
        // `margin_from_profile` needs on real text), window 8, 32 modes, 8 power iterations, then
        // Law 4's diagonal whitening and the hubness fit.
        let spectral = std::env::var("SERVEFOLD_SPECTRAL").ok().map(|path| {
            let txt = std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("SERVEFOLD_SPECTRAL {path}: {e}"));
            let tk = crate::serve::gguf::tokenizer_for(dir);
            let cut = txt
                .char_indices()
                .nth(2_000_000)
                .map_or(txt.len(), |(i, _)| i);
            let toks: Vec<u32> = tk
                .encode(&txt[..cut])
                .into_iter()
                .map(|t| t as u32)
                .collect();
            let t0 = std::time::Instant::now();
            let mut se = modelfold::SpectralEmbed::from_cooccurrence_normalized(
                &toks,
                model.cfg.vocab,
                8,
                32,
                8,
            );
            se.whiten_diag(&toks);
            se.fit_hub(2000, 10);
            eprintln!(
                "spectral key: {} tokens, dim {}, built in {:.1} s",
                toks.len(),
                se.dim,
                t0.elapsed().as_secs_f64()
            );
            std::sync::Arc::new(se)
        });
        // The GPU context is built ONCE here, not per session — see the field's note. Gated on
        // SERVEFOLD_GPU so the CPU path is untouched when it is not asked for.
        #[cfg(feature = "gpu")]
        let mut model = model;
        // ── THE AS-STORED BONSAI DEVICE CHAIN ──────────────────────────────────────────────────
        // `as-stored` + `SERVEFOLD_GPU` is the PQ2_0 device path, and it is the DeviceChain, not
        // the generic `GpuDecode` below: the chain reads the file's own 34-byte blocks through
        // apeiron's PQ2_0 gemv, its inverse-embed and its GDN host seams, while the generic
        // decode has no PQ2_0 kernel, no inverse-embed kernel and no f32 form for the GDN's two
        // small projections. One device chart of the 27B fits an 8 GiB card; two do not, so this
        // and `gpu` are mutually exclusive (see `Engine::bonsai`).
        #[cfg(feature = "gpu")]
        let bonsai = if prec == Precision::AsStored && std::env::var_os("SERVEFOLD_GPU").is_some() {
            let built = (|| {
                let b = crate::serve::bonsai::stored::AsStoredModel::load(dir)
                    .unwrap_or_else(|e| panic!("{dir}: {e}"));
                let gg =
                    crate::serve::gguf::Gguf::open(dir).unwrap_or_else(|e| panic!("{dir}: {e}"));
                let dev = nous::gpu::Gpu::new()
                    .map_err(|e| format!("SERVEFOLD_GPU: no Vulkan device: {e}"))?;
                // ── THE FIT CHECK, BEFORE THE CHART IS BUILT ──────────────────────────────
                // The chart's bytes from the file's stored-block layout against the card's
                // own heap reading, less what this context already holds, the dense face and
                // the PR 103 margin. A card that cannot hold it is refused BY NAME here;
                // without this the first allocation panics inside the chain's load.
                // the chart plus the chunk path's own windows: both are allocated by the
                // chain's load, so both are priced before it
                let need = crate::serve::bonsai::gpu::chart_device_bytes(&gg)
                    + crate::serve::bonsai::gpu::chunk_device_bytes(&b)
                    + crate::serve::bonsai::gpu::kv_carrier_bytes(
                        &b,
                        crate::serve::model::kv_cap(),
                    );
                let heap = crate::serve::gpu_pool::device_local_heap_bytes(&dev.vk);
                let holds = dev.vk.allocation_bytes();
                let margin = crate::serve::gpu_pool::pool_margin_from_env();
                if let Err(short) = crate::serve::bonsai::gpu::chart_fit(
                    heap,
                    holds,
                    crate::serve::gpu::dense_face_bytes(),
                    margin,
                    need,
                ) {
                    return Err(format!(
                        "bonsai: {short} (device-local heap {heap} B, this context holds \
{holds} B) - the chart was not built"
                    ));
                }
                crate::serve::bonsai::gpu::DeviceChain::load(b, &gg, dev)
            })();
            match built {
                Ok(ch) => {
                    eprintln!(
                        "bonsai: as-stored device chain ready ({:.1} MiB on the device, the file's \
PQ2_0 blocks as apeiron's chart)",
                        ch.device_bytes() as f64 / 1048576.0
                    );
                    Some(std::sync::Mutex::new(ch))
                }
                Err(e) => {
                    eprintln!("{e} — serving as-stored on the CPU path");
                    None
                }
            }
        } else {
            None
        };
        #[cfg(feature = "gpu")]
        let gpu = std::env::var_os("SERVEFOLD_GPU").and_then(|_| {
            if bonsai.is_some() {
                return None;
            }
            let t0 = std::time::Instant::now();
            let g = crate::serve::gpu::GpuDecode::new(&model, crate::serve::model::kv_cap() as u32);
            if g.is_some() {
                eprintln!(
                    "gpu decode context ready ({} ms, tmax {})",
                    t0.elapsed().as_millis(),
                    crate::serve::model::kv_cap()
                );
                // ── `SERVEFOLD_GPU_ONLY=1`: give back the CPU-side weight mirrors ──────────────
                // A `Proj` keeps several representations of one tensor. `words`/`dm` are what the
                // device just uploaded; `dmf`/`rowq`/`rowq2`/`qsub`/`qsup`/`cpu` are what the CPU
                // kernels stream, and on the device path NOTHING reads them again — but nothing
                // dropped them either, so they stayed resident for the life of the process.
                //
                // That is not a rounding error at long context: the 0.8B held 3.7 GiB of non-KV
                // resident set for a ~0.5 GB packed model, and the 27B held ~15.2 GiB beside its
                // 8.12 GiB of KV. Both compete for the same ~25 GB of spendable RAM as the KV
                // does, so this is context.
                //
                // Behind a flag, and the flag is a PROMISE the caller makes: the cold/spinor reads
                // and the f64 reference stream exactly what this drops, so they can no longer run.
                // `fresh_decode_state` refuses them by name rather than reading empty slices.
                if std::env::var_os("SERVEFOLD_GPU_ONLY").is_some() {
                    if model.cfg.hc > 1 {
                        // THE QWEN4 HC CHAIN'S OWN RELEASE — the dense one cannot run here (the
                        // host seams read the hc mixers' native faces, the router, the shared
                        // gate, the PLE projections and the resident experts' row charts on every
                        // token, and it would serve an FFN that reads freed weights). This sheds
                        // the device-only roles' CPU faces only — the keep list, each entry named
                        // by its seam, is `release_qwen4_device_only_faces`'s doc. The
                        // keep-shared-for-pool flag is the pool's own gate: the pool's lazy
                        // shared ride re-derives the pair's device chart from the served face
                        // at the first routed request, so the face must survive this release
                        // whenever the pool may arm.
                        let shed = crate::serve::model::release_qwen4_device_only_faces(
                            &mut model,
                            crate::serve::model::vram_pool_enabled_from_env(),
                        );
                        let total: usize = shed.iter().map(|(_, b)| b).sum();
                        eprintln!(
                            "gpu: SERVEFOLD_GPU_ONLY (qwen4 hc chain) — released {:.2} GiB of \
device-only CPU faces (cold/spinor/flat-store and the f64 reference are refused from here)",
                            total as f64 / (1u64 << 30) as f64
                        );
                        if std::env::var_os("SERVEFOLD_MEM").is_some() {
                            for (role, b) in &shed {
                                eprintln!("[gpu-only] {role:<16} {b:>10} B released");
                            }
                        }
                    } else {
                        let freed = model.release_cpu_mirrors();
                        eprintln!(
                            "gpu: SERVEFOLD_GPU_ONLY — released {:.2} GiB of CPU-side weight mirrors \
(cold/spinor and the f64 reference are refused from here)",
                            freed as f64 / (1u64 << 30) as f64
                        );
                    }
                }
            }
            g.map(std::sync::Mutex::new)
        });
        // The checkpoint's own tokenizer, recorded once for [`referent_bearing`]. Not an `Engine`
        // field: `Engine` is built by struct literal outside this file (`examples/cold_live.rs`).
        // A `.gguf` carries its tokenizer in metadata and has no sibling file, so the existence
        // check is on the MODEL path and the read goes through `tokenizer_for` — the directory arm
        // keeps its exact old behaviour (probe `<dir>/tokenizer.json`, `None` if absent).
        let has_tok = if dir.ends_with(".gguf") {
            std::path::Path::new(dir).exists()
        } else {
            std::path::Path::new(&format!("{dir}/tokenizer.json")).exists()
        };
        let _ = MODEL_TOKENIZER.set(has_tok.then(|| crate::serve::gguf::tokenizer_for(dir)));
        #[cfg(feature = "gpu")]
        return Engine {
            model,
            precision: prec,
            spectral,
            adapter,
            gpu,
            bonsai,
            prefill_gpu: std::sync::OnceLock::new(),
            prefill_stack: std::sync::OnceLock::new(),
        };
        #[cfg(not(feature = "gpu"))]
        Engine {
            model,
            precision: prec,
            spectral,
            adapter,
        }
    }

    /// Load a Qwen4 checkpoint with an explicit [`model::WfProfile`] sidecar, failing closed on
    /// hash or shape mismatch before loading weight tensors.
    pub fn load_qwen4_with_profile(
        dir: &str,
        prec: Precision,
        tier_opts: Option<model::TierOpts>,
        profile: Option<&model::WfProfile>,
    ) -> Result<Engine, String> {
        Self::refuse_fatal_flags();
        let c = match prec {
            Precision::F16 => Carrier::F16,
            Precision::Q8 => Carrier::Q8,
            Precision::Q2 => Carrier::Q2,
            Precision::Q4 => Carrier::Q4,
            other => {
                return Err(format!(
                    "load_qwen4_with_profile: unsupported precision {other:?}"
                ))
            }
        };
        let model =
            model::load_model_qwen4exp_gguf_with_profile(dir, c, false, tier_opts, profile)?;
        model::mem_report(&model, "after load");
        let _ = MODEL_TOKENIZER.set(
            std::path::Path::new(dir)
                .exists()
                .then(|| crate::serve::gguf::tokenizer_for(dir)),
        );
        #[cfg(feature = "gpu")]
        return Ok(Engine {
            model,
            precision: prec,
            spectral: None,
            adapter: None,
            gpu: None,
            bonsai: None,
            prefill_gpu: std::sync::OnceLock::new(),
            prefill_stack: std::sync::OnceLock::new(),
        });
        #[cfg(not(feature = "gpu"))]
        Ok(Engine {
            model,
            precision: prec,
            spectral: None,
            adapter: None,
        })
    }

    /// Teacher-force `toks` through Qwen4's chunked prefill path (`cpu_prefill_qwen4exp_chunked_with`)
    /// or sequential step (`chunk == 0`), returning the last token's logits.
    pub fn prefill_qwen4_chunked(
        &self,
        toks: &[usize],
        chunk: usize,
        prefill_rows: usize,
    ) -> Vec<f64> {
        let mut st = Qwen4State::new(&self.model.cfg);
        self.prefill_qwen4_chunked_state(&mut st, toks, chunk, prefill_rows)
    }

    /// [`Engine::prefill_qwen4_chunked`] over a caller-carried state: the same body, with the
    /// recurrent carry, the KV and the position kept between calls, so a driver can run the
    /// prompt one chunk at a time and measure each chunk. `st` is a state of this engine's
    /// stack; `chunk` is the delta-net composition width (`1..=CHUNK_MAX`) and `prefill_rows`
    /// the super-chunk rows (`0` = the dial's width).
    pub fn prefill_qwen4_chunked_state(
        &self,
        st: &mut Qwen4State,
        toks: &[usize],
        chunk: usize,
        prefill_rows: usize,
    ) -> Vec<f64> {
        if toks.is_empty() {
            return Vec::new();
        }
        if chunk == 0 {
            let mut out = Vec::new();
            for &t in toks {
                out = cpu_step_qwen4exp(&self.model, st, t);
            }
            return out;
        }
        set_prefill_rows(prefill_rows);
        cpu_prefill_qwen4exp_chunked_with(&self.model, st, toks, chunk)
    }

    // ── THE QWEN4EXP DEVICE CHAIN's chunked prefill (Orca item 578; feature `gpu`) ──────────────
    /// A fresh host state for the qwen4exp DEVICE chain, the device's recurrent carry cleared the
    /// way a fresh session clears it. `None` without a device context.
    #[cfg(feature = "gpu")]
    pub fn qwen4_device_host(&self) -> Option<crate::serve::gpu::Qwen4Host> {
        let g = self.gpu.as_ref()?;
        g.lock().unwrap().reset_recurrent();
        Some(crate::serve::gpu::Qwen4Host::new(&self.model.cfg))
    }

    /// Teacher-force `toks` through the qwen4exp DEVICE chain at the dial's width — the DIAL
    /// answers (`SERVEFOLD_CHUNKED_PREFILL` as a number, `auto` sized for this chain, or unset =
    /// the per-token step) — over a caller-carried host state; the last row's logits.
    #[cfg(feature = "gpu")]
    pub fn prefill_qwen4_device_state(
        &self,
        host: &mut crate::serve::gpu::Qwen4Host,
        toks: &[usize],
    ) -> Vec<f64> {
        let chunk = crate::serve::model::chunk_auto::resolve_chunked_prefill_device(&self.model);
        self.prefill_qwen4_device_chunked_state(host, toks, chunk)
    }

    /// [`Self::prefill_qwen4_device_state`] at an EXPLICIT width (`0` = the per-token step, the
    /// sequential prefill; `1..=CHUNK_MAX` = chunks of that width through
    /// `GpuDecode::step_qwen4_chunk`, the state carried chunk to chunk) — the E3a bench's arms.
    #[cfg(feature = "gpu")]
    pub fn prefill_qwen4_device_chunked_state(
        &self,
        host: &mut crate::serve::gpu::Qwen4Host,
        toks: &[usize],
        chunk: usize,
    ) -> Vec<f64> {
        if toks.is_empty() {
            return Vec::new();
        }
        let mut g = self
            .gpu
            .as_ref()
            .expect("qwen4 device prefill without a device context")
            .lock()
            .unwrap();
        let mut out: Vec<f64> = Vec::new();
        if chunk == 0 {
            for (i, &t) in toks.iter().enumerate() {
                let l = g.step_qwen4(&self.model, host, t, i + 1 == toks.len());
                if i + 1 == toks.len() {
                    out = l.iter().map(|&v| f64::from(v)).collect();
                }
            }
            return out;
        }
        let n_chunks = toks.len().div_ceil(chunk);
        for (i, sub) in toks.chunks(chunk).enumerate() {
            let l = g.step_qwen4_chunk(&self.model, host, sub, i + 1 == n_chunks);
            if i + 1 == n_chunks {
                out = l.iter().map(|&v| f64::from(v)).collect();
            }
        }
        out
    }

    /// The device chain's last `[chunk]` line — the placement per stage (Orca item 578) — for
    /// a bench row; `None` until a chunk ran or without a device context.
    #[cfg(feature = "gpu")]
    pub fn qwen4_device_last_chunk_line(&self) -> Option<String> {
        self.gpu.as_ref()?.lock().unwrap().qwen4_last_chunk_line()
    }

    /// This process's share of the card in MiB — the runtime's allocation high-water mark (Orca
    /// item 580's device receipt) — or `None` without a device context.
    #[cfg(feature = "gpu")]
    pub fn device_allocation_peak_mib(&self) -> Option<u64> {
        self.gpu.as_ref()?.lock().unwrap().allocation_peak_mib()
    }

    /// Re-arm the allocation mark at the current level (a stage boundary; item 580).
    #[cfg(feature = "gpu")]
    pub fn device_reset_allocation_peak(&self) {
        if let Some(g) = self.gpu.as_ref() {
            g.lock().unwrap().reset_allocation_peak();
        }
    }

    /// One decode step of the qwen4exp DEVICE chain over the caller-carried host state: the
    /// per-token step (`GpuDecode::step_qwen4`), the same step the session loop runs.
    #[cfg(feature = "gpu")]
    pub fn qwen4_device_step(
        &self,
        host: &mut crate::serve::gpu::Qwen4Host,
        tok: usize,
    ) -> Vec<f64> {
        let mut g = self
            .gpu
            .as_ref()
            .expect("qwen4 device step without a device context")
            .lock()
            .unwrap();
        g.step_qwen4(&self.model, host, tok, true)
            .iter()
            .map(|&v| f64::from(v))
            .collect()
    }

    /// Re-plan tiered MoE decode priorities right after prefill completes (`O(L * (E^2 + E*T))`).
    pub fn replan_after_prefill(
        &self,
        tally: &model::PrefillRequestTally,
        alpha: f64,
    ) -> Option<model::ReplanResult> {
        let mut tables: Vec<Option<&model::TierTable>> =
            Vec::with_capacity(self.model.layers.len());
        let mut states: Vec<Option<&model::LayerProfileState>> =
            Vec::with_capacity(self.model.layers.len());
        let mut bytes_vec: Vec<&[u64]> = Vec::with_capacity(self.model.layers.len());
        let mut caps_vec: Vec<[u64; 3]> = Vec::with_capacity(self.model.layers.len());
        let fallback_bytes = vec![1u64; tally.n_experts];
        let mut any_tiered = false;

        for lw in &self.model.layers {
            if let Some(t) = lw.tiers.as_ref() {
                any_tiered = true;
                tables.push(Some(t));
                states.push(t.profile.as_deref());
                bytes_vec.push(&t.bytes);
                caps_vec.push(model::tier_caps(t.device_budget, t.cpu_budget));
            } else {
                tables.push(None);
                states.push(None);
                bytes_vec.push(&fallback_bytes);
                caps_vec.push([0, u64::MAX, u64::MAX]);
            }
        }
        if !any_tiered {
            return None;
        }
        let res = model::replan_all_layers(&states, tally, &bytes_vec, &caps_vec, alpha).ok()?;
        for (l, table_opt) in tables.into_iter().enumerate() {
            if let Some(table) = table_opt {
                table.apply_decode_replan(&res.plans[l], &res.priorities[l]);
            }
        }
        Some(res)
    }

    /// Teacher-force `toks` and fold every `(final hidden, next token)` pair into a [`RidgeFold`] —
    /// the closed-form weight-side finetune's ONE pass. No gradients, no epochs; the ledger is a
    /// `(B,U)` monoid, so shards merge (`gram_stack`) and any stage subtracts exactly
    /// (`stage_removal_exact`). Runs on the BASE model (the adapter, if any, is not fed back).
    pub fn fold_ridge(&self, toks: &[usize], lam: f32, beta: f32) -> modelfold::RidgeFold {
        let c = &self.model.cfg;
        let mut rf = modelfold::RidgeFold::new(c.hidden, c.vocab, lam, beta);
        let mut st = self.new_state();
        for (pos, w) in toks.windows(2).enumerate() {
            let h = cpu_hidden(&self.model, &mut st, pos, w[0], 0);
            let x: Vec<f32> = h.iter().map(|&v| v as f32).collect();
            rf.fold(&x, w[1] as u32);
        }
        rf
    }

    /// The checkpoint's shape (layers, heads, hidden, vocab …).
    pub fn config(&self) -> &Config {
        &self.model.cfg
    }

    /// A fresh KV-cache decode state.
    pub fn new_state(&self) -> CpuState {
        CpuState::new(&self.model.cfg)
    }

    /// The mirror a GPU decode state should carry: **empty unless the batched-prefill bridge needs
    /// it**. `seed_kv` is the only reader and it is gated on the watermark, which stays 0 without
    /// `SERVEFOLD_GPU_PREFILL` — so with the bridge off this allocates nothing and the device's own
    /// KV is the only copy. See `CpuState::empty` for what that is worth (24.3 KB/token measured).
    pub fn new_gpu_mirror(&self) -> CpuState {
        #[cfg(feature = "gpu")]
        if !crate::serve::gpu::gpu_prefill_on() {
            return CpuState::empty(&self.model.cfg);
        }
        CpuState::new(&self.model.cfg)
    }

    /// Next-token logits for `tok` at `pos`, advancing the KV state.
    pub fn forward(&self, st: &mut CpuState, pos: usize, tok: usize) -> Vec<f64> {
        cpu_step(&self.model, st, pos, tok)
    }

    /// Held-out bits/token: teacher-force `toks`, average −log₂ P(next) — the model's text-compression
    /// rate, the quality metric (lower = better; the fp16 load is the floor).
    ///
    /// **Driven through [`Engine::fresh_decode_state`], not through `cpu_step`.** It used to build a
    /// bare `CpuState` and call the dense forward directly, which silently made it a DENSE-ONLY
    /// instrument: a hybrid checkpoint has a recurrent carry on 48 of its 64 blocks and a `CpuState`
    /// holds none of it, so the measurement would have read uninitialised projections and still
    /// returned a plausible number. Routing it through the same state constructor the served path
    /// uses means the quality metric grades WHAT IS SERVED, for every model the engine can load —
    /// and a new `DecodeState` variant reaches it without an edit here.
    ///
    /// The cost is that this is the served read, so `GenParams` selects it: the default is the full
    /// KV, and a caller wanting the cold or spinor read passes its own params.
    pub fn bits_per_token(&self, toks: &[usize]) -> f64 {
        self.bits_per_token_with(toks, &GenParams::default())
    }

    /// [`Engine::bits_per_token`] under explicit generation parameters — so "what does the cold tier
    /// cost in bits/token" is the same instrument with a different `GenParams`, not a second one.
    pub fn bits_per_token_with(&self, toks: &[usize], p: &GenParams) -> f64 {
        let mut st = self.fresh_decode_state(p);
        let (mut bits, mut n) = (0.0f64, 0usize);
        for (pos, w) in toks.windows(2).enumerate() {
            let logits = self.advance(&mut st, pos, w[0]);
            let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
            let z: f64 = logits.iter().map(|&l| (l as f64 - mx).exp()).sum();
            let p = (logits[w[1]] as f64 - mx).exp() / z;
            bits += -p.max(1e-12).log2();
            n += 1;
        }
        bits / n.max(1) as f64
    }
}
