//! The carrier PACK and the CPU-face gate: which stream a carrier is declared to serve on, and
//! the col-major -> row-major chart repack the AVX2 row kernels read.

use super::*;
use nous::gpu::simt::Carrier;

/// **The CPU serving face every carrier is DECLARED to dispatch on** — the one table that says
/// whether a `"f32-mirror"` reading is the design or a packer defect, checked against
/// [`Proj::cpu_face`] at the end of every [`pack_proj`] call.
///
/// Two classes, and the distinction is the one `[Q2-FIX]` had no way to make:
///
/// * **SERVING carriers** — `Q4 → "rowq"`, `Q2 → "rowq2"`. A packed row kernel streams these; the
///   product decodes on them. `f32-mirror` here is the `[Q2-FIX]` defect, a 32-bits/weight silent
///   fallback that still prints a bits/token number, and this table turns it into a pack-time panic.
/// * **REFERENCE carriers** — `F32`/`F16`/`Q8 → "f32-mirror"`. The mirror IS their serving stream by
///   design, and `f32-mirror` on them is not a defect to fix. They are the correctness references the
///   serving carriers are graded against, not decode targets.
///
/// **Why `Q8` is in the reference class, argued from the record and from measurement** (LANE I,
/// 2026-07-31; `STATE.md` OPEN #5 closed here):
///
/// 1. `AC-CARRIER`'s target is *"every quantisation level the library ships must SERVE the model —
///    bits/token inside a stated band of its own f16, on real prose."* It is a QUALITY bar, written
///    when three carriers had gone PAST uniform-over-vocab. Q8 is the tightest row on the ladder:
///    **4.8159 vs F16's 4.8091, +0.0068 bits/token**, against Q4's +0.1419 and tern3's +0.3489
///    (0.5B-instruct / c4_en / 512 tok, within-run). Q8 passes the gate as stated; there is no speed
///    clause in it.
/// 2. `f32-mirror` is not a Q8 property — **F16 shares it and is SLOWER on it**: measured the same
///    round-robin, `f16 | 4.8091 | 14.5 tok/s | 97xf32-mirror` against `q8 | 4.8159 | 16.2 tok/s |
///    97xf32-mirror`. If the census string were the defect, the ladder's reference row is equally
///    defective.
/// 3. The production basis is **ternary weights × int8 activations × int8 KV**; there is no 8-bit
///    WEIGHT rung in it. Every face that actually serves the product is ≤ 4 bits: `97xrowq` (Q4),
///    `98xrowq` (tern3), `73xrowq 24xrowq2` (the Q2 mixed recipe). A CPU Q8 row kernel has no
///    serving customer.
/// 4. Priced, it loses on both of its own axes, and both prices are measured, not guessed.
///    **BANDWIDTH** (`decode-is-bandwidth-bound`, tok/s ≈ mem_bw ÷ model_bytes): streamed
///    bits/weight is `rowq2` 3.0, `rowq` 5.0, a hypothetical `rowq8` **9.0**, the mirror 32. The law
///    predicts mirror/`rowq` = 32/5 = 6.4× and the two round-robin sweeps measured 7.7× and 5.8×, so
///    it is validated on this data — and it then puts `rowq8` at **5/9 = 0.556× of Q4** to buy
///    0.1351 bits/token. **INSTRUCTION DENSITY** (`AGENTS.md`'s rung-3-vs-4 method, `objdump` on this
///    box, the `fe5f95d` counting rule): ours `row_dot_q2sb_avx2` 43/256 = **0.1680**, ggml
///    `ggml_vec_dot_tq2_0_q8_K` 44/256 = 0.1719, ours `row_dot_q4_avx2` 40/128 = **0.3125**, ours
///    `row_dot_q2_avx2` 24/64 = **0.3750**, ggml `ggml_vec_dot_q4_K_q8_K` 97/256 = 0.3789, **ggml
///    `ggml_vec_dot_q8_0_q8_0` 17/32 = 0.5312**, ggml `ggml_vec_dot_q4_0_q8_0` 22/32 = 0.6875. The
///    reference implementation's own best x86 8-bit weight dot — using VNNI `vpdpbusd`, which none of
///    our kernels have — is **1.70× worse than our `row_dot_q4_avx2`**, and structurally so: an ymm
///    holds 32 int8 codes, so an 8-bit block yields 32 MACs per weight load where q4 yields 128 and
///    tq2_0 yields 256, while the ~11-instruction per-block epilogue is the same. **8 bits/weight is
///    the worst instruction-density point on this ISA.**
/// 5. A row chart is ADDITIVE, not a replacement: `rowq` joined `words`/`dm`/`dmf` rather than
///    displacing them, and measured, Q4's chart is **2716.8 MB** against Q8's **2655.0 MB** — the
///    carrier that HAS the row kernel carries more bytes. `rowq8` would add ≈ 1.0 B/weight to Q8.
///
/// ⇒ **Q8 is a reference carrier on the CPU. The correct action was subtraction — name the class,
/// gate it, and do not build the kernel** (`ROADMAP.md` §3: *find the face that already does it*).
///
/// Adding a `Carrier` variant forces a line here, which is the point: the classification cannot be
/// left implicit again.
///
/// ## `Carrier::F32` DOES NOT REACH THE GPU DECODE PATH, and the boundary is four lines deep
///
/// Stated here rather than discovered again, because the shader arm exists and reads as if it
/// served (`VERF-6`: module, line, reason). Verified 2026-08-16, and the first of the four was run,
/// not read — `gpu_decode_bench --carrier f16` on qwen2.5-0.5b prints the refusal below:
///
/// 1. `gpu.rs::carrier_of` requires a non-empty `dm`, so it returns `None` for F32 (and F16), and
///    `GpuDecode::new` refuses: *"decode needs a (words, dm) DP4A chart … Refusing rather than
///    emitting zeros at a record tok/s"*. `GpuPrefill::new` skips such a projection; the stack
///    prefill `?`s out.
/// 2. `gpu.rs::make_gemv`'s non-chart arm hardcodes `gemv_bytes(…, Carrier::F16)` — its `carrier`
///    argument is read only by `is_chart()` and `chart_bytes` — so an F32 face bound there would be
///    decoded by `UnpackHalf2x16` regardless.
/// 3. `serve::Precision` has no `F32` variant at all, so no `--carrier` string and no `Engine::load`
///    can ask for one.
/// 4. `gemv_module`'s F32 arm (`modelfold/src/simt/gemv.rs`) is real and byte-pinned by
///    `gemv_digest`, but every instantiation is the split-K **stage-2** reduce over `s·m` f32
///    partials against a ones-vector — a kernel argument, not a weight carrier.
///
/// **This is a boundary to name, not to force.** Decode is bandwidth-bound (tok/s ≈ mem_bw ÷
/// model_bytes), and an F32 weight stream is 32 bits/weight against `rowq`'s 5.0 and `rowq2s`'s
/// 2.0625 — 6.4× the bytes of the carrier the product actually serves, to buy a precision the CPU
/// mirror already provides as the reference. The same subtraction argument that kept `rowq8` from
/// being built applies a fortiori.
pub fn declared_cpu_face(c: Carrier) -> &'static str {
    match c {
        Carrier::F32 | Carrier::F16 | Carrier::Q8 => "f32-mirror",
        Carrier::Q4 => "rowq",
        // Q5/Q6 are apeiron's two-plane chart carriers: the serving crate packs NO chart for
        // them (their tensors serve from the native face), so the declared CPU face is `rown` —
        // a pack that claimed one would fail the gate below by name.
        Carrier::Q5 | Carrier::Q6 | Carrier::IQ4_XS | Carrier::IQ4_NL => "rown",
        // The DECLARATION follows the routing, or the gate below fires on a correct pack:
        // `Proj::cpu_face` reports `rowq2s` ahead of `rowq2`, so under `SERVEFOLD_Q2SB` a Q2 pack
        // legitimately serves on the superblock face and a fixed "rowq2" here would call it a
        // defect. `q2sb_fits(k)` cannot be consulted here — this table does not see `k` — so a width
        // that is not a multiple of 128 makes `tern3_pack_q2sb_naive` fall back to the per-32 chart
        // and `pack_src`'s gate then PANICS, naming both faces. That is the intended outcome: the
        // alternative is serving a 3.0 bpw chart while the dial and every byte count say 2.0625.
        // Every width of the models served today is a multiple of 128 (Qwen3.8-27B: 5120, 17408).
        Carrier::Q2 => {
            if q2sb_enabled() {
                "rowq2s"
            } else {
                "rowq2"
            }
        }
        // **Q3 is a GPU-ONLY carrier for now.** Its two-plane chart has no AVX2 row face, so it
        // declares the 4-bit one: `pack_proj_q3` builds `rowq` from the SAME codes it planes, at
        // 4 bits where the device reads 3. That costs host RAM on a load that keeps the CPU face
        // and nothing on a `SERVEFOLD_GPU_FACE` load, which sheds it. Declaring "rowq2" instead
        // would make `pack_src`'s face gate pass on a Proj the CPU matvec would misread.
        Carrier::Q3 => "rowq",
        // The carriers apeiron main added after the pinned v0.5.0 tag (the Q5_K superblock, the
        // IQ ladders): this crate packs NO chart for them, so they declare the native face.
        // A wildcard rather than a list because the tag this branch builds against does not
        // have the variants at all - an enumerated arm would not compile there.
        _ => "rown",
    }
}

/// **The exact bytes a carrier's CPU face must occupy at `(m, k)`** — `None` where this table does
/// not pin the geometry.
///
/// [`declared_cpu_face`] gates WHICH face is populated. It cannot catch a path that fills the right
/// face with the wrong metadata, and one did: the two-level scale pair (`qsub`/`qsup`, 0.5
/// bits/weight) was emitted only by `q4_row_chart_direct`, which is guarded by
/// `!gpu_face_wanted()`. Every load that also built the GPU chart produced a perfectly valid `rowq`
/// face carrying `dfr`/`lofr` at 1.0 bits/weight instead — **5.0 bits/weight where every record
/// said 4.5** — and nothing in the pack said a word. It took a per-role manifest to see it.
///
/// So the companion gate is on BYTES, and it is exact rather than approximate: two scale faces for
/// one carrier is a contradiction, not a tolerance.
pub fn declared_served_bytes(c: Carrier, m: usize, k: usize) -> Option<usize> {
    let blocks = k / 32;
    // the two-level pair when the dial is on, else two f16 per 32-block
    let scales = if q4_sub8_enabled() {
        m * blocks * 2 + m * 2 * 2
    } else {
        m * blocks * 2 * 2
    };
    match c {
        Carrier::Q4 => Some(m * k / 2 + scales),
        // the superblock face has its own geometry (`dsb`, per 256) and is not pinned here
        Carrier::Q2 if !q2sb_enabled() => Some(m * k / 4 + scales),
        Carrier::F16 => Some(m * k * 2),
        _ => None,
    }
}

/// **The packer's SOURCE face** — the two ways weights arrive on disk, behind one row read.
///
/// `Bf16` is the CHECKPOINT face: safetensors store bf16, so [`pack_proj`] has taken `&[&[u16]]`
/// since the first carrier and every loader spoke it. `F32` is everything else — a dequantised GGUF
/// block, a NumPy export, a trainer checkpoint. Until this existed those callers had to round to
/// bf16 first, which is **7 explicit mantissa bits where a dequantised `Q8_0` value carries ~17**:
/// a lossy step BEFORE the carrier does its own work, on top of the source quantisation.
/// `load_model_qwen35_gguf` did exactly that and its comment said so.
///
/// Rows are widened into a per-row f32 buffer, so every pack loop below sees ONE type and the
/// source branch is per **row**, not per weight — the packer has one body, not two.
#[derive(Clone, Copy)]
pub enum Src<'a> {
    /// bf16 halves, row-major, as a safetensors tensor stores them.
    Bf16(&'a [&'a [u16]]),
    /// f32, row-major — a dequantised block, an export, a checkpoint.
    F32(&'a [&'a [f32]]),
}

impl Src<'_> {
    /// Concatenated PARTS (`qkv` is packed from three tensors, `gateup` from two).
    fn parts(&self) -> usize {
        match self {
            Src::Bf16(r) => r.len(),
            Src::F32(r) => r.len(),
        }
    }
    fn part_len(&self, p: usize) -> usize {
        match self {
            Src::Bf16(r) => r[p].len(),
            Src::F32(r) => r[p].len(),
        }
    }
    /// Total rows at width `k` — the packed tensor's `m`.
    fn rows(&self, k: usize) -> usize {
        (0..self.parts()).map(|p| self.part_len(p) / k).sum()
    }
    /// Widen row `r` of part `p` into `out` (`out.len() == k`).
    fn row_into(&self, p: usize, r: usize, k: usize, out: &mut [f32]) {
        match self {
            Src::Bf16(s) => {
                for (o, &h) in out.iter_mut().zip(&s[p][r * k..(r + 1) * k]) {
                    *o = bf16_to_f32(h);
                }
            }
            Src::F32(s) => out.copy_from_slice(&s[p][r * k..(r + 1) * k]),
        }
    }
    /// Every value in source order — the whole-tensor face the Q2 packer and the F32 carrier read.
    fn all(&self) -> Vec<f32> {
        match self {
            Src::Bf16(s) => s
                .iter()
                .flat_map(|r| r.iter().map(|&h| bf16_to_f32(h)))
                .collect(),
            Src::F32(s) => s.iter().flat_map(|r| r.iter().copied()).collect(),
        }
    }
}

/// Pack a row-major bf16 [m,k] tensor for the chosen carrier. f16 → col-major words; q4/q2 →
/// the DP4A k-packed chart (per-(block,row) absmax affine along k) + f16-packed (d, lo). The CPU
/// mirror (when `mirror`) is the exact dequant the GPU decodes.
/// Decode f16-packed (d, lo) chart words to interleaved f32 pairs (`[d0, lo0, d1, lo1, …]`).
pub(crate) fn dmf_of(dm: &[u32]) -> Vec<f32> {
    let mut out = vec![0f32; dm.len() * 2];
    for (i, &w) in dm.iter().enumerate() {
        out[2 * i] = f16_to_f32((w & 0xffff) as u16);
        out[2 * i + 1] = f16_to_f32((w >> 16) as u16);
    }
    out
}

/// Build the row-major CPU chart (`rowq`, `dfr`, `lofr`) from a **Q4** col-major chart.
///
/// ⚠ The `carrier` argument is not decoration. This guard used to be a bare length test
/// `words.len() != m*k/8` that returned three empty vectors, and an empty `rowq` is INDISTINGUISHABLE
/// downstream from "this carrier has no row kernel": `cpu_matvec_f32_with` falls through to the f32
/// mirror and prints a number either way. `Carrier::Q2` packs 16 codes/u32, so it failed the test
/// silently and served its mirror at **20.7261 bits/token** (`[Q2-FIX]`). Naming the carrier makes
/// "Q4 with the wrong length" a PANIC and "not Q4" an explicit, single, documented return.
pub(crate) fn row_chart_of(
    carrier: Carrier,
    words: &[u32],
    dm: &[u32],
    m: usize,
    k: usize,
) -> (Vec<u8>, Vec<u16>, Vec<u16>) {
    if carrier != Carrier::Q4 {
        // Q8 (4 codes/u32) has no row kernel — `row_dot_q4_avx2`/`row_dot_q2_avx2` are the only two —
        // so it serves on the f32 mirror BY CONSTRUCTION, not by a failed check. Q2 never reaches here.
        // LANE I adjudicated whether that construction is a defect: it is NOT. `Carrier::Q8` is a
        // REFERENCE carrier on the CPU (`declared_cpu_face`), which is why `pack_proj`'s gate accepts
        // `f32-mirror` for it and panics on it for Q4/Q2. Short form of the argument: 8 bits/weight is
        // the worst point on both of this kernel's axes — 9.0 streamed bits/weight against `rowq`'s
        // 5.0, and ggml's own VNNI `ggml_vec_dot_q8_0_q8_0` at 17/32 = 0.5312 instr/MAC against this
        // function's `row_dot_q4_avx2` at 40/128 = 0.3125 (both `objdump`ed on this box) — to buy
        // 0.1351 bits/token over Q4. Do not add a third row kernel here.
        return (vec![], vec![], vec![]);
    }
    assert!(
        words.len() == m * k / 8 && k.is_multiple_of(32),
        "Q4 chart is {} words, expected m·k/8 = {} (k={k})",
        words.len(),
        m * k / 8
    );
    let blocks = k / 32;
    let mut rowq = vec![0u8; m * k / 2];
    // store the f16 scale bits directly (they are already f16 in `dm`) — no widen, half the bytes.
    let (mut dfr, mut lofr) = (vec![0u16; m * blocks], vec![0u16; m * blocks]);
    for rr in 0..m {
        for b in 0..blocks {
            let w = dm[b * m + rr];
            dfr[rr * blocks + b] = (w & 0xffff) as u16;
            lofr[rr * blocks + b] = (w >> 16) as u16;
            for j in 0..16 {
                let get = |kk: usize| ((words[(kk / 8) * m + rr] >> ((kk % 8) * 4)) & 0xF) as u8;
                rowq[rr * (k / 2) + b * 16 + j] = get(b * 32 + j) | (get(b * 32 + 16 + j) << 4);
            }
        }
    }
    (rowq, dfr, lofr)
}

/// Pack for `carrier`, then GATE the result against [`declared_cpu_face`] — one check on every
/// return path, replacing the `Carrier::Q2`-only assert `[Q2-FIX]` left behind. The class it closes
/// is *"a packer emitted a chart no CPU kernel reads and the run printed a bits/token number
/// anyway"*: that is now a pack-time panic for a SERVING carrier, and a declared, documented
/// classification for a REFERENCE one. It is a guard, not a code path — nothing it does changes a
/// value, so the ladder is bit-identical with it in (verified: F16 4.8091 · Q8 4.8159 · Q4 4.9510 ·
/// tern3 5.1580 · Q2 6.2697, same faces, before and after).
pub fn pack_proj(carrier: Carrier, rows: &[&[u16]], k: usize, mirror: bool) -> Proj {
    pack_src(carrier, Src::Bf16(rows), k, mirror)
}

/// **[`pack_proj`] from an f32 source** — the entry point every non-safetensors loader needs.
///
/// Same carriers, same gates, same bytes out; the only difference is that the values arrive with
/// their full f32 mantissa instead of having been rounded to bf16 first. `Src`'s doc has the
/// argument; the measurement is `results/qwen35-f32-carrier.md` (GGUF Q8_0 → fold, worst
/// correlation against llama.cpp 0.99954 through bf16, 0.99981 through this).
pub fn pack_proj_f32(carrier: Carrier, rows: &[&[f32]], k: usize, mirror: bool) -> Proj {
    pack_src(carrier, Src::F32(rows), k, mirror)
}

/// **Fold a per-32 `(dfr, lofr)` scale pair into the two-level `(qsub, qsup)` face, in place.**
///
/// The two-level face was emitted in ONE place — `q4_row_chart_direct`, the fused row-chart path —
/// and that path is guarded by `!gpu_face_wanted()`. So every load that also builds the GPU chart,
/// which is every GPU serving run, silently fell back to two f16 per 32-block: **5.0 bits/weight
/// where the record said 4.5**. The 12.37 GB figure for Qwen3.8-27B was measured on a CPU-only load
/// and does not describe what a `SERVEFOLD_GPU_FACE=1` load holds. `served_manifest` found this by
/// printing bits/weight per role instead of one total.
///
/// Applied as a POST-PASS rather than by duplicating the emission: the codes are already chosen
/// against the exact `(d, lo)`, so re-deriving the pair rounds each scale to 8 bits after the fact
/// and biases every weight by up to ~1/510. That is exactly the cost `q2_chart` already documents
/// and measures at +0.27 %, and it is cheaper than a second copy of the quantiser.
pub(crate) fn fold_scales_two_level(p: &mut Proj) {
    if p.dfr.is_empty() || !p.qsub.is_empty() || p.m == 0 {
        return;
    }
    let blocks = p.dfr.len() / p.m;
    if blocks == 0 || p.lofr.len() != p.dfr.len() {
        return;
    }
    let mut qsub = vec![0u8; p.m * blocks * 2];
    let mut qsup = vec![0u16; p.m * 2];
    // Row-parallel, like every other pass in this packer. Row `r` owns `qsub[r·blocks·2 ..]` and
    // `qsup[r·2 ..]` and reads only its own `dfr`/`lofr` slice, so the rows are disjoint and
    // `par_chunks_mut` needs no unsafe. Left serial, this was ~10% CPU on a 32-core box during a
    // thirteen-minute 27B load — a post-pass that undoes the packer's own parallelism.
    use rayon::prelude::*;
    qsub.par_chunks_mut(blocks * 2)
        .zip(qsup.par_chunks_mut(2))
        .enumerate()
        .for_each(|(r, (qs, sup))| {
            let (d, lo) = (
                &p.dfr[r * blocks..(r + 1) * blocks],
                &p.lofr[r * blocks..(r + 1) * blocks],
            );
            let dmax = d.iter().fold(0f32, |a, &h| a.max(f16_to_f32(h).abs()));
            let lomax = lo.iter().fold(0f32, |a, &h| a.max(f16_to_f32(h).abs()));
            // the super-pair is stored f16 and READ BACK f16 by `decode_scales_row`, so it is
            // rounded here too — quantising against a value the kernel will not see is how a
            // scale face drifts
            let dsup = f16_to_f32(f32_to_f16(dmax / 255.0)).max(f32::MIN_POSITIVE);
            let losup = f16_to_f32(f32_to_f16(lomax / 127.0)).max(f32::MIN_POSITIVE);
            for b in 0..blocks {
                qs[b * 2] = (f16_to_f32(d[b]) / dsup).round().clamp(0.0, 255.0) as u8;
                qs[b * 2 + 1] =
                    ((f16_to_f32(lo[b]) / losup).round().clamp(-127.0, 127.0) as i8) as u8;
            }
            sup[0] = f32_to_f16(dsup);
            sup[1] = f32_to_f16(losup);
        });
    p.qsub = qsub;
    p.qsup = qsup;
    // `decode_scales_row` prefers `qsub`/`qsup` when present, so leaving these would be dead weight
    // counted by `served_bytes` — the 0.5 bits/weight saving IS the clearing.
    p.dfr = Vec::new();
    p.lofr = Vec::new();
}

fn pack_src(carrier: Carrier, src: Src, k: usize, mirror: bool) -> Proj {
    let mut p = pack_proj_for(carrier, src, k, mirror);
    if q4_sub8_enabled() && carrier == Carrier::Q4 && !p.rowq.is_empty() {
        fold_scales_two_level(&mut p);
    }
    let p = p;
    assert_eq!(
        p.cpu_face(),
        declared_cpu_face(carrier),
        "carrier {} packed a chart the CPU dispatches on as `{}`, but its declared serving face is `{}` — see `declared_cpu_face`",
        carrier.name(),
        p.cpu_face(),
        declared_cpu_face(carrier)
    );
    // **An EMPTY face passes the name check.** `Proj::cpu_face` returns "f32-mirror" when every
    // other face is empty — including when the mirror itself is empty — so a Proj carrying NOTHING
    // matches the declaration for F32/F16/Q8 and packs "successfully". What that produces is not a
    // wrong answer, it is `range start index 524288 out of range for slice of length 0` from inside
    // the matvec, on a worker thread, with no carrier named: the Q8 hybrid load did exactly this.
    // The pack is where the carrier is still in scope, so the refusal belongs here.
    assert!(
        p.served_bytes() > 0,
        "carrier {} packed ZERO bytes at ({}x{}) — its declared face `{}` is empty, which the face \
check cannot see because an empty Proj reports `f32-mirror`. Refusing here rather than panicking \
inside a matvec with no carrier in scope.",
        carrier.name(),
        p.m,
        p.k,
        declared_cpu_face(carrier)
    );
    if let Some(want) = declared_served_bytes(carrier, p.m, p.k) {
        assert_eq!(
            p.served_bytes(),
            want,
            "carrier {} packed {} bytes at ({}x{}) where its declared face is {want} — the face is \
right and its SCALE metadata is not (see `declared_served_bytes`). Two scale faces for one carrier \
is a contradiction, not a tolerance: one of them is 0.5 bits/weight cheaper and nothing downstream \
can tell which it got.",
            carrier.name(),
            p.served_bytes(),
            p.m,
            p.k
        );
    }
    if let Some((face, i, v)) = first_nonfinite(&p, carrier) {
        panic!(
            "carrier {} packed a NON-FINITE value into `{face}` at index {i} ({v}) — \
the pack is corrupt, not merely inaccurate; see `first_nonfinite`",
            carrier.name()
        );
    }
    p
}

/// **Is every FLOAT this pack emitted finite?** — the gate `declared_cpu_face` could not make.
///
/// That table checks WHICH face is populated and at what length. `Carrier::F32` passed it while
/// **254 279 680 of 254 279 680** embedding values were NaN (`054ef9b`): `cpu` was the right face,
/// the right length, and entirely non-finite, and the forward then produced NaN logits rather than
/// failing. Downstream every consumer is NaN-tolerant in the worst way — `f64::min` returns the
/// non-NaN operand, so the sweep harness reported a PERFECT 1.00000 correlation for a carrier
/// emitting nothing but NaN.
///
/// So the gate belongs at the pack, where it is one linear scan of buffers just written, the fault
/// is one carrier away from its cause, and the message names the face instead of a bits/token
/// number moving somewhere downstream. Non-finiteness is tested on the BITS (`f16` exponent all
/// ones, `f32` likewise), so it costs a load and a mask per value and needs no widen.
///
/// Integer-code faces (`rowq`, `rowq2`, `rowq2s`, and a chart carrier's `words`) carry no float and
/// are not scanned — their scales, which do, are `dfr`/`lofr`/`dsb`/`dm`/`dmf` and are.
pub fn first_nonfinite(p: &Proj, carrier: Carrier) -> Option<(&'static str, usize, f32)> {
    let bad16 = |v: &[u16]| v.iter().position(|&h| h & 0x7c00 == 0x7c00);
    let bad32 = |v: &[f32]| v.iter().position(|x| !x.is_finite());
    if let Some(i) = bad32(&p.cpu) {
        return Some(("cpu", i, p.cpu[i]));
    }
    if let Some(i) = bad32(&p.dmf) {
        return Some(("dmf", i, p.dmf[i]));
    }
    for (name, f) in [
        ("dfr", &p.dfr),
        ("lofr", &p.lofr),
        ("dsb", &p.dsb),
        ("rowh", &p.rowh),
    ] {
        if let Some(i) = bad16(f) {
            return Some((name, i, f16_to_f32(f[i])));
        }
    }
    // the chart's (d, lo) pair, two f16 per word
    if let Some(i) =
        p.dm.iter()
            .position(|&w| w & 0x7c00 == 0x7c00 || (w >> 16) & 0x7c00 == 0x7c00)
    {
        return Some(("dm", i, f16_to_f32((p.dm[i] & 0xffff) as u16)));
    }
    match carrier {
        // the F32 carrier's GPU face IS the weights
        Carrier::F32 => p
            .words
            .iter()
            .position(|&w| !f32::from_bits(w).is_finite())
            .map(|i| ("words", i, f32::from_bits(p.words[i]))),
        // f16 pairs
        Carrier::F16 => p
            .words
            .iter()
            .position(|&w| w & 0x7c00 == 0x7c00 || (w >> 16) & 0x7c00 == 0x7c00)
            .map(|i| ("words", i, f16_to_f32((p.words[i] & 0xffff) as u16))),
        Carrier::Q8
        | Carrier::Q4
        | Carrier::Q2
        | Carrier::Q3
        | Carrier::Q5
        | Carrier::Q6
        | Carrier::IQ4_XS
        | Carrier::IQ4_NL => None,
        // no chart is packed here for the carriers apeiron main added after v0.5.0: nothing
        // this crate produces could carry a bad word of them
        _ => None,
    }
}

/// **The Q4 row chart, emitted directly from the source rows** — the fusion of `pack_proj_for`'s
/// col-major chart pass and [`row_chart_of`]'s transposing repack, for the case where the col-major
/// face has no consumer. See the call site for why that case is the common one and what it costs.
///
/// Row-major out means row `rr` owns `rowq[rr·k/2 ..]`, `dfr[rr·blocks ..]` and `lofr[rr·blocks ..]`
/// and touches nothing else, so the rows are ORDER-FREE and `par_chunks_mut` hands each thread a
/// disjoint borrow — the parallelism is a consequence of fixing the layout, not a separate change.
///
/// Mirror packs are excluded at the call site: reconstructing `cpu` would add a fourth per-row
/// output to zip and the mirror carriers are references, not the 27 B serving path.
pub(crate) fn q4_row_chart_direct(src: Src, m: usize, k: usize) -> Proj {
    use rayon::prelude::*;
    assert!(k.is_multiple_of(32), "chart carriers need k % 32 == 0");
    let blocks = k / 32;
    let levels = Carrier::Q4.qmask() as f32;

    // global row -> (part, row within part): `qkv` is packed from three tensors and `gateup` from
    // two, so the flat row index rayon splits on is not the source's own.
    let mut owner: Vec<(usize, usize)> = Vec::with_capacity(m);
    for pi in 0..src.parts() {
        for r in 0..src.part_len(pi) / k {
            owner.push((pi, r));
        }
    }
    assert_eq!(
        owner.len(),
        m,
        "row map disagrees with the packed row count"
    );

    // ── THE TWO-LEVEL FACE ──────────────────────────────────────────────────────────────────────
    // 8-bit sub-scales against a per-ROW f16 super-pair instead of two f16 per 32-block: 0.5
    // bits/weight of metadata against 1.0, so the chart streams 4.5 bits/weight where it streamed
    // 5.0. `block_q4_K` reaches the same 4.5 with SIX-bit sub-scales because its super-pair is per
    // 256; a per-row super-pair costs 4 bytes against k/2 code bytes and buys two more bits.
    //
    // The row is walked TWICE — once for the maxima that set the super-scales, once to quantise
    // against them. That is the price of the second level, and it is a pack-time cost only.
    if q4_sub8_enabled() {
        let mut rowq = vec![0u8; m * k / 2];
        let mut qsub = vec![0u8; m * blocks * 2];
        let mut qsup = vec![0u16; m * 2];
        rowq.par_chunks_mut(k / 2)
            .zip(qsub.par_chunks_mut(blocks * 2))
            .zip(qsup.par_chunks_mut(2))
            .enumerate()
            .for_each_init(
                || vec![0f32; k],
                |row, (rr, ((rq, qs), sup))| {
                    let (pi, r) = owner[rr];
                    src.row_into(pi, r, k, row);
                    let (mut dmax, mut lomax) = (0f32, 0f32);
                    for b in 0..blocks {
                        let vals = &row[b * 32..b * 32 + 32];
                        let lo = vals.iter().copied().fold(f32::INFINITY, f32::min);
                        let hi = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        dmax = dmax.max(if hi > lo { (hi - lo) / levels } else { 1.0 });
                        lomax = lomax.max(lo.abs());
                    }
                    // The supers are STORED f16, so sub-values snap to the grid the kernel
                    // reconstructs from — quantise against the rounded value or pack and serve
                    // disagree by exactly that rounding.
                    let dsup = f16_to_f32(f32_to_f16(dmax / 255.0)).max(f32::MIN_POSITIVE);
                    let losup = f16_to_f32(f32_to_f16(lomax / 127.0)).max(f32::MIN_POSITIVE);
                    sup[0] = f32_to_f16(dsup);
                    sup[1] = f32_to_f16(losup);
                    for b in 0..blocks {
                        let vals = &row[b * 32..b * 32 + 32];
                        let lo = vals.iter().copied().fold(f32::INFINITY, f32::min);
                        let hi = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let d = if hi > lo { (hi - lo) / levels } else { 1.0 };
                        // `d` is a magnitude and never 0 (a flat block still needs a unit step);
                        // `lo` is signed.
                        let d8 = (d / dsup).round().clamp(1.0, 255.0) as u8;
                        let l8 = (lo / losup).round().clamp(-127.0, 127.0) as i8;
                        qs[b * 2] = d8;
                        qs[b * 2 + 1] = l8 as u8;
                        // The CODE quantises against the RECONSTRUCTED pair, unlike the f16 path
                        // which uses the unrounded one: the kernel's value is `d8·dsup`, and
                        // quantising against anything else biases every code by the sub-scale's
                        // own rounding.
                        let (dq, lq) = (d8 as f32 * dsup, l8 as f32 * losup);
                        let code =
                            |v: f32| (((v - lq) / dq).round() as i64).clamp(0, levels as i64) as u8;
                        for j in 0..16 {
                            rq[b * 16 + j] = code(vals[j]) | (code(vals[16 + j]) << 4);
                        }
                    }
                },
            );
        return Proj {
            cb: Vec::new(),
            cbc: Vec::new(),
            cbs: Vec::new(),
            cbs32: Vec::new(),
            words: vec![],
            dm: vec![],
            dmf: vec![],
            rowq,
            rowq2: vec![],
            rowq2s: vec![],
            dsb: vec![],
            qsub,
            qsup,
            rowh: vec![],
            dfr: vec![],
            lofr: vec![],
            cpu: vec![],
            m,
            k,
            rown: vec![],
            rown_ty: 0,
            planes: vec![],
            pq2: None,
        };
    }

    let mut rowq = vec![0u8; m * k / 2];
    let mut dfr = vec![0u16; m * blocks];
    let mut lofr = vec![0u16; m * blocks];

    rowq.par_chunks_mut(k / 2)
        .zip(dfr.par_chunks_mut(blocks))
        .zip(lofr.par_chunks_mut(blocks))
        .enumerate()
        .for_each_init(
            || vec![0f32; k],
            |row, (rr, ((rq, df), lf))| {
                let (pi, r) = owner[rr];
                src.row_into(pi, r, k, row);
                // ── SUB8: the 0.5 bits/weight our chart spends and llama.cpp's does not ──────────
                // Our per-32 metadata is an f16 `d` AND an f16 `lo` = 4 bytes per 32 weights = 1.0
                // bit/weight, so a "4-bit" chart streams 5.0. `block_q4_K` spends 16 bytes per 256
                // where we spend 32 — 6-bit scales and mins under an f16 super-pair — and lands at
                // 4.5. The gap is ENTIRELY metadata; the codes are identical 4-bit values.
                //
                // This dial simulates the fix WITHOUT the kernel: round `d` and `lo` through an
                // 8-bit grid relative to the ROW's maxima, exactly as an 8-bit sub-scale under a
                // per-row f16 super-scale would, and keep storing the result in the existing f16
                // fields. Bytes do not move here — QUALITY does, and quality is the thing that has
                // to be proven before a layout and a kernel are written for it.
                //
                // 8 bits per sub-scale against Q4_K's 6 is the point: a per-ROW super-scale
                // amortizes to nothing over k=5120, so the same 4.5 bits/weight buys 8-bit
                // sub-scales where their per-256 super-block only affords 6.
                let sub8 = q4_sub8_enabled();
                let (mut dmax, mut lomax) = (0f32, 0f32);
                if sub8 {
                    for b in 0..blocks {
                        let vals = &row[b * 32..b * 32 + 32];
                        let lo = vals.iter().copied().fold(f32::INFINITY, f32::min);
                        let hi = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let d = if hi > lo { (hi - lo) / levels } else { 1.0 };
                        dmax = dmax.max(d);
                        lomax = lomax.max(lo.abs());
                    }
                }
                // The super-scales are themselves f16 (that is what a real chart would store), so
                // the grid a sub-value snaps to is the one the kernel would reconstruct from.
                let dsup = f16_to_f32(f32_to_f16(dmax / 255.0)).max(f32::MIN_POSITIVE);
                let losup = f16_to_f32(f32_to_f16(lomax / 127.0)).max(f32::MIN_POSITIVE);
                for b in 0..blocks {
                    let vals = &row[b * 32..b * 32 + 32];
                    let lo = vals.iter().copied().fold(f32::INFINITY, f32::min);
                    let hi = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let d = if hi > lo { (hi - lo) / levels } else { 1.0 };
                    // u8 magnitude for `d` (always >= 0), i8 for `lo` (signed)
                    let (d, lo) = if sub8 {
                        (
                            ((d / dsup).round().clamp(1.0, 255.0)) * dsup,
                            ((lo / losup).round().clamp(-127.0, 127.0)) * losup,
                        )
                    } else {
                        (d, lo)
                    };
                    let d16 = f16_to_f32(f32_to_f16(d));
                    let d16 = if d16 == 0.0 { 1.0 } else { d16 };
                    let lo16 = f16_to_f32(f32_to_f16(lo));
                    df[b] = f32_to_f16(d16);
                    lf[b] = f32_to_f16(lo16);
                    // the CODE quantises against the unrounded (lo, d) — as the two-pass path does
                    let code =
                        |v: f32| (((v - lo) / d).round() as i64).clamp(0, levels as i64) as u8;
                    for j in 0..16 {
                        rq[b * 16 + j] = code(vals[j]) | (code(vals[16 + j]) << 4);
                    }
                }
            },
        );

    Proj {
        cb: Vec::new(),
        cbc: Vec::new(),
        cbs: Vec::new(),
        cbs32: Vec::new(),
        words: vec![],
        dm: vec![],
        dmf: vec![],
        rowq,
        rowq2: vec![],
        rowq2s: vec![],
        dsb: vec![],
        qsub: vec![],
        qsup: vec![],
        rowh: vec![],
        dfr,
        lofr,
        cpu: vec![],
        m,
        k,
        rown: vec![],
        rown_ty: 0,
        planes: vec![],
        pq2: None,
    }
}

pub(crate) fn pack_proj_for(carrier: Carrier, src: Src, k: usize, mirror: bool) -> Proj {
    let m: usize = src.rows(k);
    // ── ONE 2-BIT PACKER. The generic min/max affine below is not it. ────────────────────────────
    // `[Q2-FIX]` left a naming collision plus a fork: `SERVEFOLD_Q2` packed through
    // `tern3_pack_q2_naive` (fitted `(d, lo)`, 11.6023 bits/token) while `Precision::Q2` packed here
    // (min/max affine, **20.7261 — past the 17.21 uniform-over-vocab line**) and, worse, emitted
    // `words.len() == m·k/16` where `row_chart_of`'s guard demands `m·k/8`, so it served its own f32
    // mirror at 32 bits/weight and still printed a number. Deleting the fork is the fix: two packers
    // for one carrier is a duplication signal, and the measured-better one already exists.
    // **The 3-bit rung** — the one format change `results/scale-ladder.md` says closes the 27B.
    // Its own packer, like Q2's, because the generic chart path below is single-plane by
    // construction (`words[(kk/pack)·m + r]`) and cannot express plane B.
    if carrier == Carrier::Q3 {
        let w: Vec<f32> = src.all();
        let mut p = tern3_pack_q3_naive(&w, m, k);
        if !mirror {
            p.cpu = Vec::new();
        }
        return p;
    }
    if carrier == Carrier::Q2 {
        let w: Vec<f32> = src.all();
        // `SERVEFOLD_Q2SB` routes the 2-bit packers to the SUPERBLOCK chart, and this entry point
        // was the one that did not ask. Every other 2-bit packer consults `q2sb_enabled()`; the
        // carrier path called `tern3_pack_q2_naive` unconditionally, so the dial silently did
        // nothing for `Precision::Q2` / `Carrier::Q2` — the exact route every GGUF and safetensors
        // loader takes.
        //
        // The superblock chart is the narrower AND the faster of the two: 2.0625 bits/weight
        // (2 per code + one f16 per 256) against the per-32 affine chart's 3.0, and
        // `row_dot_q2sb_avx2` at 43/256 = 0.1680 instr/MAC is the best density in the record,
        // ahead of ggml's own `ggml_vec_dot_tq2_0_q8_K` at 0.1719. At Qwen3.8-27B that is 7.04 GB
        // against 10.2 — the difference between fitting a 16 GB card and not.
        let mut p = if q2sb_enabled() {
            tern3_pack_q2sb_naive(&w, m, k)
        } else {
            tern3_pack_q2_naive(&w, m, k)
        };
        if !mirror {
            p.cpu = Vec::new();
        }
        return p;
    }
    let mut cpu = vec![0f32; if mirror { m * k } else { 0 }];
    let mut row = vec![0f32; k];
    // ── F32 IS A CARRIER AND HAD NO BRANCH. ──────────────────────────────────────────────────────
    // It fell through to the chart path below, where `levels = qmask()` is meaningless for a float
    // carrier, `d = (hi − lo)/levels` degenerates and EVERY weight packs to a non-finite value. The
    // `declared_cpu_face` assert did not catch it because `cpu` was the right face and the right
    // length — just entirely NaN. Measured on Qwen3.5-0.8B: 254 279 680 of 254 279 680 embedding
    // values non-finite, and the forward then produced NaN logits rather than failing. That class
    // is now `first_nonfinite`, checked on every pack.
    //
    // **F32 is F16 at `pack() == 1`, and it is written as exactly that** — the same col-major
    // `words` the device gemv indexes and the same `cpu` mirror the CPU serves on. `054ef9b`'s
    // stopgap wrote `words` ROW-major, which is the layout no kernel reads: `gemv_module`'s F32 arm
    // (`modelfold/src/simt/gemv.rs:449`) loads `W[kid·M + r]`, column-major, identically to the F16
    // arm's `W[kid·(M/2) + r/2]`. Nothing binds it today (see the GPU note on `declared_cpu_face`),
    // so this fixes a face that was wrong rather than a number that was wrong — but a dead face in
    // the wrong layout is how the next `[AC4-LOADER]` gets written.
    if carrier == Carrier::F32 {
        let mut words = vec![0u32; k * m];
        let mut rr = 0usize;
        for pi in 0..src.parts() {
            for r in 0..src.part_len(pi) / k {
                src.row_into(pi, r, k, &mut row);
                for (kk, &v) in row.iter().enumerate() {
                    words[kk * m + rr] = v.to_bits();
                    if mirror {
                        cpu[rr * k + kk] = v;
                    }
                }
                rr += 1;
            }
        }
        return Proj {
            cb: Vec::new(),
            cbc: Vec::new(),
            cbs: Vec::new(),
            cbs32: Vec::new(),
            words,
            dm: vec![],
            dmf: vec![],
            rowq: vec![],
            rowq2: vec![],
            rowq2s: vec![],
            dsb: vec![],
            qsub: vec![],
            qsup: vec![],
            rowh: vec![],
            dfr: vec![],
            lofr: vec![],
            cpu,
            m,
            k,
            rown: vec![],
            rown_ty: 0,
            planes: vec![],
            pq2: None,
        };
    }
    if carrier == Carrier::F16 {
        let mut words = vec![0u32; k * m / 2];
        let mut rr = 0usize;
        for pi in 0..src.parts() {
            for r in 0..src.part_len(pi) / k {
                src.row_into(pi, r, k, &mut row);
                for (kk, &v) in row.iter().enumerate() {
                    let h = f32_to_f16(v);
                    words[kk * (m / 2) + rr / 2] |= (h as u32) << ((rr % 2) * 16);
                    if mirror {
                        cpu[rr * k + kk] = f16_to_f32(h);
                    }
                }
                rr += 1;
            }
        }
        return Proj {
            cb: Vec::new(),
            cbc: Vec::new(),
            cbs: Vec::new(),
            cbs32: Vec::new(),
            words,
            dm: vec![],
            dmf: vec![],
            rowq: vec![],
            rowq2: vec![],
            rowq2s: vec![],
            dsb: vec![],
            qsub: vec![],
            qsup: vec![],
            rowh: vec![],
            dfr: vec![],
            lofr: vec![],
            cpu,
            m,
            k,
            rown: vec![],
            rown_ty: 0,
            planes: vec![],
            pq2: None,
        };
    }
    // ── THE COLUMN-MAJOR INTERMEDIATE IS DEAD WORK WHEN NOTHING UPLOADS IT ───────────────────────
    // The chart path below writes `words` COL-major — `words[(kk/pack)·m + rr]`, so consecutive
    // weights of one row land `m` u32 apart (20 KB at m = 5120) — and `row_chart_of` then reads it
    // back with the same stride to emit the ROW-major `rowq` the AVX2 kernel actually streams.
    // `shed_dead_faces` then frees `words`/`dm` outright whenever `gpu_face_wanted()` is false.
    //
    // So on a CPU-only load every one of those scattered writes, and the whole transposing read
    // after it, is work whose only consumer is `Vec::new()`. Measured on Qwen3.8-27B (perf, 47 338
    // samples): `pack_src` 69.8% + `row_chart_of` 15.5% = 85% of a 222.6 s load, against
    // `dequant_prefix`'s 8.9%. The bytes were never the problem; the transpose was.
    //
    // Fusing the two passes emits `rowq`/`dfr`/`lofr` straight from the source row. Every write is
    // then contiguous within its row — and, because rows become disjoint, `par_chunks_mut` splits
    // them with no unsafe and no shared state. The arithmetic is transcribed from the two passes it
    // replaces, INCLUDING the detail that the code uses the unrounded `(v − lo)/d` while the mirror
    // reconstructs from the f16 `d16`/`lo16`; `q4_direct_matches_the_two_pass_chart` pins them equal.
    if carrier == Carrier::Q4 && !mirror && !gpu_face_wanted() && !fat_load() {
        return q4_row_chart_direct(src, m, k);
    }
    assert!(k.is_multiple_of(32), "chart carriers need k % 32 == 0");
    let pack = carrier.pack() as usize;
    let width = (32 / pack) as u32;
    let levels = carrier.qmask() as f32;
    let blocks = k / 32;
    // ASYMMETRIC affine quant per 32-block: w = d·q + lo, d = (hi−lo)/levels. DM is COL-major
    // (b·m + rr, coalesced across rows), ONE u32 per (block, row) f16-packed (d16 | lo16<<16).
    let mut words = vec![0u32; k / pack * m];
    let mut dm = vec![0u32; m * blocks];
    let mut rr = 0usize;
    for pi in 0..src.parts() {
        for r in 0..src.part_len(pi) / k {
            src.row_into(pi, r, k, &mut row);
            for b in 0..blocks {
                let vals = &row[b * 32..b * 32 + 32];
                let lo = vals.iter().copied().fold(f32::INFINITY, f32::min);
                let hi = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let d = if hi > lo { (hi - lo) / levels } else { 1.0 };
                let d16 = f16_to_f32(f32_to_f16(d));
                let d16 = if d16 == 0.0 { 1.0 } else { d16 };
                let lo16 = f16_to_f32(f32_to_f16(lo));
                let dm_idx = b * m + rr; // col-major (coalesced across rows) — one (d, lo) word per (block, row)
                dm[dm_idx] = (f32_to_f16(d16) as u32) | ((f32_to_f16(lo16) as u32) << 16);
                for (j, &v) in vals.iter().enumerate() {
                    let q = (((v - lo) / d).round() as i64).clamp(0, levels as i64) as u32;
                    let kk = b * 32 + j;
                    words[(kk / pack) * m + rr] |= q << ((kk % pack) as u32 * width);
                    if mirror {
                        cpu[rr * k + kk] = d16 * q as f32 + lo16;
                    }
                }
            }
            rr += 1;
        }
    }
    {
        let (rowq, dfr, lofr) = row_chart_of(carrier, &words, &dm, m, k);
        Proj {
            cb: Vec::new(),
            cbc: Vec::new(),
            cbs: Vec::new(),
            cbs32: Vec::new(),
            dmf: dmf_of(&dm),
            rowq,
            rowq2: vec![],
            rowq2s: vec![],
            dsb: vec![],
            qsub: vec![],
            qsup: vec![],
            rowh: vec![],
            dfr,
            lofr,
            words,
            dm,
            cpu,
            m,
            k,
            rown: vec![],
            rown_ty: 0,
            planes: vec![],
            pq2: None,
        }
    }
}
