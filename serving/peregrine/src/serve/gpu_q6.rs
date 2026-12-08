//! **THE Q6_K DEVICE CHART AND ITS PER-16 GEMV** (feature `gpu`) — the exact device path the
//! VRAM expert pool ([`crate::serve::gpu_pool`]) serves a native Q6_K projection through, so
//! "native type 14 has no exact per-32 GPU chart" stops refusing every Qwen4-35B down
//! projection and the expert goes to the device.
//!
//! WHY THERE IS NO EXACT CONVERSION INTO A SERVED CHART. The file's Q6_K carries ONE SCALE
//! EVERY 16 WEIGHTS (16 `int8` group scales per 256-weight super-block; `gguf::dequant_q6_k_block`
//! is the CPU kernel this module mirrors), while every per-32 chart the device already serves
//! folds its affine into ONE `(d, lo)` pair per 32 weights. A 32-weight block of Q6_K with
//! scales `s0`, `s1` is `d·s0·(q−32)` on the first 16 weights and `d·s1·(q−32)` on the second;
//! a single per-32 pair `(D, L)` serves both halves only if `s0 = s1` — not true in the file.
//! Re-mapping the second half's codes to close the gap needs `q′ = (s1/s0)·(q−32) + 32`,
//! which is not an integer map, and dequantising to F16/F32 rounds every weight AND multiplies
//! the expert's bytes (8.5 → 16–32 bpw), which is what the pool's budget cannot pay. So this
//! module keeps the file's own shape: a **per-16 chart in the device kernel**, built here.
//!
//! THE CHART (`q6k_gpu_chart`) — exact, nothing re-quantized: the 6-bit codes `q ∈ [0, 63]`
//! scatter 1:1 into the k-packed `u32` words the DP4A gemvs read, ONE UNSIGNED BYTE per
//! weight at the Q8-style packing (`words[(kk/4)·m + r] |= q << ((kk%4)·8)`), and `dm` keeps
//! ONE `u32` per (32-block, row) holding the file's OWN numbers unpacked by the kernel:
//! `f16(d) | (s0 as u8) << 16 | (s1 as u8) << 24`. No f16 fold of `d·s`: `d` is the file's
//! f16 (exact on unpack) and `s0`/`s1` the file's int8 scales (exact bytes) — the kernel
//! multiplies them in f32, where an 11-bit significand times a 7-bit integer is exact. The
//! only rounding on the weight side is therefore ZERO; the whole distance to the CPU kernel
//! is the shared per-32 int8 activation quantisation every carrier on the device takes
//! (`gpu_pool::PoolGpu::quantize_h2`), plus f32 sum order. The affine leg is carried in the
//! kernel by Σxq per half (one extra `OpSUDot` per weight word against `0x01010101`, the
//! signed lane sum), so no second Σx stream is needed and the activation windows the pool
//! already fills serve unchanged.
//!
//! THE KERNEL (`q6k_gemv_bytes`) — same grid and split-K contract as the served DP4A gemv
//! (`modelfold::simt::gemv_dp4a_dyn_bytes_sc`): `gid.x` = row, `gid.y` = k-window under
//! split-K, stage-1 partials at `OUT[s·M + r]` reduced by the SAME F32 stage-2 the other
//! chart carriers use, so the pool builds this with the scratch it already sizes
//! ([`crate::serve::gpu_pool::reduce_scratch_for`] counts this carrier's `span = k/32`).
//! Per 32-block, per half h ∈ {0, 1}: `acc += d·s_h·sx[b]·(ACCQ_h − 32·SXQ_h)`, where ACCQ_h
//! is four `OpSUDot`s over the half's four weight words and SXQ_h the four lane sums —
//! the CPU order (weights in k order, scales applied per 16) preserved, one f32 fold per
//! block instead of per weight. This module is deliberately SEPARATE from
//! [`crate::serve::gpu`]: it adds a dispatch arm and a chart without touching the dense
//! decode chain's file.

use crate::serve::gguf::{GGML_TYPE_Q6_K, Q6_K_BLOCK_BYTES, QK_K};
use crate::serve::gpu::{local_wg, segs, Gemv, GpuCtx};
use crate::serve::model::{f16_to_f32, f32_to_f16, Proj};
use modelfold::gpu::Handle;
use modelfold::simt::{gemv_bytes, Carrier};

/// **The GPU face, built at insert from the file's bytes** — the col-major `(words, dm)` chart
/// at the Q8-style byte packing, converted FROM the native Q6_K face ([`native_face_proj`]'s
/// `rown`, the file's own 210-byte blocks VERBATIM). The pool's admission calls this so a
/// pooled expert serves its file weights on the device exactly as the CPU kernel unfolds them:
/// codes `q` (unsigned 0..63, the kernel subtracts 32 in the epilogue) one byte each, and the
/// per-16 scales as raw bytes beside the f16 `d` — unpacked, never re-quantized.
///
/// Errors name the shape problem: this face is only a whole number of 256-weight super-blocks
/// per row (`k % 256 == 0`, `rown.len() == m·(k/256)·210`).
///
/// [`native_face_proj`]: crate::serve::model::native_face_proj
pub fn q6k_gpu_chart(p: &Proj) -> Result<(Vec<u32>, Vec<u32>), String> {
    let (m, k) = (p.m, p.k);
    if p.rown.is_empty() || p.rown_ty != GGML_TYPE_Q6_K {
        return Err(format!(
            "{m}x{k}: no native Q6_K face to convert (type {})",
            p.rown_ty
        ));
    }
    if !k.is_multiple_of(256) {
        return Err(format!(
            "{m}x{k}: a Q6_K face needs whole 256-weight super-blocks, k = {k}"
        ));
    }
    let sbr = k / 256; // super-blocks per row
    if p.rown.len() != m * sbr * Q6_K_BLOCK_BYTES {
        return Err(format!(
            "{m}x{k}: native Q6_K holds {} B, want {}",
            p.rown.len(),
            m * sbr * Q6_K_BLOCK_BYTES
        ));
    }
    let blocks = k / 32;
    let mut words = vec![0u32; m * (k / 4)];
    let mut dm = vec![0u32; m * blocks];
    for (t, blk) in p.rown.chunks_exact(Q6_K_BLOCK_BYTES).enumerate() {
        let (r, sb) = (t / sbr, t % sbr);
        // the block's layout, per `dequant_q6_k_block`: ql[128], qh[64], scales[16], f16 d LAST
        let d0 = QK_K / 2 + QK_K / 4 + QK_K / 16;
        let d = f16_to_f32(u16::from_le_bytes([blk[d0], blk[d0 + 1]]));
        let dw = u32::from(f32_to_f16(d));
        let ql = &blk[..QK_K / 2];
        let qh = &blk[QK_K / 2..3 * QK_K / 4];
        let sc = &blk[3 * QK_K / 4..d0];
        for b in 0..8usize {
            // sub-block b of the super-block: quarter n = b/4 supplies its ql/qh/sc bytes and
            // group g = b%4 its two per-16 scales — the same walk the CPU dequant runs
            let (n, g) = (b / 4, b % 4);
            let qlq = &ql[n * 64..n * 64 + 64];
            let qhq = &qh[n * 32..n * 32 + 32];
            let s0 = sc[8 * n + 2 * g] as i8;
            let s1 = sc[8 * n + 2 * g + 1] as i8;
            let bl = sb * 8 + b;
            dm[bl * m + r] = dw | (u32::from(s0 as u8) << 16) | (u32::from(s1 as u8) << 24);
            for l in 0..32usize {
                // the 6-bit code at k = sb·256 + b·32 + l, the CPU dequant's four plane pairs
                let q = match g {
                    0 => u32::from(qlq[l] & 0xF) | (u32::from(qhq[l] & 3) << 4),
                    1 => u32::from(qlq[l + 32] & 0xF) | (u32::from((qhq[l] >> 2) & 3) << 4),
                    2 => u32::from(qlq[l] >> 4) | (u32::from((qhq[l] >> 4) & 3) << 4),
                    _ => u32::from(qlq[l + 32] >> 4) | (u32::from((qhq[l] >> 6) & 3) << 4),
                };
                let kk = bl * 32 + l;
                words[(kk / 4) * m + r] |= q << ((kk % 4) * 8);
            }
        }
    }
    Ok((words, dm))
}

/// **The per-16 Q6_K gemv as bytes** — [`q6k_gemv_module`] little-endian, what
/// `vkCreateShaderModule` loads.
pub fn q6k_gemv_bytes(m: u32, k: u32, local: u32, segments: u32) -> Vec<u8> {
    q6k_gemv_module(m, k, local, segments)
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect()
}

/// **The per-16 Q6_K chart GEMV module** — the served DP4A gemv's grid and split-K contract,
/// with the block loop rewritten for TWO 16-weight halves per 32-block and the dm word read as
/// `(f16 d, int8 s0, int8 s1)`. Bindings: 0 = W (u32 codes, one unsigned byte per weight,
/// k-packed `W[c·M + r]`), 1 = XQ (u32 int8 activations, word `c` at k = 4c..4c+3), 2 = OUT
/// (f32, stage-1 partials at `s·M + r` under split-K), 3 = DM (u32 per block·row), 4 = SX
/// (f32 per-32-block activation scale — the pool's existing `sx` stream). Dispatch
/// `groups = (⌈m/local⌉, segments)`.
///
/// Per 32-block the epilogue folds `d·s_h·sx·(ACCQ_h − 32·SXQ_h)` for both halves, where
/// `ACCQ_h = Σ_h q·xq` (DP4A) and `SXQ_h = Σ_h xq` (DP4A against `0x01010101`, the signed
/// lane sum) — the WHOLE fold carries the block's activation scale: `sx·(ACCQ − 32·SXQ)` is
/// the quantised form of `Σ_h (q−32)·x`, so the term is `d·s_h·Σ_h (q−32)·x`, the CPU
/// kernel's own fold at the shared int8 activation quantisation. (Leaving `sx` off the
/// affine leg — `sx·ACCQ − 32·SXQ` — keeps `32·Σ c` unscaled where the CPU folds
/// `32·sx·Σ c`: the block term lands `32·Σc·(1−sx)` off, ~1/sx of the true value. That
/// was the first hardware run's wrong partials, fixed 2026-12-08.)
fn q6k_gemv_module(m: u32, k: u32, local: u32, segments: u32) -> Vec<u32> {
    assert!(
        k.is_multiple_of(32),
        "q6: the chart folds whole 32-blocks, k = {k}"
    );
    assert!(segments >= 1, "q6: segments must be >= 1");
    let blocks = k / 32;
    let split = segments > 1;
    let seg = blocks.div_ceil(segments);

    // ── the SPIR-V response set, exactly the ids modelfold's emitter pins ── the opcodes and
    // enumerants are cited from spirv.core.grammar.json (the pinned modelfold keeps them
    // private, so this module carries the subset it needs).
    const OP_EXTENSION: u32 = 10;
    const OP_EXT_INST_IMPORT: u32 = 11;
    const OP_EXT_INST: u32 = 12;
    const OP_MEMORY_MODEL: u32 = 14;
    const OP_ENTRY_POINT: u32 = 15;
    const OP_EXECUTION_MODE: u32 = 16;
    const OP_CAPABILITY: u32 = 17;
    const OP_TYPE_VOID: u32 = 19;
    const OP_TYPE_BOOL: u32 = 20;
    const OP_TYPE_INT: u32 = 21;
    const OP_TYPE_FLOAT: u32 = 22;
    const OP_TYPE_VECTOR: u32 = 23;
    const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
    const OP_TYPE_STRUCT: u32 = 30;
    const OP_TYPE_POINTER: u32 = 32;
    const OP_TYPE_FUNCTION: u32 = 33;
    const OP_CONSTANT: u32 = 43;
    const OP_FUNCTION: u32 = 54;
    const OP_FUNCTION_END: u32 = 56;
    const OP_VARIABLE: u32 = 59;
    const OP_LOAD: u32 = 61;
    const OP_STORE: u32 = 62;
    const OP_ACCESS_CHAIN: u32 = 65;
    const OP_COMPOSITE_EXTRACT: u32 = 81;
    const OP_DECORATE: u32 = 71;
    const OP_MEMBER_DECORATE: u32 = 72;
    const OP_CONVERT_S_TO_F: u32 = 111;
    const OP_IADD: u32 = 128;
    const OP_FADD: u32 = 129;
    const OP_FSUB: u32 = 131;
    const OP_IMUL: u32 = 132;
    const OP_FMUL: u32 = 133;
    const OP_SELECT: u32 = 169;
    const OP_ULESS_THAN: u32 = 176;
    const OP_SHIFT_RIGHT_LOGICAL: u32 = 194;
    const OP_BITWISE_XOR: u32 = 198;
    const OP_BITWISE_AND: u32 = 199;
    const OP_LABEL: u32 = 248;
    const OP_LOOP_MERGE: u32 = 246;
    const OP_SELECTION_MERGE: u32 = 247;
    const OP_BRANCH: u32 = 249;
    const OP_BRANCH_CONDITIONAL: u32 = 250;
    const OP_RETURN: u32 = 253;
    const OP_BITCAST: u32 = 124;
    const OP_SUDOT: u32 = 4452;
    const CAP_SHADER: u32 = 1;
    const CAP_DOT_PRODUCT: u32 = 6019;
    const CAP_DOT_INPUT_4X8_PACKED: u32 = 6018;
    const MODEL_GL_COMPUTE: u32 = 5;
    const ADDR_LOGICAL: u32 = 0;
    const MEM_GLSL450: u32 = 1;
    const MODE_LOCAL_SIZE: u32 = 17;
    const SC_INPUT: u32 = 1;
    const SC_FUNCTION: u32 = 7;
    const SC_STORAGE_BUFFER: u32 = 12;
    const DEC_ARRAY_STRIDE: u32 = 6;
    const DEC_BLOCK: u32 = 2;
    const DEC_BUILT_IN: u32 = 11;
    const DEC_BINDING: u32 = 33;
    const DEC_DESCRIPTOR_SET: u32 = 34;
    const DEC_OFFSET: u32 = 35;
    const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;
    const GLSL_UNPACK_HALF2X16: u32 = 62;
    const PACKED_VEC_4X8: u32 = 0;

    let mut idc = 0u32;
    macro_rules! id {
        () => {{
            idc += 1;
            idc
        }};
    }
    // types and module-scope state
    let (void, fnty, uint, sint, float, bool_t, uvec3, vec2f) =
        (id!(), id!(), id!(), id!(), id!(), id!(), id!(), id!());
    let (ptr_in_uvec3, gid, rta_u, buf_u, ptr_sb_buf_u, rta_f, buf_f, ptr_sb_buf_f) =
        (id!(), id!(), id!(), id!(), id!(), id!(), id!(), id!());
    let (w_var, xq, out, dm, sx) = (id!(), id!(), id!(), id!(), id!());
    let (ptr_sb_u, ptr_sb_f, ptr_fn_u, ptr_fn_f, glsl, main_fn, b_entry) =
        (id!(), id!(), id!(), id!(), id!(), id!(), id!());
    let (cvar, accvar, gidv, r) = (id!(), id!(), id!(), id!());
    let (b_then, b_endif, in_range, b_ohdr, b_ochk, ochk_c, ocond, b_obody, b_ocont, b_omerge) = (
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
    );
    let (bb, cbase, pd, dmidx1, dmidx, dmw, dmlo, dmunp, dv) = (
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
    );
    let (s0u1, s0u, s0x, s0w, s0i, s0f, s1u, s1x, s1w, s1i, s1f) = (
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
    );
    let (pxs, xsv, pout, oi1, oi2, accf) = (id!(), id!(), id!(), id!(), id!(), id!());
    // split-K-only ids
    let (s_var, w0, wend_raw, over, wend) = (id!(), id!(), id!(), id!(), id!());
    // per-unroll-slot ids: 8 words per 32-block, each taking the same 9-temp shape
    let inner: Vec<[u32; 11]> = (0..8)
        .map(|_| {
            [
                id!(),
                id!(),
                id!(),
                id!(),
                id!(),
                id!(),
                id!(),
                id!(),
                id!(),
                id!(),
                id!(),
            ]
        })
        .collect();
    // constants, deduped by (type, bits) — a macro, not closures: one shared set of captures
    let mut const_words: Vec<u32> = Vec::new();
    let mut cvals: Vec<((u32, u32), u32)> = Vec::new();
    macro_rules! kconst {
        ($ty:expr, $bits:expr) => {{
            let (ty, v) = ($ty, $bits);
            if let Some(&(_, cid)) = cvals.iter().find(|&&((t, val), _)| t == ty && val == v) {
                cid
            } else {
                idc += 1;
                let cid = idc;
                cvals.push(((ty, v), cid));
                const_words.extend([(4 << 16) | OP_CONSTANT, ty, cid, v]);
                cid
            }
        }};
    }
    let c_u0 = kconst!(uint, 0);
    let c_u1 = kconst!(uint, 1);
    let c_m = kconst!(uint, m);
    let c_blocks = kconst!(uint, blocks);
    let c_cpb = kconst!(uint, 8); // words per 32-block at one byte per code
    let c_seg = split.then(|| kconst!(uint, seg));
    let c_one8 = kconst!(uint, 0x0101_0101); // the per-byte 1 the lane-sum dot multiplies
    let c_ffff = kconst!(uint, 0xffff);
    let c_ff = kconst!(uint, 0xff);
    let c_80 = kconst!(uint, 0x80);
    let c_neg80 = kconst!(uint, 0xffff_ff80); // +this == −0x80 wrapping, i8's sign-extend trick
    let c_sh16 = kconst!(uint, 16);
    let c_sh24 = kconst!(uint, 24);
    let c_f0 = kconst!(float, 0f32.to_bits());
    let c_f32 = kconst!(float, 32f32.to_bits());
    let c_s0 = id!();
    const_words.extend([(4 << 16) | OP_CONSTANT, sint, c_s0, 0]);
    // the per-unroll-slot word offsets 0..8 (0 and 1 dedupe to c_u0/c_u1) and the two tail
    // ids — ALL constants must exist before the constants section is emitted below
    let mut c_j = [0u32; 8];
    for (j, slot) in c_j.iter_mut().enumerate() {
        *slot = kconst!(uint, j as u32);
    }
    let (c2, cn) = (id!(), id!());
    // the epilogue's SSA temps — allocated with the rest so the header bound is final
    let (aq0f, t0, sq0f, q0, dif0, dd0, terma, aq1f, t1, sq1f, q1, dif1, dd1, termb, tsum, a0, a1) = (
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
        id!(),
    );

    let mut w = vec![
        modelfold::simt::SPV_MAGIC,
        modelfold::simt::SPV_VERSION_1_3,
        0,
        idc + 1,
        0,
    ];
    w.extend([(2 << 16) | OP_CAPABILITY, CAP_SHADER]);
    w.extend([(2 << 16) | OP_CAPABILITY, CAP_DOT_PRODUCT]);
    w.extend([(2 << 16) | OP_CAPABILITY, CAP_DOT_INPUT_4X8_PACKED]);
    let ext = lit_string("SPV_KHR_integer_dot_product");
    w.push(((1 + ext.len() as u32) << 16) | OP_EXTENSION);
    w.extend(&ext);
    let g = lit_string("GLSL.std.450");
    w.push(((2 + g.len() as u32) << 16) | OP_EXT_INST_IMPORT);
    w.push(glsl);
    w.extend(&g);
    w.extend([(3 << 16) | OP_MEMORY_MODEL, ADDR_LOGICAL, MEM_GLSL450]);
    let nm = lit_string("main");
    w.push(((3 + nm.len() as u32 + 1) << 16) | OP_ENTRY_POINT);
    w.extend([MODEL_GL_COMPUTE, main_fn]);
    w.extend(&nm);
    w.push(gid);
    w.extend([
        (6 << 16) | OP_EXECUTION_MODE,
        main_fn,
        MODE_LOCAL_SIZE,
        local,
        1,
        1,
    ]);
    // decorations
    w.extend([
        (4 << 16) | OP_DECORATE,
        gid,
        DEC_BUILT_IN,
        BUILTIN_GLOBAL_INVOCATION_ID,
    ]);
    w.extend([(4 << 16) | OP_DECORATE, rta_u, DEC_ARRAY_STRIDE, 4]);
    w.extend([(3 << 16) | OP_DECORATE, buf_u, DEC_BLOCK]);
    w.extend([(5 << 16) | OP_MEMBER_DECORATE, buf_u, 0, DEC_OFFSET, 0]);
    w.extend([(4 << 16) | OP_DECORATE, rta_f, DEC_ARRAY_STRIDE, 4]);
    w.extend([(3 << 16) | OP_DECORATE, buf_f, DEC_BLOCK]);
    w.extend([(5 << 16) | OP_MEMBER_DECORATE, buf_f, 0, DEC_OFFSET, 0]);
    for (var, binding) in [(w_var, 0u32), (xq, 1), (out, 2), (dm, 3), (sx, 4)] {
        w.extend([(4 << 16) | OP_DECORATE, var, DEC_DESCRIPTOR_SET, 0]);
        w.extend([(4 << 16) | OP_DECORATE, var, DEC_BINDING, binding]);
    }
    // types
    w.extend([(2 << 16) | OP_TYPE_VOID, void]);
    w.extend([(3 << 16) | OP_TYPE_FUNCTION, fnty, void]);
    w.extend([(4 << 16) | OP_TYPE_INT, uint, 32, 0]);
    w.extend([(4 << 16) | OP_TYPE_INT, sint, 32, 1]);
    w.extend([(3 << 16) | OP_TYPE_FLOAT, float, 32]);
    w.extend([(2 << 16) | OP_TYPE_BOOL, bool_t]);
    w.extend([(4 << 16) | OP_TYPE_VECTOR, uvec3, uint, 3]);
    w.extend([(4 << 16) | OP_TYPE_VECTOR, vec2f, float, 2]);
    w.extend([(4 << 16) | OP_TYPE_POINTER, ptr_in_uvec3, SC_INPUT, uvec3]);
    w.extend([(4 << 16) | OP_VARIABLE, ptr_in_uvec3, gid, SC_INPUT]);
    w.extend([(3 << 16) | OP_TYPE_RUNTIME_ARRAY, rta_u, uint]);
    w.extend([(3 << 16) | OP_TYPE_STRUCT, buf_u, rta_u]);
    w.extend([
        (4 << 16) | OP_TYPE_POINTER,
        ptr_sb_buf_u,
        SC_STORAGE_BUFFER,
        buf_u,
    ]);
    w.extend([(3 << 16) | OP_TYPE_RUNTIME_ARRAY, rta_f, float]);
    w.extend([(3 << 16) | OP_TYPE_STRUCT, buf_f, rta_f]);
    w.extend([
        (4 << 16) | OP_TYPE_POINTER,
        ptr_sb_buf_f,
        SC_STORAGE_BUFFER,
        buf_f,
    ]);
    // the five buffers: W, XQ, OUT, DM (uint), SX (float)
    w.extend([
        (4 << 16) | OP_VARIABLE,
        ptr_sb_buf_u,
        w_var,
        SC_STORAGE_BUFFER,
    ]);
    w.extend([(4 << 16) | OP_VARIABLE, ptr_sb_buf_u, xq, SC_STORAGE_BUFFER]);
    w.extend([
        (4 << 16) | OP_VARIABLE,
        ptr_sb_buf_f,
        out,
        SC_STORAGE_BUFFER,
    ]);
    w.extend([(4 << 16) | OP_VARIABLE, ptr_sb_buf_u, dm, SC_STORAGE_BUFFER]);
    w.extend([(4 << 16) | OP_VARIABLE, ptr_sb_buf_f, sx, SC_STORAGE_BUFFER]);
    w.extend([
        (4 << 16) | OP_TYPE_POINTER,
        ptr_sb_u,
        SC_STORAGE_BUFFER,
        uint,
    ]);
    w.extend([
        (4 << 16) | OP_TYPE_POINTER,
        ptr_sb_f,
        SC_STORAGE_BUFFER,
        float,
    ]);
    w.extend([(4 << 16) | OP_TYPE_POINTER, ptr_fn_u, SC_FUNCTION, uint]);
    w.extend([(4 << 16) | OP_TYPE_POINTER, ptr_fn_f, SC_FUNCTION, float]);
    // constants
    w.extend(&const_words);
    // main
    w.extend([(5 << 16) | OP_FUNCTION, void, main_fn, 0, fnty]);
    w.extend([(2 << 16) | OP_LABEL, b_entry]);
    w.extend([(4 << 16) | OP_VARIABLE, ptr_fn_u, cvar, SC_FUNCTION]);
    w.extend([(4 << 16) | OP_VARIABLE, ptr_fn_f, accvar, SC_FUNCTION]);
    w.extend([(4 << 16) | OP_LOAD, uvec3, gidv, gid]);
    w.extend([(5 << 16) | OP_COMPOSITE_EXTRACT, uint, r, gidv, 0]);
    if split {
        w.extend([(5 << 16) | OP_COMPOSITE_EXTRACT, uint, s_var, gidv, 1]);
        w.extend([
            (5 << 16) | OP_IMUL,
            uint,
            w0,
            s_var,
            c_seg.expect("split above"),
        ]);
        w.extend([
            (5 << 16) | OP_IADD,
            uint,
            wend_raw,
            w0,
            c_seg.expect("split above"),
        ]);
        w.extend([(5 << 16) | OP_ULESS_THAN, bool_t, over, c_blocks, wend_raw]);
        w.extend([(6 << 16) | OP_SELECT, uint, wend, over, c_blocks, wend_raw]);
    }
    w.extend([(5 << 16) | OP_ULESS_THAN, bool_t, in_range, r, c_m]);
    w.extend([(3 << 16) | OP_SELECTION_MERGE, b_endif, 0]);
    w.extend([(4 << 16) | OP_BRANCH_CONDITIONAL, in_range, b_then, b_endif]);
    w.extend([(2 << 16) | OP_LABEL, b_then]);
    w.extend([(3 << 16) | OP_STORE, cvar, if split { w0 } else { c_u0 }]);
    w.extend([(3 << 16) | OP_STORE, accvar, c_f0]);
    w.extend([(2 << 16) | OP_BRANCH, b_ohdr]);
    // outer loop over the segment's 32-blocks
    w.extend([(2 << 16) | OP_LABEL, b_ohdr]);
    w.extend([(4 << 16) | OP_LOOP_MERGE, b_omerge, b_ocont, 0]);
    w.extend([(2 << 16) | OP_BRANCH, b_ochk]);
    w.extend([(2 << 16) | OP_LABEL, b_ochk]);
    w.extend([(4 << 16) | OP_LOAD, uint, ochk_c, cvar]);
    w.extend([
        (5 << 16) | OP_ULESS_THAN,
        bool_t,
        ocond,
        ochk_c,
        if split { wend } else { c_blocks },
    ]);
    w.extend([(4 << 16) | OP_BRANCH_CONDITIONAL, ocond, b_obody, b_omerge]);
    w.extend([(2 << 16) | OP_LABEL, b_obody]);
    w.extend([(4 << 16) | OP_LOAD, uint, bb, cvar]);
    // dm word: f16(d) | (s0 as u8) << 16 | (s1 as u8) << 24 — the file's own numbers, unpacked
    w.extend([(5 << 16) | OP_IMUL, uint, dmidx1, bb, c_m]);
    w.extend([(5 << 16) | OP_IADD, uint, dmidx, dmidx1, r]);
    w.extend([(6 << 16) | OP_ACCESS_CHAIN, ptr_sb_u, pd, dm, c_u0, dmidx]);
    w.extend([(4 << 16) | OP_LOAD, uint, dmw, pd]);
    w.extend([(5 << 16) | OP_BITWISE_AND, uint, dmlo, dmw, c_ffff]);
    w.extend([
        (6 << 16) | OP_EXT_INST,
        vec2f,
        dmunp,
        glsl,
        GLSL_UNPACK_HALF2X16,
        dmlo,
    ]);
    w.extend([(5 << 16) | OP_COMPOSITE_EXTRACT, float, dv, dmunp, 0]);
    // the two int8 scales, sign-extended with the `(x ^ 0x80) + (−0x80)` wrap
    w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, uint, s0u1, dmw, c_sh16]);
    w.extend([(5 << 16) | OP_BITWISE_AND, uint, s0u, s0u1, c_ff]);
    w.extend([(5 << 16) | OP_BITWISE_XOR, uint, s0x, s0u, c_80]);
    w.extend([(5 << 16) | OP_IADD, uint, s0w, s0x, c_neg80]);
    w.extend([(4 << 16) | OP_BITCAST, sint, s0i, s0w]);
    w.extend([(4 << 16) | OP_CONVERT_S_TO_F, float, s0f, s0i]);
    w.extend([(5 << 16) | OP_SHIFT_RIGHT_LOGICAL, uint, s1u, dmw, c_sh24]);
    w.extend([(5 << 16) | OP_BITWISE_XOR, uint, s1x, s1u, c_80]);
    w.extend([(5 << 16) | OP_IADD, uint, s1w, s1x, c_neg80]);
    w.extend([(4 << 16) | OP_BITCAST, sint, s1i, s1w]);
    w.extend([(4 << 16) | OP_CONVERT_S_TO_F, float, s1f, s1i]);
    // the per-32-block activation scale
    w.extend([(6 << 16) | OP_ACCESS_CHAIN, ptr_sb_f, pxs, sx, c_u0, bb]);
    w.extend([(4 << 16) | OP_LOAD, float, xsv, pxs]);
    w.extend([(5 << 16) | OP_IMUL, uint, cbase, bb, c_cpb]);
    // the unrolled eight weight words: four dots per half, plus the signed lane sums
    let (mut accq0, mut sxq0) = (c_s0, c_s0);
    let (mut accq1, mut sxq1) = (c_s0, c_s0);
    for (cj, t) in inner.iter().enumerate() {
        let [cc, widx1, widx, pw, wword, pxw, xword, dot, lsum, anext, lnext] = *t;
        w.extend([(5 << 16) | OP_IADD, uint, cc, cbase, c_j[cj]]);
        w.extend([(5 << 16) | OP_IMUL, uint, widx1, cc, c_m]);
        w.extend([(5 << 16) | OP_IADD, uint, widx, widx1, r]);
        w.extend([(6 << 16) | OP_ACCESS_CHAIN, ptr_sb_u, pw, w_var, c_u0, widx]);
        w.extend([(4 << 16) | OP_LOAD, uint, wword, pw]);
        w.extend([(6 << 16) | OP_ACCESS_CHAIN, ptr_sb_u, pxw, xq, c_u0, cc]);
        w.extend([(4 << 16) | OP_LOAD, uint, xword, pxw]);
        // codes × activations: vec1 signed (the int8 activations), vec2 unsigned (the codes)
        w.extend([
            (6 << 16) | OP_SUDOT,
            sint,
            dot,
            xword,
            wword,
            PACKED_VEC_4X8,
        ]);
        // the signed lane sum: dot against one per byte — Σ_h xq, the affine leg's own stream
        w.extend([
            (6 << 16) | OP_SUDOT,
            sint,
            lsum,
            xword,
            c_one8,
            PACKED_VEC_4X8,
        ]);
        let (aprev, lprev, aout) = if cj < 4 {
            (accq0, sxq0, true)
        } else {
            (accq1, sxq1, false)
        };
        w.extend([(5 << 16) | OP_IADD, sint, anext, aprev, dot]);
        w.extend([(5 << 16) | OP_IADD, sint, lnext, lprev, lsum]);
        if aout {
            accq0 = anext;
            sxq0 = lnext;
        } else {
            accq1 = anext;
            sxq1 = lnext;
        }
    }
    // epilogue: acc += d·s_h·sx·(ACCQ_h − 32·SXQ_h), halves in k order — the whole fold
    // carries the per-32 activation scale, exactly the doc's `32·sx·SXQ` quantised form
    // (`32·SXQ` alone would compute Σ (q−32)·c·sx − 32·Σc, ~1/sx too large)
    w.extend([(4 << 16) | OP_CONVERT_S_TO_F, float, aq0f, accq0]);
    w.extend([(4 << 16) | OP_CONVERT_S_TO_F, float, sq0f, sxq0]);
    w.extend([(5 << 16) | OP_FMUL, float, q0, c_f32, sq0f]);
    w.extend([(5 << 16) | OP_FSUB, float, t0, aq0f, q0]);
    w.extend([(5 << 16) | OP_FMUL, float, dif0, xsv, t0]);
    w.extend([(5 << 16) | OP_FMUL, float, dd0, dv, s0f]);
    w.extend([(5 << 16) | OP_FMUL, float, terma, dd0, dif0]);
    w.extend([(4 << 16) | OP_CONVERT_S_TO_F, float, aq1f, accq1]);
    w.extend([(4 << 16) | OP_CONVERT_S_TO_F, float, sq1f, sxq1]);
    w.extend([(5 << 16) | OP_FMUL, float, q1, c_f32, sq1f]);
    w.extend([(5 << 16) | OP_FSUB, float, t1, aq1f, q1]);
    w.extend([(5 << 16) | OP_FMUL, float, dif1, xsv, t1]);
    w.extend([(5 << 16) | OP_FMUL, float, dd1, dv, s1f]);
    w.extend([(5 << 16) | OP_FMUL, float, termb, dd1, dif1]);
    w.extend([(5 << 16) | OP_FADD, float, tsum, terma, termb]);
    w.extend([(4 << 16) | OP_LOAD, float, a0, accvar]);
    w.extend([(5 << 16) | OP_FADD, float, a1, a0, tsum]);
    w.extend([(3 << 16) | OP_STORE, accvar, a1]);
    w.extend([(2 << 16) | OP_BRANCH, b_ocont]);
    w.extend([(2 << 16) | OP_LABEL, b_ocont]);
    w.extend([(4 << 16) | OP_LOAD, uint, c2, cvar]);
    w.extend([(5 << 16) | OP_IADD, uint, cn, c2, c_u1]);
    w.extend([(3 << 16) | OP_STORE, cvar, cn]);
    w.extend([(2 << 16) | OP_BRANCH, b_ohdr]);
    w.extend([(2 << 16) | OP_LABEL, b_omerge]);
    w.extend([(4 << 16) | OP_LOAD, float, accf, accvar]);
    if split {
        w.extend([(5 << 16) | OP_IMUL, uint, oi1, s_var, c_m]);
        w.extend([(5 << 16) | OP_IADD, uint, oi2, oi1, r]);
        w.extend([(6 << 16) | OP_ACCESS_CHAIN, ptr_sb_f, pout, out, c_u0, oi2]);
    } else {
        w.extend([(6 << 16) | OP_ACCESS_CHAIN, ptr_sb_f, pout, out, c_u0, r]);
    }
    w.extend([(3 << 16) | OP_STORE, pout, accf]);
    w.extend([(2 << 16) | OP_BRANCH, b_endif]);
    w.extend([(2 << 16) | OP_LABEL, b_endif]);
    w.extend([(1 << 16) | OP_RETURN]);
    w.extend([(1 << 16) | OP_FUNCTION_END]);
    w
}

/// A NUL-terminated LE-packed literal string, padded to the word (the SPIR-V string encoding).
fn lit_string(s: &str) -> Vec<u32> {
    let mut bytes: Vec<u8> = s.as_bytes().to_vec();
    bytes.push(0);
    while !bytes.len().is_multiple_of(4) {
        bytes.push(0);
    }
    bytes
        .chunks(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// **The pool's Q6_K gemv** — the same [`Gemv`] the other chart carriers build, with the
/// per-16 pipeline in stage 1 and the shared F32 reduce in stage 2 (split-K partials at
/// `s·M + r`, the ones-vector reduce the pool already sizes scratch for). `x` is the
/// activation word window this projection folds (the pool's contiguous per-16 window), `sx`
/// the per-32-block activation scales the pool already fills.
///
/// # Safety
/// Vulkan pipeline/descriptor creation over caller-owned handles, exactly
/// [`crate::serve::gpu::make_gemv`]'s contract.
#[allow(clippy::too_many_arguments)]
pub unsafe fn make_gemv_q6(
    g: &GpuCtx,
    w: Handle,
    dm: Handle,
    x: Handle,
    sx: Handle,
    y: Handle,
    partials: Handle,
    ones: Handle,
    m: u32,
    k: u32,
) -> Gemv {
    let span = k / 32;
    // Q6DBG: SERVEFOLD_Q6_NOSPLIT=1 forces one segment — stage-1 writes y directly and the
    // shared F32 stage-2 reduce never runs (splits stage-1 from stage-2 when grading)
    let s = if std::env::var("SERVEFOLD_Q6_NOSPLIT").is_ok_and(|v| v == "1") {
        1
    } else {
        segs(m, span)
    };
    let out1 = if s > 1 { partials } else { y };
    let (l1, d1) = g.vk.ssbo_set(&[w, x, out1, dm, sx]);
    let pipe = g.vk.pipeline(&q6k_gemv_bytes(m, k, local_wg(), s), l1);
    let stage2 = (s > 1).then(|| {
        let (l2, d2) = g.vk.ssbo_set(&[partials, ones, y]);
        let p2 =
            g.vk.pipeline(&gemv_bytes(m, s, local_wg(), 1, Carrier::F32), l2);
        (p2, l2, d2, (m.div_ceil(local_wg()), 1u32))
    });
    Gemv {
        pipe,
        layout: l1,
        dset: d1,
        groups: (m.div_ceil(local_wg()), s),
        stage2,
        segs: 1,
        // codes (one byte per weight) + the per-32 scale words, what the dispatch READS
        bytes: ((k / 4 + k / 32) * m) as u64 * 4,
        m,
        k,
    }
}

/// Packs ONE 210-byte Q6_K block the way the file lays it out — ql[128], qh[64],
/// scales[16], f16 d LAST — from 256 codes, 16 scales and the block scale. The TEST FIXTURE
/// both device lanes share (`gpu_pool`'s chain test builds whole experts from these).
#[cfg(test)]
pub(crate) fn pack_q6k_block(q: &[u8; 256], scales: &[i8; 16], d: f32) -> [u8; Q6_K_BLOCK_BYTES] {
    let mut blk = [0u8; Q6_K_BLOCK_BYTES];
    for n in 0..2usize {
        let (ql0, qh0, sc0) = (n * 64, 128 + n * 32, 192 + n * 8);
        for l in 0..32usize {
            let q1 = u32::from(q[n * 128 + l]);
            let q2 = u32::from(q[n * 128 + 32 + l]);
            let q3 = u32::from(q[n * 128 + 64 + l]);
            let q4 = u32::from(q[n * 128 + 96 + l]);
            blk[ql0 + l] = ((q1 & 0xF) | ((q3 & 0xF) << 4)) as u8;
            blk[ql0 + 32 + l] = ((q2 & 0xF) | ((q4 & 0xF) << 4)) as u8;
            blk[qh0 + l] = (((q1 >> 4) & 3)
                | (((q2 >> 4) & 3) << 2)
                | (((q3 >> 4) & 3) << 4)
                | (((q4 >> 4) & 3) << 6)) as u8;
        }
        for b in 0..8usize {
            blk[sc0 + b] = scales[8 * n + b] as u8;
        }
    }
    let dh = f32_to_f16(d).to_le_bytes();
    blk[208] = dh[0];
    blk[209] = dh[1];
    blk
}

#[cfg(test)]
mod q6_chart_tests {
    use super::*;
    use crate::serve::gguf::dequant_q6_k_block;

    /// xorshift64 — no `rand` dependency for a fixture.
    struct Xs(u64);
    impl Xs {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn byte(&mut self) -> u8 {
            (self.next() >> 56) as u8
        }
    }

    /// **THE CHART MATCHES THE CPU KERNEL, BIT FOR BIT** — for every weight the chart's
    /// `d·s·(q−32)` (the same multiply order the dequant runs) equals
    /// `dequant_q6_k_block`'s f32 exactly. This is the exactness claim, tested on the host:
    /// the codes scatter 1:1 and the scales are the file's own bytes; the DEVICE adds only the
    /// shared int8 activation quantisation every carrier takes.
    #[test]
    fn q6k_chart_matches_the_cpu_dequant_exactly() {
        for (m, k) in [(2usize, 256usize), (3usize, 512usize), (5usize, 256usize)] {
            let sbr = k / 256;
            let mut rng = Xs(0x6001_0001);
            let mut raw = Vec::with_capacity(m * sbr * Q6_K_BLOCK_BYTES);
            let mut d_bits = Vec::with_capacity(m * sbr);
            for _ in 0..m * sbr {
                let q: Vec<u8> = (0..256).map(|_| rng.byte() % 64).collect();
                let scales: Vec<i8> = (0..16).map(|_| (rng.byte() % 120) as i8 - 60).collect();
                let d = 0.03125 * (1.0 + f64::from(rng.byte() % 32));
                d_bits.push(f32_to_f16(d as f32));
                raw.extend_from_slice(&pack_q6k_block(
                    q.as_slice().try_into().expect("256 codes"),
                    scales.as_slice().try_into().expect("16 scales"),
                    d as f32,
                ));
            }
            let p = Proj {
                rown: raw,
                rown_ty: GGML_TYPE_Q6_K,
                m,
                k,
                ..Proj::empty()
            };
            let (words, dm) = q6k_gpu_chart(&p).expect("the Q6_K face converts");
            assert_eq!(words.len(), m * (k / 4));
            assert_eq!(dm.len(), m * (k / 32));
            // the CPU kernel, block by block
            let mut want = Vec::with_capacity(m * k);
            for t in 0..m * sbr {
                let blk = &p.rown[t * Q6_K_BLOCK_BYTES..(t + 1) * Q6_K_BLOCK_BYTES];
                let mut out = [0f32; QK_K];
                dequant_q6_k_block(blk, &mut out);
                want.extend_from_slice(&out);
            }
            // the chart's own unfold, in the SAME multiply order
            for r in 0..m {
                for bl in 0..k / 32 {
                    let dw = dm[bl * m + r];
                    let d = f16_to_f32((dw & 0xffff) as u16);
                    let s0 = ((dw >> 16) & 0xff) as u8 as i8;
                    let s1 = ((dw >> 24) & 0xff) as u8 as i8;
                    for l in 0..32usize {
                        let kk = bl * 32 + l;
                        let code = (words[(kk / 4) * m + r] >> ((kk % 4) * 8)) & 0xff;
                        let s = if l < 16 { s0 } else { s1 };
                        let w = d * f32::from(s) * ((code as i32) - 32) as f32;
                        assert_eq!(
                            w.to_bits(),
                            want[r * k + kk].to_bits(),
                            "row {r} weight {kk}: chart {w:e} vs CPU {:e}",
                            want[r * k + kk]
                        );
                    }
                }
            }
            // and the block scales came through verbatim: the f16 d the chart carries is the
            // file's own f16, not a re-folded product
            for (t, &bits) in d_bits.iter().enumerate() {
                let (r, sb) = (t / sbr, t % sbr);
                for b in 0..8usize {
                    let dw = dm[(sb * 8 + b) * m + r];
                    assert_eq!(
                        dw & 0xffff,
                        u32::from(bits),
                        "row {r} block {b}: d re-folded"
                    );
                }
            }
        }
    }

    /// The generated module is a well-formed SPIR-V 1.3 compute module: magic, version, a
    /// bound that covers the ids the body allocates, and a whole number of words.
    #[test]
    fn q6k_gemv_module_header_is_sane() {
        for (m, k, seg) in [(512u32, 256u32, 1u32), (512, 256, 4), (3072, 5120, 8)] {
            let bytes = q6k_gemv_bytes(m, k, 128, seg);
            assert_eq!(bytes.len() % 4, 0, "{m}x{k}x{seg}: whole words");
            let words: Vec<u32> = bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            assert_eq!(words[0], modelfold::simt::SPV_MAGIC);
            assert_eq!(words[1], modelfold::simt::SPV_VERSION_1_3);
            assert!(
                words[3] > 64,
                "{m}x{k}x{seg}: bound {} covers the body",
                words[3]
            );
        }
    }
}
