//! simt_nn::pq2 — **the PQ2_0 signed fold over FLOAT activations**: a PrismML GGUF's 2-bit ternary
//! blocks read AS STORED by a warp-per-row kernel,
//!
//! ```text
//! y[r] = Σ_b d_rb · ( Σ_{i ∈ plus(rb)} x[i] − Σ_{i ∈ minus(rb)} x[i] ),
//! ```
//!
//! with NO activation quantization — the device twin of the CPU kernel peregrine pins
//! (`serve::model::ternary_gemv::pq2_gemv`), to the same bound. The block is the file's own 34
//! bytes: an f16 scale `d`, then 32 code bytes, weight `4m + l` at bits `2l..2l+2` of byte `m`.
//! No code path forms a weight value: the code `q` enters as `q − 1 ∈ {−1, 0, 1, 2}` multiplying the
//! ACTIVATION, the block's signed partial sum of activations is scaled once by `d`.
//!
//! Why a float kernel beside the DP4A one ([`super::gemv_dp4a_pq2_bytes`]): the DP4A path
//! quantizes the activation to int8 per 32 (`quantize_vec`), which is a few 1e-3 of relative error
//! on a projection's output — fine for serving, over the 1e-3 parity bound the as-stored path is
//! gated on (Orca item 523). This kernel reads the same bytes with no quantizer in front: the
//! layout is a pure byte permutation of the file's (codes and scales separated, row-major), the
//! arithmetic is the CPU kernel's, and the cost is the memory stream the DP4A kernel pays too.
//!
//! **Layout.** Per row of input width `k` (`kb = k / 128` blocks): `codes` holds `kb·8` u32 words
//! — word `b·8 + c` is the file's code bytes `4c..4c+4` of block `b`, little-endian, so weight
//! `4m + l` of byte `m` sits at bits `2l` of byte `c·4 + m` of the word — and `d` holds `⌈kb/2⌉`
//! words, the file's two f16 scales per word, block `b` in half `b & 1`. Together that is exactly
//! the file's 34 bytes per block, nothing else.
//!
//! **Schedule.** `local` lanes per workgroup, a multiple of 32; each warp (32 lanes) owns one row;
//! lane `j` folds blocks `b = j, j + 32, …` (strided, so a warp's word loads are contiguous
//! across lanes), accumulating `d_b · partial_b(x)` in f32; one subgroup add closes the row.
//! x is read from global memory and stays in cache across the rows that share it.

use super::*;

/// The module (see the module doc). Bindings: 0 = codes (u32), 1 = d (u32, f16 pairs),
/// 2 = x (f32, `k`), 3 = y (f32, `m`). Dispatch `(m.div_ceil(local / 32), 1)`.
pub fn gemv_pq2_f32_module(m: u32, k: u32, local: u32) -> Vec<u32> {
    gemv_pq2_f32_module_probe(m, k, local, 0)
}

/// [`gemv_pq2_f32_module`] with a PROBE body instead of the kernel — the device-side debug
/// ladder for the self-test, `#[doc(hidden)]`: 1 `y[row] = row`; 2 `y[row] = d` of the lane's
/// first block; 3 `y[row] = x[lane]`; 4 `y[row] = codes[row·8·kb + lane]` as float; 5 the
/// signed fold of the lane's block WITHOUT the scale, warp-summed (the kernel minus `d`).
#[doc(hidden)]
pub fn gemv_pq2_f32_module_probe(m: u32, k: u32, local: u32, probe: u32) -> Vec<u32> {
    assert!(
        k % 128 == 0,
        "PQ2_0: input width {k} is not a multiple of 128"
    );
    assert!(
        local.is_multiple_of(32) && local.is_power_of_two(),
        "local {local} must be a power-of-two multiple of 32 (one warp per row)"
    );
    let kb = k / 128;
    let dwr = kb.div_ceil(2);
    let rows_per_wg = local / 32;
    let mut k_ = Kb::new();
    let codes = k_.ssbo_u(0);
    let dw = k_.ssbo_u(1);
    let x = k_.ssbo_f(2);
    let y = k_.ssbo_f(3);
    let u = k_.uint;
    let f = k_.float;
    let c0 = k_.cu(0);
    let c1 = k_.cu(1);
    let c3 = k_.cu(3);
    let c4 = k_.cu(4);
    let c5 = k_.cu(5);
    let c8 = k_.cu(8);
    let c31 = k_.cu(31);
    let c32 = k_.cu(32);
    let c128 = k_.cu(128);
    let c255 = k_.cu(255);
    let cffff = k_.cu(0xffff);
    let ckb = k_.cu(kb);
    let cm = k_.cu(m);
    let crpw = k_.cu(rows_per_wg);
    let f0 = k_.cf(0.0);
    let f1 = k_.cf(1.0);
    let tid = k_.local_index();
    let wg = k_.wg_index();
    let row_in_wg = k_.e(OP_SHIFT_RIGHT_LOGICAL2, u, &[tid, c5]);
    let lane = k_.e(OP_BITWISE_AND, u, &[tid, c31]);
    let wg_rows = k_.imul(wg, crpw);
    let row = k_.iadd(wg_rows, row_in_wg);
    let inrange = k_.ult(row, cm);
    if probe != 0 {
        let (glsl, vec2f, bt) = (k_.glsl, k_.vec2f, k_.bool_t);
        k_.iff(inrange, |k| {
            let v = match probe {
                1 => k.utof(row),
                2 => {
                    let ckb8 = k.cu(kb * 8);
                    let _ = ckb8;
                    let cdwr = k.cu(dwr);
                    let dw_base = k.imul(row, cdwr);
                    let inb = k.ult(lane, ckb);
                    let acc = k.fvar_f();
                    k.store_var(acc, f0);
                    k.iff(inb, |k| {
                        let bq = k.e(OP_SHIFT_RIGHT_LOGICAL2, u, &[lane, c1]);
                        let dwi = k.iadd(dw_base, bq);
                        let w = k.load_u(dw, dwi);
                        let half = k.e(OP_BITWISE_AND, u, &[lane, c1]);
                        let shift = k.e(OP_SHIFT_LEFT_LOGICAL, u, &[half, c4]);
                        let sh = k.e(OP_SHIFT_RIGHT_LOGICAL2, u, &[w, shift]);
                        let bits = k.e(OP_BITWISE_AND, u, &[sh, cffff]);
                        let unp = k.e(OP_EXT_INST, vec2f, &[glsl, GLSL_UNPACK_HALF2X16, bits]);
                        let d = k.e(OP_COMPOSITE_EXTRACT, f, &[unp, 0]);
                        k.store_var(acc, d);
                    });
                    k.load_var_f(acc)
                }
                3 => k.load_f(x, lane),
                4 => {
                    let ckb8 = k.cu(kb * 8);
                    let base = k.imul(row, ckb8);
                    let wi = k.iadd(base, lane);
                    let w = k.load_u(codes, wi);
                    k.utof(w)
                }
                _ => {
                    // the signed fold of the lane's block, no scale: the kernel's body minus `d`
                    let acc = k.fvar_f();
                    k.store_var(acc, f0);
                    let ckb8 = k.cu(kb * 8);
                    let cb_base = k.imul(row, ckb8);
                    k.loop_step(lane, ckb, c32, |k, b| {
                        let b8 = k.imul(b, c8);
                        let cb = k.iadd(cb_base, b8);
                        let xb = k.imul(b, c128);
                        let part = k.fvar_f();
                        k.store_var(part, f0);
                        for c in 0..8u32 {
                            let cc = k.cu(c);
                            let wi = k.iadd(cb, cc);
                            let w = k.load_u(codes, wi);
                            for mi in 0..4u32 {
                                let smi = k.cu(8 * mi);
                                let shifted = k.e(OP_SHIFT_RIGHT_LOGICAL2, u, &[w, smi]);
                                let byte = k.e(OP_BITWISE_AND, u, &[shifted, c255]);
                                for l in 0..4u32 {
                                    let sl = k.cu(2 * l);
                                    let sh2 = k.e(OP_SHIFT_RIGHT_LOGICAL2, u, &[byte, sl]);
                                    let code = k.e(OP_BITWISE_AND, u, &[sh2, c3]);
                                    let off = k.cu(c * 16 + mi * 4 + l);
                                    let xi32 = k.iadd(xb, off);
                                    let xi = k.load_f(x, xi32);
                                    let q = k.utof(code);
                                    let qm = k.fsub(q, f1);
                                    let v = k.fmul(qm, xi);
                                    let p0 = k.load_var_f(part);
                                    let p1 = k.fadd(p0, v);
                                    k.store_var(part, p1);
                                }
                            }
                        }
                        let p = k.load_var_f(part);
                        let a0 = k.load_var_f(acc);
                        let a1 = k.fadd(a0, p);
                        k.store_var(acc, a1);
                    });
                    let accv = k.load_var_f(acc);
                    k.sg_fadd(accv)
                }
            };
            let is0 = k.e(OP_IEQ, bt, &[lane, c0]);
            k.iff(is0, |k| {
                k.store_f(y, row, v);
            });
        });
        return k_.finish(local);
    }
    k_.iff(inrange, |k| {
        let acc = k.fvar_f();
        k.store_var(acc, f0);
        let ckb8 = k.cu(kb * 8);
        let cdwr = k.cu(dwr);
        let cb_base = k.imul(row, ckb8);
        let dw_base = k.imul(row, cdwr);
        let (glsl, vec2f, bt) = (k.glsl, k.vec2f, k.bool_t);
        k.loop_step(lane, ckb, c32, |k, b| {
            // the block's scale: the file's f16 in half b & 1 of word b >> 1 of this row
            let bq = k.e(OP_SHIFT_RIGHT_LOGICAL2, u, &[b, c1]);
            let dwi = k.iadd(dw_base, bq);
            let w = k.load_u(dw, dwi);
            let half = k.e(OP_BITWISE_AND, u, &[b, c1]);
            // 16·(b & 1): the half's bit position in the word
            let shift = k.e(OP_SHIFT_LEFT_LOGICAL, u, &[half, c4]);
            let sh = k.e(OP_SHIFT_RIGHT_LOGICAL2, u, &[w, shift]);
            let bits = k.e(OP_BITWISE_AND, u, &[sh, cffff]);
            let unp = k.e(OP_EXT_INST, vec2f, &[glsl, GLSL_UNPACK_HALF2X16, bits]);
            let d = k.e(OP_COMPOSITE_EXTRACT, f, &[unp, 0]);
            // the block's 128 weights: 8 words, 4 bytes each, 4 codes per byte
            let b8 = k.imul(b, c8);
            let cb = k.iadd(cb_base, b8);
            let xb = k.imul(b, c128);
            let part = k.fvar_f();
            k.store_var(part, f0);
            for c in 0..8u32 {
                let cc = k.cu(c);
                let wi = k.iadd(cb, cc);
                let w = k.load_u(codes, wi);
                for mi in 0..4u32 {
                    let smi = k.cu(8 * mi);
                    let shifted = k.e(OP_SHIFT_RIGHT_LOGICAL2, u, &[w, smi]);
                    let byte = k.e(OP_BITWISE_AND, u, &[shifted, c255]);
                    for l in 0..4u32 {
                        let sl = k.cu(2 * l);
                        let sh2 = k.e(OP_SHIFT_RIGHT_LOGICAL2, u, &[byte, sl]);
                        let code = k.e(OP_BITWISE_AND, u, &[sh2, c3]);
                        let off = k.cu(c * 16 + mi * 4 + l);
                        let xi32 = k.iadd(xb, off);
                        let xi = k.load_f(x, xi32);
                        // (q − 1)·x: the signed fold over the activation, no weight formed
                        let q = k.utof(code);
                        let qm = k.fsub(q, f1);
                        let v = k.fmul(qm, xi);
                        let p0 = k.load_var_f(part);
                        let p1 = k.fadd(p0, v);
                        k.store_var(part, p1);
                    }
                }
            }
            let p = k.load_var_f(part);
            let a0 = k.load_var_f(acc);
            let dp = k.fmul(d, p);
            let a1 = k.fadd(a0, dp);
            k.store_var(acc, a1);
        });
        let accv = k.load_var_f(acc);
        let sum = k.sg_fadd(accv);
        let is0 = k.e(OP_IEQ, bt, &[lane, c0]);
        k.iff(is0, |k| {
            k.store_f(y, row, sum);
        });
    });
    k_.finish(local)
}

/// [`gemv_pq2_f32_module`] as bytes.
pub fn gemv_pq2_f32_bytes(m: u32, k: u32, local: u32) -> Vec<u8> {
    gemv_pq2_f32_module(m, k, local)
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect()
}

/// The device layout of one row-major PQ2_0 tensor (`m` rows of `kb = k / 128` blocks of 34
/// bytes), exactly as [`gemv_pq2_f32_module`] indexes it: `(codes, d)` — the file's code bytes
/// as `m·kb·8` words, the file's f16 scales two per word (`m·⌈kb/2⌉` words). A pure permutation
/// of the file's bytes: every byte lands in exactly one word, nothing is recomputed.
pub fn pq2_f32_layout(raw: &[u8], m: usize, k: usize) -> (Vec<u32>, Vec<u32>) {
    let kb = k / 128;
    let dwr = kb.div_ceil(2);
    assert_eq!(raw.len(), m * kb * 34, "PQ2_0 tensor bytes");
    let mut codes = vec![0u32; m * kb * 8];
    let mut d = vec![0u32; m * dwr];
    for r in 0..m {
        for b in 0..kb {
            let o = (r * kb + b) * 34;
            for c in 0..8 {
                codes[(r * kb + b) * 8 + c] = u32::from_le_bytes([
                    raw[o + 2 + c * 4],
                    raw[o + 3 + c * 4],
                    raw[o + 4 + c * 4],
                    raw[o + 5 + c * 4],
                ]);
            }
            let f16 = u16::from_le_bytes([raw[o], raw[o + 1]]) as u32;
            let w = &mut d[r * dwr + b / 2];
            if b % 2 == 0 {
                *w = (*w & 0xffff_0000) | f16;
            } else {
                *w = (*w & 0x0000_ffff) | (f16 << 16);
            }
        }
    }
    (codes, d)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The module walks (word counts self-consistent) at the shapes the Bonsai file carries.
    #[test]
    fn module_walks() {
        for (m, k) in [
            (10240u32, 5120u32),
            (5120, 6144),
            (5120, 17408),
            (248320, 5120),
        ] {
            let w = gemv_pq2_f32_module(m, k, 128);
            assert_eq!(w[0], SPV_MAGIC);
            assert!(w.len() > 100);
        }
    }

    /// The layout is a permutation of the file's bytes: every code byte and every scale byte of
    /// a synthetic tensor is found, verbatim, at the word and bit position the kernel reads.
    #[test]
    fn layout_is_the_file_bytes() {
        let (m, k) = (3usize, 256usize);
        let kb = k / 128;
        let mut raw = vec![0u8; m * kb * 34];
        for (i, b) in raw.iter_mut().enumerate() {
            *b = (i * 7 + 3) as u8;
        }
        let (codes, d) = pq2_f32_layout(&raw, m, k);
        assert_eq!(codes.len(), m * kb * 8);
        assert_eq!(d.len(), m * (kb / 2));
        for r in 0..m {
            for b in 0..kb {
                let o = (r * kb + b) * 34;
                for c in 0..8 {
                    let w = codes[(r * kb + b) * 8 + c];
                    for j in 0..4 {
                        assert_eq!((w >> (8 * j)) & 0xff, u32::from(raw[o + 2 + c * 4 + j]));
                    }
                }
                let w = d[r * (kb / 2) + b / 2];
                let half = (w >> (16 * (b as u32 & 1))) & 0xffff;
                assert_eq!(half, u32::from(u16::from_le_bytes([raw[o], raw[o + 1]])));
            }
        }
    }
}

const OP_SHIFT_RIGHT_ARITHMETIC: u32 = 195;

/// **The residual quantizer — the second int8 pass of a two-pass activation.** `quantize_vec`
/// writes the int8 chart of `x` (`xq`, `sx`); this reads the SAME `x`, reconstructs the quantized
/// value `sx·xq` of every element, and writes the chart of the residual `x − sx·xq` into
/// (`xq2`, `sx2`, `xs2`). Two gemvs over the same stored blocks — one per chart — then sum to a
/// 16-bit-effective activation, `x ≈ sx·xq + sx2·xq2`, at twice the DP4A work and no extra weight
/// traffic per pass: the activation stays a vector-side quantity, no weight is touched.
/// Bindings: 0 = x (f32, `n`), 1 = xq (u32), 2 = sx (f32, `n/32`), 3 = xq2 (u32 out),
/// 4 = sx2 (f32 out), 5 = xs2 (f32 out), 6 = xs (f32, `n/32`, in/out: the FIRST chart's block
/// sums). The gemv's offset term is the block sum of the activation its chart represents, so the
/// two passes' offsets must add up to `Σx`: this kernel rewrites `xs[b]` to the first chart's
/// RECONSTRUCTED sum `sx·Σxq = Σx − Σr` (the single-pass form keeps the quantizer's true `Σx`,
/// which makes the `−1` of `q − 1` exact at one pass and double-counts it at two). One workgroup of 256,
/// dispatch 1; `dpw` the chart's words per 32-block (4 for the Q2 pack).
pub fn quantize_residual_vec_module(n: u32, dpw: u32) -> Vec<u32> {
    quantize_residual_vec_module_probe(n, dpw, 0)
}

/// [`quantize_residual_vec_module`] with a PROBE body — the debug ladder for the self-test,
/// `#[doc(hidden)]`: `sx2[i]` (sized `n` by the caller) receives 1 the reconstructed code as a
/// float, 2 `sx·code`, 3 the raw chart word as a float, 4 the extracted signed byte, 5 `x[i]`.
#[doc(hidden)]
pub fn quantize_residual_vec_module_probe(n: u32, dpw: u32, probe: u32) -> Vec<u32> {
    const WG: u32 = 256;
    assert!(n % 32 == 0, "the activation chart is per-32-block");
    let mut k = Kb::new();
    let x = k.ssbo_f(0);
    let xq = k.ssbo_u(1);
    let sx = k.ssbo_f(2);
    let xq2 = k.ssbo_u(3);
    let sx2 = k.ssbo_f(4);
    let xs2 = k.ssbo_f(5);
    let xs = k.ssbo_f(6);
    let (nrm, nrmp) = k.shared_f32(n);
    let sint = k.sint_ty();
    let tid = k.gid_comp(0);
    let cwg = k.cu(WG);
    let cn = k.cu(n);
    let f = k.float;
    let si = sint;
    let c4 = k.cu(4);
    let c16 = k.cu(16);
    let c32 = k.cu(32);
    // the mask and the shift amounts on the signed path are SIGNED constants: OpBitwiseAnd wants
    // both operands of one type, and the shifts take their count in the shifted value's type
    let csint = |k: &mut Kb, v: u32| -> u32 {
        let sint_id = k.sint_ty();
        let id = k.id();
        k.ty(OP_CONSTANT, &[sint_id, id, v]);
        id
    };
    let cff = csint(&mut k, 0xff);
    let si8 = csint(&mut k, 8);
    let si24 = csint(&mut k, 24);
    // words per 32-block: 32 elements, 4 to a word
    let cwpb = k.cu(32 / 4);
    // the residual into shared: r[i] = x[i] − sx[i/32]·xq[i]. The chart's de-interleaved pack
    // (`emit_quantize_from_shared`): element `i` of block `b = i/32`, at `within = i%32`, is byte
    // `(within%16)/4` of word `b·8 + (within/16)·4 + within%4` — a signed byte, sign-extended.
    k.loop_step(tid, cn, cwg, |k, i| {
        let v = k.load_f(x, i);
        let blk = k.udiv(i, c32);
        let within = k.umod(i, c32);
        let q16 = k.udiv(within, c16);
        let w16 = k.umod(within, c16);
        let byte = k.udiv(w16, c4);
        let byte_s = k.e(OP_BITCAST, si, &[byte]);
        let ll = k.umod(within, c4);
        let cdpw = k.cu(dpw);
        let wq = k.imul(q16, cdpw);
        let wbase = k.imul(blk, cwpb);
        let wi0 = k.iadd(wbase, wq);
        let wi = k.iadd(wi0, ll);
        let w = k.load_u(xq, wi);
        let sw = k.e(OP_BITCAST, si, &[w]);
        let shb = k.e(OP_IMUL, si, &[byte_s, si8]);
        let shr = k.e(OP_SHIFT_RIGHT_ARITHMETIC, si, &[sw, shb]);
        let sb = k.e(OP_BITWISE_AND, si, &[shr, cff]);
        let sl = k.e(OP_SHIFT_LEFT_LOGICAL, si, &[sb, si24]);
        let se = k.e(OP_SHIFT_RIGHT_ARITHMETIC, si, &[sl, si24]);
        let qf = k.e(OP_CONVERT_S_TO_F, f, &[se]);
        let sc = k.load_f(sx, blk);
        let recv = k.fmul(sc, qf);
        let r = k.fsub(v, recv);
        if probe == 1 {
            k.store_f(sx2, i, qf);
        } else if probe == 2 {
            k.store_f(sx2, i, recv);
        } else if probe == 3 {
            let wf = k.utof(w);
            k.store_f(sx2, i, wf);
        } else if probe == 4 {
            let bf = k.e(OP_CONVERT_S_TO_F, f, &[byte_s]);
            k.store_f(sx2, i, bf);
        } else if probe == 5 {
            k.store_f(sx2, i, v);
        } else if probe == 6 {
            let sef = k.e(OP_CONVERT_S_TO_F, f, &[shr]);
            k.store_f(sx2, i, sef);
        } else {
            k.shared_store(nrm, nrmp, i, r);
        }
    });
    if probe != 0 {
        return k.finish(WG);
    }
    k.wg_barrier();
    k.emit_quantize_from_shared(nrm, nrmp, xq2, sx2, xs2, n, dpw, sint, tid, WG, None);
    // the first chart's reconstructed block sums replace its true sums:
    // `sx·Σxq = Σx − Σr`, so xs[b] ← xs[b] − xs2[b] (the quantizer's true sum minus the residual's)
    let cblk = k.cu(n / 32);
    k.loop_step(tid, cblk, cwg, |k, b| {
        let a = k.load_f(xs, b);
        let r = k.load_f(xs2, b);
        let d = k.fsub(a, r);
        k.store_f(xs, b, d);
    });
    k.finish(WG)
}

/// [`quantize_residual_vec_module`] as bytes.
pub fn quantize_residual_vec_bytes(n: u32, dpw: u32) -> Vec<u8> {
    quantize_residual_vec_module(n, dpw)
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect()
}

/// `y[i] = a[i] + b[i]` over `n` — the two-pass sum. Bindings: 0 = a, 1 = b, 2 = y. Dispatch
/// `n.div_ceil(local)`.
pub fn add_vec_module(n: u32, local: u32) -> Vec<u32> {
    let mut k = Kb::new();
    let a = k.ssbo_f(0);
    let b = k.ssbo_f(1);
    let y = k.ssbo_f(2);
    let i = k.gid_comp(0);
    let cn = k.cu(n);
    let inrange = k.ult(i, cn);
    k.iff(inrange, |k| {
        let va = k.load_f(a, i);
        let vb = k.load_f(b, i);
        let s = k.fadd(va, vb);
        k.store_f(y, i, s);
    });
    k.finish(local)
}

/// [`add_vec_module`] as bytes.
pub fn add_vec_bytes(n: u32, local: u32) -> Vec<u8> {
    add_vec_module(n, local)
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect()
}

/// **A plain f32 row-major matvec**, one warp per row (the `gemv_pq2_f32` schedule without the
/// codes): `y[r] = Σ_k W[r·k + kk]·x[kk]`, lane `j` of row `r`'s warp folds `kk = j, j+32, …`
/// and one subgroup add closes the row. For the small F32 projections beside the ternary ones
/// (the GDN's `ssm_beta`/`ssm_alpha`, `[n_embd, n_v_heads]`), where the chart gemv family's
/// column-major one-thread-per-row form leaves the device idle. Bindings: 0 = W (f32, `m·k`,
/// row-major, the GGUF's own order for `[k, m]` tensors), 1 = x (f32, `k`), 2 = y (f32, `m`).
/// Dispatch `(m.div_ceil(local / 32), 1)`; `local` a multiple of 32.
pub fn gemv_f32rows_module(m: u32, k: u32, local: u32) -> Vec<u32> {
    assert!(
        local.is_multiple_of(32) && local.is_power_of_two(),
        "local {local} must be a power-of-two multiple of 32 (one warp per row)"
    );
    let rows_per_wg = local / 32;
    let mut k_ = Kb::new();
    let w = k_.ssbo_f(0);
    let x = k_.ssbo_f(1);
    let y = k_.ssbo_f(2);
    let u = k_.uint;
    let f = k_.float;
    let c0 = k_.cu(0);
    let c5 = k_.cu(5);
    let c31 = k_.cu(31);
    let c32 = k_.cu(32);
    let ck = k_.cu(k);
    let cm = k_.cu(m);
    let crpw = k_.cu(rows_per_wg);
    let f0 = k_.cf(0.0);
    let bt = k_.bool_t;
    let tid = k_.local_index();
    let wg = k_.wg_index();
    let row_in_wg = k_.e(OP_SHIFT_RIGHT_LOGICAL2, u, &[tid, c5]);
    let lane = k_.e(OP_BITWISE_AND, u, &[tid, c31]);
    let wg_rows = k_.imul(wg, crpw);
    let row = k_.iadd(wg_rows, row_in_wg);
    let inrange = k_.ult(row, cm);
    k_.iff(inrange, |k| {
        let acc = k.fvar_f();
        k.store_var(acc, f0);
        let base = k.imul(row, ck);
        k.loop_step(lane, ck, c32, |k, kk| {
            let wi = k.iadd(base, kk);
            let wv = k.load_f(w, wi);
            let xv = k.load_f(x, kk);
            let p = k.fmul(wv, xv);
            let a0 = k.load_var_f(acc);
            let a1 = k.fadd(a0, p);
            k.store_var(acc, a1);
        });
        let accv = k.load_var_f(acc);
        let sum = k.sg_fadd(accv);
        let is0 = k.e(OP_IEQ, bt, &[lane, c0]);
        k.iff(is0, |k| {
            k.store_f(y, row, sum);
        });
    });
    k_.finish(local)
}

/// [`gemv_f32rows_module`] as bytes.
pub fn gemv_f32rows_bytes(m: u32, k: u32, local: u32) -> Vec<u8> {
    gemv_f32rows_module(m, k, local)
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect()
}
