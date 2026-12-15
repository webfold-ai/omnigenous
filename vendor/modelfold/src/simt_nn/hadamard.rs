//! simt_nn::hadamard — the normalized block Walsh–Hadamard transform on an ACTIVATION, with the
//! fold's sign vector and, for the grouped GDN output projection, its tiled→grouped gather: the
//! device half of the PrismML fold. A folded weight is stored in the rotated basis and the
//! reference computes `y = W_f·(H·(s ⊙ (P·x)))`; a chart that keeps the file's bytes therefore
//! needs `H·(s ⊙ (P·x))` on the activation before the gemv — this kernel is that, in place.
//!
//! ONE workgroup (`local` lanes, dispatch `(1,1,1)`) walks the blocks of `x[0..n]` in turn: a
//! block is gathered into shared memory (`x[π(j)]` under a grouped gather, else `x[j]`),
//! multiplied by its sign `s[j]`, transformed in place by `log₂(block)` butterfly stages with a
//! workgroup barrier between stages, scaled by `1/√block` and stored back at `j` — in the GROUPED
//! order the fold's weight rows are indexed in, which is exactly what the as-stored gemv consumes.
//! The algebra is the one peregrine's `model::hadamard` pins on the host (signs BEFORE the
//! transform on activations; the un-fold is its adjoint).
//!
//! Bindings: 0 = x (rw f32, n), 1 = s (f32, n). `block` a power of two; `n % block == 0`.
//! `grouped = Some((hd, nk, rep))` gathers `x[d + hd·k_i + hd·nk·r_i]` into grouped position
//! `j = d + hd·r_i + hd·rep·k_i` (`hd·nk·rep == n`; the gather is a pure index map over the whole
//! width, so a block may straddle key heads — the fold's blocks are blocks of the GROUPED vector).

use super::*;

/// The block FWHT with signs and an optional tiled→grouped gather, in place (see the module doc).
pub fn fwht_sign_module(
    n: u32,
    block: u32,
    local: u32,
    grouped: Option<(u32, u32, u32)>,
) -> Vec<u32> {
    assert!(
        block.is_power_of_two() && block >= 2,
        "block {block} must be a power of two >= 2"
    );
    assert!(
        n.is_multiple_of(block),
        "n = {n} is not a multiple of block {block}"
    );
    assert!(
        local.is_power_of_two(),
        "local {local} must be a power of two"
    );
    if let Some((hd, nk, rep)) = grouped {
        assert_eq!(
            hd * nk * rep,
            n,
            "the grouped GDN shape {hd}×{nk}×{rep} must tile the whole input width {n}"
        );
    }
    let mut k = Kb::new();
    let x = k.ssbo_f(0);
    let s = k.ssbo_f(1);
    let tid = k.gid_comp(0); // one workgroup: gid.x is the lane
    let uint = k.uint;
    let c0 = k.cu(0);
    let c1 = k.cu(1);
    let wg = k.cu(local);
    let cb = k.cu(block);
    let chb = k.cu(block / 2);
    let nb = k.cu(n / block);
    let clog = k.cu(block.trailing_zeros());
    let inv = k.cf((1.0 / (block as f64).sqrt()) as f32);
    let (sh, shp) = k.shared_f32(block);
    let geom = grouped.map(|(hd, nk, rep)| (k.cu(hd), k.cu(hd * nk), k.cu(rep)));
    let cn = k.cu(n);
    // the gather: grouped j = d + hd·(r + rep·k_i) → tiled d + hd·k_i + hd·nk·r (identity ungrouped)
    let gather = |k: &mut Kb, geom: Option<(u32, u32, u32)>, jj: u32| -> u32 {
        match geom {
            Some((chd, chdnk, crep)) => {
                let d = k.umod(jj, chd);
                let q = k.udiv(jj, chd);
                let r = k.umod(q, crep);
                let ki = k.udiv(q, crep);
                let a = k.imul(ki, chd);
                let bb = k.imul(r, chdnk);
                let da = k.iadd(d, a);
                k.iadd(da, bb)
            }
            None => jj,
        }
    };
    // A grouped block reads x across the WHOLE width (the gather is a map over all of x, so a
    // block of the GROUPED vector straddles key heads), and the transform is in place: walked
    // block by block it would read what an earlier block already overwrote — MEASURED, rel 0.86
    // against the host on the 6144-wide GDN projection. So under a gather the signed, gathered
    // vector is staged whole first (n·4 bytes of shared memory: 24 KiB at that width) and the
    // blocks are transformed out of that copy. Ungrouped, a block is its own source and is
    // staged per block (the FFN width is 68 KiB whole, over the shared-memory budget).
    let full = grouped.map(|_| k.shared_f32(n));
    if let Some((fl, flp)) = full {
        k.loop_step(tid, cn, wg, |k, j| {
            let src = gather(k, geom, j);
            let v = k.load_f(x, src);
            let sv = k.load_f(s, j);
            let t = k.fmul(v, sv);
            k.shared_store(fl, flp, j, t);
        });
        k.wg_barrier();
    }
    k.loop_u(c0, nb, |k, b| {
        let base = k.imul(b, cb);
        // into shared: the staged value, or (ungrouped) the sign-times-gather of this block
        k.loop_step(tid, cb, wg, |k, j| {
            let t = match full {
                Some((fl, flp)) => {
                    let jj = k.iadd(base, j);
                    k.shared_load(fl, flp, jj)
                }
                None => {
                    let jj = k.iadd(base, j);
                    let src = gather(k, geom, jj);
                    let v = k.load_f(x, src);
                    let sv = k.load_f(s, jj);
                    k.fmul(v, sv)
                }
            };
            k.shared_store(sh, shp, j, t);
        });
        k.wg_barrier();
        // log₂(block) butterfly stages: pairs (i, i + len) within segments of 2·len
        k.loop_u(c0, clog, |k, st| {
            let len = k.e(OP_SHIFT_LEFT_LOGICAL, uint, &[c1, st]);
            let len2 = k.iadd(len, len);
            k.loop_step(tid, chb, wg, |k, p| {
                let seg = k.udiv(p, len);
                let jj = k.umod(p, len);
                let seg2 = k.imul(seg, len2);
                let i0 = k.iadd(seg2, jj);
                let i1 = k.iadd(i0, len);
                let a = k.shared_load(sh, shp, i0);
                let b = k.shared_load(sh, shp, i1);
                let sum = k.fadd(a, b);
                let dif = k.fsub(a, b);
                k.shared_store(sh, shp, i0, sum);
                k.shared_store(sh, shp, i1, dif);
            });
            k.wg_barrier();
        });
        // the 1/√block normalization, back to global memory in the grouped order
        k.loop_step(tid, cb, wg, |k, j| {
            let v = k.shared_load(sh, shp, j);
            let o = k.fmul(v, inv);
            let t = k.iadd(base, j);
            k.store_f(x, t, o);
        });
        k.wg_barrier();
    });
    k.finish(local)
}

/// [`fwht_sign_module`] as bytes.
pub fn fwht_sign_bytes(
    n: u32,
    block: u32,
    local: u32,
    grouped: Option<(u32, u32, u32)>,
) -> Vec<u8> {
    fwht_sign_module(n, block, local, grouped)
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect()
}
