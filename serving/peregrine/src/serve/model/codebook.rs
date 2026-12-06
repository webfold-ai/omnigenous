//! **The Lloyd codebook carrier** — the fit, the dial, and the Q32.32 slab conversion.
//!
//! A projection carried on this face stores [`Proj::cb`] (the codebook, `2^bits` Q32.32 `i64`
//! words) and [`Proj::cbc`] (one code per weight, row major), and serves rows through
//! `row_dot_cb_portable` (rowdot.rs). The fit is [`fit_codebook`]: round the f32 slab ONCE to
//! Q32.32 words, then `apeiron::learn::code::lloyd::lloyd_fit` picks `2^bits` words and a
//! nearest code per weight under its laws L1–L7 (nearest = ascending scan with the lowest
//! index winning ties; centroids = round-half-to-even quotients; `bits` in `2..=8`).
//!
//! **Input convention.** `lloyd_fit` takes the data as Q32.32 `i64` words. The slab arrives
//! f32, so it is rounded ONCE — scale by 2^32, round half away from zero ([`to_q32_32`]) —
//! which is the engine's own f32→Q32.32 convention (apeiron `src/engine/num/dequant.rs`:
//! "`F32::to_q32` adds the half quantum and truncates", i.e. a tie away from zero). The ×2^32
//! and the half-quantum add are exact in f64 (a power of two, and `|s| < 2^52` keeps the sum
//! representable), so the words here are exactly `to_q32`'s.
//!
//! **Off by default.** The dial is `SERVEFOLD_CODEBOOK_BITS` (2..=8; UNSET = OFF) and
//! `SERVEFOLD_CODEBOOK_ITERS` (default 8, passed straight to `lloyd_fit`). With the bits var
//! unset nothing runs, no byte accounting changes, and every load is bit-identical to before.
//!
//! **Not persisted.** The tern3 pack (`tern3_io.rs`) pins its layout to `PACK_MAGIC` /
//! `PACK_VERSION` and reads fixed-width fields past them; adding a face would break the
//! version and every existing file, so the codebook face is re-fitted at load and never saved.

use super::*;
use apeiron::learn::code::lloyd::{self, LloydError};
use modelfold::simt::Carrier;

/// **The f32 → Q32.32 rounding the fit takes** — scale by 2^32, round half away from zero (the
/// engine's convention; the module doc has the exactness argument). Values at or past ±2^31
/// leave the Q32.32 grid: the engine's converter refuses there, `as i64` saturates — the fit is
/// only ever fed weights, many orders below the edge.
pub fn to_q32_32(x: &[f32]) -> Vec<i64> {
    x.iter()
        .map(|&v| {
            let s = f64::from(v) * 4294967296.0; // ×2^32, exact in f64
            let r = if s >= 0.0 { s + 0.5 } else { s - 0.5 };
            // `.trunc`, not `.floor`/`.ceil` — the sign move already made the tie go away from
            // zero, and truncation of `s ± 0.5` is exactly the round-halves-away quotient.
            r.trunc() as i64
        })
        .collect()
}

/// **Fit a codebook to an f32 slab** — [`to_q32_32`], then `apeiron::learn::code::lloyd::lloyd_fit`
/// at `2^bits` words (`bits` in `2..=8`, laws L1–L7) for at most `iters` Lloyd steps, returning
/// `(codebook, codes)` with one code per slab weight. Deterministic: integer arithmetic only,
/// no thread, no float on the kernel path.
pub fn fit_codebook(x: &[f32], bits: u32, iters: u32) -> Result<(Vec<i64>, Vec<u8>), LloydError> {
    let words = to_q32_32(x);
    let f = lloyd::lloyd_fit(&words, bits, iters)?;
    Ok((f.codebook, f.codes))
}

/// **The codebook dial** — `SERVEFOLD_CODEBOOK_BITS` (2..=8, unset = OFF) and
/// `SERVEFOLD_CODEBOOK_ITERS` (default 8). Read once into a `OnceLock`: a getenv per load site
/// takes the env lock, and the dial cannot change under a running load anyway.
pub(crate) fn codebook_dial() -> Option<(u32, u32)> {
    static D: std::sync::LazyLock<Option<(u32, u32)>> = std::sync::LazyLock::new(|| {
        let raw = std::env::var_os("SERVEFOLD_CODEBOOK_BITS")?;
        let bits: u32 = raw
            .to_str()
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| {
                panic!("SERVEFOLD_CODEBOOK_BITS={raw:?} is not an integer in 2..=8")
            });
        assert!(
            (2..=8).contains(&bits),
            "SERVEFOLD_CODEBOOK_BITS={bits} outside 2..=8"
        );
        let iters = match std::env::var_os("SERVEFOLD_CODEBOOK_ITERS") {
            None => 8,
            Some(v) => v
                .to_str()
                .and_then(|s| s.parse().ok())
                .unwrap_or_else(|| panic!("SERVEFOLD_CODEBOOK_ITERS={v:?} is not an integer")),
        };
        Some((bits, iters))
    });
    *D
}

/// The activation face the codebook row dot consumes — the SAME per-32-block int8 absmax
/// quantization the q4/q2 charts take in `cpu_matvec_f32_with` (scale `mx/127`, ties away from
/// zero by `.round()`), with a shorter tail block when `k % 32 != 0`. Returns `(xq, xs)`: the
/// int8 codes and each block's scale.
pub(crate) fn quantize_act_cb(xf: &[f32]) -> (Vec<i8>, Vec<f32>) {
    let mut xq = vec![0i8; xf.len()];
    let mut xs = Vec::with_capacity(xf.len().div_ceil(32));
    let mut bl = 0usize;
    while bl < xf.len() {
        let len = 32.min(xf.len() - bl);
        let seg = &xf[bl..bl + len];
        let mx = seg.iter().fold(0f32, |m, &v| m.max(v.abs()));
        let sc = if mx > 0.0 { mx / 127.0 } else { 1.0 };
        xs.push(sc);
        for (q, &v) in xq[bl..bl + len].iter_mut().zip(seg) {
            *q = (v / sc).round() as i8;
        }
        bl += len;
    }
    (xq, xs)
}

/// **Carry a packed projection on the codebook face**: fit `slab` (the row-major f32 the pack
/// just read, `p.m·p.k` values in the pack's part order), store `(cb, cbc)`, and release every
/// face the codebook replaces — [`shed_dead_faces`]' move taken one step further, because a
/// codebook projection has NO device face for anything to upload: the row chart
/// (`rowq`/`rowq2`/`rowq2s` with their scales), the f16 row face, the two-level pair, the
/// GPU/portable chart (`words`/`dm`/`dmf`) and the 3-trit planes are all dead weight the moment
/// `cb` is filled. The f32 mirror stays only when `keep_mirror` — a reference face, exactly
/// `shed_dead_faces`' rule.
///
/// `SERVEFOLD_CODEBOOK_STATS=1` prints one line per fit: shapes, convergence, the relative
/// reconstruction error against the f32 slab, and the served bits/weight of the new face.
pub(crate) fn apply_codebook_fit(
    p: &mut Proj,
    slab: &[f32],
    bits: u32,
    iters: u32,
    keep_mirror: bool,
) {
    assert_eq!(
        slab.len(),
        p.m * p.k,
        "codebook fit slab must be the whole projection (m·k values)"
    );
    let words = to_q32_32(slab);
    let f = lloyd::lloyd_fit(&words, bits, iters)
        .unwrap_or_else(|e| panic!("codebook fit failed on a {}x{} projection: {e:?}", p.m, p.k));
    p.cb = f.codebook;
    p.cbc = f.codes;
    p.words = Vec::new();
    p.dm = Vec::new();
    p.dmf = Vec::new();
    p.rowq = Vec::new();
    p.dfr = Vec::new();
    p.lofr = Vec::new();
    p.rowq2 = Vec::new();
    p.rowq2s = Vec::new();
    p.dsb = Vec::new();
    p.rowh = Vec::new();
    p.qsub = Vec::new();
    p.qsup = Vec::new();
    p.planes = Vec::new();
    if !keep_mirror {
        p.cpu = Vec::new();
    }
    if std::env::var_os("SERVEFOLD_CODEBOOK_STATS").is_some() {
        // relative reconstruction error against the f32 slab the fit read: ||x − deq|| / ||x||
        let (mut num, mut den) = (0f64, 0f64);
        for (i, &v) in slab.iter().enumerate() {
            let d = f64::from(v) - p.cb[usize::from(p.cbc[i])] as f64 / 4294967296.0;
            num += d * d;
            den += f64::from(v) * f64::from(v);
        }
        let rel = num.max(0.0).sqrt() / den.max(1e-30).sqrt();
        let n = p.m * p.k;
        eprintln!(
            "[codebook] {}x{} · 2^{bits} codes · converged={} · rel f32 err {:.3}% · {:.3} bpw served",
            p.m,
            p.k,
            f.converged,
            100.0 * rel,
            p.served_bytes() as f64 * 8.0 / n.max(1) as f64,
        );
    }
}

/// **[`pack_proj`] + the dial**: pack `carrier` as usual, then — only when
/// `SERVEFOLD_CODEBOOK_BITS` is set — fit the codebook face from the SAME bf16 sources the pack
/// just read and release the faces it replaces. With the dial unset this IS `pack_proj`, bit
/// for bit, on every load.
pub(crate) fn pack_proj_codebook(
    carrier: Carrier,
    rows: &[&[u16]],
    k: usize,
    mirror: bool,
) -> Proj {
    let mut p = pack_proj(carrier, rows, k, mirror);
    if let Some((bits, iters)) = codebook_dial() {
        let slab: Vec<f32> = rows
            .iter()
            .flat_map(|r| r.iter().map(|&h| bf16_to_f32(h)))
            .collect();
        apply_codebook_fit(&mut p, &slab, bits, iters, mirror);
    }
    p
}
