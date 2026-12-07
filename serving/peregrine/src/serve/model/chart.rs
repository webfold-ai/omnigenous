//! Chart <-> f32 helpers shared by the merged lane: bf16 rounding, the mirror expander and the
//! single-ROW chart read.

use super::*;
use modelfold::simt::Carrier;

pub fn f32_to_bf16(x: f32) -> u16 {
    let b = x.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32;
    let m = b & 0x7fffff;
    if e <= 127 - 15 {
        s
    } else if e >= 127 + 128 {
        s | (0x7f80 - (x.is_sign_negative() as u32 & 0x80) as u16)
    } else {
        (s | ((e - 127 + 127) as u16) << 7) as u16 | (m >> 16) as u16
    }
}

/// Expand a Q4 chart Proj to f32 cpu (for random-access to individual elements in absorbed MLA).
pub fn expand_chart_to_cpu(p: &mut Proj) {
    if !p.cpu.is_empty() || p.m == 0 {
        return;
    }
    let (pack, width, _blocks) = (8usize, 4u32, p.k / 32);
    let unpack_d = |rr: usize, b: usize| -> f32 {
        let v = p.dm[b * p.m + rr];
        f16_to_f32((v & 0xffff) as u16)
    };
    let unpack_lo = |rr: usize, b: usize| -> f32 {
        let v = p.dm[b * p.m + rr];
        f16_to_f32((v >> 16) as u16)
    };
    let get_q = |rr: usize, kk: usize| -> u32 {
        let widx = (kk / pack) * p.m + rr;
        (p.words[widx] >> ((kk % pack) as u32 * width)) & 0xf
    };
    p.cpu = (0..p.m * p.k)
        .map(|idx| {
            let r = idx / p.k;
            let k = idx % p.k;
            let b = k / 32;
            let q = get_q(r, k) as f32;
            unpack_d(r, b) * q + unpack_lo(r, b)
        })
        .collect();
}

/// Dequantize one row from a Q4 chart Proj (no CPU fallback needed for the full matrix).
pub fn chart_get_row(p: &Proj, row: usize) -> Vec<f64> {
    let pack = 8usize;
    let width = 4u32;
    let _blocks = p.k / 32;
    let get_q = |kk: usize| -> u32 {
        let widx = (kk / pack) * p.m + row;
        (p.words[widx] >> ((kk % pack) as u32 * width)) & 0xf
    };
    let unpack_d = |b: usize| -> f32 {
        let v = p.dm[b * p.m + row];
        f16_to_f32((v & 0xffff) as u16)
    };
    let unpack_lo = |b: usize| -> f32 {
        let v = p.dm[b * p.m + row];
        f16_to_f32((v >> 16) as u16)
    };
    (0..p.k)
        .map(|k| {
            let b = k / 32;
            let q = get_q(k) as f32;
            (unpack_d(b) * q + unpack_lo(b)) as f64
        })
        .collect()
}

// ── chart byte accounting ───────────────────────────────────────────────────────────────────────
// Moved verbatim from `serve/gpu.rs`, whose whole module sits behind the `gpu` feature: the MoE
// planner's format choice (`serve/model/moe.rs`) prices candidate carriers with `chart_bytes` on
// the HOST, off the hot path, and the host must not need the gpu feature to run it. Same numbers,
// one definition, two readers — `prefill_tile` and the profiler keep computing the same quantity.

/// Chart bytes for one `m×k` projection: `k/pack` code words + `k/32` scale words, per row.
/// `prefill_tile` computes the identical quantity at `gpu.rs:2072`; it lives here so the profiler
/// and the tiler cannot drift apart.
pub fn chart_bytes(m: u32, k: u32, carrier: Carrier) -> u64 {
    chart_bytes_tl(m, k, carrier, false)
}

/// [`chart_bytes`] with the scale face declared. The two-level face (`tl_face`) stores a `(d8, l8)`
/// BYTE pair per (block, row) packed two rows to a word, plus one f16 super-pair per row — half the
/// per-32 scale stream, and the whole point of the face.
///
/// This is the roofline's DENOMINATOR, so getting it wrong does not just misreport a number: it
/// reports a kernel as closer to the card's limit than it is. The first version of the two-level
/// face left this at the single-level formula, and `DEC_PROF` on the 27B duly claimed 11 735 MB of
/// weight traffic against 11.60 GB actually resident.
pub fn chart_bytes_tl(m: u32, k: u32, carrier: Carrier, two_level: bool) -> u64 {
    if carrier.is_chart() {
        // `code_words_per_row` and not `k / pack`: Carrier::Q3 is TWO planes, and `pack()` only
        // describes the first. Using `pack()` here would undercount the 3-bit chart by a third and
        // report its gemvs as a third closer to the roofline than they are.
        let codes = carrier.code_words_per_row(k) as u64 * m as u64 * 4;
        let scales = if two_level {
            (k / 32) as u64 * m.div_ceil(2) as u64 * 4 + m as u64 * 4
        } else {
            (k / 32) as u64 * m as u64 * 4
        };
        codes + scales
    } else {
        m as u64 * k as u64 * 4 / carrier.pack() as u64
    }
}
