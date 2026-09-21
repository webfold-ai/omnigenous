//! Chart <-> f32 helpers shared by the merged lane: bf16 rounding, the mirror expander and the
//! single-ROW chart read.

use super::*;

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
    let blocks = p.k / 32;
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
