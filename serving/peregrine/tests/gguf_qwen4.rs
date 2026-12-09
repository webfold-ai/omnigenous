//! Integration pins for the Qwen4 GGUF slice (branch `peewee/wire-qwen4-gguf`).
//!
//! What is pinned, and against what:
//!
//! - **Q4_K / Q6_K** — peregrine's whole-tensor dequant vs apeiron's block dequantizer applied
//!   block by block to the same fixture bytes, bit for bit.
//! - **Q5_K** — apeiron implements Q2_K, Q3_K, Q4_K and Q6_K but NO Q5_K, so the reference is
//!   ggml's `dequantize_row_q5_K` written out in this file from the upstream source
//!   (ggml/src/ggml-quants.c), independent of peregrine's implementation.
//! - **IQ4_NL / BF16** — values computed in this file from the published `kvalues_iq4nl` table and
//!   the bf16 definition (`f32::from_bits(b << 16)`).
//! - **Split sets** — `tiny-00001-of-00002.gguf` / `tiny-00002-of-00002.gguf`, written by
//!   `~/factory/peewee-models/write_gguf.py` (regenerate into `PEREGRINE_GGUF_FIXTURES`, default
//!   `/home/ctown-admin/factory/peewee-models/fixtures`). File 2's only tensor ends exactly at EOF,
//!   so a range read that spilled past the tensor would fault at EOF instead of succeeding.
//! - **Q8_0 models on the box** — values recorded BEFORE this change from an independent Python
//!   parse of the files (see the Q8_REFS comment); peregrine must still produce them exactly.

use apeiron::format::quant as aq;
use peregrine::serve::gguf::*;
use std::path::PathBuf;

/// Fixture dir; override with `PEREGRINE_GGUF_FIXTURES` when not on the build box.
fn fixtures() -> PathBuf {
    let dir = std::env::var("PEREGRINE_GGUF_FIXTURES")
        .unwrap_or_else(|_| "/home/ctown-admin/factory/peewee-models/fixtures".into());
    let p = PathBuf::from(dir);
    assert!(
        p.is_dir(),
        "GGUF fixtures missing at {} — regenerate with: python3 ~/factory/peewee-models/write_gguf.py {}",
        p.display(),
        p.display()
    );
    p
}

fn fpath(name: &str) -> String {
    fixtures().join(name).to_string_lossy().into_owned()
}

/// The model dir holding the two Q8_0 smoke models; override with `PEREGRINE_GGUF_MODELS`.
fn models() -> String {
    std::env::var("PEREGRINE_GGUF_MODELS")
        .unwrap_or_else(|_| "/home/ctown-admin/factory/peewee-models".into())
}

/// One recorded Q8_0 row: `(file, tensor, elems, first 16 weights as f32 bits, min, max)`.
type Q8Ref = (&'static str, &'static str, usize, &'static [f32], f32, f32);

/// Recorded from an INDEPENDENT Python parse (struct/`<e`/`<b`) of each file before the Qwen4 slice
/// touched gguf.rs: dims, element count, the first 16 dequantized weights as f32 bit patterns
/// (`d·q`, exact in f32: an 11-bit f16 mantissa times a 7-bit int8 fits in 24 bits), and the
/// min/max weight. Q8_0 is the load path's floor; these rows hold it in place.
const Q8_REFS: [Q8Ref; 2] = [
    (
        "qwen2.5-0.5b-instruct-q8_0.gguf",
        "blk.0.attn_q.weight",
        802_816,
        &[
            f32::from_bits(0xBA96_7800),
            f32::from_bits(0xBB3C_1600),
            f32::from_bits(0x3BF4_8300),
            f32::from_bits(0x3C10_3300),
            f32::from_bits(0x3B16_7800),
            f32::from_bits(0xBB96_7800),
            f32::from_bits(0x3B55_2A00),
            f32::from_bits(0xBA48_A000),
            f32::from_bits(0x3C2F_8C00),
            f32::from_bits(0xBB23_0200),
            f32::from_bits(0xBB9C_BD00),
            f32::from_bits(0x3C61_B400),
            f32::from_bits(0x3BAF_8C00),
            f32::from_bits(0x3A7A_C800),
            f32::from_bits(0xBC10_3300),
            f32::from_bits(0xBA16_7800),
        ],
        f32::from_bits(0xC035_B1C0),
        f32::from_bits(0x402D_2300),
    ),
    (
        "Qwen3-0.6B-Q8_0.gguf",
        "blk.0.attn_q.weight",
        2_097_152,
        &[
            f32::from_bits(0x3B54_1800),
            f32::from_bits(0xBB67_6000),
            f32::from_bits(0xBC4F_4600),
            f32::from_bits(0x3CA6_4D00),
            f32::from_bits(0x3C67_6000),
            f32::from_bits(0xBB67_6000),
            f32::from_bits(0xBB1A_4000),
            f32::from_bits(0x3CA6_4D00),
            f32::from_bits(0xBC4F_4600),
            f32::from_bits(0xBC7A_A800),
            f32::from_bits(0xBA9A_4000),
            f32::from_bits(0x3D0B_CA00),
            f32::from_bits(0x3B1A_4000),
            f32::from_bits(0xBC45_A200),
            f32::from_bits(0xBC10_9C00),
            f32::from_bits(0x399A_4000),
        ],
        f32::from_bits(0xBF17_6440),
        f32::from_bits(0x3F24_54C0),
    ),
];

/// ggml's published `kvalues_iq4nl` (ggml/src/ggml-common.h), the codebook IQ4_NL indexes.
const KVALUES_IQ4NL_PUBLISHED: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// ggml's `get_scale_min_k4`, written out for the Q5_K reference (12 packed scale bytes, eight
/// 6-bit (scale, min) pairs).
fn scale_min_k4(q: &[u8], j: usize) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// One Q5_K block → 256 weights, from ggml's `dequantize_row_q5_K` as written upstream (ggml
/// master, ggml-quants.c): block `{ f16 d; f16 dmin; u8 scales[12]; u8 qh[32]; u8 qs[128] }`, four
/// 64-weight groups, group `b` using scale pair `2b`/`2b+1` and qh bit `2b` (lows) / `2b+1`
/// (highs) — `u1`/`u2` start at 1/2 and rotate left by 2 per group while `qh` stays put.
fn q5_k_reference_block(blk: &[u8]) -> [f32; 256] {
    let d = peregrine::serve::model::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
    let dmin = peregrine::serve::model::f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
    let scales = &blk[4..16];
    let qh = &blk[16..48];
    let qs = &blk[48..176];
    let mut out = [0f32; 256];
    for b in 0..4 {
        let (sl, ml) = scale_min_k4(scales, 2 * b);
        let d1 = d * f32::from(sl);
        let m1 = dmin * f32::from(ml);
        let (sh, mh) = scale_min_k4(scales, 2 * b + 1);
        let d2 = d * f32::from(sh);
        let m2 = dmin * f32::from(mh);
        for l in 0..32 {
            let lo = i32::from(qs[32 * b + l] & 0xF)
                + if u32::from(qh[l]) & (1 << (2 * b)) != 0 {
                    16
                } else {
                    0
                };
            let hi = i32::from(qs[32 * b + l] >> 4)
                + if u32::from(qh[l]) & (2 << (2 * b)) != 0 {
                    16
                } else {
                    0
                };
            out[64 * b + l] = d1 * lo as f32 - m1;
            out[64 * b + 32 + l] = d2 * hi as f32 - m2;
        }
    }
    out
}

/// Q4_K and Q6_K: peregrine's whole-tensor dequant equals apeiron's block dequantizer on the same
/// fixture bytes, element for element, f32 bit patterns included.
#[test]
fn q4_k_and_q6_k_match_apeiron_block_by_block() {
    for (file, ty, ape_ty) in [
        ("fixture-q4_k.gguf", GGML_TYPE_Q4_K, aq::GGML_TYPE_Q4_K),
        ("fixture-q6_k.gguf", GGML_TYPE_Q6_K, aq::GGML_TYPE_Q6_K),
    ] {
        let g = Gguf::open(&fpath(file)).expect(file);
        let t = g.tensor("test.weight").expect(file);
        assert_eq!(t.ggml_type, ty);
        assert_eq!(t.dims, vec![256, 2]);
        let raw = g.tensor_bytes(t).expect(file);
        let got = g.dequant("test.weight").expect(file);
        assert_eq!(got.len(), t.n_elements() as usize);
        let (qk, bb) = block_geom(ty).unwrap();
        let mut exp = [0f32; QK_K];
        for b in 0..raw.len() / bb {
            match ape_ty {
                aq::GGML_TYPE_Q4_K => aq::dequant_q4_k_block(&raw[b * bb..(b + 1) * bb], &mut exp)
                    .expect("apeiron q4_k"),
                _ => aq::dequant_q6_k_block(&raw[b * bb..(b + 1) * bb], &mut exp)
                    .expect("apeiron q6_k"),
            }
            for i in 0..qk {
                assert_eq!(
                    got[b * qk + i].to_bits(),
                    exp[i].to_bits(),
                    "{file}: block {b} element {i}"
                );
            }
        }
    }
}

/// Q5_K: apeiron has no Q5_K dequantizer, so the pin is ggml's algorithm written out in
/// [`q5_k_reference_block`] — applied block by block to the fixture bytes.
#[test]
fn q5_k_matches_ggml_reference() {
    let g = Gguf::open(&fpath("fixture-q5_k.gguf")).unwrap();
    let t = g.tensor("test.weight").unwrap();
    assert_eq!(t.ggml_type, GGML_TYPE_Q5_K);
    let raw = g.tensor_bytes(t).unwrap();
    let got = g.dequant("test.weight").unwrap();
    assert_eq!(got.len(), 512);
    for b in 0..raw.len() / Q5_K_BLOCK_BYTES {
        let exp = q5_k_reference_block(&raw[b * Q5_K_BLOCK_BYTES..(b + 1) * Q5_K_BLOCK_BYTES]);
        for i in 0..QK_K {
            assert_eq!(
                got[b * QK_K + i].to_bits(),
                exp[i].to_bits(),
                "q5_k block {b} element {i}"
            );
        }
    }
}

/// Q5_K group structure, one hand-built block with every value derived in the comments: d = 1.0,
/// dmin = 0.5, scale bytes `[2,3,4,5, 1,1,2,2, 6,7,8,9]` giving pairs 0..3 = (2,1),(3,1),(4,2),(5,2)
/// and pairs 4..7 = (6,0),(7,0),(8,0),(9,0) through ggml's nibble/crumbs packing, qs[l] = 0x21
/// (low nibble 1, high nibble 2) and qh[l] = 0x15 = 0b10101 (bits 0, 2 and 4 set) so groups 0, 1
/// and 2 add 16 to their LOW nibble while every HIGH nibble stays at 2.
#[test]
fn q5_k_group_structure_by_hand() {
    let mut blk = vec![0u8; Q5_K_BLOCK_BYTES];
    blk[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0
    blk[2..4].copy_from_slice(&0x3800u16.to_le_bytes()); // dmin = 0.5
    let scales = [2u8, 3, 4, 5, 1, 1, 2, 2, 6, 7, 8, 9];
    blk[4..16].copy_from_slice(&scales);
    for l in 0..32 {
        blk[16 + l] = 0x15; // qh: bit 0 (group 0 low) and bit 2 (group 1 high)
    }
    for l in 0..128 {
        blk[48 + l] = 0x21; // low nibble 1, high nibble 2
    }
    let mut out = [0f32; QK_K];
    dequant_q5_k_block(&blk, &mut out);
    // group 0, lows (pair (2,1), d1 = 2, m1 = 0.5, qh bit 0 set → q = 1+16): 2·17 − 0.5 = 33.5
    assert_eq!(out[0], 33.5);
    // group 0, highs (pair (3,1), d2 = 3, m2 = 0.5, qh bit 1 clear → q = 2): 3·2 − 0.5 = 5.5
    assert_eq!(out[32], 5.5);
    // group 1, lows (pair (4,2), d1 = 4, m1 = 1, qh bit 2 set → q = 17): 4·17 − 1 = 67
    assert_eq!(out[64], 67.0);
    // group 1, highs (pair (5,2), d2 = 5, m2 = 1, qh bit 3 clear → q = 2): 5·2 − 1 = 9
    assert_eq!(out[96], 9.0);
    // group 2, lows (pair (6,0), d1 = 6, m1 = 0, qh bit 4 set → q = 17): 6·17 = 102
    assert_eq!(out[128], 102.0);
    // group 2, highs (pair (7,0), d2 = 7, m2 = 0, bit 5 clear → q = 2): 14
    assert_eq!(out[160], 14.0);
    // group 3, lows (pair (8,0), d1 = 8, m1 = 0, bit 6 clear → q = 1): 8
    assert_eq!(out[192], 8.0);
    // group 3, highs (pair (9,0), d2 = 9, m2 = 0, bit 7 clear → q = 2): 18
    assert_eq!(out[224], 18.0);
    // and the written-out ggml reference agrees on the whole block
    let exp = q5_k_reference_block(&blk);
    for i in 0..QK_K {
        assert_eq!(out[i].to_bits(), exp[i].to_bits(), "element {i}");
    }
}

/// IQ4_NL: every nibble of the published codebook, the 16-apart nibble order, and the scaling.
#[test]
fn iq4_nl_values_by_hand() {
    // (a) sweep the codebook: one block per nibble value n, d = 1.0; w[j] = KV[n] for j < 16 and
    //     w[j + 16] = KV[n] for j < 16 — the LOW nibble of qs[j] is weight j, the HIGH is j+16.
    for (n, &kv) in KVALUES_IQ4NL_PUBLISHED.iter().enumerate() {
        let byte = ((n << 4) | n) as u8;
        let mut blk = vec![0x00u8, 0x3C]; // d = 1.0
        blk.extend_from_slice(&[byte; 16]);
        let w = dequant_iq4_nl(&blk, 32);
        assert_eq!(w.len(), 32);
        for j in 0..16 {
            assert_eq!(w[j], f32::from(kv), "nibble {n} w[{j}]");
            assert_eq!(w[j + 16], f32::from(kv), "nibble {n} w[{}]", j + 16);
        }
    }
    // (b) the 16-apart pairing is not adjacent: qs[0] = 0x98 → w[0] = KV[8] = 1, w[16] = KV[9] = 13.
    let mut blk = vec![0x00u8, 0x3C, 0x98];
    blk.extend_from_slice(&[0u8; 15]);
    let w = dequant_iq4_nl(&blk, 32);
    assert_eq!(w[0], 1.0);
    assert_eq!(w[16], 13.0);
    assert_eq!(w[1], f32::from(KVALUES_IQ4NL_PUBLISHED[0])); // qs[1] = 0 → both nibbles −127
                                                             // (c) the f16 scale multiplies: d = 0.5 (0x3800) halves everything.
    blk[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
    let w = dequant_iq4_nl(&blk, 32);
    assert_eq!(w[0], 0.5);
    assert_eq!(w[16], 6.5);
}

/// IQ4_NL through the whole reader: Gguf::open → dequant on the fixture file equals the block
/// function applied to the file's own raw bytes (dispatch consistency), and the values come from
/// the published table, not from the crate's copy of it.
#[test]
fn iq4_nl_fixture_dispatch() {
    let g = Gguf::open(&fpath("fixture-iq4_nl.gguf")).unwrap();
    let t = g.tensor("test.weight").unwrap();
    assert_eq!(t.ggml_type, GGML_TYPE_IQ4_NL);
    let raw = g.tensor_bytes(t).unwrap();
    let got = g.dequant("test.weight").unwrap();
    assert_eq!(got.len(), 512);
    for b in 0..16usize {
        let blk = &raw[b * IQ4_NL_BLOCK_BYTES..(b + 1) * IQ4_NL_BLOCK_BYTES];
        let d = peregrine::serve::model::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for j in 0..16usize {
            let lo = f32::from(KVALUES_IQ4NL_PUBLISHED[usize::from(blk[2 + j] & 0xF)]);
            let hi = f32::from(KVALUES_IQ4NL_PUBLISHED[usize::from(blk[2 + j] >> 4)]);
            assert_eq!(
                got[32 * b + j].to_bits(),
                (d * lo).to_bits(),
                "block {b} w[{j}]"
            );
            assert_eq!(
                got[32 * b + j + 16].to_bits(),
                (d * hi).to_bits(),
                "block {b} w[{}]",
                j + 16
            );
        }
    }
}

/// BF16: f32 with its bottom 16 bits dropped. Literal decimal pairs first (derived by hand from
/// the bit layout), then the definition across a deterministic sweep of bit patterns, then the
/// fixture file through the whole reader.
#[test]
fn bf16_widening() {
    // (a) literals: 0x3F80 → 1.0; 0xC090 → 0xC0900000 = −(2²·1.125) = −4.5; 0x42C8 → 0x42C80000
    //     = 2⁶·1.5625 = 100; 0x3E80 → 0.25; 0x0000 → +0.0; 0x8000 → −0.0.
    for (bits, v) in [
        (0x3F80u16, 1.0f32),
        (0xBF80, -1.0),
        (0xC090, -4.5),
        (0x42C8, 100.0),
        (0x3E80, 0.25),
        (0x0000, 0.0),
    ] {
        let raw = bits.to_le_bytes();
        let w = dequant_raw("t", GGML_TYPE_BF16, &raw, 1).unwrap();
        assert_eq!(w.len(), 1);
        assert_eq!(w[0].to_bits(), v.to_bits(), "bf16 {bits:#06x}");
        assert_eq!(
            w[0].to_bits(),
            (u32::from(bits) << 16),
            "bf16 {bits:#06x} widening"
        );
    }
    // (b) −0.0 keeps its sign bit.
    let w = dequant_raw("t", GGML_TYPE_BF16, &0x8000u16.to_le_bytes(), 1).unwrap();
    assert_eq!(w[0].to_bits(), 0x8000_0000);
    // (c) deterministic sweep: widen is exactly `bits << 16`, subnormals included.
    let mut x: u32 = 0x1234_5678;
    for _ in 0..256 {
        let bits = (x & 0xFFFF) as u16;
        let raw = bits.to_le_bytes();
        let w = dequant_raw("t", GGML_TYPE_BF16, &raw, 1).unwrap();
        assert_eq!(w[0].to_bits(), u32::from(bits) << 16, "bf16 {bits:#06x}");
        x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    }
    // (d) the fixture file: dequant equals direct widening of the raw payload.
    let g = Gguf::open(&fpath("fixture-bf16.gguf")).unwrap();
    let t = g.tensor("test.weight").unwrap();
    assert_eq!(t.ggml_type, GGML_TYPE_BF16);
    let raw = g.tensor_bytes(t).unwrap();
    let got = g.dequant("test.weight").unwrap();
    assert_eq!(got.len(), raw.len() / 2);
    for (i, c) in raw.chunks_exact(2).enumerate() {
        assert_eq!(
            got[i].to_bits(),
            u32::from(u16::from_le_bytes(c.try_into().unwrap())) << 16,
            "bf16 fixture element {i}"
        );
    }
}

/// Block geometry: the (weights, bytes) pairs the header arithmetic rests on, and the bits/weight
/// they imply — Q4_K 4.5, Q5_K 5.5, Q6_K 6.5625, IQ4_NL 4.5, BF16 2.0. apeiron's own tests assert
/// the same 144/210 for Q4_K/Q6_K.
#[test]
fn block_geom_sizes() {
    assert_eq!(block_geom(GGML_TYPE_Q4_K), Some((256, 144)));
    assert_eq!(block_geom(GGML_TYPE_Q5_K), Some((256, 176)));
    assert_eq!(block_geom(GGML_TYPE_Q6_K), Some((256, 210)));
    assert_eq!(block_geom(GGML_TYPE_IQ4_NL), Some((32, 18)));
    assert_eq!(block_geom(GGML_TYPE_BF16), Some((1, 2)));
    assert_eq!(8.0 * 144.0 / 256.0, 4.5);
    assert_eq!(8.0 * 176.0 / 256.0, 5.5);
    assert_eq!(8.0 * 210.0 / 256.0, 6.5625);
    assert_eq!(8.0 * 18.0 / 32.0, 4.5);
    // sizing a directory entry of each new type lands on the same byte counts
    let t = GTensor {
        name: "t".into(),
        dims: vec![2048, 512],
        ggml_type: GGML_TYPE_Q4_K,
        offset: 0,
    };
    assert_eq!(t.n_elements(), 1_048_576);
    assert_eq!(t.n_bytes(), Some(4096 * 144));
}

/// The split set: opening EITHER file finds all four tensors, the metadata is whole from either
/// half, and every tensor dequants identically no matter which file's handle found it.
#[test]
fn split_set_opens_all_four_tensors_from_either_file() {
    let names = ["a.weight", "b.weight", "c.weight", "d.weight"];
    let g1 = Gguf::open(&fpath("tiny-00001-of-00002.gguf")).unwrap();
    assert_eq!(g1.splits.len(), 1, "file 1 should carry one sibling");
    assert_eq!(g1.meta_i64("split.count"), Some(2));
    assert_eq!(g1.meta_i64("split.no"), Some(0));
    assert_eq!(g1.meta_i64("split.tensors.count"), Some(4));
    let g2 = Gguf::open(&fpath("tiny-00002-of-00002.gguf")).unwrap();
    assert_eq!(g2.splits.len(), 1, "file 2 should carry one sibling");
    assert_eq!(g2.meta_i64("split.no"), Some(1));
    for n in names {
        assert!(g1.tensor(n).is_some(), "{n} not found from file 1");
        assert!(g2.tensor(n).is_some(), "{n} not found from file 2");
    }
    // types are found intact across the fall-through: d.weight is the IQ4_NL PLE stand-in
    assert_eq!(g1.tensor("d.weight").unwrap().ggml_type, GGML_TYPE_IQ4_NL);
    assert_eq!(g1.tensor("d.weight").unwrap().dims, vec![32, 64]);
    // every tensor dequants bit-identically from either handle
    for n in names {
        let a = g1.dequant(n).unwrap();
        let b = g2.dequant(n).unwrap();
        assert_eq!(a.len(), b.len(), "{n}");
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "{n}[{i}]");
        }
    }
    // the local-vs-sibling split of names matches the files
    assert_eq!(g1.tensor("a.weight").unwrap().offset, 0);
    assert_eq!(g2.tensors.len(), 1);
    assert_eq!(g2.tensors[0].name, "d.weight");
}

/// `dequant_range` over a tensor living in file 2, reached through file 1's handle: the slice of
/// the whole-tensor dequant, element for element; the final block reads cleanly even though the
/// file ends at the tensor's last byte (any spill past the tensor would fault at EOF); and
/// misaligned or out-of-range reads are refused.
#[test]
fn split_range_reads() {
    let g = Gguf::open(&fpath("tiny-00001-of-00002.gguf")).unwrap();
    let whole = g.dequant("d.weight").unwrap();
    assert_eq!(whole.len(), 2048);
    // blocks 8..24 → elements [256, 768)
    let mid = g.dequant_range("d.weight", 256, 512).unwrap();
    assert_eq!(mid.len(), 512);
    for i in 0..512 {
        assert_eq!(
            mid[i].to_bits(),
            whole[256 + i].to_bits(),
            "element {}",
            256 + i
        );
    }
    // the LAST block: file 2 ends exactly at d.weight's last byte, so this can only succeed if
    // the read stayed inside the tensor.
    let last = g.dequant_range("d.weight", 2048 - 32, 32).unwrap();
    assert_eq!(last.len(), 32);
    for i in 0..32 {
        assert_eq!(last[i].to_bits(), whole[2048 - 32 + i].to_bits());
    }
    // a whole-tensor range is the whole tensor
    let all = g.dequant_range("d.weight", 0, 2048).unwrap();
    assert_eq!(all.len(), whole.len());
    // misaligned ranges are refused (not rounded, not truncated)
    assert!(g.dequant_range("d.weight", 8, 32).is_err());
    assert!(g.dequant_range("d.weight", 0, 16).is_err());
    // ranges past the tensor are refused, including an empty range at its end
    assert!(g.dequant_range("d.weight", 2048, 32).is_err());
    assert!(g.dequant_range("d.weight", 0, 2080).is_err());
    // unknown tensors are refused
    assert!(g.dequant_range("nope.weight", 0, 32).is_err());
}

/// A split file whose sibling is missing: `open` reports the sibling path and fails — it must not
/// hang, panic, or come back as a servable half-set.
#[test]
fn missing_sibling_is_an_error() {
    // copy file 1 into a temp dir under its own name, so the `-00001-of-00002` pattern matches and
    // the sibling `tiny-00002-of-00002.gguf` is genuinely absent
    let dir = std::env::temp_dir().join(format!("peregrine-gguf-missing-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let tmp = dir.join("tiny-00001-of-00002.gguf");
    std::fs::copy(fpath("tiny-00001-of-00002.gguf"), &tmp).unwrap();
    let err = match Gguf::open(tmp.to_str().unwrap()) {
        Ok(_) => panic!("open must fail when a named sibling split is missing"),
        Err(e) => e,
    };
    assert!(
        err.contains("00002-of-00002"),
        "error should name the missing sibling, got: {err}"
    );
    let _ = std::fs::remove_file(&tmp);
    let _ = std::fs::remove_dir(&dir);
}

/// The two box Q8_0 models still open and dequantize exactly as before this change (values
/// recorded from an independent parse — see [`Q8_REFS`]).
#[test]
fn q8_0_box_models_dequant_unchanged() {
    for (file, name, n, first, min, max) in Q8_REFS {
        let path = format!("{}/{}", models(), file);
        let g = Gguf::open(&path).unwrap_or_else(|e| {
            panic!("{path}: {e} (run on the build box or set PEREGRINE_GGUF_MODELS)")
        });
        let w = g
            .dequant(name)
            .unwrap_or_else(|e| panic!("{path} {name}: {e}"));
        assert_eq!(w.len(), n, "{file} {name}");
        for (i, exp) in first.iter().enumerate() {
            assert_eq!(w[i].to_bits(), exp.to_bits(), "{file} {name}[{i}]");
        }
        let mn = w.iter().fold(f32::INFINITY, |a, &x| a.min(x));
        let mx = w.iter().fold(f32::NEG_INFINITY, |a, &x| a.max(x));
        assert_eq!(mn.to_bits(), min.to_bits(), "{file} {name} min");
        assert_eq!(mx.to_bits(), max.to_bits(), "{file} {name} max");
    }
}

/// **THE SERVING EXAMPLE'S LOAD PATH KEEPS THE DISK TIER'S EXPERTS OUT OF RAM.** The 2026-12-08
/// 08:31 `qwen4_serve` start (older head) printed a correct plan per layer — tier0 53, tier1 51,
/// tier2 152 — and then STILL packed every disk-tier expert: resident climbed ~440 MB per block
/// to 16 GB. This pins the lazy contract through the example's own entry — `Engine::load` on a
/// split qwen4exp GGUF (engine.rs's qwen4exp arm → `load_model_qwen4exp_gguf` →
/// `load_model_qwen4exp_gguf_tiers(tier_opts_from_env())`): with tier 0 disabled
/// (`SERVEFOLD_MOE_TIER0_BYTES=0`) and a 1-byte tier-1 budget, the planner must send EVERY
/// expert to disk, and the loaded model must hold none of them — every slot an
/// [`ExpertSlot::OnDisk`](peregrine::serve::ExpertSlot) slab, zero resident expert faces —
/// while the same file loaded dense packs all of them and the non-expert weights stay.
#[test]
fn qwen4_serve_load_path_disk_tier_experts_have_zero_resident_bytes() {
    let path = fpath("tiny-qwen4-00001-of-00002.gguf");

    // The dense reference (gate off): every expert packed resident, its faces counted the way
    // `mem_report` counts them.
    let dense = peregrine::serve::Engine::load(&path, peregrine::serve::Precision::Q4, 0);
    let mut slots = 0usize;
    let mut dense_resident_bytes = 0usize;
    for l in &dense.model.layers {
        for slot in &l.experts {
            slots += 1;
            if let Some(w) = slot.resident() {
                dense_resident_bytes += w.gateup.face_bytes().iter().map(|(_, b)| b).sum::<usize>();
                dense_resident_bytes += w.down.face_bytes().iter().map(|(_, b)| b).sum::<usize>();
            }
        }
    }
    assert!(slots > 0, "the fixture has MoE trunk layers");
    assert!(dense_resident_bytes > 0, "the dense load packs the experts");

    // Tiered through the example's path: tier 0 off, tier 1 capped at one byte ⇒ the plan puts
    // every expert on disk. The guard restores the process dials even on a failed assert.
    struct DialGuard;
    impl Drop for DialGuard {
        fn drop(&mut self) {
            std::env::remove_var("SERVEFOLD_MOE_TIERS");
            std::env::remove_var("SERVEFOLD_MOE_TIER0_BYTES");
        }
    }
    std::env::set_var("SERVEFOLD_MOE_TIERS", "1");
    std::env::set_var("SERVEFOLD_MOE_TIER0_BYTES", "0");
    let guard = DialGuard;
    let tiered = peregrine::serve::Engine::load(&path, peregrine::serve::Precision::Q4, 0);
    drop(guard);

    let mut on_disk = 0usize;
    let mut tiered_resident_bytes = 0usize;
    let mut tiered_layers = 0usize;
    for l in &tiered.model.layers {
        let tiers = l
            .tiers
            .as_ref()
            .expect("the tier gate arms a table on every MoE layer");
        tiered_layers += 1;
        assert_eq!(
            tiers.tier.len(),
            l.experts.len(),
            "one planned tier per expert"
        );
        for (e, slot) in l.experts.iter().enumerate() {
            assert_eq!(
                tiers.tier[e], 2,
                "a 1-byte tier-1 budget with tier 0 off plans every expert to disk"
            );
            if slot.resident().is_none() {
                on_disk += 1;
            }
            if let Some(w) = slot.resident() {
                tiered_resident_bytes +=
                    w.gateup.face_bytes().iter().map(|(_, b)| b).sum::<usize>();
                tiered_resident_bytes += w.down.face_bytes().iter().map(|(_, b)| b).sum::<usize>();
            }
        }
    }
    assert!(tiered_layers > 0, "every trunk layer plans tiers");
    assert_eq!(
        on_disk, slots,
        "every expert must be an OnDisk file slab, not a packed one"
    );
    assert_eq!(
        tiered_resident_bytes, 0,
        "the disk tier's experts must contribute ZERO resident bytes"
    );
    // The model itself still loaded: the lm head stays resident beside the empty expert slots,
    // so this pins EXCLUSION of the disk tier, not an empty model. (The qwen4exp token
    // embedding rides as raw checkpoint rows, not a packed `embed` Proj — that face is empty
    // by design on this architecture.)
    let lm = tiered
        .model
        .lm
        .as_ref()
        .expect("the qwen4exp load packs an lm head");
    assert!(
        lm.face_bytes().iter().any(|(_, b)| *b > 0),
        "the non-expert weights stay resident"
    );
}
