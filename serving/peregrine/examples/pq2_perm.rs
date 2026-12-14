//! `pq2_perm` — recover the PQ2_0 code order from ground truth instead of assuming it.
//!
//! peregrine's GGUF reader decodes the PrismML `PQ2_0` block (34 bytes: an fp16 scale, then 32
//! bytes of 2-bit codes) in upstream `TQ2_0`'s plane order, and its own doc records that the
//! order inside a block is a bijection no statistic can settle. With a reference-dequantized copy
//! of the same model (the reference runtime's `llama-quantize --allow-requantize … Q8_0`), the
//! truth is observable: the same tensor, block by block, is the same multiset `{−d, 0, +d}` in a
//! different order. For every pair of positions `(i, j)` this counts the blocks in which
//! peregrine's code at `i` equals the reference's code at `j`; the true image of `i` agrees in
//! every block, every other position in about a third to a half.
//!
//! ```text
//! pq2_perm <original.gguf> <requantized.gguf> [tensor] [max_blocks]
//! ```
//!
//! Prints the vote matrix's winners as a permutation, the agreement per position, and whether the
//! permutation is one of the orders named in the reader (identity = the plane order it assumes).

use peregrine::serve::gguf::{Gguf, GGML_TYPE_PQ2_0, PQ2_0_QK};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (Some(orig), Some(refq)) = (args.first().cloned(), args.get(1).cloned()) else {
        eprintln!("usage: pq2_perm <original.gguf> <requantized.gguf> [tensor] [max_blocks]");
        std::process::exit(64);
    };
    let a = Gguf::open(&orig).expect("open original");
    let b = Gguf::open(&refq).expect("open requantized");
    let name = args.get(2).cloned().unwrap_or_else(|| {
        a.tensors
            .iter()
            .find(|t| t.ggml_type == GGML_TYPE_PQ2_0 && t.dims.len() == 2 && t.dims[0] >= 4096)
            .map(|t| t.name.clone())
            .expect("a PQ2_0 matrix")
    });
    let max_blocks: usize = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(20_000);
    let (ta, tb) = (
        a.tensor(&name).expect("tensor in original"),
        b.tensor(&name).expect("tensor in requantized"),
    );
    println!(
        "tensor {name}: original type {} {:?}, reference type {} {:?}",
        ta.ggml_type, ta.dims, tb.ggml_type, tb.dims
    );
    assert_eq!(ta.dims, tb.dims, "the two files disagree on the shape");
    let k = ta.dims[0] as usize;
    assert!(k.is_multiple_of(PQ2_0_QK));
    // whole rows only; cap the read at max_blocks blocks
    let rows = (max_blocks / (k / PQ2_0_QK)).max(1);
    let n = (rows * k).min(ta.n_elements() as usize);
    let wa = a.dequant_prefix(&name, n).expect("dequant original prefix");
    let wb = b
        .dequant_prefix(&name, n)
        .expect("dequant reference prefix");
    assert_eq!(wa.len(), wb.len());
    let raw_a = a
        .tensor_bytes_prefix(ta, (n / PQ2_0_QK * 34) as u64)
        .expect("raw blocks of the original");
    let nblocks = n / PQ2_0_QK;
    // the vote: M[i][j] = blocks in which peregrine's code at i equals the reference's code at j
    let mut m = vec![0u32; PQ2_0_QK * PQ2_0_QK];
    let mut nz = [0u64; PQ2_0_QK]; // blocks in which peregrine's code at i is nonzero (votes cast)
    let mut hist = [0u64; 3];
    let mut ref_hist = [0u64; 3];
    for blk in 0..nblocks {
        let o = blk * 34;
        let d = peregrine::serve::gguf::pq2_0_scale(&raw_a, blk);
        for i in 0..PQ2_0_QK {
            let cp = code(wa[blk * PQ2_0_QK + i], d);
            let cr = code(wb[blk * PQ2_0_QK + i], d);
            hist[(cp + 1) as usize] += 1;
            ref_hist[(cr + 1) as usize] += 1;
            if cp == 0 {
                continue; // a zero votes for nothing: every zero position would agree
            }
            nz[i] += 1;
            for j in 0..PQ2_0_QK {
                if code(wb[blk * PQ2_0_QK + j], d) == cp {
                    m[i * PQ2_0_QK + j] += 1;
                }
            }
        }
    }
    let mut perm = vec![usize::MAX; PQ2_0_QK];
    let mut weak = 0;
    for i in 0..PQ2_0_QK {
        let (mut best, mut bj) = (0u32, usize::MAX);
        for j in 0..PQ2_0_QK {
            if m[i * PQ2_0_QK + j] > best {
                best = m[i * PQ2_0_QK + j];
                bj = j;
            }
        }
        perm[i] = bj;
        if u64::from(best * 10) < nz[i] * 9 {
            weak += 1;
        }
    }
    let _ = hist;
    let agree: Vec<f64> = perm
        .iter()
        .enumerate()
        .map(|(i, &j)| {
            if j == usize::MAX || nz[i] == 0 {
                0.0
            } else {
                m[i * PQ2_0_QK + j] as f64 / nz[i] as f64
            }
        })
        .collect();
    let min_agree = agree.iter().cloned().fold(f64::MAX, f64::min);
    let mut is_identity = true;
    let mut plane_to_byte_major = true;
    for i in 0..PQ2_0_QK {
        if perm[i] != i {
            is_identity = false;
        }
        // peregrine reads weight l*32+m from byte m, bits 2l; the byte-major order would be m*4+l
        let (l, mm) = (i / 32, i % 32);
        if perm[i] != mm * 4 + l {
            plane_to_byte_major = false;
        }
    }
    println!(
        "blocks {nblocks} ({} rows), peregrine code histogram [-,0,+] {hist:?}, reference {ref_hist:?}",
        n / k
    );
    println!(
        "permutation: identity={is_identity} byte-major(m*4+l)={plane_to_byte_major} weak_positions={weak} min_agreement={min_agree:.4} mean_agreement={:.4}",
        agree.iter().sum::<f64>() / agree.len() as f64
    );
    println!("first 40 images: {:?}", &perm[..40]);
    println!("images 32..72: {:?}", &perm[32..72]);
    // a sortedness check: a true permutation is a bijection
    let mut seen = vec![false; PQ2_0_QK];
    for &j in &perm {
        if j != usize::MAX {
            seen[j] = true;
        }
    }
    println!("bijection: {}", seen.iter().all(|&s| s));
}

/// The ternary code of `w` under block scale `d`: −1, 0 or +1 (ties to 0).
fn code(w: f32, d: f32) -> i32 {
    if d == 0.0 {
        return 0;
    }
    let q = (w / d).round();
    q.clamp(-1.0, 1.0) as i32
}
