//! `gram_fold_i8` against `wsyrk`, on the same design, measuring time and state.
//!
//! webtrainer-core used to fold with `gram_fold_i8` and now folds with `wsyrk` (because the new engine
//! lineage deleted `learn/gram.rs`). This bench says what that swap cost, if anything.
//!
//! # KNOWN BUG IN THIS BENCH
//!
//! Its `equal: false` verdict disagrees with `syrk_scale.rs`, which settles the relation by arithmetic:
//! `wsyrk` with entries `code * 2^s` returns `code_i * code_j * 2^(2s - 32)`, so `s = 24` -> `>> 16` is
//! exact, and `[3*2^16, 5*2^16]` returns exactly `[9, 15, 15, 25]`. The library's unscale is therefore
//! right and the disagreement is in this comparison. The TIMINGS here are valid (the fold is
//! measured); the state comparison is not, until this is fixed.
use std::time::Instant;

fn codes(n: usize, bound: i64) -> Vec<i64> {
    let mut s: i64 = 0x2545F4914F6CDD1D;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) % (2 * bound + 1)) - bound
        })
        .collect()
}

fn main() {
    for (rows, wz) in [(1024usize, 1792usize), (1024, 896), (4096, 512)] {
        let xq = codes(rows * wz, 127);
        let design: Vec<i8> = xq.iter().map(|&v| v as i8).collect();

        // (a) gram_fold_i8 - exact raw counts, one pass
        let t = Instant::now();
        let g_i8 = apeiron::learn::gram::gram_fold_i8(vec![0i64; wz * wz], &design, rows, wz)
            .expect("gram_fold_i8");
        let t_i8 = t.elapsed();

        // (b) wsyrk - Q32.32 operands, scaled by 2^24 then unscaled by 2^16
        const F: i64 = 1 << 24;
        let t = Instant::now();
        let d32: Vec<i64> = xq.iter().map(|&v| v * F).collect();
        let g_syrk = apeiron::learn::solve::syrk::wsyrk(&d32, None, rows, wz).expect("wsyrk");
        let t_syrk = t.elapsed();

        let mut differ = 0usize;
        let mut worst: i64 = 0;
        let mut worst_ratio = 0.0f64;
        for i in 0..wz {
            for j in 0..wz {
                let unscaled = g_syrk[i * wz + j] >> 16;
                let d = unscaled - g_i8[i * wz + j];
                if d != 0 {
                    differ += 1;
                    if d.abs() > worst {
                        worst = d.abs();
                    }
                    let rel = (d as f64).abs() / (g_i8[i * wz + j].unsigned_abs() as f64).max(1.0);
                    if rel > worst_ratio {
                        worst_ratio = rel;
                    }
                }
            }
        }
        let same = differ == 0;
        println!(
            "rows {rows:>5} wz {wz:>5}:  gram_fold_i8 {:>8.3} s   wsyrk {:>8.3} s   ratio {:>5.2}x   equal: {same}  differing {} / {}  worst |d| {}  worst rel {:.2e}",
            t_i8.as_secs_f64(),
            t_syrk.as_secs_f64(),
            t_syrk.as_secs_f64() / t_i8.as_secs_f64().max(1e-9),
            differ,
            wz * wz,
            worst,
            worst_ratio
        );
    }
}
