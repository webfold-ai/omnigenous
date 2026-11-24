//! `fold_fixture` — the Rust side of the AlgoPerf adapter's equivalence fixture.
//!
//! ```sh
//! cargo run --release --example fold_fixture -- > webtrainer-core/fixtures/fold_fixture.txt
//! ```
//!
//! The AlgoPerf arm is a *Python* submission (the official harness's submission API is Python),
//! so the closed-form fold it runs has to be proven to be *the same fold* as the Rust one in this
//! repository — not a lookalike. This example writes the exact integers of one fold and the exact
//! weights its ridge solve produces, plus the raw `(x, y)` the fold was built from, so the Python
//! side can recompute all three and compare.
//!
//! The format is line-oriented and unambiguous; the reader is
//! `mlperf/algoperf/tests/test_fold_equivalence.py`.

use std::fmt::Write as _;

use webtrainer_core::GramShard;

/// A deterministic splitmix64 — the fixture must be byte-identical on every machine, so no
/// `rand` dependency and no clock.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A uniform draw in `[-1, 1)`.
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64)) * 2.0 - 1.0
    }
}

fn main() {
    const D: usize = 4;
    const OUT_DIM: usize = 2;
    const ROWS: usize = 6;
    const NMAX: u32 = 127;
    const LAMBDA: f64 = 1e-6;

    let mut rng = SplitMix64(0x5EED_1234_ABCD_0001);
    let x: Vec<f64> = (0..ROWS * D).map(|_| rng.next_f64()).collect();
    let y: Vec<f64> = (0..ROWS * OUT_DIM).map(|_| rng.next_f64()).collect();

    // The canonical fold: the direct integer grid (`apeiron::learn::gram::gram_fold_i8`).
    let shard = GramShard::from_direct_int_grid(&x, &y, ROWS, D, OUT_DIM, NMAX);
    let w = shard.solve_ridge(LAMBDA);

    let mut out = String::new();
    out.push_str("# webtrainer-core fold fixture v1\n");
    let _ = writeln!(out, "d {D}");
    let _ = writeln!(out, "out_dim {OUT_DIM}");
    let _ = writeln!(out, "rows {ROWS}");
    let _ = writeln!(out, "nmax {NMAX}");
    let _ = writeln!(out, "lambda {LAMBDA:e}");
    let _ = writeln!(out, "x {}", x.len());
    for chunk in x.chunks(D) {
        let parts: Vec<String> = chunk.iter().map(|v| format!("{v:.17e}")).collect();
        let _ = writeln!(out, "row {}", parts.join(" "));
    }
    let _ = writeln!(out, "y {}", y.len());
    for chunk in y.chunks(OUT_DIM) {
        let parts: Vec<String> = chunk.iter().map(|v| format!("{v:.17e}")).collect();
        let _ = writeln!(out, "row {}", parts.join(" "));
    }
    let _ = writeln!(out, "g {}", shard.g.len());
    for chunk in shard.g.chunks(D) {
        let parts: Vec<String> = chunk.iter().map(|v| v.to_string()).collect();
        let _ = writeln!(out, "row {}", parts.join(" "));
    }
    let _ = writeln!(out, "b {}", shard.b.len());
    for chunk in shard.b.chunks(OUT_DIM) {
        let parts: Vec<String> = chunk.iter().map(|v| v.to_string()).collect();
        let _ = writeln!(out, "row {}", parts.join(" "));
    }
    let _ = writeln!(out, "w {}", w.len());
    for chunk in w.chunks(OUT_DIM) {
        let parts: Vec<String> = chunk.iter().map(|v| format!("{v:.17e}")).collect();
        let _ = writeln!(out, "row {}", parts.join(" "));
    }
    print!("{out}");
}
