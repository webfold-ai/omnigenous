//! The sharded lift, measured on the round-trip's own shape.
//!
//! `embed_tokens` in the recorded round-trip is a `1024 x 896` calibration against `151936` output
//! columns, and its lift cost **267 s** against **0.9 s** for the fold/unlearn. This measures the
//! accumulate at that shape and answers one question: does splitting the rows across threads give
//! the same state faster?
use std::time::Instant;
use webtrainer_core::GramShard;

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
    let (rows, d, k, nmax) = (1024usize, 896usize, 896usize, 127u32);
    let xq = codes(rows * d, 127);
    let yq = codes(rows * k, 127);

    let t = Instant::now();
    let whole = GramShard::from_quantized_codes(&xq, &yq, rows, d, k, nmax);
    let base = t.elapsed();
    println!(
        "1 shard      {:>9.3} s   (rows {rows}, d {d}, k {k}, {:.1} M codes)",
        base.as_secs_f64(),
        ((rows * (d + k)) as f64) / 1e6
    );

    for shards in [2usize, 4, 8] {
        let t = Instant::now();
        let per = rows.div_ceil(shards);
        let mut handles = Vec::new();
        for s in 0..shards {
            let lo = (s * per).min(rows);
            let hi = ((s + 1) * per).min(rows);
            if lo >= hi {
                continue;
            }
            let n = hi - lo;
            let xs = xq[lo * d..hi * d].to_vec();
            let ys = yq[lo * k..hi * k].to_vec();
            handles.push(std::thread::spawn(move || {
                GramShard::from_quantized_codes(&xs, &ys, n, d, k, nmax)
            }));
        }
        let mut acc = GramShard::zeros(d, k, nmax);
        for h in handles {
            acc.merge(&h.join().expect("shard thread"));
        }
        let took = t.elapsed();
        println!(
            "{shards:>2} shards    {:>9.3} s   {:>5.2}x   identical: G {} B {} rows {}",
            took.as_secs_f64(),
            base.as_secs_f64() / took.as_secs_f64(),
            acc.g == whole.g,
            acc.b == whole.b,
            acc.rows == whole.rows
        );
    }
}
