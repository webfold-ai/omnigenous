//! **THE ROUTE TALLY'S ORACLE COVERAGE** — the hindsight number for the hot-expert pool's
//! size decision: with the run's own routing in hand, the share of expert uses that would
//! have HIT if the best N experts of each layer had stayed resident.
//!
//! The input is the file `SERVEFOLD_ROUTE_TALLY_FILE=<path>` names — the per-layer,
//! per-expert selection counts one serving run wrote ([`crate::serve::model::
//! route_tally_dump_if_armed`]): a `<layers> <experts>` header, then `<layer> <expert>
//! <count>` lines. The oracle sorts each layer's row, sums its top N counts, and divides
//! the grand sum by the run's total uses — for N = 26, 64, 128 and 256 by default (the
//! resident sets a 2/4/8 GiB pool around the desktop's expert price can hold, plus the
//! full-layer bound). A layer with fewer experts than N is fully covered at its own size.
//!
//! ```sh
//! cargo run --release -p peregrine --example route_oracle -- <tally-file> [N...]
//! ```

use std::fs;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(path) = args.first() else {
        panic!("usage: route_oracle <tally-file> [N...] (top-N sizes, default 26 64 128 256)");
    };
    let ns: Vec<usize> = if args.len() > 1 {
        args[1..]
            .iter()
            .map(|s| {
                s.trim()
                    .parse()
                    .unwrap_or_else(|_| panic!("{s}: not an expert count"))
            })
            .collect()
    } else {
        vec![26, 64, 128, 256]
    };

    let text = fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let mut lines = text.lines();
    let header = lines.next().unwrap_or_else(|| panic!("{path}: empty"));
    let mut h = header.split_whitespace();
    let n_layers: usize = h
        .next()
        .unwrap_or_else(|| panic!("{path}: header is `<layers> <experts>`, got {header:?}"))
        .parse()
        .unwrap_or_else(|_| panic!("{path}: header layers is not a count: {header:?}"));
    let n_experts: usize = h
        .next()
        .unwrap_or_else(|| panic!("{path}: header is `<layers> <experts>`, got {header:?}"))
        .parse()
        .unwrap_or_else(|_| panic!("{path}: header experts is not a count: {header:?}"));
    let mut counts = vec![vec![0u64; n_experts]; n_layers];
    let mut total = 0u64;
    for line in lines {
        let mut f = line.split_whitespace();
        let (l, e, c) = match (f.next(), f.next(), f.next()) {
            (Some(l), Some(e), Some(c)) => (l, e, c),
            _ => panic!("{path}: a line is `<layer> <expert> <count>`, got {line:?}"),
        };
        let l: usize = l
            .parse()
            .unwrap_or_else(|_| panic!("{path}: layer {l:?}: not a number"));
        let e: usize = e
            .parse()
            .unwrap_or_else(|_| panic!("{path}: expert {e:?}: not a number"));
        let c: u64 = c
            .parse()
            .unwrap_or_else(|_| panic!("{path}: count {c:?}: not a number"));
        assert!(
            l < n_layers && e < n_experts,
            "{path}: line {line:?} outside the {n_layers}x{n_experts} the header names"
        );
        counts[l][e] += c;
        total += c;
    }

    println!("{path}: {n_layers} layers x {n_experts} experts, {total} routed uses");
    if total == 0 {
        println!("the run recorded no routed uses — nothing to cover");
        return;
    }
    // ORACLE COVERAGE: per layer the top-N counts, summed over layers, over the run's uses.
    println!("{:>8} {:>12} {:>10}", "top-N", "uses hit", "coverage");
    for n in ns {
        let hit: u64 = counts
            .iter()
            .map(|row| {
                let mut r = row.clone();
                r.sort_unstable();
                r.iter().rev().take(n).sum::<u64>()
            })
            .sum();
        println!(
            "{n:>8} {hit:>12} {:>9.2}%",
            hit as f64 * 100.0 / total as f64
        );
    }
    println!(
        "(oracle = with hindsight; the adaptive pool's measured hits run below it while \
         the hot set still shifts)"
    );
}
