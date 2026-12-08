//! The expert-cache hit-rate comparison, runnable on a real trace.
//!
//! ```sh
//! cargo run --release -p peregrine --example expert_cache_sim
//! cargo run --release -p peregrine --example expert_cache_sim -- path/to/trace.txt
//! ```
//!
//! The trace file format: one line per token, the token's routed expert ids separated by spaces,
//! commas or tabs (`12 408 907 ...`). A line that parses to no ids is skipped; anything that is
//! not an id refuses loudly. The expert count is the largest id + 1. Without a file, the three
//! synthetic traces of `expert_cache_tests` run — the stationary skewed trace (activation shares
//! fitted to the published Qwen4-35B-A3B table), the same shape with two alternating prompt
//! regimes every 256 tokens, and a fresh hot set every 64 tokens — and the stationary shares are
//! printed against the published numbers they chase.
//!
//! Every number is measured in-process: plain LRU, static pinning (the hottest experts of the
//! first 256 tokens), and the recency + frequency policy at half-lives 32/128/512 tokens, each
//! at 5%, 10.6% (the published run's 1082-of-10240 slots) and 30% of the expert count.

use peregrine::serve::model::{
    bursty_trace, drifting_trace, format_table, run_comparison, stationary_trace, trace_shares,
    Trace, PUBLISHED_BREAKPOINTS, PUBLISHED_SHARES, TRACE_N_EXPERTS, TRACE_TOPK,
};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1) {
        None => synthetic(),
        Some(path) => real(path),
    }
}

/// The synthetic traces — the same the test runs, printed without assertions.
fn synthetic() {
    const TOKENS: usize = 16_384;
    const SEED: u64 = 0x0C_AF_CA_FE_01;
    let stationary = stationary_trace(TOKENS, TRACE_N_EXPERTS, TRACE_TOPK, SEED);
    let shares = trace_shares(&stationary, TRACE_N_EXPERTS);
    println!("stationary trace shares vs published (model: w(rank) = 0.981^rank + 0.0243):");
    for (at, (got, want)) in PUBLISHED_BREAKPOINTS
        .iter()
        .zip(shares.iter().zip(PUBLISHED_SHARES.iter()))
    {
        println!(
            "  top-{at:<5} experts: measured {:.1}%  published {:.1}%",
            got * 100.0,
            want * 100.0
        );
    }
    let drift = drifting_trace(TOKENS, TRACE_N_EXPERTS, TRACE_TOPK, 256, SEED);
    let bursty = bursty_trace(TOKENS, TRACE_N_EXPERTS, TRACE_TOPK, 64, SEED);
    let mut rows = Vec::new();
    for (name, trace) in [
        ("stationary", &stationary),
        ("drift-256", &drift),
        ("burst-64", &bursty),
    ] {
        rows.extend(run_comparison(name, trace, TRACE_N_EXPERTS as usize));
    }
    print!("{}", format_table(&rows));
}

/// A real trace: one line per token, the routed expert ids.
fn real(path: &str) {
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("expert_cache_sim: read {path}: {e}"));
    let trace: Trace = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            l.split([',', ' ', '\t'])
                .filter(|s| !s.is_empty())
                .map(|s| {
                    s.parse::<u32>().unwrap_or_else(|e| {
                        panic!("expert_cache_sim: {path}: not an expert id: {s:?}: {e}")
                    })
                })
                .collect::<Vec<u32>>()
        })
        .collect();
    assert!(!trace.is_empty(), "expert_cache_sim: {path}: no tokens");
    let uses: usize = trace.iter().map(|t| t.len()).sum();
    let n_experts = trace
        .iter()
        .flatten()
        .max()
        .map(|&m| m as usize + 1)
        .expect("non-empty trace has ids");
    let picks = uses as f64 / trace.len() as f64;
    println!(
        "trace {path}: {} tokens, {uses} uses, {picks:.2} picks/token, {n_experts} experts",
        trace.len()
    );
    let shares = trace_shares(&trace, n_experts as u32);
    println!("measured activation shares:");
    for (at, got) in PUBLISHED_BREAKPOINTS.iter().zip(shares.iter()) {
        println!("  top-{at:<5} experts: {:.1}%", got * 100.0);
    }
    let rows = run_comparison(path, &trace, n_experts);
    print!("{}", format_table(&rows));
}
