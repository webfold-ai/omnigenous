//! The decision surface's request-path latency, measured in process.
//!
//! The surface is the one this crate serves: `POST /decide`, `POST /search`,
//! `POST /v1/systemone` and `GET /health`. The measurement is in process (no socket), so
//! it isolates the request path - the parse, the lift, the read and the response write -
//! from the network and the scheduler.
//!
//! One command, one machine, the same corpus every run:
//!
//! ```sh
//! cargo run --release --example serve_latency
//! ```
//!
//! It prints, per route, the mean and the median and p95 of the per-request time over
//! `REQUESTS` requests, and it repeats the whole set `ROUNDS` times so the spread between
//! rounds is visible. A change inside the spread is not a change.
//!
//! The corpus is synthetic and the numbers are a request-path latency, NOT a quality
//! result: nothing here says the answer is right.

use peregrine_ng::serve::decider::{respond_decider, DeciderExample, FoldDecider};
use std::time::Instant;

/// Requests per route per round.
const REQUESTS: usize = 2_000;
/// Rounds over the whole set.
const ROUNDS: usize = 3;

fn corpus() -> Vec<DeciderExample> {
    let mut out = Vec::new();
    for (i, text) in [
        "who played mavis in hotel transylvania",
        "what is the capital of france",
        "when did the ipod touch 6 gen come out",
        "where did they film hot tub time machine",
        "def parse_iso8601(s: str) -> int:\n    return 0\n",
        "Natalia sold clips to 48 of her friends in April",
    ]
    .iter()
    .enumerate()
    {
        out.push(DeciderExample {
            text: (*text).to_string(),
            is_large: i % 2 == 0,
            needs_search: i % 3 == 0,
            image: None,
        });
    }
    out
}

/// The percentiles of a set of durations, in microseconds.
fn report(name: &str, samples: &mut [f64]) {
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;
    let p50 = samples[samples.len() / 2];
    let p95 = samples[(samples.len() * 95 / 100).min(samples.len() - 1)];
    println!(
        "| {name} | {mean:.3} | {p50:.3} | {p95:.3} |",
        name = name,
        mean = mean,
        p50 = p50,
        p95 = p95
    );
}

fn main() {
    let decider = FoldDecider::fit(&corpus(), 0.05).expect("the decider fits");
    let decide_body = r#"{"text":"who sang the theme song for miami vice"}"#.to_string();
    let systemone_body = r#"{"state":"write a rust function that parses an rfc 3339 timestamp","questions":{"q1":{"type":"choice","criteria":["how to parse a timestamp in rust","how to bake sourdough bread","who won the 1998 world cup"]}}}"#.to_string();

    println!("| route | mean_us | p50_us | p95_us |");
    println!("|---|---|---|---|");
    for round in 0..ROUNDS {
        let mut decide = Vec::with_capacity(REQUESTS);
        let mut systemone = Vec::with_capacity(REQUESTS);
        let mut health = Vec::with_capacity(REQUESTS);
        let mut sink = Vec::new();
        for _ in 0..REQUESTS {
            let t = Instant::now();
            sink.clear();
            let _ = respond_decider(&mut sink, &decider, "POST", "/decide", &decide_body);
            decide.push(t.elapsed().as_secs_f64() * 1e6);

            let t = Instant::now();
            sink.clear();
            let _ = respond_decider(
                &mut sink,
                &decider,
                "POST",
                "/v1/systemone",
                &systemone_body,
            );
            systemone.push(t.elapsed().as_secs_f64() * 1e6);

            let t = Instant::now();
            sink.clear();
            let _ = respond_decider(&mut sink, &decider, "GET", "/health", "");
            health.push(t.elapsed().as_secs_f64() * 1e6);
        }
        report(&format!("/decide round {round}"), &mut decide);
        report(&format!("/v1/systemone round {round}"), &mut systemone);
        report(&format!("/health round {round}"), &mut health);
    }
}
