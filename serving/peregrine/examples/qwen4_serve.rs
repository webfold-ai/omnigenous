//! Serve a `qwen4exp` GGUF (split or single-file) through peregrine's OpenAI-shaped HTTP
//! surface: `GET /health`, `GET /v1/models`, `POST /v1/completions`, `POST /v1/chat/completions`.
//!
//! ```sh
//! cargo run --release -p peregrine --example qwen4_serve -- <model.gguf> [addr] [f16|q8|q4|q2]
//! ```
//!
//! The expert-residency dial is the loaders' own gate, read at `Engine::load`:
//! `SERVEFOLD_MOE_TIERS=<bytes>` (the tier-1 CPU-resident budget per layer) with
//! `SERVEFOLD_MOE_TIER0_BYTES` (the device budget; `SERVEFOLD_VRAM_POOL=1` +
//! `SERVEFOLD_VRAM_POOL_BYTES` are the #33 forward's names for it), and `SERVEFOLD_TIER_POLICY`
//! (`lru` | `freq`) for the cache policy. Unset, every expert packs resident byte for byte.

use peregrine::serve::{gguf::tokenizer_for, server, Engine, Precision};
use std::sync::Arc;

fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = args
        .first()
        .cloned()
        .unwrap_or_else(|| panic!("usage: qwen4_serve <model.gguf> [addr] [f16|q8|q4|q2]"));
    let addr = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| String::from("0.0.0.0:8080"));
    let prec = args
        .get(2)
        .map(|s| Precision::parse(s).unwrap_or_else(|| panic!("unknown precision {s}")))
        .unwrap_or(Precision::Q4);

    let t0 = std::time::Instant::now();
    let engine = Engine::load(&path, prec, 0);
    println!(
        "[load] {path} at {prec:?} in {:.1} s",
        t0.elapsed().as_secs_f64()
    );
    let tok = Arc::new(tokenizer_for(&path));
    server::serve(Arc::new(engine), tok, &addr, 256)
}
