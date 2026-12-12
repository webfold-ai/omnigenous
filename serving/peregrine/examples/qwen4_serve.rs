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
//!
//! The KV capacity, the longest context the server accepts, is the library's `kv_cap` (4096
//! tokens by default) and must be set before the model loads: `SERVEFOLD_KV_CAP=<tokens>` raises
//! it. On the device chain a token of state costs about 21.8 KB (22,015 bytes measured on the
//! real model; `docs/STATE.md`, section 3), so 65536 is about 1.4 GB of video memory. The CPU
//! reference state keeps K and V as f64: 92,160 bytes a token, about 6 GB at that capacity.

use peregrine::serve::{gguf::tokenizer_for, server, set_kv_cap, Engine, Precision};
use std::io::Write;
use std::sync::Arc;

fn main() {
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

    if let Ok(v) = std::env::var("SERVEFOLD_KV_CAP") {
        let n: usize = v
            .trim()
            .parse()
            .unwrap_or_else(|_| panic!("SERVEFOLD_KV_CAP={v}: not a token count"));
        set_kv_cap(n);
        println!("[kv] capacity {n} tokens");
    }
    let t0 = std::time::Instant::now();
    let engine = Engine::load(&path, prec, 0);
    println!(
        "[load] {path} at {prec:?} in {:.1} s",
        t0.elapsed().as_secs_f64()
    );
    let tok = Arc::new(tokenizer_for(&path));
    let served = server::serve(Arc::new(engine), tok, &addr, 256);
    // THE CLEAN EXIT (the speed slice's exit fix, peewee/vram-pool 45fdffbc): `serve` returns
    // only when the listener is refused; a normal return would run the C atexit Vulkan
    // teardown behind the engine's live contexts — the exit-time segfault the pool arms
    // measured (rc=139). libc's exit_group runs no atexit handler; stdout and stderr flush
    // first. std has no `_exit`, and `std::process::exit` runs exactly the atexit that faults.
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    match served {
        Ok(()) => unsafe { libc::_exit(0) },
        Err(err) => {
            eprintln!("qwen4_serve: serving {addr} failed: {err}");
            let _ = std::io::stderr().flush();
            unsafe { libc::_exit(1) }
        }
    }
}
