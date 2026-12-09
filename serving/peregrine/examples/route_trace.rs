//! The route-trace driver: one prompt set in, one sequence traced, prefill and decode both.
//!
//! ```sh
//! cargo run --release -p peregrine --example route_trace -- <model.gguf> <prompt-file> [f16|q8|q4|q2]
//! ```
//!
//! The file is the whole prompt — one user turn; the sets under
//! `examples/data/route-trace-prompts/` carry their own `<|im_start|>` markers and end with a
//! question. Decoding is greedy (temperature 0), so a rerun traces the same tokens.
//!
//! Dials:
//! - `SERVEFOLD_ROUTE_TRACE_FILE=<path>` arms the trace — the record layout is documented in
//!   `src/serve/model/moe.rs` — and every routed use of the run appends there, prefill and
//!   decode alike. Unset, nothing writes and this is generate.rs with a file prompt.
//! - `SERVEFOLD_KV_CAP=<tokens>` raises the KV capacity before the model loads; the
//!   long-context set is longer than the library's 4096-token default.
//! - `SERVEFOLD_GEN_TOKENS=<n>` sets the decode length, 256 by default.
//! - `SERVEFOLD_MOE_TIERS` and friends are the loaders' own gates, read at `Engine::load`.

use peregrine::serve::{gguf::tokenizer_for, set_kv_cap, Engine, GenParams, Precision};
use std::io::Write;
use std::time::Instant;

const DEFAULT_GEN_TOKENS: usize = 256;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = args
        .first()
        .cloned()
        .unwrap_or_else(|| panic!("usage: route_trace <model.gguf> <prompt-file> [f16|q8|q4|q2]"));
    let prompt_file = args.get(1).cloned().unwrap_or_else(|| {
        panic!("route_trace: no prompt file — usage: route_trace <model.gguf> <prompt-file> [prec]")
    });
    let prec = match args.get(2).map(|s| s.as_str()) {
        Some("q4") | None => Precision::Q4,
        Some("q8") => Precision::Q8,
        Some("q2") => Precision::Q2,
        Some("f16") => Precision::F16,
        Some(other) => panic!("unknown precision {other} — use f16|q8|q4|q2"),
    };
    let prompt_text = std::fs::read_to_string(&prompt_file)
        .unwrap_or_else(|err| panic!("route_trace: read {prompt_file}: {err}"));

    if let Ok(t) = std::env::var("SERVEFOLD_ROUTE_TRACE_FILE") {
        println!("[trace] armed: {t}");
    }
    if let Ok(v) = std::env::var("SERVEFOLD_KV_CAP") {
        let n: usize = v
            .trim()
            .parse()
            .unwrap_or_else(|_| panic!("SERVEFOLD_KV_CAP={v}: not a token count"));
        set_kv_cap(n);
        println!("[kv] capacity {n} tokens");
    }
    let max_tokens: usize = match std::env::var("SERVEFOLD_GEN_TOKENS") {
        Err(_) => DEFAULT_GEN_TOKENS,
        Ok(v) if v.trim().is_empty() => DEFAULT_GEN_TOKENS,
        Ok(v) => v
            .trim()
            .parse()
            .unwrap_or_else(|_| panic!("SERVEFOLD_GEN_TOKENS={v}: not a token count")),
    };

    let t0 = Instant::now();
    let engine = Engine::load(&path, prec, 0);
    println!(
        "[load] {path} at {prec:?} in {:.1} s · layers {} · vocab {}",
        t0.elapsed().as_secs_f64(),
        engine.config().layers,
        engine.config().vocab
    );
    let tk = tokenizer_for(&path);
    let prompt: Vec<usize> = tk.encode(&prompt_text);
    println!("[prompt] {prompt_file}: {} tokens", prompt.len());

    let p = GenParams {
        max_tokens,
        temperature: 0.0,
        eos: tk.eos_id(),
        ..GenParams::default()
    };
    // The prefill-only pass: max_tokens = 0 folds the prompt and stops at the boundary read.
    let prefill_p = GenParams { max_tokens: 0, ..p };

    // THE TWO-PASS SPLIT (generate.rs's): prefill only, then the decode loop over the same
    // carried session — the trace marks both passes, and the two tok/s numbers stay honest.
    let mut sess = engine.new_session(&p);
    let t_pre = Instant::now();
    engine.session_generate_stream(&mut sess, &prompt, &prefill_p, |_| true);
    let prefill = t_pre.elapsed();
    // THE DECODE WINDOW'S OWN BILL: the Qwen4 prefill routes per token through the same
    // forward, so its fetches and prefetches are in the counters too — zero them here so the
    // `[speed]` bill states what the DECODE window moved (the simulator's quantities). The
    // caches keep their contents: the prefill warmed them.
    peregrine::serve::model::tier_counters_reset();
    let t_dec = Instant::now();
    let out = engine.session_generate_stream(&mut sess, &prompt, &p, |_| true);
    let decode = t_dec.elapsed();
    let ps = prefill.as_secs_f64().max(1e-9);
    let ds = decode.as_secs_f64().max(1e-9);
    println!(
        "[speed] prompt: {} tok in {:.2} s = {:.1} tok/s · generation: {} tok in {:.2} s = {:.1} tok/s{}",
        prompt.len(),
        prefill.as_secs_f64(),
        prompt.len() as f64 / ps,
        out.len(),
        decode.as_secs_f64(),
        out.len() as f64 / ds,
        peregrine::serve::model::tier_bill_suffix()
    );
    // THE CLEAN SHUTDOWN (generate.rs's): flush, then `_exit` — the loader/ICD atexit teardown
    // has been observed to segfault after a completed run; exit_group runs no atexit handler.
    // The trace survives it: each record is one unbuffered write_all (see moe.rs).
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    unsafe { libc::_exit(0) };
}
