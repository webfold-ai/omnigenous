//! Serve a Hugging Face model directory through peregrine's public API and generate greedily on
//! CPU: `Engine::load`, one session, and the honest two-pass prompt/generation split.
//!
//! ```sh
//! cargo run --release --locked -p peregrine --example generate -- <model-dir> [prompt] [f16|q8|q4|q2]
//! ```
//!
//! Loads the model directory with `Engine::load` (the hybrid loader is selected by detection,
//! `DecodeState::Hybrid` by `cfg.dn`), prefills the prompt, decodes up to 32 tokens greedily
//! (`temperature 0`), printing each token's piece as decoded from `tokenizer.json`'s vocab,
//! and reports prompt and generation tokens per second.

use peregrine::serve::{Engine, GenParams, Precision};
use std::io::Write;
use std::time::Instant;

const DEFAULT_PROMPT: &str = "<|im_start|>user\nTell me an interesting fact about the universe.\
<|im_end|>\n<|im_start|>assistant\n";
const MAX_TOKENS: usize = 32;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = args
        .first()
        .cloned()
        .unwrap_or_else(|| panic!("usage: generate <model-dir> [prompt] [f16|q8|q4|q2]"));
    let prompt_text = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| DEFAULT_PROMPT.to_string());
    // Q4, not F16/Q8: the hybrid loader sheds the f32 mirror (`mirror = false`), and F16/Q8's
    // declared CPU serving face IS that mirror (`declared_cpu_face`), so their matvecs read an
    // empty face. Q4 (rowq) and Q2 (rowq2) carry their own packed charts and serve on CPU.
    let prec = match args.get(2).map(|s| s.as_str()) {
        Some("q4") | None => Precision::Q4,
        Some("q8") => Precision::Q8,
        Some("q2") => Precision::Q2,
        Some("f16") => Precision::F16,
        Some(other) => panic!("unknown precision {other} — use f16|q8|q4|q2"),
    };
    // Generation length: `SERVEFOLD_GEN_TOKENS` overrides the 32-token default. A boundary
    // probe needs 32; a measurement of a cache that fills over hundreds of routed calls (the
    // VRAM hot-expert pool's tok/s, hits and misses) needs a longer run, without recompiling.
    let max_tokens: usize = match std::env::var("SERVEFOLD_GEN_TOKENS") {
        Err(_) => MAX_TOKENS,
        Ok(v) if v.trim().is_empty() => MAX_TOKENS,
        Ok(v) => v
            .trim()
            .parse()
            .unwrap_or_else(|_| panic!("SERVEFOLD_GEN_TOKENS={v}: not a token count")),
    };

    let t0 = Instant::now();
    let engine = Engine::load(&dir, prec, 0);
    println!(
        "[load] {dir} at {prec:?} in {:.1} s · layers {} · vocab {}",
        t0.elapsed().as_secs_f64(),
        engine.config().layers,
        engine.config().vocab
    );

    let tk = peregrine::serve::gguf::tokenizer_for(&dir);
    let prompt: Vec<usize> = tk.encode(&prompt_text);
    println!("[prompt] {} tokens:", prompt.len());
    for &id in &prompt {
        println!("  {:>7}  {:?}", id, tk.decode(&[id]));
    }

    let p = GenParams {
        max_tokens,
        temperature: 0.0,
        eos: tk.eos_id(),
        ..GenParams::default()
    };
    // the prefill-only pass: max_tokens = 0 folds the prompt and stops at the boundary read.
    let prefill_p = GenParams { max_tokens: 0, ..p };

    // Two calls over one carried session: the first prefills only, the second finds the prompt
    // already folded (`is_prefix_of`) and runs the pure decode loop — that split is what makes the
    // two tok/s numbers honest.
    let mut sess = engine.new_session(&p);
    let t_pre = Instant::now();
    engine.session_generate_stream(&mut sess, &prompt, &prefill_p, |_| true);
    let prefill = t_pre.elapsed();
    // THE DECODE WINDOW'S OWN BILL (route_trace.rs's): zero the counters between the two
    // passes so the bill states what the decode window moved — the caches keep their
    // prefill-warmed contents.
    peregrine::serve::model::tier_counters_reset();

    println!("[generate] up to {max_tokens} tokens greedy (temperature 0):",);
    let t_dec = Instant::now();
    let out = engine.session_generate_stream(&mut sess, &prompt, &p, |t| {
        print!("{}", tk.decode(&[t]));
        let _ = std::io::stdout().flush();
        true
    });
    let decode = t_dec.elapsed();
    println!();
    println!("[text] {:?}", tk.decode(&out));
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
    // The tier counters are process-global and a tiered run must state its own bill; the per-fetch
    // lines of `fetch_expert` (stderr) carry the misses, this carries the totals — under the same
    // report dial as the loaders' memory report.
    if std::env::var_os("SERVEFOLD_MEM").is_some() {
        use std::sync::atomic::Ordering::Relaxed;
        println!(
            "[tiers] fetches {} (disk misses {}, cache hits {}), {} B moved, {} evictions",
            peregrine::serve::model::TIER_FETCHES.load(Relaxed),
            peregrine::serve::model::TIER_FETCH_MISSES.load(Relaxed),
            peregrine::serve::model::TIER_CACHE_HITS.load(Relaxed),
            peregrine::serve::model::TIER_FETCH_BYTES.load(Relaxed),
            peregrine::serve::model::TIER_EVICTIONS.load(Relaxed),
        );
    }
    // THE ROUTE-TALLY DUMP (`SERVEFOLD_ROUTE_TALLY_FILE=<path>`): the per-layer, per-expert
    // selection counts of this run, when the dial names a file. The oracle coverage — the
    // share of uses the best 26/64/128/256 experts of each layer would have hit — computes
    // from it; nothing writes without the dial.
    peregrine::serve::model::route_tally_dump_if_armed();
    // THE CLEAN SHUTDOWN: flush, then `_exit`. The Vulkan contexts live to process end (the
    // never-freed convention; the pinned modelfold has no Drop), and the loader/ICD atexit
    // cleanup has been observed to segfault intermittently after a completed run — two or
    // more live contexts crash it deterministically. Everything this binary owes is already
    // written: the text, the speeds, the counters above, the dump — flushed now, then the
    // cleanup is skipped rather than crashed through.
    {
        use std::io::Write as _;
        let _ = std::io::stdout().flush();
        let _ = std::io::stderr().flush();
    }
    // libc's exit_group: no atexit handlers, so the Vulkan loader's cleanup never runs.
    // std has no `_exit` — `std::process::exit` runs the very atexit that segfaults.
    unsafe { libc::_exit(0) };
}
