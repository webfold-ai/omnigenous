//! Load a real index entrant (GLiDE-9B, Qwen3.5-9B hybrid) on peregrine and exercise the Gram path.
//!
//! ```sh
//! cargo run --release --example glide9b_probe -- <model.gguf> [precision]
//! ```
//!
//! Three things, in order — each one a precondition for the next:
//!
//! 1. the checkpoint **loads and forwards** (`Engine::load` → `forward`), so a served model is a
//!    served model and not a table of shapes;
//! 2. the model **scores text** (`bits_per_token`): real prose must sit far below shuffled text, or
//!    the weights are not the weights;
//! 3. the **Gram path** works on it (`fold_ridge`): a ridge head folded from the checkpoint's own
//!    token stream, which is the same `XᵀX`/`XᵀY`/`chol_solve` the decider uses.

use peregrine::serve::{Engine, Precision};

fn rss_mb() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmRSS:"))
                .and_then(|l| l.split_whitespace().nth(1).map(|v| v.parse::<u64>().ok()))
                .flatten()
        })
        .map(|kb| kb / 1024)
        .unwrap_or(0)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = args
        .first()
        .cloned()
        .unwrap_or_else(|| panic!("usage: glide9b_probe <model.gguf> [f16|q8|q4|q2]"));
    let prec = match args.get(1).map(|s| s.as_str()) {
        Some("f16") => Precision::F16,
        Some("q8") => Precision::Q8,
        Some("q2") => Precision::Q2,
        _ => Precision::Q4,
    };

    let t0 = std::time::Instant::now();
    let engine = Engine::load(&path, prec, 0);
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "loaded {path} at {prec:?} in {load_ms:.0} ms · RSS {} MiB",
        rss_mb()
    );

    let tok = peregrine::serve::gguf::tokenizer_for(&path);
    let ids = tok.encode("which banking intent is: my card was swallowed by the ATM");
    println!(
        "tokenizer: {} tokens for a 10-word request; first ids {:?}",
        ids.len(),
        &ids[..ids.len().min(8)]
    );

    // 2. Does it score text like a model? Prose should be cheaper than the same words shuffled.
    let prose = "i lost my card and need a replacement sent to my home address";
    let shuffled = "card home i my sent replacement to lost and address need a";
    let p = engine.bits_per_token(&tok.encode(prose));
    let s = engine.bits_per_token(&tok.encode(shuffled));
    println!("bits/token  prose {p:.3}  shuffled {s:.3}  (prose < shuffled is the sanity check)");

    // 1b. One forward, so a crash lands here and not inside a benchmark.
    let mut st = engine.new_state();
    let mut last = Vec::new();
    for (pos, &t) in ids.iter().enumerate() {
        last = engine.forward(&mut st, pos, t);
    }
    let (arg, val) = last
        .iter()
        .enumerate()
        .fold((0usize, f64::NEG_INFINITY), |a, (i, &v)| {
            if v > a.1 {
                (i, v)
            } else {
                a
            }
        });
    println!(
        "forward ok: logits[{}]={:.3}, argmax token {arg}",
        last.len(),
        val
    );

    // 3. The Gram path: fold a ridge head from the checkpoint's own stream.
    let t1 = std::time::Instant::now();
    let fold = engine.fold_ridge(&ids, 1e-3, 1.0);
    println!(
        "fold_ridge over {} tokens in {:.2} ms · RSS {} MiB",
        ids.len(),
        t1.elapsed().as_secs_f64() * 1000.0,
        rss_mb()
    );
    let _ = fold;

    // THE CLEAN SHUTDOWN (examples/generate.rs has the full note): the Vulkan contexts live
    // to process end (the never-freed convention; the pinned modelfold has no Drop), and
    // the loader's atexit cleanup has been observed to segfault after a completed run when
    // two or more contexts are live. Everything above is printed; flush and skip the
    // cleanup rather than crash through it.
    {
        use std::io::Write as _;
        let _ = std::io::stdout().flush();
        let _ = std::io::stderr().flush();
    }
    // libc's exit_group: no atexit, no loader teardown (std has no `_exit`; see
    // examples/generate.rs).
    unsafe { libc::_exit(0) };
}
