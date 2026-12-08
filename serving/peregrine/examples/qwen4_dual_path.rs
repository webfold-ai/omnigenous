//! ONE process, ONE load, BOTH paths on the same prompt ids: the rank probe's flow (session
//! built with the prefill params, boundary read, continuation call) and the generate example's
//! flow (session built with the decode params, prefill pass, decode pass). At the end of prefill
//! and after every decode step of each path this prints the emitted token and the top 5 ids and
//! logits of the boundary the next step samples from — the divergence read off the transcript,
//! not inferred.
//!
//! The per-step dump decomposes each decode loop into `max_tokens = 1` calls: with
//! `GenParams::default`'s sampler (temperature 0, top_p 1, rep_pen 1 — all off, greedy argmax)
//! that is the same computation as the one-shot loop, step for step.
//!
//! ```sh
//! cargo run --release -p peregrine --example qwen4_dual_path -- <file1.gguf> [q4]
//! ```

use peregrine::serve::{gguf::tokenizer_for, Engine, GenParams, Precision, Tokenizer};

/// "The capital of France is", the ids both previous runs reported.
const PROMPT: [usize; 5] = [760, 6511, 314, 9338, 369];

fn dump(tk: &Tokenizer, tag: &str, step: usize, emitted: Option<usize>, logits: &[f32]) {
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    let top = idx
        .iter()
        .take(5)
        .map(|&i| format!("{}:{:.4} {:?}", i, logits[i], tk.decode(&[i])))
        .collect::<Vec<_>>()
        .join("  ");
    let em = emitted
        .map(|t| format!("emit {} {:?}", t, tk.decode(&[t])))
        .unwrap_or_else(|| "emit —".into());
    println!("[{tag} step {step}] {em} · top5 {top}");
}

/// One path: prefill, boundary dump, then `steps` single-token decode calls, each dumping the
/// emitted token and the boundary the NEXT step samples from.
fn run_path(
    engine: &Engine,
    tk: &Tokenizer,
    tag: &str,
    prompt: &[usize],
    sess_params: &GenParams,
    prefill_params: &GenParams,
    steps: usize,
) -> Vec<usize> {
    let mut sess = engine.new_session(sess_params);
    engine.session_generate_stream(&mut sess, prompt, prefill_params, |_| true);
    dump(tk, tag, 0, None, sess.last_logits());
    let one = GenParams {
        max_tokens: 1,
        ..*prefill_params
    };
    let mut out = Vec::new();
    for k in 1..=steps {
        // the session grows BEYOND `prompt` after the first call, and `is_prefix_of` then fails
        // (the session is longer than the prompt) — each call would rewind to a fresh state and
        // re-fold the bare prompt, re-emitting boundary 0 forever. The turn API's own rule: the
        // caller hands the FULL covered stream, so pass prompt + everything emitted so far.
        let mut full = prompt.to_vec();
        full.extend_from_slice(&out);
        let got = engine.session_generate_stream(&mut sess, &full, &one, |_| true);
        let t = got[0];
        out.push(t);
        dump(tk, tag, k, Some(t), sess.last_logits());
        if Some(t) == one.eos {
            break;
        }
    }
    let text: String = out.iter().map(|&t| tk.decode(&[t])).collect();
    println!("[{tag} text] {text:?}");
    out
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = args
        .first()
        .cloned()
        .expect("usage: qwen4-dual-path <file1.gguf> [precision]");
    let prec = args
        .get(1)
        .and_then(|s| Precision::parse(s))
        .unwrap_or(Precision::Q4);

    let t0 = std::time::Instant::now();
    let engine = Engine::load(&dir, prec, 0);
    eprintln!(
        "[load] {dir} at {prec:?} in {:.1} s",
        t0.elapsed().as_secs_f64()
    );
    let tk = tokenizer_for(&dir);
    let prompt = PROMPT.to_vec();

    // PATH R — the rank probe's flow: the session is built with the PREFILL params and the
    // continuation call carries max_tokens.
    let pr = GenParams {
        max_tokens: 0,
        temperature: 0.0,
        eos: tk.eos_id(),
        ..GenParams::default()
    };
    let _p2 = GenParams {
        max_tokens: 24,
        ..pr
    };
    let r = run_path(&engine, &tk, "R", &prompt, &pr, &pr, 24);

    // PATH G — the generate example's flow: the session is built with the DECODE params and the
    // prefill runs under `max_tokens = 0`.
    let pg = GenParams {
        max_tokens: 32,
        temperature: 0.0,
        eos: tk.eos_id(),
        ..GenParams::default()
    };
    let prefill_pg = GenParams {
        max_tokens: 0,
        ..pg
    };
    let g = run_path(&engine, &tk, "G", &prompt, &pg, &prefill_pg, 32);

    let agree = r.iter().zip(g.iter()).take_while(|(a, b)| a == b).count();
    println!(
        "[dual-path] R {} tokens, G {} tokens, first {} steps agree; R[0] {} G[0] {}",
        r.len(),
        g.len(),
        agree,
        r.first().copied().unwrap_or(0),
        g.first().copied().unwrap_or(0),
    );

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
